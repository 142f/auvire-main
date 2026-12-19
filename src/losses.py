import torchvision
import torch.nn as nn
import torch
import torch.nn.functional as F


def ctr_diou_loss_1d(
    input_offsets: torch.Tensor,
    target_offsets: torch.Tensor,
    reduction: str = "none",
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Distance-IoU Loss (Zheng et. al)
    https://arxiv.org/abs/1911.08287

    This is an implementation that assumes a 1D event is represented using
    the same center point with different offsets, e.g.,
    (t1, t2) = (c - o_1, c + o_2) with o_i >= 0

    Reference code from
    https://github.com/facebookresearch/fvcore/blob/master/fvcore/nn/giou_loss.py

    Args:
        input/target_offsets (Tensor): 1D offsets of size (N, 2)
        reduction: 'none' | 'mean' | 'sum'
                 'none': No reduction will be applied to the output.
                 'mean': The output will be averaged.
                 'sum': The output will be summed.
        eps (float): small number to prevent division by zero
    """
    input_offsets = input_offsets.float()
    target_offsets = target_offsets.float()
    # check all 1D events are valid
    assert (input_offsets >= 0.0).all(), "predicted offsets must be non-negative"
    assert (target_offsets >= 0.0).all(), "GT offsets must be non-negative"

    lp, rp = input_offsets[:, 0], input_offsets[:, 1]
    lg, rg = target_offsets[:, 0], target_offsets[:, 1]

    # intersection key points
    lkis = torch.min(lp, lg)
    rkis = torch.min(rp, rg)

    # iou
    intsctk = rkis + lkis
    unionk = (lp + rp) + (lg + rg) - intsctk
    iouk = intsctk / unionk.clamp(min=eps)

    # smallest enclosing box
    lc = torch.max(lp, lg)
    rc = torch.max(rp, rg)
    len_c = lc + rc

    # offset between centers
    rho = 0.5 * (rp - lp - rg + lg)

    # diou
    loss = 1.0 - iouk + torch.square(rho / len_c.clamp(min=eps))

    if reduction == "mean":
        loss = loss.mean() if loss.numel() > 0 else 0.0 * loss.sum()
    elif reduction == "sum":
        loss = loss.sum()

    return loss


class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma, reduction):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        return torchvision.ops.sigmoid_focal_loss(inputs, targets, self.alpha, self.gamma, self.reduction)


class BCELoss(nn.Module):
    def __init__(self):
        super(BCELoss, self).__init__()
        self.loss_obj = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, inputs, targets):
        return self.loss_obj(inputs, targets)


class CombinedLoss(nn.Module):

    def __init__(self, alpha, gamma, composition, factor, soft_classification=False,
                 soft_classification_floor=0.0,
                 boundary_dist=False, boundary_bins=96, boundary_bin_size=0.5, boundary_dfl_weight=0.25):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.l_focal = 1.0 if "focal" in composition else 0.0
        self.l_diou = 1.0 if "diou" in composition else 0.0
        self.l_sl1 = 1.0 if "sl1" in composition else 0.0
        self.l_rec = 1.0 if "rec" in composition else 0.0
        self.l_det = 1.0 if "det" in composition else 0.0
        # Legacy optional S1 soft classification, not one of the four archived
        # innovations: a positive frame is labelled with the IoU its own detached
        # regression reaches. Off by default; only for the historical S1 arm.
        self.soft_classification = bool(soft_classification)
        # Floor on the soft target: a fake frame is never labelled below this value,
        # so early training (where the regressor is still random and the IoU is ~0)
        # still teaches "this frame is fake" instead of "everything is real".
        self.soft_classification_floor = float(soft_classification_floor)
        # BDR: decoupled start/end boundary distributions. Off by default; when
        # off the loss path below is exactly the legacy focal+diou(+sl1) path.
        self.boundary_dist = bool(boundary_dist)
        self.boundary_bins = int(boundary_bins)
        self.boundary_bin_size = float(boundary_bin_size)
        self.boundary_dfl_weight = float(boundary_dfl_weight)
        self.factor = factor
        self.bce = BCELoss()

    def smooth_l1(self, inputs, targets):
        loss = torch.nn.functional.smooth_l1_loss(inputs[:, :, 1:3] / 25, targets[:, :, 1:] / 25, reduction="none")
        loss = loss.mean(dim=-1)
        loss = targets[:, :, 0] * loss
        return loss

    def focal(self, inputs, targets):
        target = targets[:, :, 0]
        if self.soft_classification:
            with torch.no_grad():
                pred_left, pred_right = inputs[:, :, 1].detach(), inputs[:, :, 2].detach()
                gt_left, gt_right = targets[:, :, 1], targets[:, :, 2]
                intersection = torch.minimum(pred_left, gt_left) + torch.minimum(pred_right, gt_right)
                union = torch.maximum(pred_left, gt_left) + torch.maximum(pred_right, gt_right)
                iou = intersection / union.clamp(min=1e-8)
            if self.soft_classification_floor > 0.0:
                iou = self.soft_classification_floor + (1.0 - self.soft_classification_floor) * iou
            target = target * iou
        loss = torchvision.ops.sigmoid_focal_loss(
            inputs[:, :, 0],
            target,
            self.alpha,
            self.gamma,
            "none",
        )
        return loss

    def diou(self, inputs, targets):
        loss = ctr_diou_loss_1d(
            input_offsets=inputs[:, :, 1:3].reshape((-1, 2)),
            target_offsets=targets[:, :, 1:].view(-1, 2),
            reduction="none",
        ).view(inputs.shape[0], inputs.shape[1])
        loss = targets[:, :, 0] * loss
        return loss

    def num_positives(self, targets):
        den = targets[:, :, 0].sum(dim=-1)
        den[den == 0] = 1
        return den

    def boundary_distribution_loss(self, inputs, targets):
        """DFL on decoupled per-frame start/end boundary distributions.

        inputs: [B, T, 3 + 2*num_bins]; channels 3:3+B are start logits and
        3+B:3+2B are end logits. targets: [B, T, 3] with target[:, :, 1:3] as
        continuous left/right offsets in frames. Returns per-sample loss [B].
        """
        bins = self.boundary_bins
        bin_size = self.boundary_bin_size
        mask = targets[:, :, 0] > 0
        if not bool(mask.any()):
            return inputs.sum() * 0.0

        def dfl(logits, y):
            y = y.clamp(min=0.0, max=(bins - 1) * bin_size)
            pos = y / bin_size
            lo = pos.floor().long().clamp(min=0, max=bins - 1)
            hi = (lo + 1).clamp(max=bins - 1)
            w_hi = (pos - lo.to(y.dtype)).clamp(min=0.0, max=1.0)
            w_lo = 1.0 - w_hi
            logp = F.log_softmax(logits, dim=-1)
            loss = -(
                logp.gather(-1, lo.unsqueeze(-1)).squeeze(-1) * w_lo
                + logp.gather(-1, hi.unsqueeze(-1)).squeeze(-1) * w_hi
            )
            return loss

        start_logits = inputs[:, :, 3:3 + bins][mask]
        end_logits = inputs[:, :, 3 + bins:3 + 2 * bins][mask]
        left = targets[:, :, 1][mask]
        right = targets[:, :, 2][mask]
        flat = dfl(start_logits, left) + dfl(end_logits, right)
        out = torch.zeros(inputs.shape[0], dtype=flat.dtype, device=flat.device)
        rows = mask.nonzero(as_tuple=False)[:, 0]
        out.index_add_(0, rows, flat)
        return out / self.num_positives(targets)

    def localization_loss(self, inputs, targets):
        losses = []
        for i, input_ in enumerate(inputs):
            target_ = targets[:, :: self.factor[i], :]
            loss_ = (
                self.l_focal * self.focal(input_, target_)
                + self.l_diou * self.diou(input_, target_)
                + self.l_sl1 * self.smooth_l1(input_, target_)
            ).sum(dim=-1) / self.num_positives(target_)
            if self.boundary_dist:
                loss_ = loss_ + self.boundary_dfl_weight * self.boundary_distribution_loss(input_, target_)
            losses.append(loss_)
        return torch.stack(losses, dim=-1).mean(dim=-1)

    def detection_loss(self, inputs, targets):
        alpha = 4
        video_level_inputs = [
            torch.sum(input_[:, :, 0] * torch.softmax(alpha * input_[:, :, 0], dim=-1), dim=-1) for input_ in inputs
        ]
        video_level_targets = [torch.any(targets[:, :, 0], dim=-1).float() for _ in inputs]
        return torch.stack(
            [self.bce(input_, target_) for input_, target_ in zip(video_level_inputs, video_level_targets)], dim=-1
        ).mean(dim=-1)

    def reconstruction_loss(self, dissimilarity, targets):
        fakes = torch.any(targets[:, :, 0], dim=-1).view(-1, 1)
        masked_dissimilarity = dissimilarity.masked_fill(fakes, 0.0)
        return masked_dissimilarity.mean(dim=-1)

    def forward(self, inputs, targets, errors):
        loss_loc = self.localization_loss(inputs, targets)
        loss_det = self.detection_loss(inputs, targets)
        loss_rec = self.reconstruction_loss(errors, targets)
        loss = (loss_loc + self.l_det * loss_det + self.l_rec * loss_rec) / (1 + self.l_det + self.l_rec)
        return loss.mean()
