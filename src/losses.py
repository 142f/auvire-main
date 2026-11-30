import torchvision
import torch.nn as nn
import torch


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
                 soft_classification_floor=0.0, global_rank=0.0, global_rank_margin=1.0,
                 global_rank_k=256, instance_max=0.0, instance_iou=0.9):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.l_focal = 1.0 if "focal" in composition else 0.0
        self.l_diou = 1.0 if "diou" in composition else 0.0
        self.l_sl1 = 1.0 if "sl1" in composition else 0.0
        self.l_rec = 1.0 if "rec" in composition else 0.0
        self.l_det = 1.0 if "det" in composition else 0.0
        # Metric-aligned classification target (S1, main contribution): instead of a
        # hard 1 on every frame inside a fake period, a positive frame is labelled
        # with the IoU its own (detached) regression would reach. The score then
        # already orders by localization quality during training.
        self.soft_classification = bool(soft_classification)
        # Floor on the soft target: a fake frame is never labelled below this value,
        # so early training (where the regressor is still random and the IoU is ~0)
        # still teaches "this frame is fake" instead of "everything is real".
        self.soft_classification_floor = float(soft_classification_floor)
        # N5 (main contribution): a cross-video listwise ranking term. Focal is
        # computed per frame, so nothing in the objective ever compares two frames
        # that live in different videos; at inference AP pools every video into one
        # ranked list, so a positive can be buried under positives of other videos
        # (measured: 99.95% of the proposals ranked above a true positive come from
        # another video). Weight 0.0 keeps the published behaviour bit for bit.
        self.global_rank = float(global_rank)
        self.global_rank_margin = float(global_rank_margin)
        self.global_rank_k = int(global_rank_k)
        # N5-B: per-instance (per GT segment) max-supervision weight; 0.0 = off.
        self.instance_max = float(instance_max)
        self.instance_iou = float(instance_iou)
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

    def global_rank_loss(self, inputs, targets):
        """Pairwise hinge over the pooled (cross-video) ranking list.

        Relevance is the same detached-IoU-gated target S1 uses. Positives are every
        anchor whose relevance exceeds 0.5; the k highest scoring negatives of the
        whole batch form the competitor set, so a positive is only pushed above
        negatives that actually sit above it -- the ones AP@0.95 loses.
        """
        scores, rels = [], []
        for i, inp in enumerate(inputs):
            t = targets[:, :: self.factor[i], :]
            with torch.no_grad():
                pred_left, pred_right = inp[:, :, 1].detach(), inp[:, :, 2].detach()
                inter = torch.minimum(pred_left, t[:, :, 1]) + torch.minimum(pred_right, t[:, :, 2])
                union = torch.maximum(pred_left, t[:, :, 1]) + torch.maximum(pred_right, t[:, :, 2])
                iou = inter / union.clamp(min=1e-8)
                rel = t[:, :, 0] * iou
            scores.append(inp[:, :, 0])
            rels.append(rel)
        s = torch.cat(scores, dim=1).reshape(-1)
        rel = torch.cat(rels, dim=1).reshape(-1)
        # C2: the positive set is defined by the metric it has to serve. AP@0.95 only
        # counts an anchor with IoU>0.95 against a GT segment as a match, so mid-IoU
        # anchors are, at that threshold, exactly the false positives that bury the
        # true ones. C0/C1 used rel>0.5 and therefore pushed mid-IoU anchors up as
        # well (measured: AP@0.5 improved, AP@0.95 fell). Hard-coded to the evaluation
        # threshold, not a tuned knob.
        pos = rel >= 0.95
        k = min(self.global_rank_k, int((~pos).sum()))
        if not bool(pos.any()) or k <= 0:
            return s.sum() * 0.0
        pos_s, pos_r = s[pos], rel[pos]
        neg_s = torch.topk(s.masked_fill(pos, -1e4), k).values
        # C1: violation-only hinge. C0 used softplus, which keeps pushing every
        # positive up even when it already outranks the competitor set; that inflated
        # the whole positive tail and cost 0.50pp at AP@0.5. The hinge is exactly zero
        # for pairs that are already ordered and is normalised by the number of
        # violated pairs, so the term only acts where the ranking is actually wrong.
        scale = self.global_rank_margin if self.global_rank_margin > 0 else 1.0
        hinge = torch.relu((neg_s.unsqueeze(0) - pos_s.unsqueeze(1)) / scale)
        # Normalisation identical to C0 so the only changed element is the loss form.
        return (hinge * pos_r.unsqueeze(1)).sum() / (pos_r.sum() * k + 1e-8)

    def instance_max_loss(self, inputs, targets):
        """N5-B: every GT segment must own at least one confident, well-localised anchor.

        Focal averages over frames, so a video's second segment -- a small share of its
        frames -- contributes almost no gradient (measured on the 3k slice: 60.8% of the
        first segment's frames score >=0.99, only 2.1% of the second segment's do). A max
        over each segment cannot be averaged away, and restricting it to frames whose own
        box already matches the GT (detached IoU >= instance_iou) keeps it from promoting
        anchors that would be false positives at the AP@0.95 threshold.
        """
        inp, t = inputs[0], targets
        score = torch.sigmoid(inp[:, :, 0])
        with torch.no_grad():
            pred_left, pred_right = inp[:, :, 1].detach(), inp[:, :, 2].detach()
            inter = torch.minimum(pred_left, t[:, :, 1]) + torch.minimum(pred_right, t[:, :, 2])
            union = torch.maximum(pred_left, t[:, :, 1]) + torch.maximum(pred_right, t[:, :, 2])
            iou = inter / union.clamp(min=1e-8)
            mask = t[:, :, 0]
            rise = torch.clamp(mask[:, 1:] - mask[:, :-1], min=0.0)
            sid = torch.zeros_like(mask)
            sid[:, 1:] = torch.cumsum(rise, dim=1)
            good = (iou >= self.instance_iou).float() * mask
        n_seg = int(sid.max().item())
        if n_seg <= 0:
            return score.sum() * 0.0
        idx = sid.long()
        best = torch.zeros(score.shape[0], n_seg + 1, device=score.device, dtype=score.dtype)
        best = best.scatter_reduce(1, idx, score * good, reduce="amax", include_self=True)
        present = torch.zeros_like(best).scatter_reduce(1, idx, mask, reduce="amax", include_self=True)
        per_seg = 1.0 - best[:, 1:]
        w = present[:, 1:]
        return (per_seg * w).sum() / w.sum().clamp(min=1.0)

    def num_positives(self, targets):
        den = targets[:, :, 0].sum(dim=-1)
        den[den == 0] = 1
        return den

    def localization_loss(self, inputs, targets):
        return torch.stack(
            [
                (
                    self.l_focal * self.focal(input_, targets[:, :: self.factor[i], :])
                    + self.l_diou * self.diou(input_, targets[:, :: self.factor[i], :])
                    + self.l_sl1 * self.smooth_l1(input_, targets[:, :: self.factor[i], :])
                ).sum(dim=-1)
                / self.num_positives(targets[:, :: self.factor[i], :])
                for i, input_ in enumerate(inputs)
            ],
            dim=-1,
        ).mean(dim=-1)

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
        if self.global_rank > 0.0:
            loss = loss + self.global_rank * self.global_rank_loss(inputs, targets).mean()
        if self.instance_max > 0.0:
            loss = loss + self.instance_max * self.instance_max_loss(inputs, targets).mean()
        return loss.mean()
