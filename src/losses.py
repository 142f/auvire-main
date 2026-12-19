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


def _iou_1d_offsets(pred_left, pred_right, gt_left, gt_right, eps: float = 1e-8):
    """1-D IoU of predicted and GT intervals sharing the anchor's centre frame."""
    inter = torch.minimum(pred_left, gt_left) + torch.minimum(pred_right, gt_right)
    union = torch.maximum(pred_left, gt_left) + torch.maximum(pred_right, gt_right)
    return inter / union.clamp(min=eps)


class BCELoss(nn.Module):
    def __init__(self):
        super(BCELoss, self).__init__()
        self.loss_obj = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, inputs, targets):
        return self.loss_obj(inputs, targets)


class CombinedLoss(nn.Module):

    def __init__(self, alpha, gamma, composition, factor, soft_classification=False,
                 soft_classification_floor=0.0,
                 tal: bool = False, tal_alpha: float = 1.0, tal_beta: float = 2.0, tal_topk: int = 8,
                 qpta: bool = False,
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
        # QPTA (quality-protected task alignment): TAL assignment + always protect
        # the per-segment argmax-q anchor from score-driven exclusion; protected
        # anchor gets target q (its own quality) instead of normalised t_hat.
        # Separate switch qpta=True (does not enable TAL's unguarded assignment);
        # master flag self.tal is kept for the shared warm-up/eval branch.
        if bool(tal) and bool(qpta):
            raise ValueError("tal and qpta are mutually exclusive; enable qpta alone")
        self.tal_qpta = bool(qpta)
        # TAL v1 (task-aligned learning, TOOD ICCV 2021 / Rank-DETR NeurIPS 2023):
        # quality-aware top-k positive assignment + soft alignment target, 0 new
        # parameters. Off by default; off (or eval/no_grad) is the legacy path.
        self.tal = bool(tal or qpta)
        self.tal_alpha = float(tal_alpha)
        self.tal_beta = float(tal_beta)
        self.tal_topk = int(tal_topk)
        if self.tal:
            if self.tal_alpha < 0.0 or self.tal_beta <= 0.0:
                raise ValueError("tal_alpha must be >= 0 and tal_beta must be positive")
            if self.tal_topk <= 0:
                raise ValueError("tal_topk must be a positive integer")
            if bool(boundary_dist):
                raise ValueError("tal is mutually exclusive with boundary_dist")
            if bool(soft_classification):
                raise ValueError("tal is mutually exclusive with soft_classification")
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

    def task_aligned_targets(self, input_, target_, factor):
        """TAL v1: quality-aware top-k positive assignment + soft alignment target.

        Every in-segment anchor is a candidate positive. For each GT segment the
        alignment metric t = p^tal_alpha * q^tal_beta (p = sigmoid logit, q = 1-D
        IoU between the anchor's decoded interval and the GT interval, both
        detached) ranks the candidates, and the top-k anchors of that segment at
        this pyramid level are kept. Kept anchors receive the detached soft target
        t_hat = t / max(t) * max(q) over the kept set; the existing focal / DIoU /
        smooth-L1 code then uses t_hat both as the classification target and as the
        per-anchor regression weight, and its normaliser sum(t_hat) is the
        alignment-metric normaliser of TOOD TAL. Anchors outside the top-k become
        negatives (target 0). All quality/target values are computed under no_grad,
        so neither the selection nor the target back-propagates.

        Returns a new [B, T, 3] tensor: column 0 is t_hat (0 off the kept set),
        columns 1:3 keep the GT offsets untouched.
        """
        pos = target_[:, :, 0] > 0
        if not bool(pos.any()):
            return target_
        bn, tn = target_.shape[0], target_.shape[1]
        with torch.no_grad():
            eps = 1e-8
            q = _iou_1d_offsets(
                input_[:, :, 1].detach(), input_[:, :, 2].detach(),
                target_[:, :, 1], target_[:, :, 2], eps,
            )
            s = torch.sigmoid(input_[:, :, 0].detach())
            t = (s.clamp(min=eps) ** self.tal_alpha) * (q.clamp(min=0.0) ** self.tal_beta)
            frame = torch.arange(tn, device=target_.device, dtype=target_.dtype) * float(factor)
            start = torch.round((frame[None, :] - target_[:, :, 1]) * 100.0)
            end = torch.round((frame[None, :] + target_[:, :, 2]) * 100.0)
            vid = torch.arange(bn, device=target_.device, dtype=torch.long).unsqueeze(1)
            # Quantise to 0.01 frame so one GT segment gets one key at every level.
            # int64 throughout: vid * 1e12 would lose the low key bits in float32.
            key = vid * 10 ** 12 + start.long() * 10 ** 6 + end.long()
            key = torch.where(pos, key, torch.full_like(key, -1))
            t = t.masked_fill(~pos, -1.0)
            qf = q.masked_fill(~pos, 0.0)
            kf = key.reshape(-1)
            tf = t.reshape(-1)
            qf = qf.reshape(-1)
            # Group by (video, segment): sort by t descending, then stable-sort by
            # key so each segment's anchors are contiguous in descending-t order.
            o1 = torch.argsort(-tf, stable=True)
            o2 = torch.argsort(kf[o1], stable=True)
            order = o1[o2]
            k_sorted = kf[order]
            t_sorted = tf[order]
            q_sorted = qf[order]
            uniq, counts = torch.unique_consecutive(k_sorted, return_counts=True)
            group_start = torch.cumsum(counts, 0) - counts
            rank = torch.arange(kf.numel(), device=kf.device) - group_start.repeat_interleave(counts)
            gid = torch.arange(uniq.numel(), device=kf.device).repeat_interleave(counts)
            # t >= 0 selects real positives only (masked non-positives hold -1).
            valid = t_sorted >= 0.0
            top = (rank < self.tal_topk) & valid
            sel = top
            protect = torch.zeros_like(top)
            if self.tal_qpta:
                q_valid = q_sorted.masked_fill(~valid, -1.0)
                max_q_all = torch.full((uniq.numel(),), -1.0, device=kf.device).scatter_reduce_(
                    0, gid, q_valid, reduce="amax", include_self=True
                )
                protect = valid & (q_sorted >= max_q_all[gid] - 1e-12)
                sel = top | protect
            t_sel = t_sorted.masked_fill(~sel, 0.0)
            q_sel = q_sorted.masked_fill(~sel, 0.0)
            max_t = torch.zeros(uniq.numel(), device=kf.device).scatter_reduce_(
                0, gid, t_sel, reduce="amax", include_self=True
            )
            max_q = torch.zeros(uniq.numel(), device=kf.device).scatter_reduce_(
                0, gid, q_sel, reduce="amax", include_self=True
            )
            t_hat_sorted = torch.where(
                sel,
                t_sel / max_t.clamp(min=eps)[gid] * max_q[gid],
                torch.zeros_like(t_sel),
            )
            if self.tal_qpta:
                # Protected argmax-q anchor keeps its own quality as target even
                # if s is tiny (the exact case that caused TAL v1 self-lock).
                t_hat_sorted = torch.where(protect, q_sorted, t_hat_sorted)
            t_hat = torch.zeros_like(tf)
            t_hat[order] = t_hat_sorted
            out = target_.clone()
            out[:, :, 0] = t_hat.view(bn, tn)
        return out

    def localization_loss(self, inputs, targets):
        losses = []
        for i, input_ in enumerate(inputs):
            target_ = targets[:, :: self.factor[i], :]
            if self.tal and torch.is_grad_enabled():
                target_ = self.task_aligned_targets(input_, target_, self.factor[i])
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
