"""Model-EMA training-time weight averaging (default off).

Adapted from detrex.modeling.ema (Apache-2.0, Copyright 2022 IDEA Research;
Model EMA copyright Facebook, Inc.), vendored in the local Rank-DETR source
clone at detrex/modeling/ema.py.  This is a dependency-free version for the
single-process AuViRe trainer: a deep-copied evaluation model holds the
exponential moving average of every floating-point parameter and buffer.
"""

import copy

import torch


class ModelEMA:
    """Exponential moving average of a model's floating-point state."""

    def __init__(self, model, decay=0.999):
        decay = float(decay)
        if not (0.0 < decay < 1.0):
            raise ValueError("EMA decay must be in (0, 1)")
        self.decay = decay
        # The averaged copy is evaluation-only: no gradients, dropout disabled.
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.module._auvire_ema = True
        self.updates = 0
        # Cache the shadow tensors grouped by floating dtype so every step uses
        # batched foreach kernels (as in detrex EMAUpdater._ema_avg) instead of
        # hundreds of tiny Python-dispatched CUDA ops.
        state = self.module.state_dict()
        groups = {}
        self._nonfloat_shadow = []
        for name, shadow in state.items():
            if shadow.is_floating_point():
                groups.setdefault(shadow.dtype, []).append((name, shadow))
            else:
                # Integer counters (e.g. num_batches_tracked) are copied exactly.
                self._nonfloat_shadow.append((name, shadow))
        self._float_groups = list(groups.values())

    @torch.no_grad()
    def update(self, model):
        """After an optimizer step: shadow = decay*shadow + (1-decay)*live."""
        if not model.training:
            return
        decay = self.decay
        one_minus = 1.0 - decay
        # model and its deep copy have identical state_dict keys/ordering.
        live_state = model.state_dict()
        for group in self._float_groups:
            shadows = [shadow for _, shadow in group]
            lives = [live_state[name].detach().to(shadow.dtype) for name, shadow in group]
            torch._foreach_mul_(shadows, decay)
            torch._foreach_add_(shadows, lives, alpha=one_minus)
        for name, shadow in self._nonfloat_shadow:
            shadow.copy_(live_state[name].detach())
        self.updates += 1

    def state_dict(self):
        return self.module.state_dict()
