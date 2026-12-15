"""CUDA patch for the DSG / Metropolis NKD ports of the NECTR backbones.

Targets (core/models): NKD_dsg_proj.NeKDeDsgProj, NKD_dsg_unet.NeKDeDsgUNet
(install_cuda_shift_dsg) and NKD_mp_proj.NeKDeMetropolisProj,
NKD_mp_unet.NeKDeMetropolisUNet (install_cuda_shift_metropolis).

The four files share one weight producer: a pair head ``_pair_head`` applied
to [phi_i ; phi_{i+d}] for every half-plane shift d. Their reference
``_halfplane_weights`` evaluates it once per shift (S sequential network calls);
the patch gathers the pairs with ``pair_gather`` and runs the head on
(n_shifts * B)-sized batches, ``max_batch_shifts`` shifts at a time (None -> all
at once; the trainer sets 1 during validation). Kernel assembly then reuses the
existing primitives, so no new CUDA kernel is needed:

    _halfplane_weights -> pair_gather + batched _pair_head          (both)
    _accumulate        -> accumulate_uz (+ shift_gather for scale)  (both)
    forward_cached     -> packed-once cached reduction              (both)
    _dsg_nlm / build_dsg_cache / DSG_NLM_cached -> install_dsg_hooks  (DSG)
    forward            -> metropolis_aggregate                      (Metropolis)

Patching ``_accumulate`` accelerates every operator built from it (NLM,
_KT_action, MH_NLM, kernel_actions, the Laplacians, build_weight_cache). The
model files fix comp_box=True, which is the only boundary mode
``accumulate_uz``'s inverse branch implements.

Usage
-----
    from NKD_dsg_proj import NeKDeDsgProj
    from neural_shift_cuda.integration import install_cuda_shift_dsg_nectr
    install_cuda_shift_dsg_nectr(NeKDeDsgProj)

    from NKD_mp_unet import NeKDeMetropolisUNet
    from neural_shift_cuda.integration import install_cuda_shift_metropolis_nectr
    install_cuda_shift_metropolis_nectr(NeKDeMetropolisUNet)

CPU tensors, and ``model.use_cuda_shift = False``, use the reference methods.
"""

from __future__ import annotations

import inspect
from typing import List, Optional

import torch

from neural_shift_cuda import accumulate_uz, pair_gather, shift_gather
from neural_shift_cuda.metropolis import metropolis_aggregate

from .nekde_drunet_attn_patch import (
    _forward_cached_cuda as _kernel_forward_cached_cuda,
    _get_shift_tensor,
    install_dsg_hooks,
)
from .nkd_metropolis_attn_patch import (
    _forward_cached_cuda as _metropolis_forward_cached_cuda,
)


_HOOKS = ("_collect_shifts", "_normalise_sigma", "pre_activation", "_pair_head",
          "_halfplane_weights", "_edge_weights", "_accumulate", "forward_cached")


def _active(self, t: torch.Tensor) -> bool:
    return (getattr(self, "use_cuda_shift", True) and t.is_cuda
            and bool(getattr(self, "comp_box", True)))


def _shift_rows(self, device: torch.device, shifts=None) -> torch.Tensor:
    if shifts is None:
        return _get_shift_tensor(self, device)
    return torch.tensor([(int(dx), int(dy), int(bool(inv))) for dx, dy, inv in shifts],
                        dtype=torch.int64, device=device)


# ---------------------------------------------------------------------------
# Network: batched pair head over the half-plane.
# ---------------------------------------------------------------------------

def _halfplane_weights_cuda(self, phi: torch.Tensor, padded_phi=None, sigma=None,
                            shifts=None) -> List[torch.Tensor]:
    """Drop-in for the model's ``_halfplane_weights``: per-shift (B, C, H, W)
    unmasked weights, in _collect_shifts order. ``padded_phi`` is unused
    (pair_gather addresses phi circularly), kept for the hook's signature."""
    B = phi.size(0)
    shifts_t = _shift_rows(self, phi.device, shifts)
    S = shifts_t.size(0)
    chunk = int(getattr(self, "max_batch_shifts", None) or S)
    phi = phi.contiguous()
    tiles: List[torch.Tensor] = []
    for start in range(0, S, chunk):
        # Gathered per chunk so the (n*B, 2F, H, W) pair batch is bounded by
        # max_batch_shifts as well, not only the head's activations.
        pair, _ = pair_gather(phi, shifts_t[start:start + chunk].contiguous())
        tiles.extend(self._pair_head(pair).split(B, dim=0))
    return tiles


# ---------------------------------------------------------------------------
# Reductions.
# ---------------------------------------------------------------------------

def _accumulate_cuda(self, x: Optional[torch.Tensor], w_fwd, box, scale=None):
    """Drop-in for the model's ``_accumulate``: (K x, K e) from box-masked
    forward edges; with ``scale=a`` the edges are a_i w_d(i) a_{i+d}."""
    ref = w_fwd[0]
    B = ref.size(0)
    shifts_t = _get_shift_tensor(self, ref.device)
    S = shifts_t.size(0)
    if len(w_fwd) != S:
        raise ValueError(f"expected {S} forward edges, got {len(w_fwd)}.")
    w = torch.stack(list(w_fwd), dim=0)                       # (S, B, C, H, W)
    if scale is not None:
        a_nb, _ = shift_gather(scale.contiguous(), shifts_t[:, :2].contiguous())
        w = (w * scale.unsqueeze(0)) * a_nb.view(S, B, *scale.shape[1:])
    w_all = w.reshape(S * B, *ref.shape[1:]).contiguous()
    # Non-conventional: x=None still runs the U reduction on zeros, since
    # accumulate_uz always returns (U, Z); only Z is kept.
    src = torch.zeros_like(ref) if x is None else x
    U, Z = accumulate_uz(src.contiguous(), w_all, shifts_t)
    return (None if x is None else U), Z


def _metropolis_forward_cuda(self, x, guide=None, sig=None, return_D=False):
    """Drop-in for the Metropolis ``forward``: (W x, d_hat) via metropolis_aggregate
    (fused kernel under no_grad, checkpointed fused ops in training)."""
    z = x if guide is None else guide
    if z.shape != x.shape:
        raise ValueError(f"guide shape {tuple(z.shape)} must match x shape {tuple(x.shape)}.")
    sig = self._normalise_sigma(x, sig)
    phi = self.pre_activation(z, sig)
    w_half = torch.stack(_halfplane_weights_cuda(self, phi, None, sig), dim=1)  # (B,S,C,H,W)
    eps = max(self.metropolis_eps, torch.finfo(x.dtype).tiny)
    Wx, d_hat = metropolis_aggregate(w_half, x, self._collect_shifts(),
                                     use_box=True, eps=eps)
    return Wx, (d_hat if return_D else None)


# ---------------------------------------------------------------------------
# Installers.
# ---------------------------------------------------------------------------

def _check_hooks(model_cls, extra=()):
    missing = [h for h in _HOOKS + tuple(extra) if not hasattr(model_cls, h)]
    if missing:
        raise TypeError(f"{model_cls.__name__} lacks the hooks {missing}; this patch "
                        "targets NKD_dsg_proj / NKD_dsg_unet / NKD_mp_proj / NKD_mp_unet.")


def _patch_common(model_cls, forward_cached_cuda):
    original_hw = model_cls._halfplane_weights

    def patched_halfplane_weights(self, phi, padded_phi, sigma=None, shifts=None):
        if _active(self, phi):
            return _halfplane_weights_cuda(self, phi, padded_phi, sigma, shifts)
        return original_hw(self, phi, padded_phi, sigma, shifts)

    original_acc = model_cls._accumulate
    acc_has_scale = "scale" in inspect.signature(original_acc).parameters

    def patched_accumulate(self, x, w_fwd, box, scale=None):
        if _active(self, w_fwd[0]):
            return _accumulate_cuda(self, x, w_fwd, box, scale)
        if acc_has_scale:
            return original_acc(self, x, w_fwd, box, scale=scale)
        if scale is not None:
            raise TypeError(f"{type(self).__name__}._accumulate takes no scale.")
        return original_acc(self, x, w_fwd, box)

    original_cached = model_cls.forward_cached
    cached_return_D = inspect.signature(original_cached).parameters["return_D"].default

    def patched_forward_cached(self, x, cache, return_D=cached_return_D):
        if _active(self, x):
            return forward_cached_cuda(self, x, cache, return_D=return_D)
        return original_cached(self, x, cache, return_D=return_D)

    model_cls._halfplane_weights = patched_halfplane_weights
    model_cls._accumulate = patched_accumulate
    model_cls.forward_cached = patched_forward_cached


def install_cuda_shift_dsg(model_cls):
    """Patch NeKDeDsgProj / NeKDeDsgUNet. Idempotent; ``forward`` (the DSG
    denoiser) is left as orchestration and runs on the patched hooks."""
    if getattr(model_cls, "_nectr_kernel_cuda_installed", False):
        return model_cls
    _check_hooks(model_cls, ("_dsg_nlm", "build_dsg_cache", "DSG_NLM_cached"))
    _patch_common(model_cls, _kernel_forward_cached_cuda)
    install_dsg_hooks(model_cls)
    model_cls._nectr_kernel_cuda_installed = True
    return model_cls


def install_cuda_shift_metropolis(model_cls):
    """Patch NeKDeMetropolisProj / NeKDeMetropolisUNet. Idempotent."""
    if getattr(model_cls, "_nectr_kernel_cuda_installed", False):
        return model_cls
    _check_hooks(model_cls, ("forward", "kernel_actions"))
    _patch_common(model_cls, _metropolis_forward_cached_cuda)

    original_forward = model_cls.forward
    forward_return_D = inspect.signature(original_forward).parameters["return_D"].default

    def patched_forward(self, x, guide=None, sig=None, return_D=forward_return_D):
        if _active(self, x):
            return _metropolis_forward_cuda(self, x, guide, sig, return_D=return_D)
        return original_forward(self, x, guide, sig=sig, return_D=return_D)

    model_cls.forward = patched_forward
    model_cls._nectr_kernel_cuda_installed = True
    return model_cls
