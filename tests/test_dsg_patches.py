"""Equivalence tests for the two-pass DSG-NLM hooks (no network evaluated).

``_dsg_core`` (two accumulate_uz launches + one shift_gather) is compared with
the three-pass arithmetic D^{-1} K (D^{-1/2} x) sqrt(D) / sup + (1 - one_hat /
sup) x on random comp_box-masked half-plane edges. On CPU the ops run their
pure-PyTorch references, so the same tests cover both paths when a GPU exists.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from neural_shift_cuda.integration import nekde_drunet_attn_patch as nekde_patch


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _shifts(R):
    return ([(dx, dy, True) for dx in range(-R, R + 1) for dy in range(1, R + 1)]
            + [(dx, 0, dx != 0) for dx in range(0, R + 1)])


def _window(t, dx, dy, R, H, W):
    return t[..., R + dx:R + dx + H, R + dy:R + dy + W]


def _accumulate(x, w_fwd, shifts, R, box):
    H, W = x.shape[-2:]
    pad_x = F.pad(x, (R, R, R, R), mode="circular")
    Kx, d = torch.zeros_like(x), torch.zeros_like(x)
    for w, (dx, dy, inv) in zip(w_fwd, shifts):
        Kx = Kx + w * _window(pad_x, dx, dy, R, H, W)
        d = d + w
        if inv:
            wi = _window(F.pad(w, (R, R, R, R), mode="circular"), -dx, -dy, R, H, W)
            wi = wi * _window(box, -dx, -dy, R, H, W)
            Kx = Kx + wi * _window(pad_x, -dx, -dy, R, H, W)
            d = d + wi
    return Kx, d


def _three_pass(x, w_fwd, shifts, R, box):
    _, D = _accumulate(x, w_fwd, shifts, R, box)
    sqrtD = D.sqrt()
    one_hat = sqrtD * _accumulate(1.0 / sqrtD, w_fwd, shifts, R, box)[0] / D
    sup = one_hat.amax(dim=(2, 3), keepdim=True)
    x1 = _accumulate(x / sqrtD, w_fwd, shifts, R, box)[0] / D * sqrtD / sup
    return x1 + (1.0 - one_hat / sup) * x, D


def _fixture(device, B=2, C=3, H=11, W=9, R=3):
    gen = torch.Generator().manual_seed(0)
    shifts = _shifts(R)
    w = torch.rand(len(shifts), B, C, H, W, generator=gen, dtype=torch.float64)
    w = w / w.sum(0, keepdim=True)
    box = F.pad(torch.ones(B, C, H, W, dtype=torch.float64), (R, R, R, R))
    w_fwd = [w[s] * _window(box, dx, dy, R, H, W) for s, (dx, dy, _) in enumerate(shifts)]
    x = torch.rand(B, C, H, W, generator=gen, dtype=torch.float64)
    self = SimpleNamespace(_collect_shifts=lambda: shifts)
    to = lambda t: t.to(device)
    return self, to(x), [to(t) for t in w_fwd], shifts, R, to(box)


@pytest.mark.parametrize("device", DEVICES)
def test_dsg_core_matches_three_pass(device):
    self, x, w_fwd, shifts, R, box = _fixture(device)
    u, D = nekde_patch._dsg_nlm_cuda(self, x, w_fwd, box)
    u_ref, D_ref = _three_pass(x, w_fwd, shifts, R, box)
    torch.testing.assert_close(u, u_ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(D, D_ref, rtol=1e-12, atol=1e-12)
    # W e = e
    u1, _ = nekde_patch._dsg_nlm_cuda(self, torch.ones_like(x), w_fwd, box)
    torch.testing.assert_close(u1, torch.ones_like(x), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_dsg_core_gradients_match(device):
    self, x, w_fwd, shifts, R, box = _fixture(device)
    xa = x.clone().requires_grad_()
    wa = [w.clone().requires_grad_() for w in w_fwd]
    ga = torch.autograd.grad(
        (nekde_patch._dsg_nlm_cuda(self, xa, wa, box)[0] ** 2).sum(), [xa] + wa)
    xb = x.clone().requires_grad_()
    wb = [w.clone().requires_grad_() for w in w_fwd]
    gb = torch.autograd.grad((_three_pass(xb, wb, shifts, R, box)[0] ** 2).sum(), [xb] + wb)
    for a, b in zip(ga, gb):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)
