"""Equivalence tests for nkd_nectr_patch (NKD_dsg_proj / NKD_dsg_unet /
NKD_mp_proj / NKD_mp_unet).

Each patched hook is compared with the model's own reference method in fp64.
On CPU the ops run their pure-PyTorch references, so the batching / packing
logic is covered without a GPU; with one, the same tests run the CUDA kernels.
The model files are read from ../models (override with NKD_MODELS_DIR).
"""

import importlib.util
import os
import pathlib

import pytest
import torch

from neural_shift_cuda.integration import nkd_nectr_patch as patch
from neural_shift_cuda.integration import nekde_drunet_attn_patch as nekde_patch


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
MODELS_DIR = pathlib.Path(os.environ.get(
    "NKD_MODELS_DIR", pathlib.Path(__file__).resolve().parent.parent / "models"))

_SPECS = {
    "dsg_proj": ("NKD_dsg_proj", "NeKDeDsgProj", "dsg"),
    "mp_proj": ("NKD_mp_proj", "NeKDeMetropolisProj", "mp"),
    "dsg_unet": ("NKD_dsg_unet", "NeKDeDsgUNet", "dsg"),
    "mp_unet": ("NKD_mp_unet", "NeKDeMetropolisUNet", "mp"),
}


def _load_cls(key):
    module, cls, _ = _SPECS[key]
    if key.endswith("unet"):
        pytest.importorskip("deepinv")
    path = MODELS_DIR / f"{module}.py"
    if not path.is_file():
        pytest.skip(f"{path} not found")
    spec = importlib.util.spec_from_file_location(module, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, cls)


def _model(key, device):
    torch.manual_seed(0)
    kw = dict(in_channels=3, window_rad=2)
    kw.update(dict(latent_dim=8, residual_depth=1, proj_depth=1) if key.endswith("proj")
              else dict(scales=2))
    return _load_cls(key)(**kw).to(device=device, dtype=torch.float64).eval()


def _data(device, B=2, C=3, H=9, W=7):
    gen = torch.Generator().manual_seed(1)
    x = torch.rand(B, C, H, W, generator=gen, dtype=torch.float64).to(device)
    g = torch.rand(B, C, H, W, generator=gen, dtype=torch.float64).to(device)
    s = torch.tensor([0.05, 0.1], dtype=torch.float64, device=device)
    return x, g, s


def _close(a, b, tol=1e-12):
    assert (a - b).abs().max().item() < tol


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("key", list(_SPECS))
@pytest.mark.parametrize("chunk", [None, 1, 4])
def test_halfplane_weights(device, key, chunk):
    model = _model(key, device)
    x, g, s = _data(device)
    sig = model._normalise_sigma(g, s)
    with torch.no_grad():
        phi = model.pre_activation(g, sig)
        ref = model._halfplane_weights(phi, torch.nn.functional.pad(
            phi, (2, 2, 2, 2), mode="circular"), sig)
        model.max_batch_shifts = chunk
        got = patch._halfplane_weights_cuda(model, phi, None, sig)
    assert len(got) == len(ref)
    for a, b in zip(got, ref):
        _close(a, b)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("key", ["dsg_proj", "mp_proj"])
def test_accumulate(device, key):
    model = _model(key, device)
    x, g, s = _data(device)
    with torch.no_grad():
        w_fwd, box = model._edge_weights(g, model._normalise_sigma(g, s))
        for xx in (x, None):
            Kx, d = model._accumulate(xx, w_fwd, box)
            Kx2, d2 = patch._accumulate_cuda(model, xx, w_fwd, box)
            _close(d, d2)
            if xx is not None:
                _close(Kx, Kx2)
        if key.startswith("dsg"):
            a = d.rsqrt()
            Sx, r = model._accumulate(x, w_fwd, box, scale=a)
            Sx2, r2 = patch._accumulate_cuda(model, x, w_fwd, box, scale=a)
            _close(Sx, Sx2)
            _close(r, r2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("key", ["dsg_proj", "dsg_unet"])
def test_dsg(device, key):
    model = _model(key, device)
    x, g, s = _data(device)
    with torch.no_grad():
        u_ref, D_ref = model(x, g, sig=s, return_D=True)
        w_fwd, box = model._edge_weights(g, model._normalise_sigma(g, s))
        u, D = nekde_patch._dsg_nlm_cuda(model, x, w_fwd, box)
        _close(u, u_ref)
        _close(D, D_ref)
        cache = nekde_patch._build_dsg_cache_cuda(model, g, s)
        _close(nekde_patch._dsg_nlm_cached_cuda(model, x, cache), u_ref)
        U_ref, _ = model.NLM(x, g, sig=s)
        wc = model.build_weight_cache(g, s)
        U, _ = patch._kernel_forward_cached_cuda(model, x, wc, return_D=True)
        _close(U, U_ref)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("key", ["mp_proj", "mp_unet"])
def test_metropolis(device, key):
    model = _model(key, device)
    x, g, s = _data(device)
    with torch.no_grad():
        Wx_ref, d_ref = model(x, g, sig=s, return_D=True)
        Wx, d = patch._metropolis_forward_cuda(model, x, g, s, return_D=True)
        _close(Wx, Wx_ref)
        _close(d, d_ref)
        cache = model.build_weight_cache(g, s)
        Wc, _ = patch._metropolis_forward_cached_cuda(model, x, cache)
        _close(Wc, Wx_ref)
        ones = torch.ones_like(x)
        _close(patch._metropolis_forward_cuda(model, ones, g, s)[0], ones)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("key", list(_SPECS))
def test_parameter_gradients(device, key):
    """The batched/fused path must give the reference parameter gradients."""
    model = _model(key, device).train()
    x, g, s = _data(device)
    grads = []
    for fused in (False, True):
        model.zero_grad(set_to_none=True)
        if not fused:
            out = model(x, g, sig=s)[0]
        elif _SPECS[key][2] == "mp":
            out = patch._metropolis_forward_cuda(model, x, g, s)[0]
        else:
            sig = model._normalise_sigma(g, s)
            phi = model.pre_activation(g, sig)
            w = patch._halfplane_weights_cuda(model, phi, None, sig)
            box = torch.nn.functional.pad(torch.ones_like(g), (2, 2, 2, 2))
            w_fwd = [a * box[..., 2 + dx:2 + dx + g.size(2), 2 + dy:2 + dy + g.size(3)]
                     for a, (dx, dy, _) in zip(w, model._collect_shifts())]
            out = nekde_patch._dsg_nlm_cuda(model, x, w_fwd, box)[0]
        (out ** 2).sum().backward()
        grads.append([p.grad.clone() for p in model.parameters()])
    for a, b in zip(*grads):
        _close(a, b, tol=1e-10)


@pytest.mark.parametrize("key", list(_SPECS))
def test_installer(key):
    """Installed on a subclass: idempotent, and on CPU it routes to the reference."""
    base = _load_cls(key)
    cls = type(f"Patched{base.__name__}", (base,), {})
    install = (patch.install_cuda_shift_dsg if _SPECS[key][2] == "dsg"
               else patch.install_cuda_shift_metropolis)
    assert install(install(cls)) is cls
    ref, model = _model(key, "cpu"), _model(key, "cpu")
    model.__class__ = cls
    x, g, s = _data("cpu")
    with torch.no_grad():
        _close(model(x, g, sig=s)[0], ref(x, g, sig=s)[0], tol=1e-15)
    if torch.cuda.is_available():
        model, ref = model.cuda(), ref.cuda()
        x, g, s = _data("cuda")
        with torch.no_grad():
            _close(model(x, g, sig=s)[0], ref(x, g, sig=s)[0])
