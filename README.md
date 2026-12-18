# neural_shift_cuda

CUDA-accelerated shift gathering and kernel aggregation for learned image denoisers.
The extension provides drop-in PyTorch model patches, autograd support, and
pure-PyTorch reference implementations. The mathematical operators are unchanged
up to floating-point tolerances.

## How the parallelization works

Kernel denoisers aggregate shifted image pixels using learned spatial weights.
A radius-`R` square window contains `(2R+1)^2` shifts. Symmetric kernels need
only `S = 2R^2 + 2R + 1` predicted weight maps because each inverse pair shares
one map.

- **Fused gathering:** `shift_gather` and `pair_gather` collect shifted inputs
  and boundary masks together.
- **Batched prediction:** process shifted inputs together, or reuse shared
  feature and attention tensors, depending on the predictor architecture.
- **Parallel aggregation:** `accumulate_uz` reduces weighted pixels and degrees
  across CUDA lanes using a binary tree, with `O(log S)` shift-axis dependency
  depth. For symmetric kernels, the inverse contribution is computed from the
  same weight map.
- **Numerical stability:** accumulate fp16, bfloat16 and fp32 inputs in fp32;
  retain fp64 for fp64 inputs. Use 64-bit indexing and optionally max-shifted
  normalized aggregation to avoid overflow.

The patches accelerate both forward aggregation and its gradients and support
reusing fixed-reference weight caches where the model provides them.

## Supported models

| Model | Installer | Paper / code |
| --- | --- | --- |
| SAND | `install_cuda_shift_metropolis_dss` | Forthcoming |
| Metro-SSD | `install_cuda_shift_metropolis` | [OpenReview manuscript](https://openreview.net/forum?id=BIaYwsXw57) |
| DSG-SSD | `install_cuda_shift_dsg_attn` | [OpenReview manuscript](https://openreview.net/forum?id=BIaYwsXw57) |
| NECTR-DRUNet-Attn | `install_cuda_shift_attn` | [OpenReview manuscript](https://openreview.net/forum?id=BIaYwsXw57) |
| NECTR-light | `install_cuda_shift_nectr` | [Paper](https://arxiv.org/abs/2607.23347) · [Code](https://github.com/arghyasinha/nectr) |
| NECTR-UNet | `install_cuda_shift_nectr` | [Paper](https://arxiv.org/abs/2607.23347) · [Code](https://github.com/arghyasinha/nectr) |

SAND uses doubly substochastic normalization; Metro-SSD and DSG-SSD use
Metropolis and Sreehari normalization, respectively. Additional model patches
are available in `neural_shift_cuda.integration`.

## Requirements

- CUDA-capable GPU, SM 6.0 (Pascal) or newer.
- CUDA toolkit (`nvcc`) compatible with the installed PyTorch build.
- PyTorch >= 1.12.

The extension builds on the installing machine. Blackwell SM 12.0 native code
requires CUDA >= 13.0; older toolkits use the SM 9.0 PTX fallback.

## Install

```bash
pip install --no-build-isolation --force-reinstall -v \
    "git+https://github.com/trishitmg/neural_shift_cuda.git@main"
```

For an editable installation:

```bash
git clone https://github.com/trishitmg/neural_shift_cuda.git
cd neural_shift_cuda
pip install --no-build-isolation -v -e .
```

Verify the installation:

```bash
python -c "from neural_shift_cuda import accumulate_uz, normalized_accumulate_uz; print('ok')"
```

## Use

Import your model from its source file and call the corresponding installer
**once**, before instantiation. For example, for NECTR-DRUNet-Attn:

```python
from neural_shift_cuda.integration import install_cuda_shift_attn

# model_type is the imported model type, before creating an instance.
install_cuda_shift_attn(model_type)
```

For the other models, use the corresponding installer listed above.

Set `model.use_cuda_shift = False` to switch an instance to the reference path.
For the original NECTR models, `model.use_cuda_pair_gather = False` also disables
fused pair gathering.

### Fixed-reference weight caches

For models with a patched cache API, build the cache once and reuse it on new
iterates:

```python
cache = model.build_weight_cache(guide, sig=sigma)
Wx, D = model.forward_cached(x, cache, return_D=True)
```

Check the model's cache interface; the cached weights and device shift tables
are reused when the cache is unchanged.

### Overflow-safe normalized aggregation

For row-normalized aggregation, `normalized_accumulate_uz` computes the quotient
of the weighted sum and the degree using a max-shifted reduction. The optional
log-degree remains representable even when the degree itself overflows.

```python
from neural_shift_cuda import normalized_accumulate_uz

# x: (B,C,H,W), weights: (S*B,C,H,W), shifts: (S,3)
D, log_C = normalized_accumulate_uz(
    x, weights, shifts, return_log_degree=True
)
```

For an exponential weight activation, pass the logits directly, using `-inf`
for masked edges:

```python
masked_logits = logits.masked_fill(~valid_edge_mask, -torch.inf)
D = normalized_accumulate_uz(
    x, masked_logits, shifts, log_weights=True
)
```

The operation supports differentiation with respect to the image and weights
or logits. Invalid weights are rejected by default; `validate=False` skips
validation when the caller already enforces the input contract.

## Benchmarks

Serial PyTorch versus parallel `neural_shift_cuda`, measured with
`tests/benchmark_archs.py`. All models use **B = 8, C = 3, 64 × 64 images,
R = 5, fp32**, and 5 warm-up iterations. SAND, Metro-SSD and DSG-SSD use 20
timed iterations; the three NECTR variants use 25. Times are reported medians
in milliseconds, rounded to two decimal places. Speed-up is serial / parallel.
The full step is forward + backward, excluding the optimizer update.

### SAND

| Stage                   | Serial (ms) | Parallel (ms) |  Speed-up |
| ----------------------- | ----------: | ------------: | --------: |
| Forward (inference)     |       30.87 |         21.90 |     1.41× |
| Forward (train)         |       38.58 |         21.87 |     1.76× |
| Backward                |      166.08 |         73.85 |     2.25× |
| **Full step (fwd+bwd)** |  **204.66** |     **95.73** | **2.14×** |

### Metro-SSD

| Stage                   | Serial (ms) | Parallel (ms) |  Speed-up |
| ----------------------- | ----------: | ------------: | --------: |
| Forward (inference)     |       25.56 |         12.89 |     1.98× |
| Forward (train)         |       32.88 |         16.04 |     2.05× |
| Backward                |      127.23 |         64.16 |     1.98× |
| **Full step (fwd+bwd)** |  **160.11** |     **80.20** | **2.00×** |

### DSG-SSD

| Stage                   | Serial (ms) | Parallel (ms) |  Speed-up |
| ----------------------- | ----------: | ------------: | --------: |
| Forward (inference)     |       25.12 |         12.85 |     1.95× |
| Forward (train)         |       32.09 |         15.90 |     2.02× |
| Backward                |      120.67 |         64.04 |     1.88× |
| **Full step (fwd+bwd)** |  **152.76** |     **79.94** | **1.91×** |

### NECTR-DRUNet-Attn

| Stage                   | Serial (ms) | Parallel (ms) |  Speed-up |
| ----------------------- | ----------: | ------------: | --------: |
| Forward (inference)     |       26.53 |         12.75 |     2.08× |
| Forward (train)         |       32.85 |         12.83 |     2.56× |
| Backward                |       87.50 |         39.71 |     2.20× |
| **Full step (fwd+bwd)** |  **120.35** |     **52.54** | **2.29×** |

### NECTR-light

| Stage                   | Serial (ms) | Parallel (ms) |  Speed-up |
| ----------------------- | ----------: | ------------: | --------: |
| Forward (inference)     |       58.88 |         49.61 |     1.19× |
| Forward (train)         |       59.56 |         50.37 |     1.18× |
| Backward                |      137.09 |         88.76 |     1.54× |
| **Full step (fwd+bwd)** |  **196.65** |    **139.14** | **1.41×** |

### NECTR-UNet

| Stage                   | Serial (ms) | Parallel (ms) |  Speed-up |
| ----------------------- | ----------: | ------------: | --------: |
| Forward (inference)     |      132.85 |        112.23 |     1.18× |
| Forward (train)         |      136.32 |        112.72 |     1.21× |
| Backward                |      241.42 |        183.21 |     1.32× |
| **Full step (fwd+bwd)** |  **377.74** |    **295.93** | **1.28×** |

### Peak training memory

| Model | Serial (MB) | Parallel (MB) | Parallel / serial |
| --- | ---: | ---: | ---: |
| SAND | 608.9 | 884.1 | 1.45× |
| Metro-SSD | 455.8 | 840.8 | 1.84× |
| DSG-SSD | 418.9 | 840.8 | 2.01× |
| NECTR-DRUNet-Attn | 419.4 | 434.6 | 1.04× |
| NECTR-light | 7843.7 | 7997.5 | 1.02× |
| NECTR-UNet | 7775.8 | 9407.2 | 1.21× |

Peak-memory ratios are parallel / serial; values above 1 indicate increased
memory usage.

Reproduce with:

```bash
python tests/benchmark_archs.py --config path/to/config.yaml
```

## Test

```bash
pytest -q tests/test_shift_gather.py tests/test_accumulate_uz.py
pytest -q tests/test_normalized_accumulate_uz.py
pytest -q tests/test_index_width.py
pytest -q tests/test_attn_forward_equivalence.py
pytest -q tests/test_cached_forward_patches.py
```

Benchmark the serial shift loop, exact tree, and stable tree on the target GPU:

```bash
python tests/benchmark_parallel_reduction.py --B 4 --H 128 --W 128 --R 5
```
