# Limba Reproducible Benchmark Harness

This directory provides reproducible benchmarks across CPU, CUDA, Triton, and Vulkan compute shaders, all running with full active `m = 6` L-BFGS history:

## Tier 1: Zero-Dependency Standalone C++ Benchmark (`bench_cpu_standalone.cpp`)

Requires only a C++17 compiler and CMake (no Python, PyTorch, CUDA, or external assets needed). Benchmarks **Limba (CPU SIMD/OpenMP)** head-to-head against **Gradient Descent** and **Standard L-BFGS ($m=6$)** on:
1. **2D 100:1 Stiffness-Jump PDE Quadratic** ($\kappa \approx 35,325$)
2. **3D 100:1 Heterogeneous Nonlinear Cantilever Beam** (60 frames × 15 iters/frame, with converged-reference position RMSE and tip-sag error)
3. **Multi-Scale CPU Throughput Scaling** (1,024 to 100,489 vertices with active `m = 6` history)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target bench_cpu_standalone -j
./build/bench_cpu_standalone
```

## Cross-Vendor GPU Scaling (`bench_gpu_scaling.py`)

Measures pure optimiser throughput from 1,024 to 501,264 vertices across **Vulkan (GLSL 450 via wgpu)** on any hardware GPU adapter (AMD, NVIDIA, Intel) and **Triton CUDA Graphs**, asserting `hist_len == 6` after timing:

```bash
python benchmarks/bench_gpu_scaling.py --backend all --all-adapters
```

## Tier 2: Full Physics & GPU Comparison vs. NeDO (`bench_nedo_compare.py` & `bench_beam_stiffness_sweep.py`)

Optional GPU comparison against [NeDO (Zhou et al., 2026)](https://github.com/zhojyu/nedo) at commit `7fdfb8c` (`checkpoints/2026-12-08.pt`) on NVIDIA Warp finite-element and cloth-collision scenes (100:1 stiffness and mass beams, plus the full 1,800-step 5-layer 13,005-vertex cloth drape with Displacement-Aware Truncation), plus the 100:1 / 300:1 / 1000:1 volumetric beam stiffness-ratio sweep. Both solvers run in native CUDA Graph mode in `bench_nedo_compare.py`.

Because Limba is an independent repository, NeDO's source code, weights, and third-party meshes are **not** vendored. Clone NeDO at commit `7fdfb8c` alongside this repository and run:

```bash
git clone https://github.com/zhojyu/nedo.git ../nedo
git -C ../nedo checkout 7fdfb8c
python benchmarks/bench_nedo_compare.py --nedo-dir ../nedo
python benchmarks/bench_beam_stiffness_sweep.py --nedo-dir ../nedo
```

## Native CUDA Graph Microbenchmark (`tests/test_limba_cuda.cu`)

Measures standalone zero-PyTorch CUDA Graph execution latency from 1,024 to 501,264 vertices with active `m = 6` history, and validates float32 parity and 100K active-history determinism against the C++17 CPU core:

```bash
cmake -S . -B build_cuda -DCMAKE_BUILD_TYPE=Release -DLIMBA_BUILD_CUDA=ON
cmake --build build_cuda --target test_limba_cuda -j
./build_cuda/test_limba_cuda
```
