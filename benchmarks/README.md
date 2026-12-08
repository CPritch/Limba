# Limba Reproducible Benchmark Harness

This directory provides a two-tier reproducible benchmark suite:

## Tier 1: Zero-Dependency Standalone C++ Benchmark (`bench_cpu_standalone.cpp`)

Requires only a C++17 compiler and CMake — no Python, PyTorch, CUDA, or external assets needed. Benchmarks **Limba (CPU SIMD/OpenMP)** head-to-head against **Gradient Descent** and **Standard L-BFGS ($m=6$)** on:
1. **2D 100:1 Stiffness-Jump PDE Quadratic** ($\kappa \approx 35,325$)
2. **3D 100:1 Heterogeneous Nonlinear Cantilever Beam** (60 frames × 15 iters/frame)
3. **Multi-Scale CPU Throughput Scaling** (1,024 / 5,184 / 13,225 vertices)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target bench_cpu_standalone -j
./build/bench_cpu_standalone
```

## Tier 2: Full Physics & GPU Comparison vs. NeDO (`bench_nedo_compare.py`)

Optional GPU comparison against [NeDO (Zhou et al., 2026)](https://github.com/zhojyu/nedo) on NVIDIA Warp finite-element / cloth-collision scenes (100:1 & 1000:1 heterogeneous beams, 5-layer 13,005-vertex cloth drape with Displacement-Aware Truncation).

Because Limba is a clean-room repository, NeDO's source code, weights, and third-party meshes are **not** vendored. Clone NeDO alongside this repository and run:

```bash
git clone https://github.com/zhojyu/nedo.git ../nedo
python benchmarks/bench_nedo_compare.py --nedo-dir ../nedo
```

## Native CUDA Graph Microbenchmark (`tests/test_limba_cuda.cu`)

Measures standalone zero-PyTorch CUDA Graph execution latency and validates float32 parity against the C++17 CPU core:

```bash
nvcc -O3 -std=c++17 -Iinclude -Ibackends/cuda \
     src/limba_cpu.cpp backends/cuda/limba_cuda.cu tests/test_limba_cuda.cu \
     -o build/test_limba_cuda
./build/test_limba_cuda
```
