# Limba

**A zero-dependency, zero-ML, Hessian-free graph-preconditioned optimizer for real-time deformable physics.**

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![C99 / C++17](https://img.shields.io/badge/core-C99%20%2F%20C%2B%2B17-00599C.svg)](#quick-start)
[![Backends: CPU | CUDA | Triton | GLSL | WGSL | HLSL](https://img.shields.io/badge/backends-CPU%20%7C%20CUDA%20%7C%20Triton%20%7C%20GLSL%20%7C%20WGSL%20%7C%20HLSL-2ea44f.svg)](#backends)
[![Godot 4 GDExtension](https://img.shields.io/badge/Godot%204-GDExtension-478cbf.svg)](#godot-4-gdextension)

**Limba** is a clean-room analytical optimization kernel for implicit deformable simulation (cloth, soft bodies, FEM meshes, mass-spring systems, and collision barriers). It requires **only the energy gradient `g` and mesh topology** — no Hessian assembly, no sparse linear solves, no neural weights, and zero external dependencies.

On an NVIDIA RTX 4060, Limba's native CUDA Graph backend runs at **`13.7 µs/iter`** (`0.21 ms/frame` at 15 iterations) on a 13,225-vertex mesh — **11.3× faster** than a fused FP16 neural optimizer — while achieving up to **24×–49× lower residual** on extreme heterogeneous-stiffness stress tests and **zero penetration** on 5-layer cloth draping.

---

## Visual Comparisons

Side-by-side comparison on nonlinear finite-element and cloth-collision stress tests (15 optimizer iterations/frame; **Left**: Unpreconditioned L-BFGS, **Center**: NeDO 113K-param GNN, **Right**: **Limba**):

### 1000:1 Heterogeneous Stiffness Cantilever Beam (Extreme Ill-Conditioning)
![1000:1 Stiffness Cantilever Beam Comparison](assets/beam_stiffness_1000x.gif)

### 5-Layer Cloth Draping onto Sphere (13,005 Vertices + Displacement-Aware Truncation)
![5-Layer Cloth Sphere Drape Comparison](assets/cloth_sphere_5layer.gif)

### 1000:1 Heterogeneous Mass Cantilever Beam
![1000:1 Mass Cantilever Beam Comparison](assets/beam_mass_1000x.gif)

---

## Scientific Origins & Attribution

Limba was discovered through an independent mechanistic reverse-engineering investigation of the **Neural Deformable Optimizer (NeDO)** by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen (2026) — [`github.com/zhojyu/nedo`](https://github.com/zhojyu/nedo) (Apache-2.0).

By probing, linearizing, and ablating NeDO's 113,574-parameter graph neural network, we found that the network had largely learned two classical numerical operations in disguise:
1. A **per-vertex dimensionless bounded secant step** normalizing local stiffness disparities (similar to an online diagonal Hessian estimate).
2. A **single-hop graph smoothing step** (analogous to a 1-step Neumann/Jacobi smoother).

Starting from those insights, we designed **Limba** from first principles as a pure analytical, SO(3)-equivariant optimization kernel — combining **strain-inclusive online curvature estimation**, a **strictly SPD Whitened Symmetric Neumann preconditioner**, and **Levenberg–Marquardt damped Compact L-BFGS** (`m = 6`). Limba is a **100% clean-room implementation** containing zero code, weights, or neural architectures from NeDO.

---

## The Algorithm (4 Equations, Zero ML)

At each physics timestep, `begin_step()` clears the L-BFGS curvature pairs while keeping the physical per-vertex curvature estimate $h_i$ and Rayleigh gain warm across frames. On each inner iteration given gradient $g$ and actual previous displacement $u$ (which may be truncated by CCD / Displacement-Aware Truncation):

1. **Strain-Inclusive Online Log-EMA Curvature** (immune to collision/DAT truncation spikes):
   $$\Delta_{\text{eff}}^2(i) = \|u_i\|_2^2 + c \cdot \frac{1}{|\mathcal{N}(i)|+1} \sum_{j \in \mathcal{N}(i) \cup \{i\}} \|u_i - u_j\|_2^2, \qquad h_i^{\text{obs}} = \frac{\|y_i\|_2}{\Delta_{\text{eff}}(i)}$$
   Updated via asymmetric log-space EMA ($\eta_\uparrow = 0.55$, $\eta_\downarrow = 0.35$, spike snap $4\times$).

2. **Strictly SPD Whitened Symmetric Neumann Preconditioner** (1 graph gather, guaranteed $H_0 \succ 0$, SO(3)-equivariant):
   $$H_0 = D_h^{-1/2}\!\left(I + w\, D_{\text{deg}}^{-1/2} A D_{\text{deg}}^{-1/2}\right)\! D_h^{-1/2}, \qquad w = 0.75$$

3. **Levenberg–Marquardt Damped Compact L-BFGS ($m = 6$)**:
   $$\rho_k = \frac{1}{s_k^\top y_k + \lambda_{\text{lm}}\|s_k\|_2\|y_k\|_2} \quad (\lambda_{\text{lm}} = 0.12)$$
   Implemented via the **Byrd–Nocedal–Schnabel scalar-loop formulation**, eliminating sequential vector sweeps and collapsing the GPU path into 6 fused kernels with **zero host-device synchronization** (fully CUDA Graph / command-buffer recordable).

4. **Rayleigh Calibration, Descent Guard & SO(3)-Invariant Step Clamp**:
   $$\gamma = \text{clip}\!\left(\frac{s_{\text{last}}^\top y_{\text{last}}}{y_{\text{last}}^\top H_0 y_{\text{last}}},\, 0.15,\, 2.5\right), \qquad \|p_i\|_2 \le \delta_{\max}$$

---

## Benchmarks

### 1. Tier-1 Standalone C++ Benchmark (Zero Dependencies, CPU)

Reproducible via `./build/bench_cpu_standalone` (`src/limba_cpu.cpp`, OpenMP + SIMD):

| Benchmark | Gradient Descent ($1/L$) | Standard L-BFGS ($m=6$) | **Limba (CPU C++17)** |
|---|---:|---:|---:|
| **2D 100:1 Stiffness PDE ($\kappa \approx 35{,}325$)** — `E15/E0` | `9.66e-3` | `2.29e-3` | **`3.42e-5`** (**67×** better than L-BFGS) |
| **2D 100:1 Stiffness PDE ($\kappa \approx 35{,}325$)** — `E60/E0` | `4.50e-3` | `2.52e-5` | **`5.84e-11`** (**430,000×** better!) |
| **3D 100:1 Nonlinear Cantilever Beam** (60 frames × 15 iters) — `med \|\|g\|\|` | `1.96e+3` | `2.91e+2` | **`8.17e+1`** (**3.6×** lower, `0.30 ms/frame`) |

### 2. Tier-2 Full Physics & GPU Comparison vs. NeDO (NVIDIA RTX 4060)

Reproducible via `benchmarks/bench_nedo_compare.py` against an external clone of `zhojyu/nedo`:

| Scene (NVIDIA Warp Physics) | NeDO (113K FP16 GNN, 15 iters) | **Limba Fused Triton (FP32, 15 iters)** | **Limba Fused Triton (FP32, 20 iters)** |
|---|---:|---:|---:|
| **Beam 100:1 Stiffness** (240 steps) — `med / mean` | `3.54e-1` / `5.43e-1` (`1.28 s`) | **`1.44e-2`** (**24.6×↓**) / **`1.06e-1`** (`1.39 s`) | **`7.15e-3`** (**49.5×↓**) / **`6.14e-2`** |
| **Beam 100:1 Mass** (240 steps) — `med / mean` | `9.42e-4` / `2.45e-3` (`1.27 s`) | **`3.55e-4`** (**2.65×↓**) / **`2.35e-3`** (**`1.26 s`**) | **`2.19e-4`** / **`1.86e-3`** |
| **5-Layer Cloth + Sphere** (13,005 verts + DAT, 150 steps) | `med 1.91e-1`, `mean 8.74e-1`, `pen 2.84 mm` | `med 3.33e-1`, **`mean 8.30e-1`**, **`pen 0.75 mm`** | **`med 1.72e-1`**, **`mean 4.52e-1`**, **`pen 0.00 mm`** |
| **Optimizer Kernel Latency (13K verts)** | `155.5 µs/iter` (Fused FP16 Triton) | **`100.2 µs/iter`** (Fused FP32 Triton, **1.55× faster**) | **`13.7 µs/iter`** (Native CUDA Graph, **11.3× faster**) |

### 3. Backend Throughput Scaling (Optimizer Only, 15 iters/frame)

| Mesh Scale | CPU SIMD/OpenMP (`src/limba_cpu.cpp`) | Native CUDA Graph (`backends/cuda/`, RTX 4060) |
|---|---:|---:|
| **1,024 vertices** | `42.2 µs/iter` (`0.63 ms/frame`) | **`11.5 µs/iter`** (`0.17 ms/frame`) |
| **5,184 vertices** | `79.5 µs/iter` (`1.19 ms/frame`) | **`12.5 µs/iter`** (`0.19 ms/frame`) |
| **13,225 vertices** | `161.5 µs/iter` (`2.42 ms/frame`) | **`13.7 µs/iter`** (`0.21 ms/frame`) |

---

## Backends

| Backend | Path | Dependencies | Key Features |
|---|---|---|---|
| **C99 / C++17 CPU Core** | [`include/limba/`](include/limba/), [`src/limba_cpu.cpp`](src/limba_cpu.cpp) | None (optional OpenMP) | Zero heap allocations in hot loop, SIMD-friendly SOA layout, CSR / edge / triangle / tet builders |
| **Native CUDA** | [`backends/cuda/`](backends/cuda/) | CUDA Runtime only | Zero PyTorch, 6 fused kernels, zero host sync, CUDA Graph compatible (`13.7 µs/iter` @ 13K verts) |
| **Triton / PyTorch** | [`backends/triton/`](backends/triton/) | PyTorch + Triton | Drop-in GPU Python backend + pure-Torch reference, CUDA Graph compatible (`rel_err = 1.1e-6`) |
| **GLSL 450 (Vulkan)** | [`backends/shaders/glsl/`](backends/shaders/glsl/) | Vulkan 1.1+ / Godot RD | 7 validated SPIR-V shaders, single bind group (8 bindings), portable CAS float atomics |
| **WGSL (WebGPU)** | [`backends/shaders/wgsl/limba.wgsl`](backends/shaders/wgsl/limba.wgsl) | WebGPU | Fits WebGPU minimum `maxStorageBuffersPerShaderStage = 8` limit, uniform control flow |
| **HLSL (DX12 / Unity / UE)** | [`backends/shaders/hlsl/limba.hlsl`](backends/shaders/hlsl/limba.hlsl) | SM 6.0 / DX12 / Vulkan | Dual `register()` + `[[vk::binding()]]` annotations, validated to SPIR-V via `glslangValidator` |
| **Godot 4 GDExtension** | [`godot/`](godot/) | `godot-cpp` 4.5+ | `LimbaOptimizer` solver-agnostic GDScript API + `LimbaClothMesh` 100:1 heterogeneous cloth demo |

---

## Quick Start

### C99 / C++17 (Zero Dependencies)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bench_cpu_standalone
```

```cpp
#include <limba/limba.hpp>

// 1. Initialize once from mesh edges, triangles, tetrahedra, or CSR
auto opt = limba::Optimizer::from_triangles(
    num_verts, tri_indices.data(), num_tris, pinned_mask.data()
);

// 2. Inside each physics timestep:
opt.begin_step(); // clears L-BFGS pairs; keeps physical curvature h_i warm
for (int it = 0; it < 15; ++it) {
    compute_energy_gradient(x, grad); // your FEM / cloth / barrier gradient
    opt.iterate(grad.data(), it > 0 ? actual_prev_delta.data() : nullptr, delta.data());
    apply_step_with_optional_ccd(x, delta, actual_prev_delta);
}
```

### Python / Fused Triton (GPU)

```python
from backends.triton import LimbaTritonOptimizer

opt = LimbaTritonOptimizer.from_edges(num_verts, edges, pinned_mask=pinned, device="cuda")

opt.begin_step()
prev_delta = None
for _ in range(15):
    grad = compute_energy_gradient(x)        # (N, 3) float32 CUDA tensor
    delta = opt.iterate(grad, prev_delta)    # zero host-device sync
    prev_delta = apply_and_clamp(x, delta)   # e.g. CCD / DAT truncation
```

### Native CUDA (Zero PyTorch)

```bash
cmake -S . -B build_cuda -DCMAKE_BUILD_TYPE=Release -DLIMBA_BUILD_CUDA=ON
cmake --build build_cuda -j
./build_cuda/test_limba_cuda
```

### Compute Shaders (Vulkan / WebGPU / DX12)

See [`backends/shaders/README.md`](backends/shaders/README.md) for the unified 8-binding layout and 6-dispatch command buffer sequence. Validate all shaders locally:

```bash
python tests/validate_shaders.py
```

### Godot 4 GDExtension

Tested on **Godot 4.7.2** (ABI-compatible with Godot 4.5+; `LimbaClothMesh` 784-vertex 100:1 cloth demo runs in **`0.98 ms/frame`** on CPU):

```bash
git clone --branch 4.5 --depth 1 https://github.com/godotengine/godot-cpp.git godot/godot-cpp
cmake -S godot -B godot/build -DCMAKE_BUILD_TYPE=Release
cmake --build godot/build -j
# Open godot/demo/project.godot in Godot 4.5+ / 4.7+ and press Play!
```

See [`godot/README.md`](godot/README.md) for the full `LimbaOptimizer` GDScript API and `LimbaClothMesh` interactive demo hotkeys.

---

## Repository Layout

```text
limba/
├── include/limba/          # Public C99 (limba.h) & C++17 RAII (limba.hpp) headers
├── src/                    # Zero-dependency CPU SIMD/OpenMP core (limba_cpu.cpp)
├── backends/
│   ├── cuda/               # Standalone zero-PyTorch CUDA backend (limba_cuda.cuh/.cu)
│   ├── triton/             # Fused Triton GPU backend + PyTorch reference
│   └── shaders/            # GLSL 450, WGSL, and HLSL compute shaders
├── godot/                  # Godot 4 GDExtension plugin + playable cloth demo
├── benchmarks/             # Tier-1 C++ standalone + Tier-2 NeDO comparison harness
├── tests/                  # CPU CTest, CUDA parity, Triton parity, shader validation
├── assets/                 # Side-by-side comparison GIFs
├── LICENSE-MIT
├── LICENSE-APACHE
└── NOTICE
```

---

## License

Limba is dual-licensed under your choice of:

- **MIT License** ([`LICENSE-MIT`](LICENSE-MIT))
- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE)) — includes an explicit patent grant for enterprise and commercial adoption.

See [`NOTICE`](NOTICE) for scientific origin acknowledgements.
