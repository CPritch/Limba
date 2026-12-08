# Limba

**Lightweight Iterative Mesh-preconditioned BFGS Accelerator**

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![C99 / C++17](https://img.shields.io/badge/core-C99%20%2F%20C%2B%2B17-00599C.svg)](#quick-start)
[![Backends: CPU | CUDA | Triton | GLSL | WGSL | HLSL](https://img.shields.io/badge/backends-CPU%20%7C%20CUDA%20%7C%20Triton%20%7C%20GLSL%20%7C%20WGSL%20%7C%20HLSL-2ea44f.svg)](#backends)
[![Godot 4 GDExtension](https://img.shields.io/badge/Godot%204-GDExtension-478cbf.svg)](#godot-4-gdextension)

Limba makes implicit cloth and soft-body physics fast and stable without sparse matrix assembly, linear solvers, or neural networks. Give it your mesh topology and per-vertex energy gradients each iteration; it returns stable vertex displacements in microseconds, even across **1000:1 mixed-material stiffness jumps** and sudden collision impacts.

---

## Visual Comparisons (Same 60 FPS Iteration Budget)

Both scenes run **Standard L-BFGS (`m=6`)** against **Limba (`m=6`)** on the exact same forces, colliders, and iteration budget:

| 1000:1 Armored Silk Banner (Wind + Sweeping Collider) | 1000:1 Gold-Trimmed Silk Canopy (Twin-Sphere Impact) |
| :---: | :---: |
| ![Armored Silk Banner Comparison](assets/showcase_armored_cape.gif) | ![Silk Canopy Drape Comparison](assets/showcase_silk_drape.gif) |
| *Rigid gold border + crest stitched to soft silk (1,600 verts). L-BFGS stretches 99% and tears around the collider; Limba keeps the crest intact with 0 mm penetration.* | *2,304-vertex canopy with stiff gold border and inner ring (15 iters/frame). L-BFGS stretches 63% with quad poke-through on the spheres; Limba drapes cleanly with 0 mm penetration.* |

---

## Real-Time Frame Budget (60 FPS = 16.67 ms)

Measured optimizer-only round-trip cost at **15 iterations/frame** (median of 5 runs on a 12-core desktop CPU and an NVIDIA RTX 4060):

| Mesh Size | CPU SIMD/OpenMP (`src/limba_cpu.cpp`) | % of 60 FPS Budget (CPU) | Native CUDA Graph (`backends/cuda/`) | % of 60 FPS Budget (GPU) |
|---|---:|---:|---:|---:|
| **1,024 vertices** | `0.53 ms/frame` (`35.5 µs/iter`) | `3.2%` | **`0.18 ms/frame`** (`11.7 µs/iter`) | **`1.1%`** |
| **5,184 vertices** | `1.02 ms/frame` (`67.9 µs/iter`) | `6.1%` | **`0.18 ms/frame`** (`12.2 µs/iter`) | **`1.1%`** |
| **13,225 vertices** | `2.21 ms/frame` (`147.3 µs/iter`) | `13.3%` | **`0.21 ms/frame`** (`14.2 µs/iter`) | **`1.3%`** |

- **Zero CPU-GPU syncs**: CUDA, Triton, GLSL, WGSL, and HLSL backends execute the entire iteration inside GPU command buffers or CUDA Graphs without a single host readback.
- **Zero heap allocations**: all working buffers are allocated once at mesh initialization (~268 bytes per vertex).
- **Godot 4.7.2 live playpen**: 4 simultaneous multi-material cloths (2,920 vertices total, 500:1 mixed stiffness, interactive mouse grabbing and force blasts) run end-to-end in **`4.41 ms/frame`** on CPU.

---

## Quick Start

### C++17 / C99 (Zero Dependencies)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bench_cpu_standalone
```

```cpp
#include <limba/limba.hpp>

// 1. Initialize once from triangles, edges, tetrahedra, or CSR adjacency
auto opt = limba::Optimizer::from_triangles(
    num_verts, tri_indices.data(), num_tris, pinned_mask.data()
);

// 2. Run inside your fixed physics timestep (e.g. 60 Hz)
opt.begin_step(); // clears per-frame L-BFGS pairs; keeps stiffness estimate warm
for (int it = 0; it < 15; ++it) {
    compute_energy_gradient(x, grad); // your cloth, FEM, spring, or barrier gradient
    opt.iterate(grad.data(), it > 0 ? actual_prev_delta.data() : nullptr, delta.data());
    apply_step_and_ccd(x, delta, actual_prev_delta); // feed back post-collision displacement
}
```

### Python / Fused Triton (GPU)

```python
from backends.triton import LimbaConfig, LimbaTriton

opt = LimbaTriton.from_edges(num_verts, edges, pinned_mask=pinned, config=LimbaConfig(), device="cuda")

opt.begin_step()
prev_delta = None
for _ in range(15):
    grad = compute_energy_gradient(x)       # (N, 3) float32 CUDA tensor
    delta = opt.iterate(grad, prev_delta)   # zero host syncs; CUDA-Graph safe
    prev_delta = apply_and_clamp(x, delta)  # optional CCD or contact truncation
```

### Native CUDA (Zero PyTorch)

```bash
cmake -S . -B build_cuda -DCMAKE_BUILD_TYPE=Release -DLIMBA_BUILD_CUDA=ON
cmake --build build_cuda -j
./build_cuda/test_limba_cuda
```

### Godot 4 GDExtension

Compatible with Godot 4.5, 4.6, and 4.7+:

```bash
git clone --branch 4.5 --depth 1 https://github.com/godotengine/godot-cpp.git godot/godot-cpp
cmake -S godot -B godot/build -DCMAKE_BUILD_TYPE=Release
cmake --build godot/build -j
```

Open [`godot/demo/project.godot`](godot/demo/project.godot) in Godot and press Play, or run:

```bash
godot --path godot/demo
```

Controls in the interactive playpen: **Left-Drag** grabs any cloth vertex or the metallic collider sphere, **Right-Click** fires a 3D force blast, **Middle-Drag / Scroll** orbits and zooms, `Space` toggles Limba vs. Gradient Descent, `W` toggles wind, `H` toggles 500:1 mixed materials vs. 1:1 uniform, and `R` resets. See [`godot/README.md`](godot/README.md) for the `LimbaOptimizer` GDScript API.

---

## Backends

| Backend | Path | Dependencies | Notes |
|---|---|---|---|
| **CPU (C99 / C++17)** | [`include/limba/`](include/limba/), [`src/limba_cpu.cpp`](src/limba_cpu.cpp) | None (optional OpenMP) | SIMD-friendly layout, CSR / edge / triangle / tet builders |
| **Native CUDA** | [`backends/cuda/`](backends/cuda/) | CUDA Runtime only | 6 fused kernels, zero host sync, CUDA Graph ready |
| **Triton / PyTorch** | [`backends/triton/`](backends/triton/) | PyTorch + Triton | Drop-in GPU Python backend + pure-Torch reference |
| **GLSL 450 (Vulkan)** | [`backends/shaders/glsl/`](backends/shaders/glsl/) | Vulkan 1.1+ / Godot RD | 7 SPIR-V validated shaders, 8 bindings, CAS float atomics |
| **WGSL (WebGPU)** | [`backends/shaders/wgsl/limba.wgsl`](backends/shaders/wgsl/limba.wgsl) | WebGPU | Fits minimum 8-storage-buffer WebGPU spec |
| **HLSL (DX12 / Unity / UE)** | [`backends/shaders/hlsl/limba.hlsl`](backends/shaders/hlsl/limba.hlsl) | SM 6.0 / DX12 / Vulkan | Dual `register()` + `[[vk::binding()]]` annotations |
| **Godot 4 GDExtension** | [`godot/`](godot/) | `godot-cpp` 4.5+ | `LimbaOptimizer` API + `LimbaClothMesh` demo node |

Validate all compute shaders locally with `python tests/validate_shaders.py`, and see [`backends/shaders/README.md`](backends/shaders/README.md) for the 8-binding buffer layout.

---

## How It Works (The Short Version)

Standard L-BFGS struggles on real game assets because stiff seams, heavy attachments, and sudden collisions create massive local stiffness jumps. Limba fixes this in three lightweight steps:

1. **Per-vertex stiffness tracking**: tracks each vertex's effective curvature from gradient changes relative to local neighbor strain, staying stable even when collision clamping stops a vertex dead.
2. **1-hop mesh smoothing**: applies a symmetric, rotation-invariant 1-hop graph preconditioner weighted by that per-vertex curvature, letting forces propagate across stiff-to-soft seams without assembling a matrix.
3. **Compact L-BFGS (`m=6`)**: runs damped quasi-Newton updates in a compact scalar-loop form so the entire GPU pass needs only 6 tiny dispatches and zero CPU stalls.

For the full equations, parity tests, and head-to-head benchmarks against NeDO (113K GNN) and classical solvers, see **[`RESEARCH.md`](RESEARCH.md)**.

---

## Origins & Attribution

Limba grew out of an independent mechanistic investigation of the **Neural Deformable Optimizer (NeDO)** by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen (2026), [`github.com/zhojyu/nedo`](https://github.com/zhojyu/nedo) (Apache-2.0). Probing NeDO's 113K-parameter graph network showed it had largely learned an online per-vertex secant normalizer paired with 1-hop graph smoothing. Limba is an independent, clean-room analytical implementation of those principles with no neural weights, code, or assets from NeDO.

---

## License

Dual-licensed for commercial and open-source use under your choice of:

- **MIT License** ([`LICENSE-MIT`](LICENSE-MIT))
- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE)) (includes an explicit patent grant)

See [`NOTICE`](NOTICE) for full acknowledgements.
