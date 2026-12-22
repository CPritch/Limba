<p align="center">
  <img src="assets/limba_hero_title.gif" alt="LIMBA — real-time implicit physics title banner" width="100%" />
</p>

# Limba

**Lightweight Iterative Mesh-preconditioned BFGS Accelerator**

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![C99 / C++17](https://img.shields.io/badge/core-C99%20%2F%20C%2B%2B17-00599C.svg)](#quick-start)
[![Backends: CPU | CUDA | Triton | GLSL | WGSL | HLSL](https://img.shields.io/badge/backends-CPU%20%7C%20CUDA%20%7C%20Triton%20%7C%20GLSL%20%7C%20WGSL%20%7C%20HLSL-2ea44f.svg)](#backends)
[![Godot 4 GDExtension](https://img.shields.io/badge/Godot%204-GDExtension-478cbf.svg)](#godot-4-gdextension)

Limba is a deterministic optimiser[^1] for cloth and soft-body physics simulations in real-time applications and games. The project arose from investigating[^2] [NeDO](https://github.com/zhojyu/nedo) and the fantastic work they have done in training a generic neural solver. I found (with copious help from an agent) that simple per-vertex normalisation and 1-hop mesh smoothing appears to be a large aspect of what NeDO has learned.

On the benchmark scenes provided, Limba matches or improves on NeDO without any neural weights or sparse matrices and runs [up to 2.1× faster per iteration on large meshes](#comparison-vs-nedo-rtx-5060), returning stable vertex displacements in microseconds. It handles 1000:1 stiffness jumps, runtime stiffness changes, and sudden collision impacts.

It ships as an easy-to-use, zero-dependency C99/C++17 core (plus CUDA, Triton, and compute shader backends) compatible with any engine of your choice, along with a Godot 4 demo scene for inspiration. Take a look at the showcase below to see what Limba is capable of.

https://github.com/user-attachments/assets/ab2c15f1-c435-4a21-87a8-b1bed13160b5

---

## Known Limits & Failure Modes

- **Rigid engineering structures:** Limba only propagates information across one hop per iteration, so stiff, long structures behave like flexible rubber. Use rigid bodies or a direct/FEA solver instead.
- **Extreme stiffness changes:** Anything far beyond 1000:1 stiffness ratios across a mesh will degrade. The stiffest elements end up dominating the global L-BFGS dot products and shared step scale, causing stiff regions to stretch under load. Split rigid hardware into separate rigid bodies or use kinematic pins.
- **Extreme compression:** For optimal speed Limba avoids any backtracking line-search or inversion barriers. Crushing a soft body beyond ~95% in one coarse step will likely invert tetrahedra, leaving the mesh permanently tangled and jittering after rebound. Use substeps, strain limiting, or an IPC solver instead.
- **Fast impacts without CCD:** Limba is an optimiser, not a collision engine. If a fast collider moves beyond the cloth thickness in a single frame the object will tunnel through. Integrate continuous collision detection to aid here.
- **Pinched multi-layer stacks:** Squeezing several stacked cloths causes competing contacts to fire at once. This causes layers to bleed through each other. Consider an IPC solver in this case.
- **Sudden teleports:** Displacement is capped per iteration for stability, so a 1-frame root teleport stretches unpinned cloth before snapping across the scene. On teleports or camera cuts, move the mesh with the root transform and call `reset_all()`.

> [!NOTE]
> For multi-substep cloth/contact loops (e.g. 3×5 or 5×3), use `limba_substep_config(dt_sub)` / `LimbaConfig.for_substep(dt_sub)` to avoid stale curvature decay between rapid substeps.

https://github.com/user-attachments/assets/069acbe9-944f-417b-9919-465ef4cdd0c3

---

## Performance & Frame Budget

Optimiser-only cost at **15 iterations/frame** (median of 5 warm runs; percentages are share of a 60 FPS / `16.67 ms` frame budget). Your own force and collision evaluation sits on top of these numbers:

| Mesh Size | CPU C++17 (Ryzen AI 9 465) | AMD Radeon 880M (Vulkan GLSL) | RTX 5060 (Vulkan GLSL) | RTX 5060 (CUDA Graph) |
|---|---:|---:|---:|---:|
| **1,024 verts** | `0.38 ms` (`2.3%`) | `0.72 ms` (`4.3%`) | `0.61 ms` (`3.7%`) | **`0.21 ms`** (`1.3%`) |
| **5,184 verts** | `0.49 ms` (`3.0%`) | `1.00 ms` (`6.0%`) | `0.90 ms` (`5.4%`) | **`0.22 ms`** (`1.3%`) |
| **13,225 verts** | `1.14 ms` (`6.8%`) | `1.52 ms` (`9.1%`) | `1.00 ms` (`6.0%`) | **`0.24 ms`** (`1.4%`) |
| **100,489 verts** | `11.07 ms` (`66.4%`) | `8.22 ms` (`49.3%`) | `2.72 ms` (`16.3%`) | **`0.73 ms`** (`4.4%`) |

### Comparison vs. NeDO (RTX 5060)

NeDO requires NVIDIA Warp/CUDA, so this comparison is RTX 5060 only (Limba runs cross-vendor on CPU and AMD/Vulkan as above). Across the three NVIDIA Warp scenes in `benchmarks/bench_nedo_compare.py` at 15 iterations/step, Limba reaches roughly **23× lower median residual** on the 100:1 stiffness beam, **2.6× lower residual** on the 100:1 mass beam, and runs **2.1× faster per iteration** on the 13K-vertex 5-layer cloth scene with `0.00 mm` sphere penetration (vs. `0.62 mm` for NeDO; 20 Limba iterations also beats NeDO's cloth residual).

<details>
<summary>Full NeDO vs. Limba benchmark table (RTX 5060, NVIDIA Warp scenes)</summary>

| Scene | Solver | Iters | Median `\|\|g\|\|` | Mean `\|\|g\|\|` | Max Pen | Wall Time | Optimiser |
|---|---|---:|---:|---:|---:|---:|---:|
| **Beam 100:1 Stiffness** (240 steps) | NeDO (113K FP16 GNN) | 15 | `3.97e-01` | `5.51e-01` | N/A | `0.70 s` | `39.5 µs/it` |
| **Beam 100:1 Stiffness** (240 steps) | **Limba (Triton)** | 15 | **`1.74e-02`** | **`9.56e-02`** | N/A | **`0.64 s`** | `57.0 µs/it` |
| **Beam 100:1 Stiffness** (240 steps) | **Limba (Triton)** | 20 | **`7.00e-03`** | **`6.11e-02`** | N/A | `0.82 s` | `57.4 µs/it` |
| **Beam 100:1 Mass** (240 steps) | NeDO (113K FP16 GNN) | 15 | `9.18e-04` | `2.84e-03` | N/A | `0.63 s` | `39.6 µs/it` |
| **Beam 100:1 Mass** (240 steps) | **Limba (Triton)** | 15 | **`3.58e-04`** | **`2.18e-03`** | N/A | `0.63 s` | `57.0 µs/it` |
| **Beam 100:1 Mass** (240 steps) | **Limba (Triton)** | 20 | **`3.43e-04`** | **`7.67e-04`** | N/A | `0.82 s` | `57.2 µs/it` |
| **5-Layer Cloth + Sphere** (13K verts) | NeDO (113K FP16 GNN) | 15 | `1.85e-01` | `4.14e-01` | `0.62 mm` | `1.54 s` | `125.9 µs/it` |
| **5-Layer Cloth + Sphere** (13K verts) | **Limba (Triton)** | 15 | `3.25e-01` | `9.32e-01` | **`0.00 mm`** | `1.59 s` | **`58.4 µs/it`** |
| **5-Layer Cloth + Sphere** (13K verts) | **Limba (Triton)** | 20 | **`1.81e-01`** | **`3.18e-01`** | **`0.00 mm`** | `1.87 s` | **`57.9 µs/it`** |

</details>

- **Deterministic with zero CPU-GPU syncs:** CUDA, Triton, GLSL, WGSL, and HLSL backends run inside GPU command buffers or CUDA Graphs with no host readbacks and no float atomics, producing bit-exact results across repeated runs on the same backend.
- **Zero per-step allocations:** working buffers are allocated once at mesh setup (~316 bytes/vertex on GPU).
- **Godot 4.8 showroom:** all 7 live exhibits (6,003 simulated vertices total) run simultaneously on CPU in ~14.6 ms/frame on the Ryzen AI 9 465.
- Full HLSL/WGSL numbers, scaling up to 501K vertices, and standalone comparisons against Gradient Descent and standard L-BFGS are in [`RESEARCH.md`](RESEARCH.md).

---

## Quick Start

Prebuilt archives are published on the [Releases](https://github.com/CPritch/Limba/releases) page (C/C++ SDKs for Linux/Windows/macOS, Python wheel, and a ready-to-run Godot 4 showroom).

### Godot 4 Interactive Showroom

Download `limba-godot-showroom-<version>.zip` from [Releases](https://github.com/CPritch/Limba/releases) (prebuilt binaries for Linux, Windows, and macOS are bundled in `bin/`), unzip, and open `project.godot` in Godot 4.5+ (verified on Godot 4.8-stable), or run:

```bash
godot --path /path/to/limba-godot-showroom
```

Use `1`-`7` to jump between the 7 live exhibits, `Tab` for gallery walk mode, **Left-Drag** to grab/sculpt, and **Right-Drag** to slice or slap. See [`godot/README.md`](godot/README.md) for full controls and the `LimbaOptimizer` GDScript API.

### C99 / C++17 (Zero Dependencies)

Download `limba-<version>-<platform>` from [Releases](https://github.com/CPritch/Limba/releases) for headers, a prebuilt static library, and `find_package(limba)` CMake configs, or drop [`include/limba/`](include/limba/) and [`src/limba_cpu.cpp`](src/limba_cpu.cpp) directly into your project:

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

### Python (PyTorch / Fused Triton)

Install the wheel from [Releases](https://github.com/CPritch/Limba/releases) (or directly from git):

```bash
pip install "git+https://github.com/CPritch/Limba.git"
```

```python
from limba import LimbaConfig, LimbaTriton

opt = LimbaTriton.from_edges(num_verts, edges, pinned_mask=pinned, config=LimbaConfig(), device="cuda")

opt.begin_step()
prev_delta = None
for _ in range(15):
    grad = compute_energy_gradient(x)       # (N, 3) float32 CUDA tensor
    delta = opt.iterate(grad, prev_delta)   # zero host syncs; CUDA-Graph safe
    prev_delta = apply_and_clamp(x, delta)  # optional CCD or contact truncation
```

### Compute Shaders & Native CUDA

- **GLSL 450 / HLSL SM 6.0 / WGSL:** included in the SDK release archive and [`backends/shaders/`](backends/shaders/). See [`backends/shaders/README.md`](backends/shaders/README.md) for the 8-binding buffer layout.
- **Native CUDA (zero PyTorch):** included in the SDK release archive and [`backends/cuda/`](backends/cuda/).

<details>
<summary><strong>Building from source</strong></summary>

#### C++17 / C99 Core & Tests
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bench_cpu_standalone
```

#### Native CUDA Backend
```bash
cmake -S . -B build_cuda -DCMAKE_BUILD_TYPE=Release -DLIMBA_BUILD_CUDA=ON
cmake --build build_cuda -j
./build_cuda/test_limba_cuda
```

#### Godot 4 GDExtension
```bash
git clone --branch 4.5 --depth 1 https://github.com/godotengine/godot-cpp.git godot/godot-cpp
cmake -S godot -B godot/build -DCMAKE_BUILD_TYPE=Release
cmake --build godot/build -j
godot --path godot/demo
```

</details>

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

[^1]: An optimiser is not a full physics simulation; do not expect Limba to provide any collisions or material physics. Limba is a stepper that tries to find an equilibrium for unbalanced forces given an iteration budget. On each iteration it computes a displacement for each vertex towards that equilibrium.
[^2]: I am not a physics simulation or optimisation researcher, so I defer to the experts in this space, including the [NeDO](https://github.com/zhojyu/nedo) authors and researchers like [Miles Macklin](https://mmacklin.com), [Anka He Chen](https://ankachan.github.io), and [Tiantian Liu](https://tiantianliu.cn). If they spot flaws in my maths or framing, trust their take over mine. If any group or individual would like to take ownership and responsibility of this project, I am keen to hand it over to committed FOSS developers should it prove useful.
