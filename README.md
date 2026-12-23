<p align="center">
  <img src="assets/limba_hero_title.gif" alt="LIMBA real-time implicit physics title banner" width="100%" />
</p>

# Limba

**Lightweight Iterative Mesh-preconditioned BFGS Accelerator** | [WEB DEMO](https://cpritch.github.io/Limba/)

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![C99 / C++17](https://img.shields.io/badge/core-C99%20%2F%20C%2B%2B17-00599C.svg)](#quick-start)
[![Backends: CPU | CUDA | Triton | GLSL | WGSL | HLSL](https://img.shields.io/badge/backends-CPU%20%7C%20CUDA%20%7C%20Triton%20%7C%20GLSL%20%7C%20WGSL%20%7C%20HLSL-2ea44f.svg)](#backends)
[![Godot 4 GDExtension](https://img.shields.io/badge/Godot%204-GDExtension-478cbf.svg)](#godot-4-interactive-showroom)

Limba is a deterministic, gradient-only implicit optimiser[^1] for soft-body and moderate-contrast cloth simulations in real-time applications and games. You bring your own energy gradients (FEM, springs, cloth, or contact barriers); Limba requires no Hessian assembly, no sparse matrices, and no graph colouring, and runs cross-vendor on CPU, CUDA, Triton, Vulkan, and WebGPU (with HLSL compute shaders compiled for DirectX 12).

The project grew out of investigating[^2] [NeDO](https://github.com/zhojyu/nedo) and the fantastic work they have done in training a generic neural solver. Probing NeDO's small graph network (with heavy help from an agent) pointed me toward combining per-vertex curvature normalisation, 1-hop mesh smoothing, and compact L-BFGS. The NeDO paper showed classical L-BFGS trailing well behind at equal wall time; on the beam and draped-cloth scenes Limba was tuned on, this lightweight gradient-only variant matches or beats NeDO for similar compute time without any neural weights, running [about 1.2× faster end-to-end on the 13K cloth scene](#comparison-vs-nedo-rtx-5060). On layered clothing at low iteration counts, NeDO is clearly better.

It handles 100:1 stiffness contrasts at 15 iterations (and up to ~1000:1 at 30+ iterations) on volumetric soft bodies, and moderate contrasts (~10:1 to 30:1) on thin cloth, along with runtime stiffness changes and sudden collision impacts (given enough iterations). It ships as a zero-dependency C99/C++17 core (plus CUDA, Triton, and compute shader backends) and a Godot 4 showroom demo. Take a look at the showcase below to see what Limba is capable of.

https://github.com/user-attachments/assets/b64dd360-3f72-4ac6-8679-f042a300128a

---

## Known Limits & Failure Modes

- **Rigid engineering structures:** Limba only propagates information across one hop per iteration, so stiff, long structures behave like flexible rubber. Use rigid bodies or a direct/FEA solver instead.
- **Extreme stiffness contrasts:** Volumetric soft bodies hold up well at 100:1 in 15 iterations and degrade gradually toward 1000:1 unless given 30+ iterations (see the beam ratio table in [`RESEARCH.md`](RESEARCH.md)), whereas thin cloth with high in-plane vs. bending anisotropy hits a gradient-only ceiling around ~30:1 (degrading under load above that). For very stiff or high-contrast thin cloth, small-step XPBD (constraint-level Gauss-Seidel) or Vertex Block Descent (VBD, per-vertex Hessians with graph colouring) is a better fit. Split rigid hardware into separate rigid bodies or kinematic pins.
- **Extreme compression:** For optimal speed Limba avoids any backtracking line-search or inversion barriers. Crushing a soft body beyond ~95% in one coarse step will likely invert tetrahedra, leaving the mesh permanently tangled and jittering after rebound. Use substeps, strain limiting, or an IPC solver instead.
- **Fast impacts without CCD:** Limba is an optimiser, not a collision engine. If a fast collider moves beyond the cloth thickness in a single frame the object will tunnel through. Integrate continuous collision detection to aid here.
- **Pinched multi-layer stacks:** Squeezing several stacked cloths causes competing contacts to fire at once. This causes layers to bleed through each other. Consider an IPC solver in this case.
- **Layered clothing on few iterations:** At around 5 iterations per step, cloth-on-cloth contact can start to chatter, and garments lose grip and slide off. Allow roughly 15 to 20 iterations, or use NeDO if your iteration budget is tighter.
- **Sudden teleports:** Displacement is capped per iteration for stability, so a 1-frame root teleport stretches unpinned cloth before snapping across the scene. On teleports or camera cuts, move the mesh with the root transform and call `reset_all()`.

> [!NOTE]
> **Units & substeps:** Default `max_step` (`0.05`) and `initial_scale` (`1e-4`) assume **metres**; scale both by `100` for centimetre engines such as Unreal. For multi-substep cloth/contact loops (e.g. 3×5 or 5×3), use `limba_substep_config(dt_sub)` / `LimbaConfig.for_substep(dt_sub)` to avoid stale curvature decay between rapid substeps. This does not prevent chatter between cloth layers.

https://github.com/user-attachments/assets/069acbe9-944f-417b-9919-465ef4cdd0c3

---

## Performance & Frame Budget

Optimiser-only cost at **15 iterations/frame** with full active `m = 6` L-BFGS history (median of 5 warm runs; percentages are share of a 60 FPS / `16.67 ms` frame budget; reproducible via `bench_cpu_standalone`, `test_limba_cuda`, and `benchmarks/bench_gpu_scaling.py`). Your own force and collision evaluation sits on top of these numbers. *(The Vulkan columns are measured via `wgpu` in Python and include ~1 ms/frame of host command-encoding overhead; pure GPU time is roughly 1 ms lower, e.g. ~1.4 ms at 13K verts on the RTX 5060.)*

| Mesh Size | CPU C++17 (Ryzen AI 9 465) | AMD Radeon 890M (Vulkan GLSL) | RTX 5060 (Vulkan GLSL) | RTX 5060 (CUDA Graph) |
|---|---:|---:|---:|---:|
| **1,024 verts** | `0.57 ms` (`3.4%`) | `2.27 ms` (`13.6%`) | `2.36 ms` (`14.1%`) | **`0.49 ms`** (`2.9%`) |
| **5,184 verts** | `1.50 ms` (`9.0%`) | `2.70 ms` (`16.2%`) | `2.36 ms` (`14.1%`) | **`0.50 ms`** (`3.0%`) |
| **13,225 verts** | `3.53 ms` (`21.2%`) | `3.90 ms` (`23.4%`) | `2.43 ms` (`14.6%`) | **`0.53 ms`** (`3.2%`) |
| **100,489 verts** | `23.50 ms` (`141%`) | `16.76 ms` (`100.6%`) | `5.39 ms` (`32.3%`) | **`1.65 ms`** (`9.9%`) |

### Comparison vs. NeDO (RTX 5060)

NeDO requires NVIDIA Warp/CUDA, so this comparison is RTX 5060 only (Limba runs cross-vendor on CPU and AMD/Vulkan as above). Both solvers are evaluated against `zhojyu/nedo` commit `7fdfb8c` (`checkpoints/2026-12-08.pt`). These beam and draped-cloth scenes were also used to choose Limba's default settings, so treat them as a best case. Median frame-wise RMS position error against a 100-iteration converged run (reproducible via `benchmarks/bench_nedo_position_error.py`):

| Scene | NeDO, 15 it | Limba, same time | Limba, 15 it |
|---|---:|---:|---:|
| **100:1 stiffness beam** | `41 mm` | `15 mm` (`12 it`) | `0.7 mm` (25% slower) |
| **Five-layer cloth** | `79-92 mm` | `57-66 mm` (`19 it`) | `77-102 mm` (about 15% faster) |

The five-layer cloth is chaotic (two 100-iteration converged runs differ by `46 mm`), so treat it as a tie. On the 100:1 mass beam, both solvers are accurate to within `0.03 mm`.

**Clothing is different.** At 5 iterations on NeDO's garment scenes, NeDO is clearly better: `28-32 mm` against `374-401 mm` on its two-layer outfit, where Limba loses the jacket entirely (full 4-garment table in [`RESEARCH.md`](RESEARCH.md)).

*(The collapsed table below shows gradient residuals and CUDA-Graph timing from `benchmarks/bench_nedo_compare.py`; note that its medians cover every step, including steps where the mesh is mostly at rest.)*

<details>
<summary>Full NeDO vs. Limba benchmark table (RTX 5060, NVIDIA Warp scenes, NeDO 7fdfb8c, native CUDA Graphs)</summary>

| Scene | Solver | Iters | Median `\|\|g\|\|` | Mean `\|\|g\|\|` | Max Edge | Wall Speed (CUDA Graph) | Optimiser (CUDA Graph) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Beam 100:1 Stiffness** (240 steps) | NeDO (113K FP16 GNN) | 15 | `3.97e-01` | `5.78e-01` | `2.412` | **`1592 step/s`** (`0.15 s`) | **`28.7 µs/it`** |
| **Beam 100:1 Stiffness** (240 steps) | **Limba (Triton)** | 15 | **`1.78e-02`** | **`1.04e-01`** | `2.441` | `1278 step/s` (`0.19 s`) | `35.5 µs/it` |
| **Beam 100:1 Stiffness** (240 steps) | **Limba (Triton)** | 20 | **`5.56e-03`** | **`9.13e-02`** | `2.442` | `952 step/s` (`0.25 s`) | `37.3 µs/it` |
| **Beam 100:1 Mass** (240 steps) | NeDO (113K FP16 GNN) | 15 | `5.29e-04` | `2.65e-03` | `1.031` | **`1590 step/s`** (`0.15 s`) | **`31.7 µs/it`** |
| **Beam 100:1 Mass** (240 steps) | **Limba (Triton)** | 15 | **`3.53e-04`** | `2.29e-03` | `1.032` | `1271 step/s` (`0.19 s`) | `35.5 µs/it` |
| **Beam 100:1 Mass** (240 steps) | **Limba (Triton)** | 20 | **`3.36e-04`** | **`7.67e-04`** | `1.031` | `944 step/s` (`0.25 s`) | `37.3 µs/it` |
| **5-Layer Cloth + Sphere** (13K verts, 1,800 steps) | NeDO (113K FP16 GNN) | 15 | `3.33e-02` | `1.24e-01` | `1.299` | `191.1 step/s` (`9.41 s`) | `125.4 µs/it` |
| **5-Layer Cloth + Sphere** (13K verts, 1,800 steps) | **Limba (Triton)** | 15 | **`1.78e-02`** | `1.68e-01` | `1.340` | **`229.1 step/s`** (`7.85 s`) | **`36.8 µs/it`** |
| **5-Layer Cloth + Sphere** (13K verts, 1,800 steps) | **Limba (Triton)** | 20 | **`8.49e-03`** | **`8.00e-02`** | `1.308` | `191.3 step/s` (`9.40 s`) | **`39.1 µs/it`** |

</details>

- **Deterministic with zero CPU-GPU syncs:** CUDA, Triton, GLSL, WGSL, and HLSL backends run inside GPU command buffers or CUDA Graphs with no host readbacks and no float atomics, producing bit-exact results across repeated runs on the same backend.
- **Zero per-step allocations:** working buffers are allocated once at mesh setup (~316 bytes/vertex on GPU).
- **Godot 4.8 showroom:** all 7 live exhibits (6,003 simulated vertices total) run simultaneously on CPU in ~13.7 ms/frame on the Ryzen AI 9 465.
- Scaling up to 501K vertices, physical cantilever error, and standalone comparisons against Gradient Descent and standard L-BFGS are in [`RESEARCH.md`](RESEARCH.md).

---

## Quick Start

Prebuilt archives are published on the [Releases](https://github.com/CPritch/Limba/releases) page (C/C++ SDKs for Linux/Windows/macOS, Python wheel, and a ready-to-run Godot 4 showroom).

### Godot 4 Interactive Showroom

Try the 7-exhibit showroom directly in your browser at **[cpritch.github.io/Limba](https://cpritch.github.io/Limba/)**, or download `limba-godot-showroom-<version>.zip` from [Releases](https://github.com/CPritch/Limba/releases) (prebuilt binaries for Linux, Windows, and macOS are bundled in `bin/`), unzip, and open `project.godot` in Godot 4.5+ (verified on Godot 4.8-stable), or run:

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
| **GLSL 450 (Vulkan)** | [`backends/shaders/glsl/`](backends/shaders/glsl/) | Vulkan 1.1+ / Godot RD | 7 SPIR-V validated shaders, 8 bindings, deterministic two-stage reductions (zero atomics) |
| **WGSL (WebGPU)** | [`backends/shaders/wgsl/limba.wgsl`](backends/shaders/wgsl/limba.wgsl) | WebGPU | Fits minimum 8-storage-buffer WebGPU spec |
| **HLSL (DX12 / Unity / UE)** | [`backends/shaders/hlsl/limba.hlsl`](backends/shaders/hlsl/limba.hlsl) | SM 6.0 / DX12 / Vulkan | Dual `register()` + `[[vk::binding()]]` annotations |
| **Godot 4 GDExtension** | [`godot/`](godot/) | `godot-cpp` 4.5+ | `LimbaOptimizer` API + 7-exhibit interactive showroom |

Validate all compute shaders locally with `python tests/validate_shaders.py`, and see [`backends/shaders/README.md`](backends/shaders/README.md) for the 8-binding buffer layout.

---

## How It Works

Standard L-BFGS struggles on real game assets because stiff seams, heavy attachments, and sudden collisions create sharp local stiffness jumps. Where XPBD solves individual constraints sequentially from constraint gradients (with graph colouring in parallel) and Vertex Block Descent (VBD) assembles per-vertex 3×3 Hessians with graph colouring, Limba stays strictly gradient-only across the whole mesh with zero Hessian assembly and zero graph colouring (building on Jacobi-preconditioned descent, L-BFGS for elastic simulation, and vector-free L-BFGS; see citations in [`RESEARCH.md`](RESEARCH.md)) in three lightweight steps:

1. **Per-vertex stiffness tracking**: tracks each vertex's effective curvature from gradient changes relative to local neighbour strain.
2. **1-hop mesh smoothing**: applies a symmetric, rotation-invariant 1-hop graph preconditioner weighted by that per-vertex curvature, letting forces propagate across stiff-to-soft seams without assembling a matrix.
3. **Compact L-BFGS (`m=6`)**: runs damped quasi-Newton updates in a compact scalar-loop form so the entire GPU pass needs only 6 tiny dispatches and zero CPU stalls.

For the full equations, parity tests, and head-to-head benchmarks against NeDO (113K GNN) and classical solvers, see **[`RESEARCH.md`](RESEARCH.md)**.

---

## Origins & Attribution

Limba grew out of investigating the **Neural Deformable Optimizer (NeDO)** by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen (2026), [github.com/zhojyu/nedo](https://github.com/zhojyu/nedo) (Apache-2.0). Limba is an independent analytical implementation with no neural weights, code, or assets from NeDO.

---

## License

Dual-licensed for commercial and open-source use under your choice of:

- **MIT License** ([`LICENSE-MIT`](LICENSE-MIT))
- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE)) (includes an explicit patent grant)

See [`NOTICE`](NOTICE) for full acknowledgements.

[^1]: An optimiser is not a full physics simulation; do not expect Limba to provide any collisions or material physics. Limba is a stepper that tries to find an equilibrium for unbalanced forces given an iteration budget. On each iteration it computes a displacement for each vertex towards that equilibrium.
[^2]: I am not a physics simulation or optimisation researcher, so I defer to the experts in this space, including the [NeDO](https://github.com/zhojyu/nedo) authors and researchers like [Miles Macklin](https://mmacklin.com), [Anka He Chen](https://ankachan.github.io), and [Tiantian Liu](https://tiantianliu.cn). If they spot flaws in my maths or framing, trust their take over mine. If any group or individual would like to take ownership and responsibility of this project, I am keen to hand it over to committed FOSS developers should it prove useful.
