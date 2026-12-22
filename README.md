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

On the benchmark scenes provided, Limba matches or improves on NeDO without any neural weights or sparse matrices and runs [up to X× faster per iteration on large meshes](RESEARCH.md)<!-- TODO: fill exact X× and section anchor after final benchmarks -->, returning stable vertex displacements in microseconds. It handles 1000:1 stiffness jumps, runtime stiffness changes, and sudden collision impacts.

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

[^1]: An optimiser is not a full physics simulation; do not expect Limba to provide any collisions or material physics. Limba is a stepper that tries to find an equilibrium for unbalanced forces given an iteration budget. On each iteration it computes a displacement for each vertex towards that equilibrium.
[^2]: I am not a physics simulation or optimisation researcher, so I defer to the experts in this space, including the [NeDO](https://github.com/zhojyu/nedo) authors and researchers like [Miles Macklin](https://mmacklin.com), [Anka He Chen](https://ankachan.github.io), and [Tiantian Liu](https://tiantianliu.cn). If they spot flaws in my maths or framing, trust their take over mine. If any group or individual would like to take ownership and responsibility of this project, I am keen to hand it over to committed FOSS developers should it prove useful.
