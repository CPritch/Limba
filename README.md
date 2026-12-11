<p align="center">
  <img src="assets/limba_hero_title.gif" alt="LIMBA — real-time implicit physics title banner" width="100%" />
</p>

# Limba

**Lightweight Iterative Mesh-preconditioned BFGS Accelerator**

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![C99 / C++17](https://img.shields.io/badge/core-C99%20%2F%20C%2B%2B17-00599C.svg)](#quick-start)
[![Backends: CPU | CUDA | Triton | GLSL | WGSL | HLSL](https://img.shields.io/badge/backends-CPU%20%7C%20CUDA%20%7C%20Triton%20%7C%20GLSL%20%7C%20WGSL%20%7C%20HLSL-2ea44f.svg)](#backends)
[![Godot 4 GDExtension](https://img.shields.io/badge/Godot%204-GDExtension-478cbf.svg)](#godot-4-gdextension)

Limba makes implicit cloth and soft-body physics fast and stable without sparse matrix assembly, linear solvers, or neural networks. Give it your mesh topology and per-vertex energy gradients each iteration; it returns stable vertex displacements in microseconds, even across **1000:1 mixed-material stiffness jumps**, live runtime stiffness changes, and sudden collision impacts.

---

## Real-Time Showcase (Limba v1.1)

Every scene below runs **end-to-end in real time on GPU** (`< 16.67 ms/frame` at 60 Hz on an RTX 5060) with **0% global artificial velocity damping** and **0 inverted tetrahedra**, rendered with Blender EEVEE Next ray tracing:

| Inflatable Tube Man (`3.66 ms` · 273 FPS) | Thermal Phase-Change Steel (`14.09 ms` · 71 FPS) | Rigged Runner Cloak Tear (`15.13 ms` · 66 FPS) |
| :---: | :---: | :---: |
| ![Wacky Waving Inflatable Tube Man](assets/showcase/tube_man.gif) | ![Thermal Phase-Change Forged Steel Bar](assets/showcase/thermal_phase.gif) | ![Rigged Runner Cloak Snag and Tear](assets/showcase/xbot_cloth_tear.gif) |
| *`135×` live flexural stiffness wave + radial pressure cycling with zero re-factorization.* | *`394×` live SNH modulus swing (`65 MPa ↔ 165 kPa`): rigid drop, molten sag, dull quench-lock.* | *Bilateral cloth-to-cloth contact over Mixamo rig + snag-driven Griffith fracture.* |

| Falling Helix Hover (`12.69 ms` · 79 FPS) | Towel Wring Supercoil (`11.50 ms` · 87 FPS) | Emerald Silk Through Gold Ring (`12.40 ms` · 81 FPS) |
| :---: | :---: | :---: |
| ![Falling Helix Hover](assets/showcase/slinky_hover.gif) | ![Towel Wring Supercoil](assets/showcase/towel_wring.gif) | ![Emerald Silk Through Gold Ring](assets/showcase/silk_ring.gif) |
| *Emergent Slinky paradox: bottom turn hovers at `+0.0 mm` until the collapse wave arrives.* | *Cloth cylinder twisted past bifurcation into tight self-contacting plectoneme supercoils.* | *Thin charmeuse silk drawn by one corner through a tight 24k gold ring, blooming on exit.* |

| Prestressed Saddle Canopy (`7.27 ms` · 138 FPS) | Origami Magic Ball (`10.92 ms` · 92 FPS) | Badminton Shuttlecock (`5.49 ms` · 182 FPS) |
| :---: | :---: | :---: |
| ![Prestressed Saddle Membrane Canopy](assets/showcase/saddle_canopy.gif) | ![Origami Magic Ball](assets/showcase/magic_ball.gif) | ![Badminton Shuttlecock on String Bed](assets/showcase/shuttlecock.gif) |
| *Rigid and volumetric spheres launching anticlastic waves across a 4-point tensile membrane.* | *Waterbomb origami tessellation morphing `2.7×` radially/axially with crisp `C8` symmetry.* | *Coupled impact: cork base, 16 blooming feathers, and `19×19` woven string-bed pocket.* |

| Giant Stockinette Knit (`10.95 ms` · 91 FPS) | Borromean Trio (`16.20 ms` · 62 FPS) | The Rattleback (`11.92 ms` · 84 FPS) |
| :---: | :---: | :---: |
| ![Giant Stockinette Knit Swatch](assets/showcase/giant_knit.gif) | ![Borromean Trio](assets/showcase/borromean_trio.gif) | ![The Rattleback](assets/showcase/rattleback.gif) |
| *6 separate yarn courses (zero glue springs): fabric stretch emerges purely from yarn contact.* | *Three topologically interlocked elastomer rings squashing and rebounding without separating.* | *Asymmetric FEM celt spun the wrong way: wobbles, halts, and reverses spin direction.* |

<details>
<summary><strong>More Real-Time Showcase Demos (6)</strong></summary>

| Elastic Timber Gridshell (`13.14 ms` · 76 FPS) | Torsion-Diamond Sleeve (`7.96 ms` · 126 FPS) | 24k Gold Mesh over Bronze (`13.95 ms` · 72 FPS) |
| :---: | :---: | :---: |
| ![Elastic Ash-Timber Gridshell](assets/showcase/gridshell.gif) | ![Torsion-Diamond Sleeve](assets/showcase/torsion_sleeve.gif) | ![24k Gold Ring-Mesh over Bronze Bust](assets/showcase/gold_mesh_bust.gif) |
| *Flat pinned lath grid buckling cleanly upward into a double-curved architectural dome.* | *Thin backlit silicone cylinder twisting into helical Yoshimura diamond buckling patterns.* | *High-density `19,300 kg/m³` gold mesh pouring in heavy catenary folds over a bronze bust.* |

| Flexure Metronome (`14.23 ms` · 70 FPS) | Soliton Bistable Arches (`12.69 ms` · 79 FPS) | 7×7 Sounding Rod Field (`9.12 ms` · 110 FPS) |
| :---: | :---: | :---: |
| ![Flexure Metronome](assets/showcase/flexure_metronome.gif) | ![Soliton Bistable Arch Chain](assets/showcase/soliton_arches.gif) | ![Sounding Rod Field](assets/showcase/sounding_rods.gif) |
| *`19,300 kg/m³` tungsten bob on thin leaf flexure ticking at constant amplitude (0% damping).* | *20 coupled bistable arches propagating a self-sustaining snap-through wave down a rail.* | *49 spring-bronze Euler-Bernoulli rods clashing in a cascade of 33,742 rod-rod contacts.* |

</details>

---

## Visual Comparisons (Same 60 FPS Iteration Budget)

Both scenes run **Standard L-BFGS (`m=6`)** against **Limba (`m=6`)** on the exact same forces, colliders, and iteration budget:

| 1000:1 Armored Silk Banner (Wind + Sweeping Collider) | 1000:1 Gold-Trimmed Silk Canopy (Twin-Sphere Impact) |
| :---: | :---: |
| ![Armored Silk Banner Comparison](assets/showcase_armored_cape.gif) | ![Silk Canopy Drape Comparison](assets/showcase_silk_drape.gif) |
| *Rigid gold border + crest stitched to soft silk (1,600 verts). L-BFGS stretches 99% and tears around the collider; Limba keeps the crest intact with 0 mm penetration.* | *2,304-vertex canopy with stiff gold border and inner ring (15 iters/frame). L-BFGS stretches 63% with quad poke-through on the spheres; Limba drapes cleanly with 0 mm penetration.* |

---

## Known Limits & Failure Modes

Limba is built for **real-time deformable assets** — not engineering FEA, rigid-body trusses, or collision detection. Knowing where a fast matrix-free solver breaks down helps you pick the right tool for each part of a scene:

| Rigid Engineering Structures (`20 GPa` Steel) | Extreme Stiffness Contrast (`1,000,000:1`) |
| :---: | :---: |
| ![Rigid Steel Cantilever Failure](assets/limits/rigid_cantilever.gif) | ![Extreme Stiffness Contrast Failure](assets/limits/extreme_stiffness_ratio.gif) |
| *Limba only passes information across immediate mesh neighbors each iteration, so very long, ultra-stiff engineering beams cannot stay rigid in 15 iterations — this `20 GPa` steel bar droops like rubber instead of holding within `4 mm`. Use rigid bodies or a direct solver for structural steel.* | *Limba handles `100:1–1,000:1` mixed materials well, but pushing a single mesh to `1,000,000:1` lets the stiffest elements drown out everything else — the supposedly rigid gold strap stretches over 50% under load. Split truly rigid hardware out as separate rigid bodies or kinematic pins.* |

| Extreme Crushing Without Line Search | Fast Impacts Without External CCD |
| :---: | :---: |
| ![Extreme Hydraulic Crush Inversion](assets/limits/extreme_crush_inversion.gif) | ![Fast Projectile Tunneling Without CCD](assets/limits/fast_tunneling_no_ccd.gif) |
| *To stay fast and predictable on GPU, Limba skips backtracking line searches and inversion barriers. Slamming a soft block past ~95% compression in one coarse step flips tetrahedra inside-out (`339` inverted), leaving a tangled collapse. Use substeps, strain limiting, or an IPC solver for extreme crushing.* | *Limba is a force optimizer, not a collision engine. When a fast object moves farther than the cloth's thickness in a single frame without Continuous Collision Detection (CCD), discrete penalties miss the crossing and the spheres phase straight through. Always pair Limba with external CCD for fast impacts.* |

| Pinched Multi-Layer Cloth Jamming | Sudden Teleports & Bone Snaps (Step-Cap Lag) |
| :---: | :---: |
| ![Pinched Multi-Layer Cloth Jamming](assets/limits/multilayer_pinch.gif) | ![Sudden Teleport Step-Cap Taffy Lag](assets/limits/teleport_step_cap.gif) |
| *Squeezing five stacked cloth layers tightly between rigid plates fires dozens of competing layer contacts at once. Without a dedicated barrier or active-set contact solver, lower layers bleed straight through upper sheets under heavy pinch. Use an IPC/barrier contact layer for tightly pinched stacks.* | *Limba caps per-vertex displacement each iteration for stability, so an instant 1-frame teleport or animation cut stretches unpinned cloth like taffy before catapulting it across the scene. On teleports or camera cuts, warp the mesh with the root transform and call `reset_all()`.* |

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
