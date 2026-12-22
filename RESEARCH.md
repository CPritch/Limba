# Limba Notes, Formulation & Benchmarks

> [!NOTE]
> This document leans more heavily on AI assistance than the rest of the repository due to my lack of formal background in numerical optimisation and physics simulation. Every section, equation, and benchmark has been reviewed and tested by a human, though mistakes in the maths, framing, or methodology are still possible. If you spot flaws, please open an issue; I defer to experts in this space.

This file collects the background behind Limba, related prior art, the mathematical steps it runs each iteration, and the full benchmark and parity tables referenced from [`README.md`](README.md).

---

## 1. Origins & Related Work

Limba grew out of investigating the **Neural Deformable Optimizer (NeDO)** by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen (2026), [github.com/zhojyu/nedo](https://github.com/zhojyu/nedo) (Apache-2.0).

NeDO trains a compact 113K-parameter graph neural network (`width=96`, 1-hop `MeanGraphBlock`, global axis scaling) to accelerate implicit deformable simulation. Probing and ablating that network (with heavy agent assistance) pointed toward combining two lightweight classical ideas with compact L-BFGS:

1. A **per-vertex bounded secant normaliser** that tracks local stiffness contrasts (acting as an online diagonal Hessian estimate).
2. A **1-hop mesh smoothing pass** (weighted neighbour blend, acting as a single-step Neumann smoother).

Limba is an independent, analytical, rotation-equivariant (SO(3)) implementation built around those principles plus compact L-BFGS. It contains no code, weights, or network architecture from NeDO.

### Prior Art & Positioning

The individual building blocks in Limba draw on a well-established line of GPU physics and numerical optimisation work:

- **Jacobi-preconditioned GPU descent for cloth and soft bodies:** Huamin Wang and Yin Yang, *"Descent Methods for Elastic Body Simulation on the GPU"*, ACM Transactions on Graphics (SIGGRAPH Asia 2016).
- **L-BFGS for real-time elastic simulation:** Tiantian Liu, Sofien Bouaziz, and Ladislav Kavan, *"Quasi-Newton Methods for Real-Time Simulation of Hyperelastic Materials"*, ACM Transactions on Graphics (2017).
- **Vector-free / scalar-loop compact L-BFGS on GPUs:** Richard H. Byrd, Jorge Nocedal, and Robert B. Schnabel, *"Representations of Quasi-Newton Matrices and Their Use in Limited Memory Methods"*, Mathematical Programming (1994); Weizhu Chen, Zhenghao Wang, and Jingren Zhou, *"Large-scale L-BFGS using MapReduce"*, NeurIPS (2014).
- **Constraint- and vertex-level local solvers (XPBD and VBD):** Miles Macklin, Matthias Müller, and Nuttapong Chentanez, *"XPBD: Position-Based Simulation of Compliant Constrained Dynamics"*, MIG (2016); Anka He Chen, Ziheng Liu, Yin Yang, and Cem Yuksel, *"Vertex Block Descent"*, ACM Transactions on Graphics (SIGGRAPH 2024).

Where XPBD solves individual constraints from constraint gradients (deliberately dropping Hessians, with graph colouring for parallel Gauss-Seidel) and Vertex Block Descent (VBD) assembles per-vertex 3×3 Hessians with graph colouring (and both excel on very stiff or extreme-contrast thin cloth), Limba stays strictly **gradient-only** across the whole mesh with zero Hessian assembly and zero graph colouring. In NeDO's paper, classical L-BFGS trailed far behind at equal wall time; the practical finding here is that pairing per-vertex strain-inclusive curvature tracking, a symmetric 1-hop Neumann preconditioner, and scalar-loop L-BFGS lets a ~250-line analytical optimiser keep pace with NeDO's 113K GNN on the tested Warp scenes without neural weights.

---

## 2. Formulation

At the start of each simulation timestep, `begin_step()` clears the L-BFGS curvature pairs $(s_k, y_k)$ so cross-frame discontinuities cannot pollute the quasi-Newton history, while keeping the per-vertex curvature estimate $h_i$ and global Rayleigh gain warm across frames.

Given the current energy gradient $g \in \mathbb{R}^{N \times 3}$ and the actual displacement $u \in \mathbb{R}^{N \times 3}$ applied on the previous iteration (after any CCD or Displacement-Aware Truncation clamping), each iteration runs four steps:

1. **Strain-Inclusive Online Curvature Estimate** (avoids stiffness spikes when $u_i \approx 0$ at a colliding vertex while neighbours still deform):
   $$\Delta_{\text{eff}}^2(i) = \|u_i\|_2^2 + c \cdot \frac{1}{|\mathcal{N}(i)|+1} \sum_{j \in \mathcal{N}(i) \cup \{i\}} \|u_i - u_j\|_2^2, \qquad h_i^{\text{obs}} = \frac{\|y_i\|_2}{\Delta_{\text{eff}}(i)}$$
   Updated in log-space with asymmetric EMA rates ($\eta_\uparrow = 0.55$, $\eta_\downarrow = 0.35$, spike snap $4\times$, $c = 1.0$).

2. **Strictly SPD Whitened Symmetric Neumann Preconditioner** (1-hop graph gather, guaranteed $H_0 \succ 0$, SO(3)-equivariant):
   $$H_0 = D_h^{-1/2}\!\left(I + w\, D_{\text{deg}}^{-1/2} A D_{\text{deg}}^{-1/2}\right)\! D_h^{-1/2}, \qquad w = 0.75$$

3. **Levenberg-Marquardt Damped Compact L-BFGS ($m = 6$, configurable up to $8$)**:
   $$\rho_k = \frac{1}{s_k^\top y_k + \lambda_{\text{lm}}\|s_k\|_2\|y_k\|_2}, \qquad \lambda_{\text{lm}} = 0.12$$
   Evaluated in the **Byrd-Nocedal-Schnabel scalar-loop form**, replacing sequential vector sweeps with small $m \times m$ scalar loops on GPU. This collapses the entire iteration into 6 compute dispatches with zero host-device syncs (CUDA Graph and Vulkan/WebGPU command-buffer safe). All GPU reductions use two-stage per-workgroup partial buffers summed in fixed ascending order (zero float atomics), giving bit-exact determinism across repeated runs on the same backend.

4. **Rayleigh Scaling, Descent Safeguard, and SO(3)-Invariant Step Cap**:
   $$\gamma = \text{clip}\!\left(\frac{s_{\text{last}}^\top y_{\text{last}}}{y_{\text{last}}^\top H_0 y_{\text{last}}},\, 0.15,\, 2.5\right), \qquad \|p_i\|_2 \le \delta_{\max}$$

**Units & Multi-Substep Preset:**
- **World units:** Default `max_step = 0.05` and `initial_scale = 1e-4` assume **metres** (matching Godot, Unity, and Warp). For centimetre engines such as Unreal Engine, scale both by `100` (`max_step = 5.0`, `initial_scale = 1e-2`).
- **Multi-substep preset (`limba_substep_config(dt_sub)` / `LimbaConfig.for_substep(dt_sub)`):** For rapid multi-substep cloth/contact loops (e.g. `3×5` or `5×3`), Limba provides a preset (`memory_m=2`, `eta_down=0.02`, `max_step=min(0.05, 3 * dt_sub)`) that prevents stale curvature decay between substeps without adding velocity damping.
- **Stiffness contrast regime:** On volumetric soft bodies, Limba holds tight accuracy at `100:1` in 15 iterations and scales to `1000:1` with 30+ iterations (see Section 5). On thin cloth with extreme in-plane vs. bending anisotropy, gradient-only updates hit a practical ceiling around `~30:1` (`1%` to `3%` stretch at 15 to 30 passes), degrading under load toward `1000:1` where small-step XPBD or VBD holds tighter inextensibility.

---

## 3. Test Hardware

All numbers below were measured on the same machine:

- **CPU:** AMD Ryzen AI 9 465 (10 cores / 20 threads)
- **Integrated GPU:** AMD Radeon 890M Graphics (`RADV STRIX1`, Mesa `26.3.1`)
- **Discrete GPU:** NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM, Blackwell `sm_120`, Driver `620.73.04`, CUDA `13.5`)

---

## 4. Tier-1 Standalone Convergence Benchmarks (CPU)

Reproducible with zero external dependencies via `./build/bench_cpu_standalone` (C++17 Release, OpenMP):

### 2D 100:1 Stiffness-Jump PDE Quadratic (256 vertices, $\kappa \approx 35{,}325$)

| Solver | Relative Energy at 15 Iters (`E15/E0`) | Relative Energy at 60 Iters (`E60/E0`) |
|---|---:|---:|
| Gradient Descent ($1/L$) | `9.662e-03` | `4.499e-03` |
| Standard L-BFGS ($m=6$) | `2.291e-03` | `2.517e-05` |
| **Limba (CPU C++17)** | **`6.310e-05`** | **`4.126e-11`** |

### 3D 100:1 Heterogeneous Nonlinear Cantilever Beam (60 frames, 15 iters/frame)

Physical error is measured at frame 60 against a 200-iteration/frame converged reference (`med ||g|| = 6.98e-02`, tip sag `-181.7 mm`):

| Solver | Median `\|\|g\|\|` | Pos RMSE vs. Ref | Final Tip Sag (Err) | Total Time (60 frames) |
|---|---:|---:|---:|---:|
| Gradient Descent ($1/L$) | `1.96e+03` | `2207.1 mm` | `-4090.4 mm` (`3908.7 mm`) | `1.84 ms` |
| Standard L-BFGS ($m=6$) | `2.90e+02` | `677.8 mm` | `-877.8 mm` (`696.2 mm`) | `5.41 ms` |
| **Limba (CPU C++17)** | **`8.03e+01`** | **`302.1 mm`** | **`-509.6 mm`** (`328.0 mm`) | `13.35 ms` |

---

## 5. Tier-2 Full Physics Comparison vs. NeDO (RTX 5060)

Reproducible via [`benchmarks/bench_nedo_compare.py`](benchmarks/bench_nedo_compare.py) against a separate clone of `zhojyu/nedo` running NVIDIA Warp scenes (NeDO is CUDA-only, so this comparison is RTX 5060 only). Both solvers run in native CUDA Graph mode; optimiser-only latency is timed inside a CUDA Graph over real captured warm scene inputs (with verified active `m = 6` history for Limba).

| Scene | Solver | Iters | Median `\|\|g\|\|` | Mean `\|\|g\|\|` | Max Edge | Wall Speed (CUDA Graph) | Optimiser (CUDA Graph) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Beam 100:1 Stiffness** (240 steps) | NeDO (113K FP16 GNN) | 15 | `3.89e-01` | `5.60e-01` | `2.414` | **`1602 step/s`** (`0.15 s`) | **`28.6 µs/it`** |
| **Beam 100:1 Stiffness** (240 steps) | **Limba (Fused Triton)** | 15 | **`2.06e-02`** | **`1.06e-01`** | `2.442` | `1280 step/s` (`0.19 s`) | `35.4 µs/it` |
| **Beam 100:1 Stiffness** (240 steps) | **Limba (Fused Triton)** | 20 | **`5.68e-03`** | **`4.93e-02`** | `2.442` | `946 step/s` (`0.25 s`) | `37.0 µs/it` |
| **Beam 100:1 Mass** (240 steps) | NeDO (113K FP16 GNN) | 15 | `9.30e-04` | `2.98e-03` | `1.031` | **`1603 step/s`** (`0.15 s`) | **`32.2 µs/it`** |
| **Beam 100:1 Mass** (240 steps) | **Limba (Fused Triton)** | 15 | **`3.46e-04`** | **`2.22e-03`** | `1.032` | `1275 step/s` (`0.19 s`) | `35.4 µs/it` |
| **Beam 100:1 Mass** (240 steps) | **Limba (Fused Triton)** | 20 | **`3.42e-04`** | **`8.14e-04`** | `1.031` | `948 step/s` (`0.25 s`) | `37.0 µs/it` |
| **5-Layer Cloth + Sphere** (13K verts, 1,800 steps) | NeDO (113K FP16 GNN) | 15 | `3.90e-02` | `9.88e-02` | `1.327` | `142.2 step/s` (`12.65 s`) | `125.4 µs/it` |
| **5-Layer Cloth + Sphere** (13K verts, 1,800 steps) | **Limba (Fused Triton)** | 15 | **`1.72e-02`** | `1.56e-01` | `1.283` | **`161.8 step/s`** (`11.12 s`) | **`36.9 µs/it`** |
| **5-Layer Cloth + Sphere** (13K verts, 1,800 steps) | **Limba (Fused Triton)** | 20 | **`8.35e-03`** | **`6.71e-02`** | **`1.241`** | `129.4 step/s` (`13.91 s`) | **`39.2 µs/it`** |

Phase breakdown on the full 1,800-step (`6.0 s`) 5-layer cloth rollout:
- **Drop & settle (steps 1 to 600):** median `||g||` = `3.00e-02` (NeDO 15 it) vs. `5.29e-03` (Limba 15 it) / `2.52e-03` (Limba 20 it).
- **Sphere spin & sliding contact (steps 601 to 1800):** median `||g||` = `4.66e-02` (NeDO 15 it) vs. `4.95e-02` (Limba 15 it) / `2.32e-02` (Limba 20 it).

### Volumetric Beam Stiffness-Ratio Sweep (NeDO 400 mm Layered Beam, 153 vertices)

Mean per-vertex position error (and mean max/tip error in parentheses) over 240 steps against a 200-iteration/step converged reference as `band_young` contrast increases from `100:1` to `1000:1`:

| Stiffness Ratio | NeDO (15 iters) | Limba (15 iters) | Limba (30 iters) |
|---|---:|---:|---:|
| **100:1** | `38.5 mm` (`90.5 mm` tip) | **`3.2 mm`** (`9.3 mm` tip) | **`1.0 mm`** (`2.8 mm` tip) |
| **300:1** | `109.9 mm` (`254.5 mm` tip) | `31.2 mm` (`71.5 mm` tip) | **`1.5 mm`** (`4.6 mm` tip) |
| **1000:1** | `183.8 mm` (`407.5 mm` tip) | `143.3 mm` (`322.5 mm` tip) | **`18.7 mm`** (`44.5 mm` tip) |

---

## 6. Cross-Vendor Optimiser Scaling (1K to 501K Vertices)

Measured optimiser-only cost at **15 iterations/frame** with full active `m = 6` L-BFGS history (replaying genuine pre-recorded 100:1 quadratic trajectories and verifying `hist_len == 6` after timing). Reproducible directly from the repository via:

- CPU: `./build/bench_cpu_standalone`
- Native CUDA Graph: `./build_cuda/test_limba_cuda`
- Triton CUDA Graph & Vulkan GLSL 450: `python benchmarks/bench_gpu_scaling.py --backend all --all-adapters`

| Mesh Size | CPU C++17 (Ryzen AI 9 465) | AMD Radeon 890M (Vulkan GLSL) | RTX 5060 (Vulkan GLSL) | RTX 5060 (CUDA Graph) | RTX 5060 (Triton Graph) |
|---|---:|---:|---:|---:|---:|
| **1,024 verts** | `0.57 ms` (`3.4%`) | `2.27 ms` (`13.6%`) | `2.36 ms` (`14.1%`) | **`0.49 ms`** (`2.9%`) | `0.51 ms` (`3.1%`) |
| **5,184 verts** | `1.50 ms` (`9.0%`) | `2.70 ms` (`16.2%`) | `2.36 ms` (`14.1%`) | **`0.50 ms`** (`3.0%`) | `0.53 ms` (`3.2%`) |
| **13,225 verts** | `3.53 ms` (`21.2%`) | `3.90 ms` (`23.4%`) | `2.43 ms` (`14.6%`) | **`0.53 ms`** (`3.2%`) | `0.57 ms` (`3.4%`) |
| **50,176 verts** | `14.55 ms` (`87.3%`) | `9.16 ms` (`54.9%`) | `3.73 ms` (`22.4%`) | **`0.98 ms`** (`5.9%`) | `1.00 ms` (`6.0%`) |
| **100,489 verts** | `23.50 ms` (`141%`) | `16.76 ms` (`100.6%`) | `5.39 ms` (`32.3%`) | `1.65 ms` (`9.9%`) | **`1.62 ms`** (`9.7%`) |
| **501,264 verts** | N/A | `73.68 ms` | `23.72 ms` | `14.50 ms` (`87.0%`) | **`14.23 ms`** (`85.4%`) |

*(Percentages are share of a 60 FPS / `16.67 ms` frame budget. The Vulkan columns are measured via `wgpu` in Python and include ~1 ms/frame of host command-encoding overhead; pure GPU compute time is roughly 1 ms lower, e.g. ~1.4 ms at 13K verts on the RTX 5060. HLSL SM 6.0 and WGSL execute the same 6-dispatch algorithm and are validated for GPU execution, parity, and determinism in `tests/test_shaders_gpu.py`; HLSL also compiles cleanly via DXC to DXIL for DirectX 12.)*

---

## 7. Numerical Parity & Determinism Verification

| Check | Measured Result |
|---|---|
| 3D SO(3) Rotation Equivariance (`test_limba_cpu`) | `8.25e-06` relative L2 |
| CPU C++17 vs. Native CUDA (`test_limba_cuda`, 256 verts, iter 15) | `5.41e-07` relative L2 |
| CPU C++17 vs. Native CUDA (`test_limba_cuda`, 100K verts, active `m=6`, iter 15) | `4.19e-04` relative L2 |
| PyTorch Reference vs. Fused Triton (`test_triton_parity.py`, iter 15) | `1.08e-06` relative L2 |
| PyTorch Reference vs. GLSL / HLSL / WGSL (`test_shaders_gpu.py`, `m=6` & `m=8`) | `1.48e-06` relative L2 |
| Triton CUDA Graph Replay vs. Eager (`test_triton_parity.py`) | `0.00e+00` (`exact`) |
| Active-History Multi-Run Bit-Exact Determinism (CUDA 100K ×20, Triton 100K ×10, GLSL/HLSL/WGSL 32×32 ×5; `hist_len=6`) | `0` divergences (`max_diff == 0.0`) |
