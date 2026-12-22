# Limba Notes, Formulation & Benchmarks

> [!NOTE]
> This document leans more heavily on AI assistance than the rest of the repository due to my lack of formal background in numerical optimisation and physics simulation. However, every section, equation, and benchmark here has been worked through, checked, and understood by a human first. If you spot flaws in the maths, framing, or methodology, please open an issue; I defer to experts in this space.

This file collects the background behind Limba, the mathematical steps it runs each iteration, and the full benchmark and parity tables referenced from [`README.md`](README.md).

---

## 1. Origins (Investigating NeDO)

Limba grew out of a series of investigations into the **Neural Deformable Optimizer (NeDO)** by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen (2026), [github.com/zhojyu/nedo](https://github.com/zhojyu/nedo) (Apache-2.0).

NeDO uses a compact 113K-parameter graph neural network (`width=96`, 1-hop `MeanGraphBlock`, global axis scaling) to accelerate implicit deformable simulation. By probing, linearising, and ablating that network (with heavy agent assistance), a large share of what it appeared to have learned looked like two classical numerical steps:

1. A **per-vertex bounded secant normaliser** that rescales local stiffness jumps (behaving like an online diagonal Hessian estimate).
2. A **1-hop mesh smoothing pass** (roughly a 75% neighbour blend, similar to a single-step Neumann smoother).

Limba is a clean-room, analytical, rotation-equivariant (SO(3)) implementation built around those principles plus compact L-BFGS. It contains no code, weights, or network architecture from NeDO.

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

**Multi-substep preset (`limba_substep_config(dt_sub)` / `LimbaConfig.for_substep(dt_sub)`):** For rapid multi-substep cloth/contact loops (e.g. `3×5` or `5×3`), Limba provides a preset (`memory_m=2`, `eta_down=0.02`, `max_step=min(0.05, 3 * dt_sub)`) that prevents stale curvature decay between substeps without adding velocity damping.

---

## 3. Test Hardware

All numbers below were measured on the same machine:

- **CPU:** AMD Ryzen AI 9 465 (10 cores / 20 threads)
- **Integrated GPU:** AMD Radeon 880M (reported under Vulkan/RADV as `Radeon 890M Graphics (RADV STRIX1)`, Mesa `26.3.1`)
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

| Solver | Median `\|\|g\|\|` | Mean `\|\|g\|\|` | Total Time (60 frames) |
|---|---:|---:|---:|
| Gradient Descent ($1/L$) | `1.963e+03` | `1.685e+03` | `2.74 ms` (`0.046 ms/fr`) |
| Standard L-BFGS ($m=6$) | `2.905e+02` | `3.472e+02` | `8.38 ms` (`0.140 ms/fr`) |
| **Limba (CPU C++17)** | **`8.031e+01`** | **`8.424e+01`** | `14.58 ms` (`0.243 ms/fr`) |

---

## 5. Tier-2 Full Physics Comparison vs. NeDO (RTX 5060)

Reproducible via [`benchmarks/bench_nedo_compare.py`](benchmarks/bench_nedo_compare.py) against a separate clone of `zhojyu/nedo` running NVIDIA Warp scenes (NeDO is CUDA-only, so this comparison is RTX 5060 only):

| Scene | Solver | Iters | Median `\|\|g\|\|` | Mean `\|\|g\|\|` | Max Pen | Wall Time | Optimiser |
|---|---|---:|---:|---:|---:|---:|---:|
| **Beam 100:1 Stiffness** (240 steps) | NeDO (113K FP16 GNN) | 15 | `3.97e-01` | `5.51e-01` | N/A | `0.70 s` | `39.5 µs/it` |
| **Beam 100:1 Stiffness** (240 steps) | **Limba (Fused Triton)** | 15 | **`1.74e-02`** | **`9.56e-02`** | N/A | **`0.64 s`** | `57.0 µs/it` |
| **Beam 100:1 Stiffness** (240 steps) | **Limba (Fused Triton)** | 20 | **`7.00e-03`** | **`6.11e-02`** | N/A | `0.82 s` | `57.4 µs/it` |
| **Beam 100:1 Mass** (240 steps) | NeDO (113K FP16 GNN) | 15 | `9.18e-04` | `2.84e-03` | N/A | `0.63 s` | `39.6 µs/it` |
| **Beam 100:1 Mass** (240 steps) | **Limba (Fused Triton)** | 15 | **`3.58e-04`** | **`2.18e-03`** | N/A | `0.63 s` | `57.0 µs/it` |
| **Beam 100:1 Mass** (240 steps) | **Limba (Fused Triton)** | 20 | **`3.43e-04`** | **`7.67e-04`** | N/A | `0.82 s` | `57.2 µs/it` |
| **5-Layer Cloth + Sphere** (13K verts) | NeDO (113K FP16 GNN) | 15 | `1.85e-01` | `4.14e-01` | `0.62 mm` | `1.54 s` | `125.9 µs/it` |
| **5-Layer Cloth + Sphere** (13K verts) | **Limba (Fused Triton)** | 15 | `3.25e-01` | `9.32e-01` | **`0.00 mm`** | `1.59 s` | **`58.4 µs/it`** |
| **5-Layer Cloth + Sphere** (13K verts) | **Limba (Fused Triton)** | 20 | **`1.81e-01`** | **`3.18e-01`** | **`0.00 mm`** | `1.87 s` | **`57.9 µs/it`** |

---

## 6. Cross-Vendor Optimiser Scaling (1K to 501K Vertices)

Measured optimiser-only cost at **15 iterations/frame** (median of 5 warm runs, 8-connected grid topology).

### CPU vs. Native CUDA Graph vs. Triton

| Mesh Size | CPU C++17 (Ryzen AI 9 465) | Native CUDA Graph (RTX 5060) | Triton CUDA Graph (RTX 5060) | Triton Eager (RTX 5060) |
|---|---:|---:|---:|---:|
| **1,024 verts** | `0.38 ms` | **`0.21 ms`** | `0.24 ms` | `0.78 ms` |
| **5,184 verts** | `0.49 ms` | **`0.22 ms`** | `0.25 ms` | `0.79 ms` |
| **13,225 verts** | `1.14 ms` | **`0.24 ms`** | `0.27 ms` | `0.79 ms` |
| **50,176 verts** | `5.21 ms` | **`0.45 ms`** | `0.47 ms` | `0.79 ms` |
| **100,489 verts** | `11.07 ms` | **`0.73 ms`** | **`0.73 ms`** | `0.79 ms` |
| **501,264 verts** | `58.72 ms` | `6.13 ms` | **`5.87 ms`** | `5.88 ms` |

### Vulkan Compute Shaders (GLSL 450 / HLSL SM 6.0 / WGSL)

Single-pass Vulkan compute queue submit+sync timings (`15 iterations/frame`, deterministic two-stage reductions):

#### NVIDIA GeForce RTX 5060 Laptop GPU (Vulkan)

| Mesh Size | GLSL 450 | HLSL SM 6.0 (DXC) | WGSL (naga) |
|---|---:|---:|---:|
| **1,024 verts** | `0.61 ms` | `0.70 ms` | **`0.57 ms`** |
| **5,184 verts** | `0.90 ms` | `0.90 ms` | **`0.88 ms`** |
| **13,225 verts** | `1.00 ms` | `1.02 ms` | **`0.97 ms`** |
| **50,176 verts** | `1.61 ms` | **`1.57 ms`** | `1.58 ms` |
| **100,489 verts** | `2.72 ms` | **`2.55 ms`** | `2.69 ms` |
| **501,264 verts** | `13.39 ms` | **`11.99 ms`** | `13.08 ms` |

#### AMD Radeon 880M Integrated GPU (Vulkan RADV)

| Mesh Size | GLSL 450 | HLSL SM 6.0 (DXC) | WGSL (naga) |
|---|---:|---:|---:|
| **1,024 verts** | **`0.72 ms`** | `0.83 ms` | `0.79 ms` |
| **5,184 verts** | **`1.00 ms`** | `1.07 ms` | `1.03 ms` |
| **13,225 verts** | `1.52 ms` | `1.54 ms` | **`1.51 ms`** |
| **50,176 verts** | **`4.47 ms`** | `4.61 ms` | `4.56 ms` |
| **100,489 verts** | **`8.22 ms`** | `8.46 ms` | `8.41 ms` |
| **501,264 verts** | **`39.65 ms`** | `40.23 ms` | `40.22 ms` |

---

## 7. Numerical Parity & Determinism Verification

| Check | Measured Result |
|---|---|
| 3D SO(3) Rotation Equivariance (`test_limba_cpu`) | `8.25e-06` relative L2 |
| CPU C++17 vs. Native CUDA (`test_limba_cuda`, iter 15) | `5.41e-07` relative L2 |
| PyTorch Reference vs. Fused Triton (`test_triton_parity.py`, iter 15) | `1.08e-06` relative L2 |
| PyTorch Reference vs. GLSL / HLSL / WGSL (`test_shaders_gpu.py`, `m=6` & `m=8`) | `1.48e-06` relative L2 |
| Triton CUDA Graph Replay vs. Eager (`test_triton_parity.py`) | `0.00e+00` (`exact`) |
| Multi-Run Bit-Exact Determinism (CUDA, Triton, GLSL, HLSL, WGSL; 32×32 & 100K) | `max_diff == 0.0` |
