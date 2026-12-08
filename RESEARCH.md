# Limba Research Notes & Benchmarks

This document collects the mathematical formulation behind **Limba**, its scientific origins in reverse-engineering [NeDO (Zhou et al., 2026)](https://github.com/zhojyu/nedo), and detailed convergence benchmarks against both classical solvers and the 113K-parameter NeDO neural optimizer.

For practical engine integration, frame budgets, and quick-start code, see [`README.md`](README.md).

---

## 1. Scientific Origins (Reverse-Engineering NeDO)

Limba started as a mechanistic interpretability study of the **Neural Deformable Optimizer (NeDO)** by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen (2026), [`github.com/zhojyu/nedo`](https://github.com/zhojyu/nedo) (Apache-2.0).

By probing, linearizing, and ablating NeDO's 113K-parameter graph neural network (`width=96`, 1-hop `MeanGraphBlock`, global axis scaling), we found that its learned update closely approximates two classical numerical operations:

1. A **per-vertex dimensionless bounded secant step** that equalizes local stiffness jumps (acting like an online diagonal Hessian normalizer).
2. A **1-hop graph smoothing pass** (roughly 75% neighbor blend, matching a single-step Neumann smoother).

Starting from those findings, Limba was designed from scratch as a clean-room, analytical, SO(3)-equivariant optimization kernel. It contains no code, weights, or network architecture from NeDO.

---

## 2. Mathematical Formulation

At each physics timestep, `begin_step()` clears the L-BFGS curvature pairs `(s_k, y_k)` so cross-frame discontinuities cannot poison the quasi-Newton model, while keeping the physical per-vertex curvature estimate $h_i$ and global Rayleigh gain warm across frames.

Given the current energy gradient $g \in \mathbb{R}^{N \times 3}$ and the actual displacement $u \in \mathbb{R}^{N \times 3}$ taken on the previous iteration (including any CCD or Displacement-Aware Truncation clamping), each iteration executes four steps:

1. **Strain-Inclusive Online Curvature Estimate** (prevents truncation spikes when $u_i \approx 0$ at a colliding vertex while neighbors still deform):
   $$\Delta_{\text{eff}}^2(i) = \|u_i\|_2^2 + c \cdot \frac{1}{|\mathcal{N}(i)|+1} \sum_{j \in \mathcal{N}(i) \cup \{i\}} \|u_i - u_j\|_2^2, \qquad h_i^{\text{obs}} = \frac{\|y_i\|_2}{\Delta_{\text{eff}}(i)}$$
   Updated in log-space with asymmetric EMA rates ($\eta_\uparrow = 0.55$, $\eta_\downarrow = 0.35$, spike snap $4\times$, $c = 1.0$).

2. **Strictly SPD Whitened Symmetric Neumann Preconditioner** (1 graph gather, guaranteed $H_0 \succ 0$, SO(3)-equivariant):
   $$H_0 = D_h^{-1/2}\!\left(I + w\, D_{\text{deg}}^{-1/2} A D_{\text{deg}}^{-1/2}\right)\! D_h^{-1/2}, \qquad w = 0.75$$

3. **Levenberg-Marquardt Damped Compact L-BFGS ($m = 6$)**:
   $$\rho_k = \frac{1}{s_k^\top y_k + \lambda_{\text{lm}}\|s_k\|_2\|y_k\|_2}, \qquad \lambda_{\text{lm}} = 0.12$$
   Evaluated using the **Byrd-Nocedal-Schnabel scalar-loop formulation**, which replaces sequential vector sweeps with small $6 \times 6$ scalar loops on GPU. This collapses the entire iteration into 6 fused compute kernels with zero host-device synchronization (fully CUDA Graph and command-buffer recordable).

4. **Rayleigh Scaling, Descent Safeguard, and SO(3)-Invariant Step Cap**:
   $$\gamma = \text{clip}\!\left(\frac{s_{\text{last}}^\top y_{\text{last}}}{y_{\text{last}}^\top H_0 y_{\text{last}}},\, 0.15,\, 2.5\right), \qquad \|p_i\|_2 \le \delta_{\max}$$

---

## 3. Tier-1 Standalone Convergence Benchmarks (CPU)

Reproducible without external dependencies via `./build/bench_cpu_standalone`:

### 2D 100:1 Stiffness-Jump PDE Quadratic (256 vertices, $\kappa \approx 35{,}325$)

| Solver | Relative Energy at 15 Iters (`E15/E0`) | Relative Energy at 60 Iters (`E60/E0`) |
|---|---:|---:|
| Gradient Descent ($1/L$) | `9.66e-3` | `4.50e-3` |
| Standard L-BFGS ($m=6$) | `2.29e-3` | `2.52e-5` |
| **Limba (CPU C++17)** | **`3.42e-5`** | **`5.84e-11`** |

### 3D 100:1 Heterogeneous Nonlinear Cantilever Beam (60 frames, 15 iters/frame)

| Solver | Median `\|\|g\|\|` | Mean `\|\|g\|\|` | Total Time (60 frames) |
|---|---:|---:|---:|
| Gradient Descent ($1/L$) | `1.96e+3` | `1.69e+3` | `2.2 ms` |
| Standard L-BFGS ($m=6$) | `2.91e+2` | `3.47e+2` | `6.1 ms` |
| **Limba (CPU C++17)** | **`8.17e+1`** | **`9.27e+1`** | `17.7 ms` (`0.30 ms/frame`) |

---

## 4. Tier-2 Full Physics Comparison vs. NeDO (NVIDIA RTX 4060)

Reproducible via [`benchmarks/bench_nedo_compare.py`](benchmarks/bench_nedo_compare.py) against an external clone of `zhojyu/nedo` running NVIDIA Warp finite-element and cloth-collision scenes.

### 5-Layer Cloth Drape on Sphere (13,005 vertices + Displacement-Aware Truncation)

![5-Layer Cloth Sphere Drape Comparison](assets/cloth_sphere_5layer.gif)

### Quantitative Comparison vs. NeDO (113K FP16 GNN)

| Scene | Solver | Iterations / Frame | Median Residual | Mean Residual | Max Penetration | Optimizer Latency |
|---|---|---:|---:|---:|---:|---:|
| **Beam 100:1 Stiffness** (240 steps) | NeDO (113K FP16 GNN) | 15 | `3.54e-1` | `5.43e-1` | N/A | `65.5 µs/iter` |
| **Beam 100:1 Stiffness** (240 steps) | **Limba (Fused FP32 Triton)** | 15 | **`1.44e-2`** | **`1.06e-1`** | N/A | `74.0 µs/iter` |
| **Beam 100:1 Stiffness** (240 steps) | **Limba (Fused FP32 Triton)** | 20 | **`7.15e-3`** | **`6.14e-2`** | N/A | `74.0 µs/iter` |
| **Beam 100:1 Mass** (240 steps) | NeDO (113K FP16 GNN) | 15 | `9.42e-4` | `2.45e-3` | N/A | `65.5 µs/iter` |
| **Beam 100:1 Mass** (240 steps) | **Limba (Fused FP32 Triton)** | 15 | **`3.55e-4`** | **`2.35e-3`** | N/A | `74.0 µs/iter` |
| **5-Layer Cloth + Sphere** (13K verts) | NeDO (113K FP16 GNN) | 15 | `1.91e-1` | `8.74e-1` | `2.84 mm` | `155.5 µs/iter` |
| **5-Layer Cloth + Sphere** (13K verts) | **Limba (Fused FP32 Triton)** | 15 | `3.33e-1` | **`8.30e-1`** | **`0.75 mm`** | **`100.2 µs/iter`** |
| **5-Layer Cloth + Sphere** (13K verts) | **Limba (Fused FP32 Triton)** | 20 | **`1.72e-1`** | **`4.52e-1`** | **`0.00 mm`** | **`100.2 µs/iter`** |
| **5-Layer Cloth Scale** (13K verts) | **Limba (Native CUDA Graph)** | 15 | *(parity `3.9e-7`)* | *(parity `3.9e-7`)* | *(parity)* | **`14.2 µs/iter`** |

### Numerical Parity Verification

| Check | Measured Error |
|---|---|
| Two-loop Limba vs. Scalar-Loop Compact L-BFGS | `1.34e-8` relative L2 |
| CPU C++17 vs. Native CUDA (`test_limba_cuda`) | `3.86e-7` relative L2 |
| PyTorch Reference vs. Fused Triton (`test_triton_parity.py`) | `1.06e-6` relative L2 |
| 3D SO(3) Rotation Equivariance (`test_limba_cpu`) | `1.88e-5` relative L2 |
