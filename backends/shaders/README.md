# Limba Compute Shader Backends (GLSL 450 / WGSL / HLSL)

All three GPU compute shader backends implement the exact 6-kernel zero-host-sync **Scalar-Loop Compact L-BFGS** pipeline (`k1`–`k6` + `begin_step`) matching the C99/C++17 CPU core, Triton backend, and native CUDA backend.

## Unified Single-Bind-Group Layout (WebGPU / Vulkan / DX12 Compatible)

Every kernel uses the same 8 bindings (1 uniform buffer + 7 storage buffers), fitting within WebGPU's strict `maxStorageBuffersPerShaderStage = 8` minimum specification. You bind **one** descriptor set / bind group at startup and dispatch all 6 kernels with compute-to-compute memory barriers, with zero CPU readbacks per iteration.

| Binding | Type | Contents | Size |
|---:|---|---|---|
| `0` | Uniform (`b0`) | `LimbaParams` (48 bytes, std140) | `48 B` |
| `1` | RO Storage (`t0`) | `grad_in`: energy gradient `g` (`xyz` packed) | `3 * N * 4 B` |
| `2` | RO Storage (`t1`) | `prev_delta_in`: actual previous displacement `u` (copy from `delta_out` if unconstrained; keep distinct from `delta_out` for WebGPU read/write aliasing rules) | `3 * N * 4 B` |
| `3` | RW Storage (`u0`) | `delta_out`: Limba step `p` | `3 * N * 4 B` |
| `4` | RO Storage (`t2`) | `topo_data`: CSR `row_ptr[0..N]` followed by `neighbors[0..E-1]` (`uint32`) | `(N + 1 + E) * 4 B` |
| `5` | RO Storage (`t3`) | `vert_meta`: `vec4(inv_deg_self, inv_sqrt_off_deg, is_free, 0.0)` per vertex | `N * 16 B` |
| `6` | RW Storage (`u1`) | `st_mem`: persistent state + scratch (`128 + 79 * N` floats, `316 B/vertex`, supports `memory_m` up to `8`) | `(128 + 79 * N) * 4 B` |
| `7` | RW Storage (`u2`) | `red_buf`: `float[48 + 48 * ceil(N / 128)]` deterministic per-workgroup reduction scratch (zero atomics) | `(48 + 48 * groups) * 4 B` |

## Initialization

At mesh creation (or `reset_all`):
1. Zero-fill `st_mem` and `red_buf`.
2. Set `st_mem[3] = 1.0 / (1.0 + neumann_w)` (initial gain EMA).
3. Fill `st_mem[128 .. 128 + N - 1] = 1.0` (initial curvature `h_i`).

## Per-Timestep Dispatch Sequence

Let `groups = (N + 127) / 128`:

1. **Timestep start**: dispatch `limba_begin_step(1, 1, 1)` + memory barrier.
2. **Each inner iteration (`k = 0 .. K-1`)**:
   - Evaluate your physics energy gradient into `grad_in` (and actual previous displacement into `prev_delta_in`).
   - Dispatch `limba_k1_prep_curv_reduce(groups, 1, 1)` → barrier
   - Dispatch `limba_k2_scalar_loop1(1, 1, 1)` → barrier
   - Dispatch `limba_k3_curv_whiten(groups, 1, 1)` → barrier
   - Dispatch `limba_k4_neumann_reduce(groups, 1, 1)` → barrier
   - Dispatch `limba_k5_scalar_loop2(1, 1, 1)` → barrier
   - Dispatch `limba_k6_finish(groups, 1, 1)` → barrier
   - Apply `x += delta_out` (optionally clamped by CCD / DAT, storing actual `u = x_new - x_old` in `prev_delta_in`).
