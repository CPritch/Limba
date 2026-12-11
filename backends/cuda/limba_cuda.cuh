/*
 * Limba — Standalone Zero-PyTorch CUDA C++17 Backend Header
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 *
 * Zero host synchronizations inside limba_cuda_begin_step() and limba_cuda_iterate():
 * 100% compatible with CUDA Streams and CUDA Graphs (cudaStreamBeginCapture).
 */

#pragma once

#include "limba/limba.h"
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LimbaCudaContext LimbaCudaContext;

/*
 * Create a GPU Limba context from host CSR adjacency arrays (validated, symmetrized,
 * self-loops & duplicates stripped).
 * - pinned_mask_host: optional [num_vertices] host array (NULL = all free)
 * - cfg: optional config pointer (NULL = limba_default_config())
 * Returns NULL on invalid input or GPU/host allocation failure.
 */
LimbaCudaContext* limba_cuda_create_from_csr(
    int32_t            num_vertices,
    const int32_t*     row_ptr_host,
    const int32_t*     neighbors_host,
    const uint8_t*     pinned_mask_host,
    const LimbaConfig* cfg
);

void limba_cuda_destroy(LimbaCudaContext* ctx);

/*
 * Update pinned vertex mask dynamically from host memory (NULL = all free).
 * Clears L-BFGS history and per-step state on stream.
 */
void limba_cuda_set_pinned(
    LimbaCudaContext* ctx,
    const uint8_t*    pinned_mask_host,
    cudaStream_t      stream
);

/*
 * Update optimizer config dynamically (sanitized to valid bounds; NULL = defaults).
 * Clears L-BFGS history on stream if memory_m shrinks below current history length.
 */
void limba_cuda_set_config(
    LimbaCudaContext*  ctx,
    const LimbaConfig* cfg,
    cudaStream_t       stream
);

/* Reset all curvature and history state on stream (CUDA-Graph capturable). */
void limba_cuda_reset_all(LimbaCudaContext* ctx, cudaStream_t stream);

/* Call once per simulation timestep (CUDA-Graph capturable, zero host syncs). */
void limba_cuda_begin_step(LimbaCudaContext* ctx, cudaStream_t stream);

/*
 * Run one fused Limba iteration on GPU (6 lightweight kernels, zero host syncs).
 * - d_grad_xyz:              device [3 * num_vertices] float32 gradient
 * - d_actual_prev_delta_xyz: device [3 * num_vertices] float32 actual post-projection delta,
 *                            or NULL to use Limba's previous unprojected proposal
 * - d_out_delta_xyz:         device [3 * num_vertices] float32 proposed vertex displacement
 */
void limba_cuda_iterate(
    LimbaCudaContext* ctx,
    const float*      d_grad_xyz,
    const float*      d_actual_prev_delta_xyz,
    float*            d_out_delta_xyz,
    cudaStream_t      stream
);

#ifdef __cplusplus
}
#endif
