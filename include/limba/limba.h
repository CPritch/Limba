/*
 * Limba — Hessian-Free Graph-Preconditioned Deformable Optimizer
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 *
 * Pure C99 solver-agnostic reverse-communication API (zero external dependencies).
 *
 * Typical per-timestep loop inside any physics engine:
 *   limba_begin_step(ctx);
 *   for (int it = 0; it < num_iters; ++it) {
 *       engine_compute_gradient(positions, grad);
 *       limba_iterate(ctx, grad, (it == 0 ? NULL : actual_prev_delta), delta);
 *       engine_apply_and_project(positions, delta, actual_prev_delta);
 *   }
 */

#ifndef LIMBA_H
#define LIMBA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(LIMBA_SHARED)
#  ifdef LIMBA_BUILDING
#    define LIMBA_API __declspec(dllexport)
#  else
#    define LIMBA_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) && __GNUC__ >= 4
#  define LIMBA_API __attribute__((visibility("default")))
#else
#  define LIMBA_API
#endif

#define LIMBA_VERSION_MAJOR 0
#define LIMBA_VERSION_MINOR 1
#define LIMBA_VERSION_PATCH 0

/* Maximum L-BFGS history depth supported without dynamic inner-loop allocations. */
#define LIMBA_MAX_M 8

typedef struct LimbaContext LimbaContext;

typedef struct LimbaConfig {
    int32_t memory_m;       /* L-BFGS history size (1..LIMBA_MAX_M, default: 6) */
    float   neumann_w;      /* Whitened symmetric Neumann weight w in [0, 1) (default: 0.75) */
    float   c_strain;       /* Local strain curvature denominator weight (default: 1.0) */
    float   lm_damp;        /* Levenberg-Marquardt L-BFGS damping lambda (default: 0.12) */
    float   eta_up;         /* Log-EMA curvature rise rate on stiffening (default: 0.55) */
    float   eta_down;       /* Log-EMA curvature decay rate on softening (default: 0.35) */
    float   spike_snap;     /* Instant curvature snap threshold (>0, default: 4.0) */
    float   cos_min;        /* Minimum cos(s, y) to accept curvature pair (default: 0.02) */
    float   kink_thresh;    /* Reset L-BFGS buffer if ||g_k|| > kink_thresh * ||g_{k-1}|| (default: 2.0) */
    float   max_step;       /* Per-vertex SO(3)-invariant Euclidean step cap in world units (default: 0.05 m; scale for cm engines; <=0 disables) */
    float   initial_scale;  /* Cold-start step scale on very first iteration in world units (default: 1e-4 m; scale for cm engines) */
} LimbaConfig;

/* Returns universal defaults ("Limba C6") validated across 100:1-1000:1 volumetric FEM and PDEs. */
LIMBA_API LimbaConfig limba_default_config(void);

/*
 * Returns substep-stabilized defaults for multi-substep cloth & contact loops
 * (memory_m=2, eta_down=0.02, max_step=min(0.05, 3.0 * dt_sub)). Prevents stale-curvature
 * decay explosions across rapid substeps (e.g. 3x5, 5x3, 5x6) without artificial damping.
 */
LIMBA_API LimbaConfig limba_substep_config(float dt_sub);

/*
 * Create a Limba optimizer context from CSR adjacency arrays.
 * - row_ptr: length num_vertices + 1
 * - neighbors: length row_ptr[num_vertices] (self-loops and duplicates are stripped automatically)
 * - pinned_mask: optional array of length num_vertices (nonzero = pinned/kinematic, NULL = all free)
 * - cfg: optional config pointer (NULL = limba_default_config())
 */
LIMBA_API LimbaContext* limba_create_from_csr(
    int32_t            num_vertices,
    const int32_t*     row_ptr,
    const int32_t*     neighbors,
    const uint8_t*     pinned_mask,
    const LimbaConfig* cfg
);

/* Convenience constructors from undirected edge pairs [u0,v0, u1,v1, ...], triangles, or tetrahedra. */
LIMBA_API LimbaContext* limba_create_from_edges(
    int32_t            num_vertices,
    const int32_t*     edge_pairs,
    int32_t            num_edges,
    const uint8_t*     pinned_mask,
    const LimbaConfig* cfg
);

LIMBA_API LimbaContext* limba_create_from_triangles(
    int32_t            num_vertices,
    const int32_t*     tri_indices,
    int32_t            num_triangles,
    const uint8_t*     pinned_mask,
    const LimbaConfig* cfg
);

LIMBA_API LimbaContext* limba_create_from_tets(
    int32_t            num_vertices,
    const int32_t*     tet_indices,
    int32_t            num_tets,
    const uint8_t*     pinned_mask,
    const LimbaConfig* cfg
);

LIMBA_API void limba_destroy(LimbaContext* ctx);

/* Update pinned vertex mask dynamically (NULL clears all pins). */
LIMBA_API void limba_set_pinned(LimbaContext* ctx, const uint8_t* pinned_mask);

/* Update solver hyperparameters without reallocating topology or losing curvature state. */
LIMBA_API void limba_set_config(LimbaContext* ctx, const LimbaConfig* cfg);

/* Call once at the start of every simulation timestep (clears L-BFGS pairs, keeps curvature warm). */
LIMBA_API void limba_begin_step(LimbaContext* ctx);

/* Hard reset of all curvature, gain, and history state (e.g. on scene reload / teleport). */
LIMBA_API void limba_reset_all(LimbaContext* ctx);

/*
 * Run one Limba optimization iteration.
 * - grad_xyz:              [3 * num_vertices] input energy gradient (AoS float3)
 * - actual_prev_delta_xyz: [3 * num_vertices] actual displacement applied on the previous iteration
 *                          (after collision truncation / DAT / constraints), or NULL to use Limba's
 *                          previous unprojected proposal (ignored on iteration 0 of each step).
 * - out_delta_xyz:         [3 * num_vertices] output proposed vertex displacement (pinned vertices = 0).
 */
LIMBA_API void limba_iterate(
    LimbaContext* ctx,
    const float*  grad_xyz,
    const float*  actual_prev_delta_xyz,
    float*        out_delta_xyz
);

/* Introspection helpers (read-only). */
LIMBA_API int32_t      limba_num_vertices(const LimbaContext* ctx);
LIMBA_API int32_t      limba_history_len(const LimbaContext* ctx);
LIMBA_API float        limba_current_gain(const LimbaContext* ctx);
LIMBA_API const float* limba_curvature_ptr(const LimbaContext* ctx);

#ifdef __cplusplus
}
#endif

#endif /* LIMBA_H */
