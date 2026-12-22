/*
 * Limba — Zero-Dependency C++17 CPU SIMD / OpenMP Implementation
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 *
 * Implements the exact 4-stage Scalar-Loop Compact L-BFGS with:
 *   1. Strain-inclusive online log-EMA per-vertex curvature h_i
 *   2. Strictly SPD Whitened Symmetric Neumann H_0 = D_h^{-1/2} (I + w A_sym) D_h^{-1/2}
 *   3. Levenberg-Marquardt damped L-BFGS curvature rho_k = 1 / (s_k.y_k + lm * ||s_k|| ||y_k||)
 */

#include "limba/limba.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#ifdef LIMBA_USE_OPENMP
#include <omp.h>
#endif

namespace {

constexpr int32_t kOmpThreshold = 1024;

inline int compute_omp_threads(int32_t n) noexcept {
#ifdef LIMBA_USE_OPENMP
    if (n < kOmpThreshold) return 1;
    const int max_t = omp_get_max_threads();
    if (max_t <= 1) return 1;
    /* Cap small/medium meshes to 4 threads to avoid cross-CCX barrier overhead;
     * scale smoothly up to full core count on large meshes (32K+ vertices). */
    const int desired = (n < 32768) ? 4 : std::max(4, static_cast<int>(n / 8192));
    return std::min(max_t, desired);
#else
    (void)n;
    return 1;
#endif
}

inline float clampf(float x, float lo, float hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline double clampd(double x, double lo, double hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline LimbaConfig sanitize_config(const LimbaConfig* in_cfg) noexcept {
    LimbaConfig c = in_cfg ? *in_cfg : limba_default_config();
    if (c.memory_m < 1) c.memory_m = 1;
    if (c.memory_m > LIMBA_MAX_M) c.memory_m = LIMBA_MAX_M;
    c.neumann_w = std::isfinite(c.neumann_w) ? clampf(c.neumann_w, 0.0f, 0.99f) : 0.75f;
    if (!std::isfinite(c.c_strain) || c.c_strain < 0.0f) c.c_strain = 0.0f;
    if (!std::isfinite(c.lm_damp) || c.lm_damp < 0.0f) c.lm_damp = 0.0f;
    c.eta_up = std::isfinite(c.eta_up) ? clampf(c.eta_up, 0.0f, 1.0f) : 0.55f;
    c.eta_down = std::isfinite(c.eta_down) ? clampf(c.eta_down, 0.0f, 1.0f) : 0.35f;
    if (!std::isfinite(c.spike_snap) || c.spike_snap < 0.0f) c.spike_snap = 0.0f;
    if (!std::isfinite(c.cos_min) || c.cos_min < 0.0f) c.cos_min = 0.0f;
    if (!std::isfinite(c.kink_thresh) || c.kink_thresh <= 1.0f) c.kink_thresh = 2.0f;
    if (!std::isfinite(c.max_step) || c.max_step < 0.0f) c.max_step = 0.0f;
    if (!std::isfinite(c.initial_scale) || c.initial_scale <= 0.0f) c.initial_scale = 1e-4f;
    return c;
}

} // namespace

struct LimbaContext {
    int32_t     n = 0;
    int         n_threads = 1;
    LimbaConfig cfg{};

    /* Clean off-diagonal CSR adjacency (no self-loops, deduplicated). */
    std::vector<int32_t> row_ptr;
    std::vector<int32_t> neighbors;
    std::vector<float>   inv_deg_self;      /* 1 / (off_deg + 1) */
    std::vector<float>   inv_sqrt_off_deg;  /* 1 / sqrt(off_deg), or 0 if isolated */
    std::vector<uint8_t> pinned;

    /* Persistent physical state (warm across timesteps). */
    std::vector<float> h;                   /* Per-vertex curvature estimate h_i */
    bool               has_h = false;
    double             gain  = 0.7;

    /* Per-step state (reset on limba_begin_step). */
    int32_t step_iter   = 0;
    double  g_prev_norm = 0.0;

    /* Ring buffer of (s, y) pairs in chronological order via slot indirection. */
    int32_t hist_len = 0;
    int32_t slot_order[LIMBA_MAX_M]{};
    double  rho[LIMBA_MAX_M]{};             /* LM-damped 1 / (sy + lm * ||s|| ||y||) */
    double  sy_raw[LIMBA_MAX_M]{};          /* Undamped s_i . y_i */
    double  gram_sy[LIMBA_MAX_M][LIMBA_MAX_M]{}; /* gram_sy[slot_a][slot_b] = S[slot_a] . Y[slot_b] */

    /* Contiguous flat buffers [LIMBA_MAX_M * 3 * N] for SIMD-friendly streaming. */
    std::vector<float> s_buf;
    std::vector<float> y_buf;

    /* Preallocated scratch arrays (zero heap allocations inside limba_iterate!). */
    std::vector<float> g_masked;
    std::vector<float> u_masked;
    std::vector<float> y_cur;
    std::vector<float> last_grad;
    std::vector<float> last_prop;
    std::vector<float> u2_tmp;
    std::vector<float> y2_tmp;
    std::vector<float> denom2_tmp;
    std::vector<float> inv_sqrt_h;
    std::vector<float> q_tmp;
    std::vector<float> whiten_tmp;
    std::vector<float> r0_tmp;
    std::vector<float> hy_tmp;

    inline float* s_slot(int32_t slot) noexcept { return s_buf.data() + static_cast<size_t>(slot) * 3u * n; }
    inline float* y_slot(int32_t slot) noexcept { return y_buf.data() + static_cast<size_t>(slot) * 3u * n; }

    /* Apply strictly SPD H_0 = D_h^{-1/2} (I + w * A_sym) D_h^{-1/2} to v_in -> v_out. */
    void apply_H0(const float* v_in, float* v_out) noexcept {
        const int32_t N = n;
        const int nt = n_threads;
        const float w = cfg.neumann_w;
        const float* ish = inv_sqrt_h.data();
        const float* isd = inv_sqrt_off_deg.data();
        const uint8_t* pin = pinned.data();
        float* wt = whiten_tmp.data();

        if (w == 0.0f) {
            #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
            for (int32_t i = 0; i < N; ++i) {
                if (pin[i]) {
                    v_out[3 * i + 0] = 0.0f;
                    v_out[3 * i + 1] = 0.0f;
                    v_out[3 * i + 2] = 0.0f;
                } else {
                    const float inv_h = ish[i] * ish[i];
                    v_out[3 * i + 0] = v_in[3 * i + 0] * inv_h;
                    v_out[3 * i + 1] = v_in[3 * i + 1] * inv_h;
                    v_out[3 * i + 2] = v_in[3 * i + 2] * inv_h;
                }
            }
            return;
        }

        /* Stage A: whiten & degree-scale: wt[i] = v_in[i] * inv_sqrt_h[i] * inv_sqrt_off_deg[i] */
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
        for (int32_t i = 0; i < N; ++i) {
            const float s = pin[i] ? 0.0f : (ish[i] * isd[i]);
            wt[3 * i + 0] = v_in[3 * i + 0] * s;
            wt[3 * i + 1] = v_in[3 * i + 1] * s;
            wt[3 * i + 2] = v_in[3 * i + 2] * s;
        }

        /* Stage B: 1-hop off-diagonal gather + unwhiten */
        const int32_t* rp = row_ptr.data();
        const int32_t* nb = neighbors.data();
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
        for (int32_t i = 0; i < N; ++i) {
            if (pin[i]) {
                v_out[3 * i + 0] = 0.0f;
                v_out[3 * i + 1] = 0.0f;
                v_out[3 * i + 2] = 0.0f;
                continue;
            }
            float sx = 0.0f, sy = 0.0f, sz = 0.0f;
            const int32_t beg = rp[i];
            const int32_t end = rp[i + 1];
            for (int32_t e = beg; e < end; ++e) {
                const int32_t j = nb[e];
                sx += wt[3 * j + 0];
                sy += wt[3 * j + 1];
                sz += wt[3 * j + 2];
            }
            const float ih = ish[i];
            const float w_isd = w * isd[i];
            const float x0 = v_in[3 * i + 0] * ih + w_isd * sx;
            const float x1 = v_in[3 * i + 1] * ih + w_isd * sy;
            const float x2 = v_in[3 * i + 2] * ih + w_isd * sz;
            v_out[3 * i + 0] = x0 * ih;
            v_out[3 * i + 1] = x1 * ih;
            v_out[3 * i + 2] = x2 * ih;
        }
    }

    double dot3N(const float* a, const float* b) const noexcept {
        const int32_t M = 3 * n;
        const int nt = n_threads;
        double sum = 0.0;
        #pragma omp parallel for reduction(+:sum) schedule(static) num_threads(nt) if(nt > 1)
        for (int32_t i = 0; i < M; ++i) {
            sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        }
        return sum;
    }

    void update_curvature() noexcept {
        const int32_t N = n;
        const int nt = n_threads;
        const float* u = u_masked.data();
        const float* y = y_cur.data();
        const uint8_t* pin = pinned.data();
        float* u2 = u2_tmp.data();
        float* y2 = y2_tmp.data();
        float* den2 = denom2_tmp.data();

        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
        for (int32_t i = 0; i < N; ++i) {
            if (pin[i]) {
                u2[i] = 0.0f;
                y2[i] = 0.0f;
            } else {
                const float ux = u[3 * i + 0], uy = u[3 * i + 1], uz = u[3 * i + 2];
                const float yx = y[3 * i + 0], yy = y[3 * i + 1], yz = y[3 * i + 2];
                u2[i] = ux * ux + uy * uy + uz * uz;
                y2[i] = yx * yx + yy * yy + yz * yz;
            }
        }

        const float cs = cfg.c_strain;
        const int32_t* rp = row_ptr.data();
        const int32_t* nb = neighbors.data();
        const float* ids = inv_deg_self.data();

        double sum_den2 = 0.0;
        double sum_y2 = 0.0;
        #pragma omp parallel for reduction(+:sum_den2, sum_y2) schedule(static) num_threads(nt) if(nt > 1)
        for (int32_t i = 0; i < N; ++i) {
            float d2 = u2[i];
            if (cs > 0.0f) {
                float ux = u[3 * i + 0], uy = u[3 * i + 1], uz = u[3 * i + 2];
                float sx = ux, sy = uy, sz = uz;
                float su2 = u2[i];
                const int32_t beg = rp[i];
                const int32_t end = rp[i + 1];
                for (int32_t e = beg; e < end; ++e) {
                    const int32_t j = nb[e];
                    sx += u[3 * j + 0];
                    sy += u[3 * j + 1];
                    sz += u[3 * j + 2];
                    su2 += u2[j];
                }
                const float inv_d = ids[i];
                const float ubx = sx * inv_d, uby = sy * inv_d, ubz = sz * inv_d;
                const float u2b = su2 * inv_d;
                float strain2 = u2[i] - 2.0f * (ux * ubx + uy * uby + uz * ubz) + u2b;
                if (strain2 < 0.0f) strain2 = 0.0f;
                d2 += cs * strain2;
            }
            den2[i] = d2;
            sum_den2 += static_cast<double>(d2);
            sum_y2 += static_cast<double>(y2[i]);
        }

        const float mean_den2 = static_cast<float>(sum_den2 / static_cast<double>(N > 0 ? N : 1));
        const float u_floor = 1e-14f * (mean_den2 > 1e-22f ? mean_den2 : 1e-22f);
        const float h_glob = clampf(
            static_cast<float>(std::sqrt(sum_y2 / (sum_den2 > 1e-30 ? sum_den2 : 1e-30))),
            1e-4f, 1e10f
        );

        const float eta_up = cfg.eta_up;
        const float eta_down = cfg.eta_down;
        const float snap = cfg.spike_snap;
        float* h_ptr = h.data();
        float* ish = inv_sqrt_h.data();

        if (!has_h) {
            #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
            for (int32_t i = 0; i < N; ++i) {
                const bool valid = (den2[i] > u_floor) && (y2[i] > 1e-28f);
                float hi = h_glob;
                if (valid) {
                    const float d_safe = den2[i] > 1e-30f ? den2[i] : 1e-30f;
                    hi = clampf(std::sqrt(y2[i] / d_safe), 1e-4f, 1e10f);
                }
                h_ptr[i] = hi;
                ish[i] = 1.0f / std::sqrt(hi > 1e-8f ? hi : 1e-8f);
            }
            has_h = true;
        } else {
            #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
            for (int32_t i = 0; i < N; ++i) {
                float hi = h_ptr[i];
                if (den2[i] > u_floor && y2[i] > 1e-28f) {
                    const float d_safe = den2[i] > 1e-30f ? den2[i] : 1e-30f;
                    const float h_obs = clampf(std::sqrt(y2[i] / d_safe), 1e-4f, 1e10f);
                    const float eta = (h_obs > hi) ? eta_up : eta_down;
                    const float log_prev = std::log(hi > 1e-10f ? hi : 1e-10f);
                    const float log_obs = std::log(h_obs > 1e-10f ? h_obs : 1e-10f);
                    float h_new = std::exp((1.0f - eta) * log_prev + eta * log_obs);
                    if (snap > 0.0f && h_obs > snap * h_new) {
                        h_new = h_obs;
                    }
                    hi = h_new;
                    h_ptr[i] = hi;
                }
                ish[i] = 1.0f / std::sqrt(hi > 1e-8f ? hi : 1e-8f);
            }
        }
    }
};

extern "C" {

LimbaConfig limba_default_config(void) {
    LimbaConfig c;
    c.memory_m      = 6;
    c.neumann_w     = 0.75f;
    c.c_strain      = 1.0f;
    c.lm_damp       = 0.12f;
    c.eta_up        = 0.55f;
    c.eta_down      = 0.35f;
    c.spike_snap    = 4.0f;
    c.cos_min       = 0.02f;
    c.kink_thresh   = 2.0f;
    c.max_step      = 0.05f;
    c.initial_scale = 1e-4f;
    return c;
}

LimbaConfig limba_substep_config(float dt_sub) {
    LimbaConfig c = limba_default_config();
    c.memory_m = 2;
    c.eta_down = 0.02f;
    if (dt_sub > 0.0f) {
        const float scaled = 3.0f * dt_sub;
        c.max_step = (scaled < 0.05f) ? scaled : 0.05f;
    }
    return c;
}

LimbaContext* limba_create_from_csr(
    int32_t            num_vertices,
    const int32_t*     row_ptr,
    const int32_t*     neighbors,
    const uint8_t*     pinned_mask,
    const LimbaConfig* cfg
) {
    if (num_vertices <= 0 || !row_ptr) {
        return nullptr;
    }
    if (row_ptr[0] != 0) {
        return nullptr;
    }
    for (int32_t i = 0; i < num_vertices; ++i) {
        if (row_ptr[i] < 0 || row_ptr[i + 1] < row_ptr[i]) {
            return nullptr;
        }
    }
    const int32_t nnz = row_ptr[num_vertices];
    if (nnz > 0 && !neighbors) {
        return nullptr;
    }

    try {
        auto ctx = std::make_unique<LimbaContext>();
        ctx->n = num_vertices;
        ctx->n_threads = compute_omp_threads(num_vertices);
        ctx->cfg = sanitize_config(cfg);

        /* Symmetrize, strip self-loops, and deduplicate off-diagonal adjacency so H_0 is always SPD. */
        std::vector<std::vector<int32_t>> adj(static_cast<size_t>(num_vertices));
        for (int32_t i = 0; i < num_vertices; ++i) {
            const int32_t beg = row_ptr[i];
            const int32_t end = row_ptr[i + 1];
            for (int32_t e = beg; e < end; ++e) {
                const int32_t j = neighbors[e];
                if (j >= 0 && j < num_vertices && j != i) {
                    adj[static_cast<size_t>(i)].push_back(j);
                    adj[static_cast<size_t>(j)].push_back(i);
                }
            }
        }

        ctx->row_ptr.resize(static_cast<size_t>(num_vertices) + 1u, 0);
        ctx->neighbors.reserve(static_cast<size_t>(nnz));
        for (int32_t i = 0; i < num_vertices; ++i) {
            auto& row = adj[static_cast<size_t>(i)];
            std::sort(row.begin(), row.end());
            row.erase(std::unique(row.begin(), row.end()), row.end());
            ctx->neighbors.insert(ctx->neighbors.end(), row.begin(), row.end());
            ctx->row_ptr[static_cast<size_t>(i) + 1u] = static_cast<int32_t>(ctx->neighbors.size());
        }

        ctx->inv_deg_self.resize(static_cast<size_t>(num_vertices));
        ctx->inv_sqrt_off_deg.resize(static_cast<size_t>(num_vertices));
        for (int32_t i = 0; i < num_vertices; ++i) {
            const int32_t off_deg = ctx->row_ptr[static_cast<size_t>(i) + 1u] - ctx->row_ptr[static_cast<size_t>(i)];
            ctx->inv_deg_self[static_cast<size_t>(i)] = 1.0f / static_cast<float>(off_deg + 1);
            ctx->inv_sqrt_off_deg[static_cast<size_t>(i)] = (off_deg > 0) ? (1.0f / std::sqrt(static_cast<float>(off_deg))) : 0.0f;
        }

        ctx->pinned.assign(static_cast<size_t>(num_vertices), 0);
        if (pinned_mask) {
            for (int32_t i = 0; i < num_vertices; ++i) {
                ctx->pinned[static_cast<size_t>(i)] = pinned_mask[i] ? 1 : 0;
            }
        }

        const size_t n1 = static_cast<size_t>(num_vertices);
        const size_t n3 = 3u * n1;
        ctx->h.assign(n1, 1.0f);
        ctx->inv_sqrt_h.assign(n1, 1.0f);
        ctx->u2_tmp.assign(n1, 0.0f);
        ctx->y2_tmp.assign(n1, 0.0f);
        ctx->denom2_tmp.assign(n1, 0.0f);

        ctx->s_buf.assign(static_cast<size_t>(LIMBA_MAX_M) * n3, 0.0f);
        ctx->y_buf.assign(static_cast<size_t>(LIMBA_MAX_M) * n3, 0.0f);

        ctx->g_masked.assign(n3, 0.0f);
        ctx->u_masked.assign(n3, 0.0f);
        ctx->y_cur.assign(n3, 0.0f);
        ctx->last_grad.assign(n3, 0.0f);
        ctx->last_prop.assign(n3, 0.0f);
        ctx->q_tmp.assign(n3, 0.0f);
        ctx->whiten_tmp.assign(n3, 0.0f);
        ctx->r0_tmp.assign(n3, 0.0f);
        ctx->hy_tmp.assign(n3, 0.0f);

        limba_reset_all(ctx.get());
        return ctx.release();
    } catch (...) {
        return nullptr;
    }
}

LimbaContext* limba_create_from_edges(
    int32_t            num_vertices,
    const int32_t*     edge_pairs,
    int32_t            num_edges,
    const uint8_t*     pinned_mask,
    const LimbaConfig* cfg
) {
    if (num_vertices <= 0 || num_edges < 0 || (num_edges > 0 && !edge_pairs)) {
        return nullptr;
    }
    try {
        std::vector<std::vector<int32_t>> adj(static_cast<size_t>(num_vertices));
        for (int32_t e = 0; e < num_edges; ++e) {
            const int32_t u = edge_pairs[2 * e + 0];
            const int32_t v = edge_pairs[2 * e + 1];
            if (u >= 0 && u < num_vertices && v >= 0 && v < num_vertices && u != v) {
                adj[static_cast<size_t>(u)].push_back(v);
                adj[static_cast<size_t>(v)].push_back(u);
            }
        }
        std::vector<int32_t> rp(static_cast<size_t>(num_vertices) + 1u, 0);
        std::vector<int32_t> nb;
        nb.reserve(static_cast<size_t>(num_edges) * 2u);
        for (int32_t i = 0; i < num_vertices; ++i) {
            auto& row = adj[static_cast<size_t>(i)];
            std::sort(row.begin(), row.end());
            row.erase(std::unique(row.begin(), row.end()), row.end());
            nb.insert(nb.end(), row.begin(), row.end());
            rp[static_cast<size_t>(i) + 1u] = static_cast<int32_t>(nb.size());
        }
        return limba_create_from_csr(num_vertices, rp.data(), nb.data(), pinned_mask, cfg);
    } catch (...) {
        return nullptr;
    }
}

LimbaContext* limba_create_from_triangles(
    int32_t            num_vertices,
    const int32_t*     tri_indices,
    int32_t            num_triangles,
    const uint8_t*     pinned_mask,
    const LimbaConfig* cfg
) {
    if (num_vertices <= 0 || num_triangles < 0 || (num_triangles > 0 && !tri_indices)) {
        return nullptr;
    }
    try {
        std::vector<int32_t> edges;
        edges.reserve(static_cast<size_t>(num_triangles) * 6u);
        for (int32_t t = 0; t < num_triangles; ++t) {
            const int32_t a = tri_indices[3 * t + 0];
            const int32_t b = tri_indices[3 * t + 1];
            const int32_t c = tri_indices[3 * t + 2];
            edges.push_back(a); edges.push_back(b);
            edges.push_back(b); edges.push_back(c);
            edges.push_back(c); edges.push_back(a);
        }
        return limba_create_from_edges(num_vertices, edges.data(), num_triangles * 3, pinned_mask, cfg);
    } catch (...) {
        return nullptr;
    }
}

LimbaContext* limba_create_from_tets(
    int32_t            num_vertices,
    const int32_t*     tet_indices,
    int32_t            num_tets,
    const uint8_t*     pinned_mask,
    const LimbaConfig* cfg
) {
    if (num_vertices <= 0 || num_tets < 0 || (num_tets > 0 && !tet_indices)) {
        return nullptr;
    }
    try {
        std::vector<int32_t> edges;
        edges.reserve(static_cast<size_t>(num_tets) * 12u);
        for (int32_t t = 0; t < num_tets; ++t) {
            const int32_t v0 = tet_indices[4 * t + 0];
            const int32_t v1 = tet_indices[4 * t + 1];
            const int32_t v2 = tet_indices[4 * t + 2];
            const int32_t v3 = tet_indices[4 * t + 3];
            edges.push_back(v0); edges.push_back(v1);
            edges.push_back(v0); edges.push_back(v2);
            edges.push_back(v0); edges.push_back(v3);
            edges.push_back(v1); edges.push_back(v2);
            edges.push_back(v1); edges.push_back(v3);
            edges.push_back(v2); edges.push_back(v3);
        }
        return limba_create_from_edges(num_vertices, edges.data(), num_tets * 6, pinned_mask, cfg);
    } catch (...) {
        return nullptr;
    }
}

void limba_destroy(LimbaContext* ctx) {
    delete ctx;
}

void limba_set_pinned(LimbaContext* ctx, const uint8_t* pinned_mask) {
    if (!ctx) return;
    if (!pinned_mask) {
        std::fill(ctx->pinned.begin(), ctx->pinned.end(), 0);
    } else {
        for (int32_t i = 0; i < ctx->n; ++i) {
            ctx->pinned[static_cast<size_t>(i)] = pinned_mask[i] ? 1 : 0;
        }
    }
    /* Clear L-BFGS history and per-step state so previously pinned/unpinned DOFs cannot poison pairs. */
    limba_begin_step(ctx);
}

void limba_set_config(LimbaContext* ctx, const LimbaConfig* cfg) {
    if (!ctx) return;
    ctx->cfg = sanitize_config(cfg);
    if (ctx->hist_len > ctx->cfg.memory_m) {
        ctx->hist_len = 0;
    }
}

void limba_begin_step(LimbaContext* ctx) {
    if (!ctx) return;
    ctx->step_iter = 0;
    ctx->hist_len = 0;
    ctx->g_prev_norm = 0.0;
}

void limba_reset_all(LimbaContext* ctx) {
    if (!ctx) return;
    ctx->has_h = false;
    ctx->gain = 1.0 / (1.0 + static_cast<double>(ctx->cfg.neumann_w));
    std::fill(ctx->h.begin(), ctx->h.end(), 1.0f);
    std::fill(ctx->inv_sqrt_h.begin(), ctx->inv_sqrt_h.end(), 1.0f);
    std::fill(ctx->last_grad.begin(), ctx->last_grad.end(), 0.0f);
    std::fill(ctx->last_prop.begin(), ctx->last_prop.end(), 0.0f);
    limba_begin_step(ctx);
}

void limba_iterate(
    LimbaContext* ctx,
    const float*  grad_xyz,
    const float*  actual_prev_delta_xyz,
    float*        out_delta_xyz
) {
    if (!ctx || !grad_xyz || !out_delta_xyz) return;
    const int32_t N = ctx->n;
    const int nt = ctx->n_threads;
    const int32_t M3 = 3 * N;
    const uint8_t* pin = ctx->pinned.data();
    float* g = ctx->g_masked.data();

    /* Mask pinned gradients and compute ||g|| and max_i ||g_i||_2 (OpenMP 2.0 / MSVC compatible). */
    double g_norm2 = 0.0;
    float  g_vec_max2 = 0.0f;
    #pragma omp parallel reduction(+:g_norm2) num_threads(nt) if(nt > 1)
    {
        float local_max2 = 0.0f;
        #pragma omp for schedule(static)
        for (int32_t i = 0; i < N; ++i) {
            if (pin[i]) {
                g[3 * i + 0] = 0.0f;
                g[3 * i + 1] = 0.0f;
                g[3 * i + 2] = 0.0f;
            } else {
                const float gx = grad_xyz[3 * i + 0];
                const float gy = grad_xyz[3 * i + 1];
                const float gz = grad_xyz[3 * i + 2];
                g[3 * i + 0] = gx;
                g[3 * i + 1] = gy;
                g[3 * i + 2] = gz;
                const float gn2 = gx * gx + gy * gy + gz * gz;
                g_norm2 += static_cast<double>(gn2);
                if (gn2 > local_max2) local_max2 = gn2;
            }
        }
        #pragma omp critical
        {
            if (local_max2 > g_vec_max2) g_vec_max2 = local_max2;
        }
    }

    const int32_t it = ctx->step_iter++;
    const double g_norm = std::sqrt(g_norm2);
    const float  g_vec_max = std::sqrt(g_vec_max2);
    if (g_norm < 1e-20) {
        std::memset(out_delta_xyz, 0, sizeof(float) * static_cast<size_t>(M3));
        std::memcpy(ctx->last_grad.data(), g, sizeof(float) * static_cast<size_t>(M3));
        std::memset(ctx->last_prop.data(), 0, sizeof(float) * static_cast<size_t>(M3));
        ctx->g_prev_norm = 0.0;
        return;
    }

    /* Cold start: very first iteration before curvature h_i has ever been observed. */
    if (it == 0 && !ctx->has_h) {
        float scale = -ctx->cfg.initial_scale / (g_vec_max + 1e-12f);
        if (ctx->cfg.max_step > 0.0f && std::fabs(scale) * g_vec_max > ctx->cfg.max_step) {
            scale = -ctx->cfg.max_step / (g_vec_max + 1e-12f);
        }
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
        for (int32_t i = 0; i < M3; ++i) {
            out_delta_xyz[i] = scale * g[i];
        }
        std::memcpy(ctx->last_grad.data(), g, sizeof(float) * static_cast<size_t>(M3));
        std::memcpy(ctx->last_prop.data(), out_delta_xyz, sizeof(float) * static_cast<size_t>(M3));
        ctx->g_prev_norm = g_norm;
        return;
    }

    /* On it > 0: build masked u_prev and y = g - g_prev, update h_i and L-BFGS ring buffer. */
    bool kink = false;
    if (it > 0) {
        const float* u_src = actual_prev_delta_xyz ? actual_prev_delta_xyz : ctx->last_prop.data();
        const float* gp = ctx->last_grad.data();
        float* u = ctx->u_masked.data();
        float* y = ctx->y_cur.data();

        double u_norm2 = 0.0;
        double y_norm2 = 0.0;
        double sy = 0.0;
        #pragma omp parallel for reduction(+:u_norm2, y_norm2, sy) schedule(static) num_threads(nt) if(nt > 1)
        for (int32_t i = 0; i < N; ++i) {
            if (pin[i]) {
                u[3 * i + 0] = u[3 * i + 1] = u[3 * i + 2] = 0.0f;
                y[3 * i + 0] = y[3 * i + 1] = y[3 * i + 2] = 0.0f;
            } else {
                for (int32_t d = 0; d < 3; ++d) {
                    const int32_t idx = 3 * i + d;
                    const float uv = u_src[idx];
                    const float yv = g[idx] - gp[idx];
                    u[idx] = uv;
                    y[idx] = yv;
                    u_norm2 += static_cast<double>(uv) * uv;
                    y_norm2 += static_cast<double>(yv) * yv;
                    sy += static_cast<double>(uv) * yv;
                }
            }
        }

        const double u_norm = std::sqrt(u_norm2);
        const double y_norm = std::sqrt(y_norm2);
        if (u_norm > 1e-20) {
            ctx->update_curvature();
        }

        if (ctx->g_prev_norm > 0.0 && g_norm > static_cast<double>(ctx->cfg.kink_thresh) * ctx->g_prev_norm) {
            kink = true;
            ctx->hist_len = 0;
        } else {
            const double un_yn = u_norm * y_norm;
            if (sy > static_cast<double>(ctx->cfg.cos_min) * un_yn && un_yn > 1e-24) {
                int32_t new_slot = 0;
                if (ctx->hist_len < ctx->cfg.memory_m) {
                    new_slot = ctx->hist_len;
                    ctx->slot_order[ctx->hist_len++] = new_slot;
                } else {
                    new_slot = ctx->slot_order[0];
                    for (int32_t k = 0; k < ctx->cfg.memory_m - 1; ++k) {
                        ctx->slot_order[k] = ctx->slot_order[k + 1];
                    }
                    ctx->slot_order[ctx->cfg.memory_m - 1] = new_slot;
                }

                float* s_dst = ctx->s_slot(new_slot);
                float* y_dst = ctx->y_slot(new_slot);
                std::memcpy(s_dst, u, sizeof(float) * static_cast<size_t>(M3));
                std::memcpy(y_dst, y, sizeof(float) * static_cast<size_t>(M3));
                ctx->sy_raw[new_slot] = sy;
                ctx->rho[new_slot] = 1.0 / (sy + static_cast<double>(ctx->cfg.lm_damp) * un_yn + 1e-12);

                /* Incrementally update only the 1 new row + 1 new column of tiny Gram matrix M = S^T Y. */
                ctx->gram_sy[new_slot][new_slot] = sy;
                for (int32_t j = 0; j < ctx->hist_len - 1; ++j) {
                    const int32_t os = ctx->slot_order[j];
                    ctx->gram_sy[new_slot][os] = ctx->dot3N(s_dst, ctx->y_slot(os));
                    ctx->gram_sy[os][new_slot] = ctx->dot3N(ctx->s_slot(os), y_dst);
                }
            } else {
                ctx->hist_len = 0;
            }
        }
    }

    const int32_t K = ctx->hist_len;

    /* === STAGE 1: v_S = S^T g + Scalar Loop 1 === */
    double v_S[LIMBA_MAX_M]{};
    double a[LIMBA_MAX_M]{};
    for (int32_t k = 0; k < K; ++k) {
        v_S[k] = ctx->dot3N(ctx->s_slot(ctx->slot_order[k]), g);
    }
    for (int32_t i = K - 1; i >= 0; --i) {
        const int32_t si = ctx->slot_order[i];
        double sq = v_S[i];
        for (int32_t j = i + 1; j < K; ++j) {
            sq -= a[j] * ctx->gram_sy[si][ctx->slot_order[j]];
        }
        a[i] = ctx->rho[si] * sq;
    }

    /* === STAGE 2: Fused q = g - sum_j a_j Y_j, single H_0(q), Rayleigh gamma === */
    float* q = ctx->q_tmp.data();
    std::memcpy(q, g, sizeof(float) * static_cast<size_t>(M3));
    for (int32_t j = 0; j < K; ++j) {
        const float aj = static_cast<float>(a[j]);
        const float* yj = ctx->y_slot(ctx->slot_order[j]);
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
        for (int32_t idx = 0; idx < M3; ++idx) {
            q[idx] -= aj * yj[idx];
        }
    }

    float* r0 = ctx->r0_tmp.data();
    ctx->apply_H0(q, r0);

    double gamma = 1.0 / (1.0 + static_cast<double>(ctx->cfg.neumann_w));
    if (K > 0) {
        const int32_t last_slot = ctx->slot_order[K - 1];
        const float* y_last = ctx->y_slot(last_slot);
        ctx->apply_H0(y_last, ctx->hy_tmp.data());
        const double denom = std::max(ctx->dot3N(y_last, ctx->hy_tmp.data()), 1e-20);
        gamma = clampd(ctx->sy_raw[last_slot] / denom, 0.15, 2.5);
        ctx->gain = 0.7 * ctx->gain + 0.3 * gamma;
    } else {
        const double def_g = 1.0 / (1.0 + static_cast<double>(ctx->cfg.neumann_w));
        gamma = kink ? (0.5 * def_g) : std::min(ctx->gain, 1.3 * def_g);
    }

    /* === STAGE 3: v_Y = Y^T r_0 + Scalar Loop 2 + Scalar Descent Check === */
    double v_Y[LIMBA_MAX_M]{};
    double c[LIMBA_MAX_M]{};
    for (int32_t k = 0; k < K; ++k) {
        v_Y[k] = ctx->dot3N(ctx->y_slot(ctx->slot_order[k]), r0);
    }
    for (int32_t i = 0; i < K; ++i) {
        const int32_t si = ctx->slot_order[i];
        double yr = gamma * v_Y[i];
        for (int32_t j = 0; j < i; ++j) {
            yr += c[j] * ctx->gram_sy[ctx->slot_order[j]][si];
        }
        const double bi = ctx->rho[si] * yr;
        c[i] = a[i] - bi;
    }

    const double gr0 = ctx->dot3N(g, r0);
    double g_dot_r = gamma * gr0;
    for (int32_t j = 0; j < K; ++j) {
        g_dot_r += c[j] * v_S[j];
    }

    /* === STAGE 4: Final fused update out = -gamma * r0 - sum_j c_j S_j (or fallback) === */
    if (g_dot_r <= 0.0) {
        /* Non-descent safeguard: fall back to damped -H_0 g and clear history. */
        const float def_g = -0.7f / (1.0f + ctx->cfg.neumann_w);
        ctx->apply_H0(g, r0);
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
        for (int32_t idx = 0; idx < M3; ++idx) {
            out_delta_xyz[idx] = def_g * r0[idx];
        }
        ctx->hist_len = 0;
    } else {
        const float neg_gamma = static_cast<float>(-gamma);
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
        for (int32_t idx = 0; idx < M3; ++idx) {
            out_delta_xyz[idx] = neg_gamma * r0[idx];
        }
        for (int32_t j = 0; j < K; ++j) {
            const float neg_cj = static_cast<float>(-c[j]);
            const float* sj = ctx->s_slot(ctx->slot_order[j]);
            #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
            for (int32_t idx = 0; idx < M3; ++idx) {
                out_delta_xyz[idx] += neg_cj * sj[idx];
            }
        }
    }

    /* Optional SO(3)-invariant per-vertex trust-region max-step clamp (Euclidean vertex norm) & pin mask. */
    if (ctx->cfg.max_step > 0.0f) {
        const float max_s = ctx->cfg.max_step;
        const float max_s2 = max_s * max_s;
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
        for (int32_t i = 0; i < N; ++i) {
            const float ux = out_delta_xyz[3 * i + 0];
            const float uy = out_delta_xyz[3 * i + 1];
            const float uz = out_delta_xyz[3 * i + 2];
            const float n2 = ux * ux + uy * uy + uz * uz;
            if (n2 > max_s2) {
                const float s = max_s / std::sqrt(n2);
                out_delta_xyz[3 * i + 0] = ux * s;
                out_delta_xyz[3 * i + 1] = uy * s;
                out_delta_xyz[3 * i + 2] = uz * s;
            }
        }
    }

    #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
    for (int32_t i = 0; i < N; ++i) {
        if (pin[i]) {
            out_delta_xyz[3 * i + 0] = 0.0f;
            out_delta_xyz[3 * i + 1] = 0.0f;
            out_delta_xyz[3 * i + 2] = 0.0f;
        }
    }

    std::memcpy(ctx->last_grad.data(), g, sizeof(float) * static_cast<size_t>(M3));
    std::memcpy(ctx->last_prop.data(), out_delta_xyz, sizeof(float) * static_cast<size_t>(M3));
    ctx->g_prev_norm = g_norm;
}

int32_t limba_num_vertices(const LimbaContext* ctx) { return ctx ? ctx->n : 0; }
int32_t limba_history_len(const LimbaContext* ctx)  { return ctx ? ctx->hist_len : 0; }
float   limba_current_gain(const LimbaContext* ctx) { return ctx ? static_cast<float>(ctx->gain) : 0.0f; }
const float* limba_curvature_ptr(const LimbaContext* ctx) { return ctx ? ctx->h.data() : nullptr; }

} // extern "C"
