/*
 * Limba — Optional Header-Only C++17 RAII Wrapper
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */

#pragma once

#include "limba.h"

#include <memory>
#include <stdexcept>

namespace limba {

using Config = LimbaConfig;

inline Config default_config() noexcept {
    return limba_default_config();
}

inline Config substep_config(float dt_sub) noexcept {
    return limba_substep_config(dt_sub);
}

class Optimizer {
public:
    Optimizer() = default;

    static Optimizer from_csr(
        int32_t num_vertices,
        const int32_t* row_ptr,
        const int32_t* neighbors,
        const uint8_t* pinned_mask = nullptr,
        const Config* cfg = nullptr
    ) {
        return Optimizer(limba_create_from_csr(num_vertices, row_ptr, neighbors, pinned_mask, cfg));
    }

    static Optimizer from_edges(
        int32_t num_vertices,
        const int32_t* edge_pairs,
        int32_t num_edges,
        const uint8_t* pinned_mask = nullptr,
        const Config* cfg = nullptr
    ) {
        return Optimizer(limba_create_from_edges(num_vertices, edge_pairs, num_edges, pinned_mask, cfg));
    }

    static Optimizer from_triangles(
        int32_t num_vertices,
        const int32_t* tri_indices,
        int32_t num_triangles,
        const uint8_t* pinned_mask = nullptr,
        const Config* cfg = nullptr
    ) {
        return Optimizer(limba_create_from_triangles(num_vertices, tri_indices, num_triangles, pinned_mask, cfg));
    }

    static Optimizer from_tets(
        int32_t num_vertices,
        const int32_t* tet_indices,
        int32_t num_tets,
        const uint8_t* pinned_mask = nullptr,
        const Config* cfg = nullptr
    ) {
        return Optimizer(limba_create_from_tets(num_vertices, tet_indices, num_tets, pinned_mask, cfg));
    }

    void set_pinned(const uint8_t* pinned_mask) noexcept {
        limba_set_pinned(ctx_.get(), pinned_mask);
    }

    void set_config(const Config& cfg) noexcept {
        limba_set_config(ctx_.get(), &cfg);
    }

    void begin_step() noexcept {
        limba_begin_step(ctx_.get());
    }

    void reset_all() noexcept {
        limba_reset_all(ctx_.get());
    }

    void iterate(const float* grad_xyz, const float* actual_prev_delta_xyz, float* out_delta_xyz) noexcept {
        limba_iterate(ctx_.get(), grad_xyz, actual_prev_delta_xyz, out_delta_xyz);
    }

    int32_t num_vertices() const noexcept { return limba_num_vertices(ctx_.get()); }
    int32_t history_len() const noexcept { return limba_history_len(ctx_.get()); }
    float   current_gain() const noexcept { return limba_current_gain(ctx_.get()); }
    const float* curvature() const noexcept { return limba_curvature_ptr(ctx_.get()); }
    LimbaContext* raw() noexcept { return ctx_.get(); }
    explicit operator bool() const noexcept { return static_cast<bool>(ctx_); }

private:
    struct Deleter {
        void operator()(LimbaContext* p) const noexcept { limba_destroy(p); }
    };

    explicit Optimizer(LimbaContext* raw_ctx) : ctx_(raw_ctx) {
        if (!ctx_) {
            throw std::runtime_error("limba: failed to initialize optimizer context");
        }
    }

    std::unique_ptr<LimbaContext, Deleter> ctx_;
};

} // namespace limba
