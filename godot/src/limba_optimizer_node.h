/*
 * Limba Godot 4 GDExtension — LimbaOptimizer RefCounted wrapper
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 */
#pragma once

#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>

#include <limba/limba.hpp>
#include <memory>
#include <vector>

namespace godot {

class LimbaOptimizer : public RefCounted {
    GDCLASS(LimbaOptimizer, RefCounted)

private:
    LimbaConfig cfg_ = limba_default_config();
    std::unique_ptr<limba::Optimizer> opt_;
    int32_t num_vertices_ = 0;

    std::vector<float> grad_buf_;
    std::vector<float> prev_buf_;
    std::vector<float> out_buf_;

protected:
    static void _bind_methods();

public:
    LimbaOptimizer() = default;
    ~LimbaOptimizer() override = default;

    // Topology initialization
    bool setup_from_edges(int32_t num_vertices, const PackedInt32Array& edges, const PackedInt32Array& pinned_indices = PackedInt32Array());
    bool setup_from_triangles(int32_t num_vertices, const PackedInt32Array& triangles, const PackedInt32Array& pinned_indices = PackedInt32Array());
    bool setup_from_tets(int32_t num_vertices, const PackedInt32Array& tets, const PackedInt32Array& pinned_indices = PackedInt32Array());
    void set_pinned(const PackedInt32Array& pinned_indices);

    // Timestep & iteration lifecycle
    void begin_step();
    void reset_all();
    PackedVector3Array iterate(const PackedVector3Array& grad, const PackedVector3Array& actual_prev_delta = PackedVector3Array());

    // Introspection & tuning
    int32_t get_num_vertices() const { return num_vertices_; }

    void set_memory_m(int32_t v);
    int32_t get_memory_m() const { return cfg_.memory_m; }

    void set_neumann_w(float v);
    float get_neumann_w() const { return cfg_.neumann_w; }

    void set_c_strain(float v);
    float get_c_strain() const { return cfg_.c_strain; }

    void set_lm_damp(float v);
    float get_lm_damp() const { return cfg_.lm_damp; }

    void set_max_step(float v);
    float get_max_step() const { return cfg_.max_step; }
};

} // namespace godot
