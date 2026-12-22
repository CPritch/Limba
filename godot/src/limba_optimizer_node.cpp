/*
 * Limba Godot 4 GDExtension — Solver-Agnostic LimbaOptimizer Implementation
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 */
#include "limba_optimizer_node.h"

#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

using namespace godot;

void LimbaOptimizer::_bind_methods() {
    ClassDB::bind_method(D_METHOD("setup_from_edges", "num_vertices", "edges", "pinned_indices"),
                         &LimbaOptimizer::setup_from_edges, DEFVAL(PackedInt32Array()));
    ClassDB::bind_method(D_METHOD("setup_from_triangles", "num_vertices", "triangles", "pinned_indices"),
                         &LimbaOptimizer::setup_from_triangles, DEFVAL(PackedInt32Array()));
    ClassDB::bind_method(D_METHOD("setup_from_tets", "num_vertices", "tets", "pinned_indices"),
                         &LimbaOptimizer::setup_from_tets, DEFVAL(PackedInt32Array()));
    ClassDB::bind_method(D_METHOD("set_pinned", "pinned_indices"),
                         &LimbaOptimizer::set_pinned);

    ClassDB::bind_method(D_METHOD("begin_step"), &LimbaOptimizer::begin_step);
    ClassDB::bind_method(D_METHOD("reset_all"), &LimbaOptimizer::reset_all);
    ClassDB::bind_method(D_METHOD("iterate", "grad", "actual_prev_delta"),
                         &LimbaOptimizer::iterate, DEFVAL(PackedVector3Array()));
    ClassDB::bind_method(D_METHOD("get_num_vertices"), &LimbaOptimizer::get_num_vertices);

    ClassDB::bind_method(D_METHOD("set_memory_m", "v"), &LimbaOptimizer::set_memory_m);
    ClassDB::bind_method(D_METHOD("get_memory_m"), &LimbaOptimizer::get_memory_m);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "memory_m", PROPERTY_HINT_RANGE, "0,8,1"), "set_memory_m", "get_memory_m");

    ClassDB::bind_method(D_METHOD("set_neumann_w", "v"), &LimbaOptimizer::set_neumann_w);
    ClassDB::bind_method(D_METHOD("get_neumann_w"), &LimbaOptimizer::get_neumann_w);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "neumann_w", PROPERTY_HINT_RANGE, "0.0,0.99,0.01"), "set_neumann_w", "get_neumann_w");

    ClassDB::bind_method(D_METHOD("set_c_strain", "v"), &LimbaOptimizer::set_c_strain);
    ClassDB::bind_method(D_METHOD("get_c_strain"), &LimbaOptimizer::get_c_strain);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "c_strain", PROPERTY_HINT_RANGE, "0.0,4.0,0.05"), "set_c_strain", "get_c_strain");

    ClassDB::bind_method(D_METHOD("set_lm_damp", "v"), &LimbaOptimizer::set_lm_damp);
    ClassDB::bind_method(D_METHOD("get_lm_damp"), &LimbaOptimizer::get_lm_damp);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "lm_damp", PROPERTY_HINT_RANGE, "0.0,1.0,0.01"), "set_lm_damp", "get_lm_damp");

    ClassDB::bind_method(D_METHOD("set_max_step", "v"), &LimbaOptimizer::set_max_step);
    ClassDB::bind_method(D_METHOD("get_max_step"), &LimbaOptimizer::get_max_step);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "max_step", PROPERTY_HINT_RANGE, "0.0,1.0,0.005"), "set_max_step", "get_max_step");
}

static std::vector<uint8_t> make_pin_mask(int32_t n, const PackedInt32Array& pinned_indices) {
    std::vector<uint8_t> mask(static_cast<size_t>(n), 0);
    for (int64_t i = 0; i < pinned_indices.size(); ++i) {
        const int32_t idx = pinned_indices[i];
        if (idx >= 0 && idx < n) mask[static_cast<size_t>(idx)] = 1;
    }
    return mask;
}

bool LimbaOptimizer::setup_from_edges(int32_t num_vertices, const PackedInt32Array& edges, const PackedInt32Array& pinned_indices) {
    if (num_vertices <= 0 || (edges.size() % 2) != 0) return false;
    auto mask = make_pin_mask(num_vertices, pinned_indices);
    try {
        auto opt = limba::Optimizer::from_edges(
            num_vertices,
            edges.ptr(),
            static_cast<int32_t>(edges.size() / 2),
            mask.data(),
            &cfg_
        );
        if (!opt) return false;
        opt_ = std::make_unique<limba::Optimizer>(std::move(opt));
    } catch (...) {
        return false;
    }
    num_vertices_ = num_vertices;
    grad_buf_.resize(static_cast<size_t>(num_vertices) * 3u);
    prev_buf_.resize(static_cast<size_t>(num_vertices) * 3u);
    out_buf_.resize(static_cast<size_t>(num_vertices) * 3u);
    return true;
}

bool LimbaOptimizer::setup_from_triangles(int32_t num_vertices, const PackedInt32Array& triangles, const PackedInt32Array& pinned_indices) {
    if (num_vertices <= 0 || (triangles.size() % 3) != 0) return false;
    auto mask = make_pin_mask(num_vertices, pinned_indices);
    try {
        auto opt = limba::Optimizer::from_triangles(
            num_vertices,
            triangles.ptr(),
            static_cast<int32_t>(triangles.size() / 3),
            mask.data(),
            &cfg_
        );
        if (!opt) return false;
        opt_ = std::make_unique<limba::Optimizer>(std::move(opt));
    } catch (...) {
        return false;
    }
    num_vertices_ = num_vertices;
    grad_buf_.resize(static_cast<size_t>(num_vertices) * 3u);
    prev_buf_.resize(static_cast<size_t>(num_vertices) * 3u);
    out_buf_.resize(static_cast<size_t>(num_vertices) * 3u);
    return true;
}

bool LimbaOptimizer::setup_from_tets(int32_t num_vertices, const PackedInt32Array& tets, const PackedInt32Array& pinned_indices) {
    if (num_vertices <= 0 || (tets.size() % 4) != 0) return false;
    auto mask = make_pin_mask(num_vertices, pinned_indices);
    try {
        auto opt = limba::Optimizer::from_tets(
            num_vertices,
            tets.ptr(),
            static_cast<int32_t>(tets.size() / 4),
            mask.data(),
            &cfg_
        );
        if (!opt) return false;
        opt_ = std::make_unique<limba::Optimizer>(std::move(opt));
    } catch (...) {
        return false;
    }
    num_vertices_ = num_vertices;
    grad_buf_.resize(static_cast<size_t>(num_vertices) * 3u);
    prev_buf_.resize(static_cast<size_t>(num_vertices) * 3u);
    out_buf_.resize(static_cast<size_t>(num_vertices) * 3u);
    return true;
}

void LimbaOptimizer::set_pinned(const PackedInt32Array& pinned_indices) {
    if (!opt_ || num_vertices_ <= 0) return;
    auto mask = make_pin_mask(num_vertices_, pinned_indices);
    opt_->set_pinned(mask.data());
}

void LimbaOptimizer::begin_step() {
    if (opt_) opt_->begin_step();
}

void LimbaOptimizer::reset_all() {
    if (opt_) opt_->reset_all();
}

PackedVector3Array LimbaOptimizer::iterate(const PackedVector3Array& grad, const PackedVector3Array& actual_prev_delta) {
    PackedVector3Array result;
    if (!opt_ || grad.size() != num_vertices_) return result;

    const Vector3* g_ptr = grad.ptr();
    for (int32_t i = 0; i < num_vertices_; ++i) {
        grad_buf_[3u * i + 0u] = static_cast<float>(g_ptr[i].x);
        grad_buf_[3u * i + 1u] = static_cast<float>(g_ptr[i].y);
        grad_buf_[3u * i + 2u] = static_cast<float>(g_ptr[i].z);
    }

    const float* prev_ptr = nullptr;
    if (actual_prev_delta.size() == num_vertices_) {
        const Vector3* p_ptr = actual_prev_delta.ptr();
        for (int32_t i = 0; i < num_vertices_; ++i) {
            prev_buf_[3u * i + 0u] = static_cast<float>(p_ptr[i].x);
            prev_buf_[3u * i + 1u] = static_cast<float>(p_ptr[i].y);
            prev_buf_[3u * i + 2u] = static_cast<float>(p_ptr[i].z);
        }
        prev_ptr = prev_buf_.data();
    }

    opt_->iterate(grad_buf_.data(), prev_ptr, out_buf_.data());

    result.resize(num_vertices_);
    Vector3* out_v = result.ptrw();
    for (int32_t i = 0; i < num_vertices_; ++i) {
        out_v[i] = Vector3(out_buf_[3u * i + 0u], out_buf_[3u * i + 1u], out_buf_[3u * i + 2u]);
    }
    return result;
}

void LimbaOptimizer::set_memory_m(int32_t v) {
    cfg_.memory_m = v < 0 ? 0 : (v > 8 ? 8 : v);
    if (opt_) opt_->set_config(cfg_);
}

void LimbaOptimizer::set_neumann_w(float v) {
    cfg_.neumann_w = v;
    if (opt_) opt_->set_config(cfg_);
}

void LimbaOptimizer::set_c_strain(float v) {
    cfg_.c_strain = v;
    if (opt_) opt_->set_config(cfg_);
}

void LimbaOptimizer::set_lm_damp(float v) {
    cfg_.lm_damp = v;
    if (opt_) opt_->set_config(cfg_);
}

void LimbaOptimizer::set_max_step(float v) {
    cfg_.max_step = v;
    if (opt_) opt_->set_config(cfg_);
}
