/*
 * Limba Godot 4 GDExtension — Multi-Material Interactive Cloth Implementation
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 */
#include "limba_cloth_mesh.h"

#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/core/class_db.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>

using namespace godot;

void LimbaClothMesh::_bind_methods() {
    ClassDB::bind_method(D_METHOD("reset_cloth"), &LimbaClothMesh::reset_cloth);
    ClassDB::bind_method(D_METHOD("step_simulation", "dt"), &LimbaClothMesh::step_simulation);

    ClassDB::bind_method(D_METHOD("grab_nearest_vertex", "ray_origin_world", "ray_dir_world", "max_dist"),
                         &LimbaClothMesh::grab_nearest_vertex, DEFVAL(0.35f));
    ClassDB::bind_method(D_METHOD("update_grab_target", "target_world"), &LimbaClothMesh::update_grab_target);
    ClassDB::bind_method(D_METHOD("release_grab"), &LimbaClothMesh::release_grab);
    ClassDB::bind_method(D_METHOD("apply_world_impulse", "hit_world", "impulse_world", "radius"),
                         &LimbaClothMesh::apply_world_impulse, DEFVAL(0.45f));
    ClassDB::bind_method(D_METHOD("get_vertex_world_position", "index"), &LimbaClothMesh::get_vertex_world_position);

    ClassDB::bind_method(D_METHOD("get_last_step_ms"), &LimbaClothMesh::get_last_step_ms);
    ClassDB::bind_method(D_METHOD("get_last_grad_norm"), &LimbaClothMesh::get_last_grad_norm);
    ClassDB::bind_method(D_METHOD("get_last_stretch_pct"), &LimbaClothMesh::get_last_stretch_pct);
    ClassDB::bind_method(D_METHOD("get_step_count"), &LimbaClothMesh::get_step_count);
    ClassDB::bind_method(D_METHOD("get_num_vertices"), &LimbaClothMesh::get_num_vertices);

    ClassDB::bind_method(D_METHOD("set_grid_x", "v"), &LimbaClothMesh::set_grid_x);
    ClassDB::bind_method(D_METHOD("get_grid_x"), &LimbaClothMesh::get_grid_x);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "grid_x", PROPERTY_HINT_RANGE, "8,64,1"), "set_grid_x", "get_grid_x");

    ClassDB::bind_method(D_METHOD("set_grid_z", "v"), &LimbaClothMesh::set_grid_z);
    ClassDB::bind_method(D_METHOD("get_grid_z"), &LimbaClothMesh::get_grid_z);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "grid_z", PROPERTY_HINT_RANGE, "8,64,1"), "set_grid_z", "get_grid_z");

    ClassDB::bind_method(D_METHOD("set_cloth_width", "v"), &LimbaClothMesh::set_cloth_width);
    ClassDB::bind_method(D_METHOD("get_cloth_width"), &LimbaClothMesh::get_cloth_width);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "cloth_width", PROPERTY_HINT_RANGE, "0.5,5.0,0.05"), "set_cloth_width", "get_cloth_width");

    ClassDB::bind_method(D_METHOD("set_cloth_height", "v"), &LimbaClothMesh::set_cloth_height);
    ClassDB::bind_method(D_METHOD("get_cloth_height"), &LimbaClothMesh::get_cloth_height);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "cloth_height", PROPERTY_HINT_RANGE, "0.5,5.0,0.05"), "set_cloth_height", "get_cloth_height");

    ClassDB::bind_method(D_METHOD("set_total_mass", "v"), &LimbaClothMesh::set_total_mass);
    ClassDB::bind_method(D_METHOD("get_total_mass"), &LimbaClothMesh::get_total_mass);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "total_mass", PROPERTY_HINT_RANGE, "0.05,5.0,0.05"), "set_total_mass", "get_total_mass");

    ClassDB::bind_method(D_METHOD("set_base_stiffness", "v"), &LimbaClothMesh::set_base_stiffness);
    ClassDB::bind_method(D_METHOD("get_base_stiffness"), &LimbaClothMesh::get_base_stiffness);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "base_stiffness", PROPERTY_HINT_RANGE, "20.0,10000.0,10.0"), "set_base_stiffness", "get_base_stiffness");

    ClassDB::bind_method(D_METHOD("set_stiffness_contrast", "v"), &LimbaClothMesh::set_stiffness_contrast);
    ClassDB::bind_method(D_METHOD("get_stiffness_contrast"), &LimbaClothMesh::get_stiffness_contrast);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "stiffness_contrast", PROPERTY_HINT_RANGE, "1.0,1000.0,1.0"), "set_stiffness_contrast", "get_stiffness_contrast");

    ClassDB::bind_method(D_METHOD("set_solver_iterations", "v"), &LimbaClothMesh::set_solver_iterations);
    ClassDB::bind_method(D_METHOD("get_solver_iterations"), &LimbaClothMesh::get_solver_iterations);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "solver_iterations", PROPERTY_HINT_RANGE, "1,60,1"), "set_solver_iterations", "get_solver_iterations");

    ClassDB::bind_method(D_METHOD("set_substeps", "v"), &LimbaClothMesh::set_substeps);
    ClassDB::bind_method(D_METHOD("get_substeps"), &LimbaClothMesh::get_substeps);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "substeps", PROPERTY_HINT_RANGE, "1,6,1"), "set_substeps", "get_substeps");

    ClassDB::bind_method(D_METHOD("set_layout_mode", "v"), &LimbaClothMesh::set_layout_mode);
    ClassDB::bind_method(D_METHOD("get_layout_mode"), &LimbaClothMesh::get_layout_mode);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "layout_mode", PROPERTY_HINT_ENUM, "Horizontal Drape,Hanging Banner,Two-Corner Sail"), "set_layout_mode", "get_layout_mode");

    ClassDB::bind_method(D_METHOD("set_material_pattern", "v"), &LimbaClothMesh::set_material_pattern);
    ClassDB::bind_method(D_METHOD("get_material_pattern"), &LimbaClothMesh::get_material_pattern);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "material_pattern", PROPERTY_HINT_ENUM, "Gold Ring Canopy,Armored Crimson Banner,Copper-Ribbed Teal,Steel-Framed Linen"), "set_material_pattern", "get_material_pattern");

    ClassDB::bind_method(D_METHOD("set_layer_offset", "v"), &LimbaClothMesh::set_layer_offset);
    ClassDB::bind_method(D_METHOD("get_layer_offset"), &LimbaClothMesh::get_layer_offset);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "layer_offset", PROPERTY_HINT_RANGE, "0.0,0.5,0.005"), "set_layer_offset", "get_layer_offset");

    ClassDB::bind_method(D_METHOD("set_use_limba", "v"), &LimbaClothMesh::set_use_limba);
    ClassDB::bind_method(D_METHOD("get_use_limba"), &LimbaClothMesh::get_use_limba);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "use_limba"), "set_use_limba", "get_use_limba");

    ClassDB::bind_method(D_METHOD("set_sphere_center", "v"), &LimbaClothMesh::set_sphere_center);
    ClassDB::bind_method(D_METHOD("get_sphere_center"), &LimbaClothMesh::get_sphere_center);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "sphere_center"), "set_sphere_center", "get_sphere_center");

    ClassDB::bind_method(D_METHOD("set_sphere_radius", "v"), &LimbaClothMesh::set_sphere_radius);
    ClassDB::bind_method(D_METHOD("get_sphere_radius"), &LimbaClothMesh::get_sphere_radius);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "sphere_radius", PROPERTY_HINT_RANGE, "0.0,2.0,0.02"), "set_sphere_radius", "get_sphere_radius");

    ClassDB::bind_method(D_METHOD("set_wind_force", "v"), &LimbaClothMesh::set_wind_force);
    ClassDB::bind_method(D_METHOD("get_wind_force"), &LimbaClothMesh::get_wind_force);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "wind_force"), "set_wind_force", "get_wind_force");
}

void LimbaClothMesh::_ready() {
    build_cloth();
    set_physics_process(true);
}

void LimbaClothMesh::reset_cloth() {
    grab_vertex_ = -1;
    build_cloth();
}

void LimbaClothMesh::build_cloth() {
    const int32_t nx = grid_x_;
    const int32_t nz = grid_z_;
    num_verts_ = nx * nz;
    const size_t n = static_cast<size_t>(num_verts_);

    x_.assign(3u * n, 0.0f);
    x_prev_.assign(3u * n, 0.0f);
    x_tilde_.assign(3u * n, 0.0f);
    v_impulse_.assign(3u * n, 0.0f);
    vert_mass_.assign(n, total_mass_ / static_cast<float>(n));
    grad_.assign(3u * n, 0.0f);
    delta_.assign(3u * n, 0.0f);
    actual_delta_.assign(3u * n, 0.0f);
    pin_mask_.assign(n, 0);
    stiff_mask_.assign(n, 0);
    springs_.clear();
    tri_indices_.clear();

    const float dx = cloth_width_  / static_cast<float>(nx - 1);
    const float dz = cloth_height_ / static_cast<float>(nz - 1);

    mesh_uvs_.resize(num_verts_);
    mesh_colors_.resize(num_verts_);
    Vector2* uv_w  = mesh_uvs_.ptrw();
    Color*   col_w = mesh_colors_.ptrw();

    // Palette per material pattern: (soft_color, stiff_color)
    Color soft_col(0.18f, 0.48f, 0.84f);
    Color stiff_col(0.94f, 0.75f, 0.27f);
    if (material_pattern_ == 1) {
        soft_col  = Color(0.76f, 0.16f, 0.24f); // crimson silk
        stiff_col = Color(0.94f, 0.76f, 0.26f); // gilded gold trim
    } else if (material_pattern_ == 2) {
        soft_col  = Color(0.14f, 0.54f, 0.62f); // deep teal fabric
        stiff_col = Color(0.84f, 0.46f, 0.26f); // copper stiffening ribs
    } else if (material_pattern_ == 3) {
        soft_col  = Color(0.86f, 0.82f, 0.72f); // warm sail linen
        stiff_col = Color(0.24f, 0.29f, 0.36f); // dark steel frame rails
    }

    for (int32_t iz = 0; iz < nz; ++iz) {
        for (int32_t ix = 0; ix < nx; ++ix) {
            const int32_t v = iz * nx + ix;
            const float u = static_cast<float>(ix) / static_cast<float>(nx - 1);
            const float w = static_cast<float>(iz) / static_cast<float>(nz - 1);
            const float px = (u - 0.5f) * cloth_width_;
            const float pz = (w - 0.5f) * cloth_height_;

            if (layout_mode_ == 0) {
                // Horizontal drape sheet in XZ plane
                const float y_start = 1.55f + layer_offset_ * 3.5f + 0.008f * std::sin(px * 3.1f) * std::cos(pz * 2.7f);
                x_[3 * v + 0] = px;
                x_[3 * v + 1] = y_start;
                x_[3 * v + 2] = pz;
            } else {
                // Vertical hanging banner / sail in XY plane (top at y = 2.45)
                const float py = 2.45f - w * cloth_height_;
                const float ripple = 0.015f * std::sin(px * 3.5f) * std::cos(py * 2.4f);
                x_[3 * v + 0] = px;
                x_[3 * v + 1] = py;
                x_[3 * v + 2] = ripple;
            }

            uv_w[v] = Vector2(u, w);

            // Multi-material stiff pattern
            bool is_stiff = false;
            if (material_pattern_ == 0) {
                // Border + concentric stiffening ring
                const float r = std::sqrt(px * px + pz * pz);
                const bool border = (ix < 2 || ix >= nx - 2 || iz < 2 || iz >= nz - 2);
                const bool ring = std::abs(r - 0.26f * cloth_width_) < 0.035f * cloth_width_;
                is_stiff = border || ring;
            } else if (material_pattern_ == 1) {
                // Armored banner: outer gold border + heraldic cross crest
                const bool border = (ix < 2 || ix >= nx - 2 || iz < 2 || iz >= nz - 2);
                const float cx = std::abs(u - 0.5f);
                const float cy = std::abs(w - 0.44f);
                const bool crest = (cx < 0.06f && cy < 0.20f) || (cy < 0.06f && cx < 0.20f);
                is_stiff = border || crest;
            } else if (material_pattern_ == 2) {
                // Structural ribs (like a kite or layered awning)
                is_stiff = (ix % 6 == 0) || (iz == 0) || (iz == nz - 1);
            } else {
                // Steel-framed sail: stiff top, bottom, and vertical battens
                is_stiff = (iz < 2 || iz >= nz - 2 || ix < 2 || ix >= nx - 2 || std::abs(u - 0.5f) < 0.045f);
            }

            stiff_mask_[static_cast<size_t>(v)] = is_stiff ? 1 : 0;
            vert_mass_[static_cast<size_t>(v)]  = (total_mass_ / static_cast<float>(n)) * (is_stiff ? 1.6f : 1.0f);
            col_w[v] = is_stiff ? stiff_col : soft_col;

            // Pinning
            if (layout_mode_ == 1 && iz == 0) {
                // Top clasp pins (left 4, center 2, right 4)
                if (ix < 4 || ix >= nx - 4 || std::abs(ix - nx / 2) <= 1) {
                    pin_mask_[static_cast<size_t>(v)] = 1;
                }
            } else if (layout_mode_ == 2 && iz == 0) {
                // Two corner pins
                if (ix < 3 || ix >= nx - 3) {
                    pin_mask_[static_cast<size_t>(v)] = 1;
                }
            }
        }
    }
    x_prev_ = x_;

    auto edge_k = [&](int32_t a, int32_t b, uint8_t kind) -> float {
        const bool stiff = (stiff_mask_[static_cast<size_t>(a)] != 0) || (stiff_mask_[static_cast<size_t>(b)] != 0);
        float k = stiff ? (base_stiffness_ * stiffness_contrast_) : base_stiffness_;
        if (kind == 1) k *= 0.5f;
        if (kind == 2) k *= (stiff ? 0.04f : 0.018f);
        return k;
    };

    auto add_spring = [&](int32_t a, int32_t b, uint8_t kind) {
        const float rx = x_[3 * a + 0] - x_[3 * b + 0];
        const float ry = x_[3 * a + 1] - x_[3 * b + 1];
        const float rz = x_[3 * a + 2] - x_[3 * b + 2];
        const float L0 = std::sqrt(rx * rx + ry * ry + rz * rz);
        springs_.push_back(Spring{a, b, L0, edge_k(a, b, kind), kind});
    };

    // Full 8-connected graph (structural + both diagonal shear edges) prevents grid/checkerboard modes!
    std::vector<int32_t> graph_edges;
    graph_edges.reserve(static_cast<size_t>(n) * 8u);
    for (int32_t iz = 0; iz < nz; ++iz) {
        for (int32_t ix = 0; ix < nx; ++ix) {
            const int32_t v = iz * nx + ix;
            if (ix + 1 < nx) {
                add_spring(v, v + 1, 0);
                graph_edges.push_back(v); graph_edges.push_back(v + 1);
            }
            if (iz + 1 < nz) {
                add_spring(v, v + nx, 0);
                graph_edges.push_back(v); graph_edges.push_back(v + nx);
            }
            if (ix + 1 < nx && iz + 1 < nz) {
                add_spring(v, v + nx + 1, 1);
                add_spring(v + 1, v + nx, 1);
                graph_edges.push_back(v);     graph_edges.push_back(v + nx + 1);
                graph_edges.push_back(v + 1); graph_edges.push_back(v + nx);
                // Alternating quad triangulation avoids directional creasing bias
                if (((ix + iz) & 1) == 0) {
                    tri_indices_.push_back(v);     tri_indices_.push_back(v + 1);      tri_indices_.push_back(v + nx + 1);
                    tri_indices_.push_back(v);     tri_indices_.push_back(v + nx + 1); tri_indices_.push_back(v + nx);
                } else {
                    tri_indices_.push_back(v);     tri_indices_.push_back(v + 1);      tri_indices_.push_back(v + nx);
                    tri_indices_.push_back(v + 1); tri_indices_.push_back(v + nx + 1); tri_indices_.push_back(v + nx);
                }
            }
            if (ix + 2 < nx) add_spring(v, v + 2, 2);
            if (iz + 2 < nz) add_spring(v, v + 2 * nx, 2);
        }
    }

    LimbaConfig cfg = limba_default_config();
    cfg.max_step = 0.055f;
    auto opt = limba::Optimizer::from_edges(
        num_verts_,
        graph_edges.data(),
        static_cast<int32_t>(graph_edges.size() / 2u),
        pin_mask_.data(),
        &cfg
    );
    opt_ = std::make_unique<limba::Optimizer>(std::move(opt));

    mesh_verts_.resize(num_verts_);
    mesh_normals_.resize(num_verts_);
    mesh_indices_.resize(static_cast<int64_t>(tri_indices_.size()));
    int32_t* idx_w = mesh_indices_.ptrw();
    for (size_t i = 0; i < tri_indices_.size(); ++i) idx_w[i] = tri_indices_[i];

    array_mesh_.instantiate();
    set_mesh(array_mesh_);

    if (get_material_override().is_null()) {
        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_flag(BaseMaterial3D::FLAG_ALBEDO_FROM_VERTEX_COLOR, true);
        mat->set_roughness(0.48f);
        mat->set_metallic(0.08f);
        mat->set_cull_mode(BaseMaterial3D::CULL_DISABLED);
        set_material_override(mat);
    }

    step_count_ = 0;
    update_mesh_geometry();
}

void LimbaClothMesh::eval_gradient(float dt, Vector3 local_sphere, float local_floor_y) {
    const float inv_h2 = 1.0f / (dt * dt);
    const size_t n = static_cast<size_t>(num_verts_);

    for (size_t i = 0; i < n; ++i) {
        const float m_inv_h2 = vert_mass_[i] * inv_h2;
        grad_[3 * i + 0] = m_inv_h2 * (x_[3 * i + 0] - x_tilde_[3 * i + 0]);
        grad_[3 * i + 1] = m_inv_h2 * (x_[3 * i + 1] - x_tilde_[3 * i + 1]);
        grad_[3 * i + 2] = m_inv_h2 * (x_[3 * i + 2] - x_tilde_[3 * i + 2]);
    }

    for (const Spring& s : springs_) {
        const int32_t a = s.a;
        const int32_t b = s.b;
        const float dx = x_[3 * a + 0] - x_[3 * b + 0];
        const float dy = x_[3 * a + 1] - x_[3 * b + 1];
        const float dz = x_[3 * a + 2] - x_[3 * b + 2];
        const float dist = std::sqrt(dx * dx + dy * dy + dz * dz) + 1e-8f;
        const float coef = s.k * (dist - s.rest_len) / dist;
        const float fx = coef * dx;
        const float fy = coef * dy;
        const float fz = coef * dz;
        grad_[3 * a + 0] += fx; grad_[3 * a + 1] += fy; grad_[3 * a + 2] += fz;
        grad_[3 * b + 0] -= fx; grad_[3 * b + 1] -= fy; grad_[3 * b + 2] -= fz;
    }

    // Smooth mouse-grab spring
    if (grab_vertex_ >= 0 && grab_vertex_ < num_verts_ && !pin_mask_[static_cast<size_t>(grab_vertex_)]) {
        const int32_t gv = grab_vertex_;
        grad_[3 * gv + 0] += grab_stiffness_ * (x_[3 * gv + 0] - static_cast<float>(grab_target_local_.x));
        grad_[3 * gv + 1] += grab_stiffness_ * (x_[3 * gv + 1] - static_cast<float>(grab_target_local_.y));
        grad_[3 * gv + 2] += grab_stiffness_ * (x_[3 * gv + 2] - static_cast<float>(grab_target_local_.z));
    }

    // Smooth sphere + floor barrier with chord-sagitta skin clearance
    const float k_col = 22000.0f;
    const float skin = 0.042f + layer_offset_;
    const float r_pad = sphere_radius_ + skin;
    const float f_pad = local_floor_y + 0.020f + layer_offset_;
    const float cx = static_cast<float>(local_sphere.x);
    const float cy = static_cast<float>(local_sphere.y);
    const float cz = static_cast<float>(local_sphere.z);

    for (size_t i = 0; i < n; ++i) {
        if (pin_mask_[i]) {
            grad_[3 * i + 0] = grad_[3 * i + 1] = grad_[3 * i + 2] = 0.0f;
            continue;
        }
        if (sphere_radius_ > 0.0f) {
            const float dx = x_[3 * i + 0] - cx;
            const float dy = x_[3 * i + 1] - cy;
            const float dz = x_[3 * i + 2] - cz;
            const float d  = std::sqrt(dx * dx + dy * dy + dz * dz) + 1e-8f;
            if (d < r_pad) {
                const float pen = r_pad - d;
                const float sc = -k_col * pen / d;
                grad_[3 * i + 0] += sc * dx;
                grad_[3 * i + 1] += sc * dy;
                grad_[3 * i + 2] += sc * dz;
            }
        }
        if (x_[3 * i + 1] < f_pad) {
            const float pen = f_pad - x_[3 * i + 1];
            grad_[3 * i + 1] -= k_col * pen;
        }
    }
}

void LimbaClothMesh::step_simulation(float dt_frame) {
    if (!opt_ || num_verts_ <= 0) return;
    if (dt_frame <= 0.0f) dt_frame = 1.0f / 60.0f;
    dt_frame = std::min(dt_frame, 1.0f / 30.0f);

    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = static_cast<size_t>(num_verts_);
    const float dt = dt_frame / static_cast<float>(substeps_);

    // Transform world-space sphere & floor into this cloth's local frame
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    const Vector3 local_sphere  = inv_xform.xform(sphere_center_);
    const float   local_floor_y = static_cast<float>(inv_xform.xform(Vector3(0.0f, floor_y_, 0.0f)).y);
    const Vector3 local_wind    = inv_xform.basis.xform(wind_force_);

    const float hard_skin = 0.026f + layer_offset_;
    const float hard_r    = sphere_radius_ + hard_skin;
    const float hard_fl   = local_floor_y + 0.012f + layer_offset_;
    const float cx = static_cast<float>(local_sphere.x);
    const float cy = static_cast<float>(local_sphere.y);
    const float cz = static_cast<float>(local_sphere.z);

    const float max_k = base_stiffness_ * stiffness_contrast_;
    const float gd_lr = 0.25f / (max_k * 8.0f + (total_mass_ / static_cast<float>(n)) / (dt * dt) + 22000.0f);
    const int32_t iters_per_sub = std::max(4, solver_iterations_ / substeps_);
    const float sub_damp = std::pow(damping_, 1.0f / static_cast<float>(substeps_));

    for (int32_t sub = 0; sub < substeps_; ++sub) {
        const float t_phase = static_cast<float>(step_count_) * 0.05f + static_cast<float>(sub) * 0.025f;

        for (size_t i = 0; i < n; ++i) {
            if (pin_mask_[i]) {
                x_tilde_[3 * i + 0] = x_[3 * i + 0];
                x_tilde_[3 * i + 1] = x_[3 * i + 1];
                x_tilde_[3 * i + 2] = x_[3 * i + 2];
                v_impulse_[3 * i + 0] = v_impulse_[3 * i + 1] = v_impulse_[3 * i + 2] = 0.0f;
            } else {
                const float vx = (x_[3 * i + 0] - x_prev_[3 * i + 0]) * sub_damp + v_impulse_[3 * i + 0] * dt;
                const float vy = (x_[3 * i + 1] - x_prev_[3 * i + 1]) * sub_damp + v_impulse_[3 * i + 1] * dt;
                const float vz = (x_[3 * i + 2] - x_prev_[3 * i + 2]) * sub_damp + v_impulse_[3 * i + 2] * dt;
                v_impulse_[3 * i + 0] = v_impulse_[3 * i + 1] = v_impulse_[3 * i + 2] = 0.0f;

                // Subtle spatial flutter on wind so fabric ripples organically
                const float gust = 1.0f + 0.35f * std::sin(t_phase + x_[3 * i + 0] * 2.5f + x_[3 * i + 1] * 1.9f);
                const float ax = static_cast<float>(local_wind.x) * gust;
                const float ay = gravity_y_ + static_cast<float>(local_wind.y) * gust;
                const float az = static_cast<float>(local_wind.z) * gust;

                x_prev_[3 * i + 0] = x_[3 * i + 0];
                x_prev_[3 * i + 1] = x_[3 * i + 1];
                x_prev_[3 * i + 2] = x_[3 * i + 2];
                x_tilde_[3 * i + 0] = x_[3 * i + 0] + vx + ax * dt * dt;
                x_tilde_[3 * i + 1] = x_[3 * i + 1] + vy + ay * dt * dt;
                x_tilde_[3 * i + 2] = x_[3 * i + 2] + vz + az * dt * dt;

                x_[3 * i + 0] = x_tilde_[3 * i + 0];
                x_[3 * i + 1] = std::max(x_tilde_[3 * i + 1], hard_fl);
                x_[3 * i + 2] = x_tilde_[3 * i + 2];
            }
        }

        opt_->begin_step();
        for (int32_t it = 0; it < iters_per_sub; ++it) {
            eval_gradient(dt, local_sphere, local_floor_y);
            if (use_limba_) {
                opt_->iterate(grad_.data(), it > 0 ? actual_delta_.data() : nullptr, delta_.data());
            } else {
                for (size_t k = 0; k < 3u * n; ++k) delta_[k] = -gd_lr * grad_[k];
            }

            // Apply displacement + Displacement-Aware Sphere & Floor projection (prevents any grid poke-through!)
            for (size_t i = 0; i < n; ++i) {
                if (pin_mask_[i]) {
                    actual_delta_[3 * i + 0] = actual_delta_[3 * i + 1] = actual_delta_[3 * i + 2] = 0.0f;
                    continue;
                }
                const float ox = x_[3 * i + 0], oy = x_[3 * i + 1], oz = x_[3 * i + 2];
                float nx = ox + delta_[3 * i + 0];
                float ny = oy + delta_[3 * i + 1];
                float nz = oz + delta_[3 * i + 2];

                if (sphere_radius_ > 0.0f) {
                    const float rx = nx - cx, ry = ny - cy, rz = nz - cz;
                    const float d = std::sqrt(rx * rx + ry * ry + rz * rz) + 1e-8f;
                    if (d < hard_r) {
                        const float sc = hard_r / d;
                        nx = cx + rx * sc;
                        ny = cy + ry * sc;
                        nz = cz + rz * sc;
                    }
                }
                if (ny < hard_fl) ny = hard_fl;

                x_[3 * i + 0] = nx; x_[3 * i + 1] = ny; x_[3 * i + 2] = nz;
                actual_delta_[3 * i + 0] = nx - ox;
                actual_delta_[3 * i + 1] = ny - oy;
                actual_delta_[3 * i + 2] = nz - oz;
            }
        }
    }

    eval_gradient(dt, local_sphere, local_floor_y);
    double gn2 = 0.0;
    for (float v : grad_) gn2 += static_cast<double>(v) * static_cast<double>(v);
    last_grad_norm_ = std::sqrt(gn2);

    double str_sum = 0.0;
    int64_t str_cnt = 0;
    for (const Spring& s : springs_) {
        if (s.kind != 0) continue;
        const float dx = x_[3 * s.a] - x_[3 * s.b];
        const float dy = x_[3 * s.a + 1] - x_[3 * s.b + 1];
        const float dz = x_[3 * s.a + 2] - x_[3 * s.b + 2];
        const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        str_sum += std::abs(dist - s.rest_len) / std::max(s.rest_len, 1e-6f);
        ++str_cnt;
    }
    last_stretch_pct_ = (str_cnt > 0) ? (100.0 * str_sum / static_cast<double>(str_cnt)) : 0.0;

    const auto t1 = std::chrono::steady_clock::now();
    last_step_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++step_count_;

    update_mesh_geometry();
}

void LimbaClothMesh::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint()) return;
    step_simulation(static_cast<float>(delta));
}

int32_t LimbaClothMesh::grab_nearest_vertex(Vector3 ray_origin_world, Vector3 ray_dir_world, float max_dist) {
    if (num_verts_ <= 0) return -1;
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    const Vector3 ro = inv_xform.xform(ray_origin_world);
    const Vector3 rd = inv_xform.basis.xform(ray_dir_world).normalized();

    int32_t best_idx = -1;
    float best_d2 = max_dist * max_dist;
    for (int32_t i = 0; i < num_verts_; ++i) {
        if (pin_mask_[static_cast<size_t>(i)]) continue;
        const Vector3 p(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
        const Vector3 ap = p - ro;
        const float t = ap.dot(rd);
        if (t < 0.0f) continue;
        const Vector3 closest = ro + rd * t;
        const float d2 = (p - closest).length_squared();
        if (d2 < best_d2) {
            best_d2 = d2;
            best_idx = i;
        }
    }
    if (best_idx >= 0) {
        grab_vertex_ = best_idx;
        grab_target_local_ = Vector3(x_[3 * best_idx + 0], x_[3 * best_idx + 1], x_[3 * best_idx + 2]);
    }
    return best_idx;
}

void LimbaClothMesh::update_grab_target(Vector3 target_world) {
    if (grab_vertex_ < 0) return;
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    grab_target_local_ = inv_xform.xform(target_world);
}

void LimbaClothMesh::release_grab() {
    grab_vertex_ = -1;
}

bool LimbaClothMesh::apply_world_impulse(Vector3 hit_world, Vector3 impulse_world, float radius) {
    if (num_verts_ <= 0 || radius <= 0.0f) return false;
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    const Vector3 hit_l = inv_xform.xform(hit_world);
    const Vector3 imp_l = inv_xform.basis.xform(impulse_world);
    const float inv_2r2 = 1.0f / (2.0f * radius * radius);

    bool touched = false;
    for (int32_t i = 0; i < num_verts_; ++i) {
        if (pin_mask_[static_cast<size_t>(i)]) continue;
        const float dx = x_[3 * i + 0] - static_cast<float>(hit_l.x);
        const float dy = x_[3 * i + 1] - static_cast<float>(hit_l.y);
        const float dz = x_[3 * i + 2] - static_cast<float>(hit_l.z);
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < radius * radius * 2.5f) {
            const float w = std::exp(-d2 * inv_2r2);
            v_impulse_[3 * i + 0] += static_cast<float>(imp_l.x) * w;
            v_impulse_[3 * i + 1] += static_cast<float>(imp_l.y) * w;
            v_impulse_[3 * i + 2] += static_cast<float>(imp_l.z) * w;
            touched = true;
        }
    }
    return touched;
}

Vector3 LimbaClothMesh::get_vertex_world_position(int32_t index) const {
    if (index < 0 || index >= num_verts_) return Vector3();
    const Vector3 p(x_[3 * index + 0], x_[3 * index + 1], x_[3 * index + 2]);
    return is_inside_tree() ? get_global_transform().xform(p) : p;
}

void LimbaClothMesh::update_mesh_geometry() {
    Vector3* vw = mesh_verts_.ptrw();
    Vector3* nw = mesh_normals_.ptrw();
    for (int32_t i = 0; i < num_verts_; ++i) {
        vw[i] = Vector3(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
        nw[i] = Vector3(0.0f, 0.0f, 0.0f);
    }

    for (size_t t = 0; t + 2 < tri_indices_.size(); t += 3) {
        const int32_t a = tri_indices_[t];
        const int32_t b = tri_indices_[t + 1];
        const int32_t c = tri_indices_[t + 2];
        const Vector3 n = (vw[c] - vw[a]).cross(vw[b] - vw[a]);
        nw[a] += n; nw[b] += n; nw[c] += n;
    }
    for (int32_t i = 0; i < num_verts_; ++i) {
        const float len = nw[i].length();
        nw[i] = (len > 1e-8f) ? (nw[i] / len) : Vector3(0.0f, 1.0f, 0.0f);
    }

    Array arrays;
    arrays.resize(Mesh::ARRAY_MAX);
    arrays[Mesh::ARRAY_VERTEX] = mesh_verts_;
    arrays[Mesh::ARRAY_NORMAL] = mesh_normals_;
    arrays[Mesh::ARRAY_TEX_UV] = mesh_uvs_;
    arrays[Mesh::ARRAY_COLOR]  = mesh_colors_;
    arrays[Mesh::ARRAY_INDEX]  = mesh_indices_;

    array_mesh_->clear_surfaces();
    array_mesh_->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);
}
