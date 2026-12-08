/*
 * Limba Godot 4 GDExtension — Real-Time Variational Cloth Demo Implementation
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
    ClassDB::bind_method(D_METHOD("get_last_step_ms"), &LimbaClothMesh::get_last_step_ms);
    ClassDB::bind_method(D_METHOD("get_last_grad_norm"), &LimbaClothMesh::get_last_grad_norm);
    ClassDB::bind_method(D_METHOD("get_step_count"), &LimbaClothMesh::get_step_count);
    ClassDB::bind_method(D_METHOD("get_num_vertices"), &LimbaClothMesh::get_num_vertices);

    ClassDB::bind_method(D_METHOD("set_grid_x", "v"), &LimbaClothMesh::set_grid_x);
    ClassDB::bind_method(D_METHOD("get_grid_x"), &LimbaClothMesh::get_grid_x);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "grid_x", PROPERTY_HINT_RANGE, "8,80,1"), "set_grid_x", "get_grid_x");

    ClassDB::bind_method(D_METHOD("set_grid_z", "v"), &LimbaClothMesh::set_grid_z);
    ClassDB::bind_method(D_METHOD("get_grid_z"), &LimbaClothMesh::get_grid_z);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "grid_z", PROPERTY_HINT_RANGE, "8,80,1"), "set_grid_z", "get_grid_z");

    ClassDB::bind_method(D_METHOD("set_cloth_size", "v"), &LimbaClothMesh::set_cloth_size);
    ClassDB::bind_method(D_METHOD("get_cloth_size"), &LimbaClothMesh::get_cloth_size);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "cloth_size", PROPERTY_HINT_RANGE, "0.5,6.0,0.1"), "set_cloth_size", "get_cloth_size");

    ClassDB::bind_method(D_METHOD("set_base_stiffness", "v"), &LimbaClothMesh::set_base_stiffness);
    ClassDB::bind_method(D_METHOD("get_base_stiffness"), &LimbaClothMesh::get_base_stiffness);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "base_stiffness", PROPERTY_HINT_RANGE, "10.0,10000.0,10.0"), "set_base_stiffness", "get_base_stiffness");

    ClassDB::bind_method(D_METHOD("set_stiffness_contrast", "v"), &LimbaClothMesh::set_stiffness_contrast);
    ClassDB::bind_method(D_METHOD("get_stiffness_contrast"), &LimbaClothMesh::get_stiffness_contrast);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "stiffness_contrast", PROPERTY_HINT_RANGE, "1.0,1000.0,1.0"), "set_stiffness_contrast", "get_stiffness_contrast");

    ClassDB::bind_method(D_METHOD("set_solver_iterations", "v"), &LimbaClothMesh::set_solver_iterations);
    ClassDB::bind_method(D_METHOD("get_solver_iterations"), &LimbaClothMesh::get_solver_iterations);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "solver_iterations", PROPERTY_HINT_RANGE, "1,60,1"), "set_solver_iterations", "get_solver_iterations");

    ClassDB::bind_method(D_METHOD("set_pin_mode", "v"), &LimbaClothMesh::set_pin_mode);
    ClassDB::bind_method(D_METHOD("get_pin_mode"), &LimbaClothMesh::get_pin_mode);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "pin_mode", PROPERTY_HINT_ENUM, "Two Corners,Top Edge,Free Sphere Drape"), "set_pin_mode", "get_pin_mode");

    ClassDB::bind_method(D_METHOD("set_use_limba", "v"), &LimbaClothMesh::set_use_limba);
    ClassDB::bind_method(D_METHOD("get_use_limba"), &LimbaClothMesh::get_use_limba);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "use_limba"), "set_use_limba", "get_use_limba");

    ClassDB::bind_method(D_METHOD("set_sphere_center", "v"), &LimbaClothMesh::set_sphere_center);
    ClassDB::bind_method(D_METHOD("get_sphere_center"), &LimbaClothMesh::get_sphere_center);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "sphere_center"), "set_sphere_center", "get_sphere_center");

    ClassDB::bind_method(D_METHOD("set_sphere_radius", "v"), &LimbaClothMesh::set_sphere_radius);
    ClassDB::bind_method(D_METHOD("get_sphere_radius"), &LimbaClothMesh::get_sphere_radius);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "sphere_radius", PROPERTY_HINT_RANGE, "0.0,2.0,0.02"), "set_sphere_radius", "get_sphere_radius");
}

void LimbaClothMesh::_ready() {
    build_cloth();
    set_physics_process(true);
}

void LimbaClothMesh::reset_cloth() {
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
    grad_.assign(3u * n, 0.0f);
    delta_.assign(3u * n, 0.0f);
    actual_delta_.assign(3u * n, 0.0f);
    pin_mask_.assign(n, 0);
    springs_.clear();
    tri_indices_.clear();

    const float dx = cloth_size_ / static_cast<float>(nx - 1);
    const float dz = cloth_size_ / static_cast<float>(nz - 1);
    const float start_y = (pin_mode_ == 2) ? (sphere_center_.y + sphere_radius_ + 0.55f) : 2.3f;

    mesh_uvs_.resize(num_verts_);
    Vector2* uv_w = mesh_uvs_.ptrw();

    for (int32_t iz = 0; iz < nz; ++iz) {
        for (int32_t ix = 0; ix < nx; ++ix) {
            const int32_t v = iz * nx + ix;
            const float px = (static_cast<float>(ix) - 0.5f * static_cast<float>(nx - 1)) * dx;
            const float pz = (static_cast<float>(iz) - 0.5f * static_cast<float>(nz - 1)) * dz;
            // Small deterministic ripple breaks exact planar symmetry on free drop
            const float ripple = 0.004f * std::sin(px * 3.1f) * std::cos(pz * 2.7f);
            x_[3 * v + 0] = px;
            x_[3 * v + 1] = start_y + ripple;
            x_[3 * v + 2] = pz;
            uv_w[v] = Vector2(static_cast<float>(ix) / static_cast<float>(nx - 1),
                              static_cast<float>(iz) / static_cast<float>(nz - 1));

            if (pin_mode_ == 0 && iz == 0 && (ix == 0 || ix == nx - 1)) {
                pin_mask_[static_cast<size_t>(v)] = 1;
            } else if (pin_mode_ == 1 && iz == 0) {
                pin_mask_[static_cast<size_t>(v)] = 1;
            }
        }
    }
    x_prev_ = x_;

    auto stripe_stiffness = [&](int32_t ix) -> float {
        // Alternating stiff / soft stripes to showcase Limba's heterogeneous-stiffness resilience
        const int32_t band = (ix * 4) / nx;
        return (band % 2 == 0) ? base_stiffness_ : (base_stiffness_ * stiffness_contrast_);
    };

    auto add_spring = [&](int32_t a, int32_t b, float k) {
        const float rx = x_[3 * a + 0] - x_[3 * b + 0];
        const float ry = x_[3 * a + 1] - x_[3 * b + 1];
        const float rz = x_[3 * a + 2] - x_[3 * b + 2];
        const float L0 = std::sqrt(rx * rx + ry * ry + rz * rz);
        springs_.push_back(Spring{a, b, L0, k});
    };

    std::vector<int32_t> graph_edges;
    for (int32_t iz = 0; iz < nz; ++iz) {
        for (int32_t ix = 0; ix < nx; ++ix) {
            const int32_t v = iz * nx + ix;
            const float k_loc = stripe_stiffness(ix);
            if (ix + 1 < nx) {
                add_spring(v, v + 1, k_loc);
                graph_edges.push_back(v); graph_edges.push_back(v + 1);
            }
            if (iz + 1 < nz) {
                add_spring(v, v + nx, k_loc);
                graph_edges.push_back(v); graph_edges.push_back(v + nx);
            }
            if (ix + 1 < nx && iz + 1 < nz) {
                add_spring(v, v + nx + 1, 0.5f * k_loc);
                add_spring(v + 1, v + nx, 0.5f * k_loc);
                tri_indices_.push_back(v);
                tri_indices_.push_back(v + 1);
                tri_indices_.push_back(v + nx + 1);
                tri_indices_.push_back(v);
                tri_indices_.push_back(v + nx + 1);
                tri_indices_.push_back(v + nx);
            }
            if (ix + 2 < nx) add_spring(v, v + 2, bend_ratio_ * k_loc);
            if (iz + 2 < nz) add_spring(v, v + 2 * nx, bend_ratio_ * k_loc);
        }
    }

    LimbaConfig cfg = limba_default_config();
    cfg.max_step = 0.08f;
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
        mat->set_albedo(Color(0.20f, 0.52f, 0.85f));
        mat->set_roughness(0.55f);
        mat->set_cull_mode(BaseMaterial3D::CULL_DISABLED);
        set_material_override(mat);
    }

    step_count_ = 0;
    update_mesh_geometry();
}

void LimbaClothMesh::eval_gradient(float dt) {
    const float inv_h2 = 1.0f / (dt * dt);
    const float m_inv_h2 = vertex_mass_ * inv_h2;
    const size_t n = static_cast<size_t>(num_verts_);

    // Inertial term: (m / h^2) * (x - x_tilde)
    for (size_t i = 0; i < n; ++i) {
        grad_[3 * i + 0] = m_inv_h2 * (x_[3 * i + 0] - x_tilde_[3 * i + 0]);
        grad_[3 * i + 1] = m_inv_h2 * (x_[3 * i + 1] - x_tilde_[3 * i + 1]);
        grad_[3 * i + 2] = m_inv_h2 * (x_[3 * i + 2] - x_tilde_[3 * i + 2]);
    }

    // Hookean spring elastic energy gradient: k * (||d|| - L0) * (d / ||d||)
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

    // Smooth quadratic penalty barrier for sphere & floor collision
    const float k_col = 25000.0f;
    const float r_pad = sphere_radius_ + 0.025f;
    const float cx = static_cast<float>(sphere_center_.x);
    const float cy = static_cast<float>(sphere_center_.y);
    const float cz = static_cast<float>(sphere_center_.z);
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
        if (x_[3 * i + 1] < floor_y_ + 0.015f) {
            const float pen = (floor_y_ + 0.015f) - x_[3 * i + 1];
            grad_[3 * i + 1] -= k_col * pen;
        }
    }
}

void LimbaClothMesh::step_simulation(float dt) {
    if (!opt_ || num_verts_ <= 0) return;
    if (dt <= 0.0f) dt = 1.0f / 60.0f;
    dt = std::min(dt, 1.0f / 30.0f);

    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = static_cast<size_t>(num_verts_);

    // Inertial prediction x_tilde = x + damp * (x - x_prev) + dt^2 * g
    for (size_t i = 0; i < n; ++i) {
        if (pin_mask_[i]) {
            x_tilde_[3 * i + 0] = x_[3 * i + 0];
            x_tilde_[3 * i + 1] = x_[3 * i + 1];
            x_tilde_[3 * i + 2] = x_[3 * i + 2];
        } else {
            const float vx = (x_[3 * i + 0] - x_prev_[3 * i + 0]) * damping_;
            const float vy = (x_[3 * i + 1] - x_prev_[3 * i + 1]) * damping_;
            const float vz = (x_[3 * i + 2] - x_prev_[3 * i + 2]) * damping_;
            x_prev_[3 * i + 0] = x_[3 * i + 0];
            x_prev_[3 * i + 1] = x_[3 * i + 1];
            x_prev_[3 * i + 2] = x_[3 * i + 2];
            x_tilde_[3 * i + 0] = x_[3 * i + 0] + vx;
            x_tilde_[3 * i + 1] = x_[3 * i + 1] + vy + gravity_y_ * dt * dt;
            x_tilde_[3 * i + 2] = x_[3 * i + 2] + vz;
            // Warm-start x at x_tilde (clamped out of sphere/floor)
            x_[3 * i + 0] = x_tilde_[3 * i + 0];
            x_[3 * i + 1] = std::max(x_tilde_[3 * i + 1], floor_y_ + 0.015f);
            x_[3 * i + 2] = x_tilde_[3 * i + 2];
        }
    }

    opt_->begin_step();
    const float max_k = base_stiffness_ * stiffness_contrast_;
    const float gd_lr = 0.25f / (max_k * 8.0f + vertex_mass_ / (dt * dt) + 25000.0f);

    for (int32_t it = 0; it < solver_iterations_; ++it) {
        eval_gradient(dt);
        if (use_limba_) {
            opt_->iterate(grad_.data(), it > 0 ? actual_delta_.data() : nullptr, delta_.data());
        } else {
            for (size_t k = 0; k < 3u * n; ++k) delta_[k] = -gd_lr * grad_[k];
        }

        // Apply step & simple displacement-aware projection against floor
        for (size_t i = 0; i < n; ++i) {
            if (pin_mask_[i]) {
                actual_delta_[3 * i + 0] = actual_delta_[3 * i + 1] = actual_delta_[3 * i + 2] = 0.0f;
                continue;
            }
            const float ox = x_[3 * i + 0], oy = x_[3 * i + 1], oz = x_[3 * i + 2];
            const float nx = ox + delta_[3 * i + 0];
            const float ny = std::max(oy + delta_[3 * i + 1], floor_y_ + 0.005f);
            const float nz = oz + delta_[3 * i + 2];
            x_[3 * i + 0] = nx; x_[3 * i + 1] = ny; x_[3 * i + 2] = nz;
            actual_delta_[3 * i + 0] = nx - ox;
            actual_delta_[3 * i + 1] = ny - oy;
            actual_delta_[3 * i + 2] = nz - oz;
        }
    }

    eval_gradient(dt);
    double gn2 = 0.0;
    for (float v : grad_) gn2 += static_cast<double>(v) * static_cast<double>(v);
    last_grad_norm_ = std::sqrt(gn2);

    const auto t1 = std::chrono::steady_clock::now();
    last_step_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++step_count_;

    update_mesh_geometry();
}

void LimbaClothMesh::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint()) return;
    step_simulation(static_cast<float>(delta));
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
    arrays[Mesh::ARRAY_INDEX]  = mesh_indices_;

    array_mesh_->clear_surfaces();
    array_mesh_->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);
}
