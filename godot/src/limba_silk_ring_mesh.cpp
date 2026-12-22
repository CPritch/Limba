/*
 * Limba Godot 4 GDExtension — Emerald Silk Through a 24k Gold Ring
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 */
#include "limba_silk_ring_mesh.h"

#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/core/class_db.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>

using namespace godot;

namespace {

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

} // namespace

void LimbaSilkRingMesh::_bind_methods() {
    ClassDB::bind_method(D_METHOD("reset_silk"), &LimbaSilkRingMesh::reset_silk);
    ClassDB::bind_method(D_METHOD("trigger_pull"), &LimbaSilkRingMesh::trigger_pull);
    ClassDB::bind_method(D_METHOD("is_pulling"), &LimbaSilkRingMesh::is_pulling);
    ClassDB::bind_method(D_METHOD("step_simulation", "dt"), &LimbaSilkRingMesh::step_simulation);

    ClassDB::bind_method(D_METHOD("grab_nearest_vertex", "ray_origin_world", "ray_dir_world", "max_dist"),
                         &LimbaSilkRingMesh::grab_nearest_vertex, DEFVAL(0.36f));
    ClassDB::bind_method(D_METHOD("update_grab_target", "target_world"), &LimbaSilkRingMesh::update_grab_target);
    ClassDB::bind_method(D_METHOD("release_grab"), &LimbaSilkRingMesh::release_grab);
    ClassDB::bind_method(D_METHOD("get_vertex_world_position", "index"), &LimbaSilkRingMesh::get_vertex_world_position);

    ClassDB::bind_method(D_METHOD("get_last_step_ms"), &LimbaSilkRingMesh::get_last_step_ms);
    ClassDB::bind_method(D_METHOD("get_num_vertices"), &LimbaSilkRingMesh::get_num_vertices);
}

void LimbaSilkRingMesh::_ready() {
    build_silk();
    set_physics_process(true);
}

void LimbaSilkRingMesh::reset_silk() {
    grab_vertex_ = -1;
    grab_cluster_.clear();
    auto_pulling_ = false;
    pull_phase_ = 0.0f;
    build_silk();
}

void LimbaSilkRingMesh::trigger_pull() {
    grab_vertex_ = -1;
    grab_cluster_.clear();
    if (pull_phase_ > 0.85f) {
        build_silk();
    }
    auto_pulling_ = true;
}

void LimbaSilkRingMesh::build_silk() {
    const int32_t N = grid_n_;
    num_verts_ = N * N;
    const size_t n = static_cast<size_t>(num_verts_);

    x_.assign(3u * n, 0.0f);
    x_prev_.assign(3u * n, 0.0f);
    x_tilde_.assign(3u * n, 0.0f);
    v_.assign(3u * n, 0.0f);
    vert_mass_.assign(n, total_mass_ / static_cast<float>(n));
    vert_strain_vis_.assign(n, 0.0f);
    pin_mask_.assign(n, 0);
    grad_.assign(3u * n, 0.0f);
    delta_.assign(3u * n, 0.0f);
    prev_delta_.assign(3u * n, 0.0f);
    springs_.clear();
    tris_.clear();

    mesh_uvs_.resize(num_verts_);
    Vector2* uw = mesh_uvs_.ptrw();

    // Diamond-oriented charmeuse silk poised cleanly on the -X side of the 24k gold ring,
    // with its leading corner (N-1, N-1) threaded right to the ring's mouth!
    lead_vertex_ = (N - 1) * N + (N - 1);

    for (int32_t iz = 0; iz < N; ++iz) {
        const float w = static_cast<float>(iz) / static_cast<float>(N - 1);
        for (int32_t ix = 0; ix < N; ++ix) {
            const float u = static_cast<float>(ix) / static_cast<float>(N - 1);
            const int32_t vi = iz * N + ix;
            // Rotate square 45 deg so corner (1, 1) points directly into the gold ring (+X)!
            const float diag = 0.5f * (u + w);       // 0 at rear corner, 1 at lead corner
            const float lat  = (u - w) * 0.5f;       // -0.5..+0.5 across width
            const float px = -0.14f - (1.0f - diag) * (silk_size_ * 0.92f);
            const float py = ring_y_ - (1.0f - diag) * 0.24f + 0.06f * std::sin(lat * 4.0f);
            const float pz = lat * (silk_size_ * 0.96f);
            x_[3 * vi + 0] = px;
            x_[3 * vi + 1] = py;
            x_[3 * vi + 2] = pz;
            uw[vi] = Vector2(u, w);
        }
    }
    x_prev_ = x_;

    auto add_sp = [&](int32_t a, int32_t b, uint8_t kind) {
        const float du = (static_cast<float>(b % N) - static_cast<float>(a % N)) * (silk_size_ / static_cast<float>(N - 1));
        const float dw = (static_cast<float>(b / N) - static_cast<float>(a / N)) * (silk_size_ / static_cast<float>(N - 1));
        const float L0 = std::sqrt(du * du + dw * dw);
        float k = stiffness_;
        if (kind == 1) k *= 0.40f;
        if (kind == 2) k *= 0.008f; // Ultra-supple fluid charmeuse silk bending!
        springs_.push_back(Spring{a, b, L0, k, kind});
    };

    std::vector<int32_t> graph_edges;
    graph_edges.reserve(n * 8u);
    for (int32_t iz = 0; iz < N; ++iz) {
        for (int32_t ix = 0; ix < N; ++ix) {
            const int32_t v = iz * N + ix;
            if (ix + 1 < N) { add_sp(v, v + 1, 0); graph_edges.push_back(v); graph_edges.push_back(v + 1); }
            if (iz + 1 < N) { add_sp(v, v + N, 0); graph_edges.push_back(v); graph_edges.push_back(v + N); }
            if (ix + 1 < N && iz + 1 < N) {
                add_sp(v, v + N + 1, 1);
                add_sp(v + 1, v + N, 1);
                graph_edges.push_back(v);     graph_edges.push_back(v + N + 1);
                graph_edges.push_back(v + 1); graph_edges.push_back(v + N);
                if (((ix + iz) & 1) == 0) {
                    tris_.push_back(v); tris_.push_back(v + N + 1); tris_.push_back(v + 1);
                    tris_.push_back(v); tris_.push_back(v + N);     tris_.push_back(v + N + 1);
                } else {
                    tris_.push_back(v);     tris_.push_back(v + N);     tris_.push_back(v + 1);
                    tris_.push_back(v + 1); tris_.push_back(v + N);     tris_.push_back(v + N + 1);
                }
            }
            if (ix + 2 < N) add_sp(v, v + 2, 2);
            if (iz + 2 < N) add_sp(v, v + 2 * N, 2);
        }
    }

    const float dt_nom = (1.0f / 60.0f) / static_cast<float>(substeps_);
    LimbaConfig cfg = limba_substep_config(dt_nom);
    cfg.max_step = 0.042f;
    auto opt = limba::Optimizer::from_edges(num_verts_, graph_edges.data(), static_cast<int32_t>(graph_edges.size() / 2u), pin_mask_.data(), &cfg);
    opt_ = std::make_unique<limba::Optimizer>(std::move(opt));

    // Gently start the initial showcase pull so visitors see the emerald silk cinching through the 24k gold ring!
    auto_pulling_ = true;
    pull_phase_ = 0.0f;

    array_mesh_.instantiate();
    set_mesh(array_mesh_);
    if (get_material_override().is_null()) {
        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_albedo(Color(0.04f, 0.56f, 0.36f));
        mat->set_roughness(0.28f);
        mat->set_cull_mode(BaseMaterial3D::CULL_DISABLED);
        set_material_override(mat);
    }

    step_count_ = 0;
    update_mesh_geometry();
}

void LimbaSilkRingMesh::eval_gradient(float dt) {
    const size_t n = static_cast<size_t>(num_verts_);
    const float inv_h2 = 1.0f / (dt * dt);
    const float inv_dt = 1.0f / dt;

    for (size_t i = 0; i < n; ++i) {
        const float m_inv_h2 = vert_mass_[i] * inv_h2;
        grad_[3 * i + 0] = m_inv_h2 * (x_[3 * i + 0] - x_tilde_[3 * i + 0]);
        grad_[3 * i + 1] = m_inv_h2 * (x_[3 * i + 1] - x_tilde_[3 * i + 1]);
        grad_[3 * i + 2] = m_inv_h2 * (x_[3 * i + 2] - x_tilde_[3 * i + 2]);
        vert_strain_vis_[i] = 0.0f;
    }

    for (const auto& s : springs_) {
        const float dx = x_[3 * s.a + 0] - x_[3 * s.b + 0];
        const float dy = x_[3 * s.a + 1] - x_[3 * s.b + 1];
        const float dz = x_[3 * s.a + 2] - x_[3 * s.b + 2];
        const float dist = std::sqrt(dx * dx + dy * dy + dz * dz) + 1e-8f;
        const float coef = s.k * (dist - s.rest_len) / dist;
        const float fx = coef * dx, fy = coef * dy, fz = coef * dz;
        grad_[3 * s.a + 0] += fx; grad_[3 * s.a + 1] += fy; grad_[3 * s.a + 2] += fz;
        grad_[3 * s.b + 0] -= fx; grad_[3 * s.b + 1] -= fy; grad_[3 * s.b + 2] -= fz;

        if (s.kind == 0) {
            const float st = clampf(std::abs(dist - s.rest_len) / std::max(s.rest_len, 1e-4f) * 8.0f, 0.0f, 1.0f);
            if (st > vert_strain_vis_[s.a]) vert_strain_vis_[s.a] = st;
            if (st > vert_strain_vis_[s.b]) vert_strain_vis_[s.b] = st;
        }
    }

    // Normal aerodynamic air drag makes light charmeuse silk float & bloom gracefully on exit!
    constexpr float aero = 0.85f;
    for (size_t ti = 0; ti + 2 < tris_.size(); ti += 3) {
        const int32_t i0 = tris_[ti], i1 = tris_[ti + 1], i2 = tris_[ti + 2];
        const float ax = x_[3 * i0 + 0], ay = x_[3 * i0 + 1], az = x_[3 * i0 + 2];
        const float bx = x_[3 * i1 + 0], by = x_[3 * i1 + 1], bz = x_[3 * i1 + 2];
        const float cx = x_[3 * i2 + 0], cy = x_[3 * i2 + 1], cz = x_[3 * i2 + 2];
        const float abx = bx - ax, aby = by - ay, abz = bz - az;
        const float acx = cx - ax, acy = cy - ay, acz = cz - az;
        const float nx = 0.5f * (aby * acz - abz * acy);
        const float ny = 0.5f * (abz * acx - abx * acz);
        const float nz = 0.5f * (abx * acy - aby * acx);
        const float area = std::sqrt(nx * nx + ny * ny + nz * nz + 1e-14f);
        const float inv_a = 1.0f / area;
        const float unx = nx * inv_a, uny = ny * inv_a, unz = nz * inv_a;
        const float vx = ((ax - x_prev_[3 * i0 + 0]) + (bx - x_prev_[3 * i1 + 0]) + (cx - x_prev_[3 * i2 + 0])) * (inv_dt / 3.0f);
        const float vy = ((ay - x_prev_[3 * i0 + 1]) + (by - x_prev_[3 * i1 + 1]) + (cy - x_prev_[3 * i2 + 1])) * (inv_dt / 3.0f);
        const float vz = ((az - x_prev_[3 * i0 + 2]) + (bz - x_prev_[3 * i1 + 2]) + (cz - x_prev_[3 * i2 + 2])) * (inv_dt / 3.0f);
        const float vn = vx * unx + vy * uny + vz * unz;
        const float dm = (aero / 3.0f) * area * vn * (0.65f + 0.35f * std::abs(vn));
        const float gx = dm * unx, gy = dm * uny, gz = dm * unz;
        grad_[3 * i0 + 0] += gx; grad_[3 * i0 + 1] += gy; grad_[3 * i0 + 2] += gz;
        grad_[3 * i1 + 0] += gx; grad_[3 * i1 + 1] += gy; grad_[3 * i1 + 2] += gz;
        grad_[3 * i2 + 0] += gx; grad_[3 * i2 + 1] += gy; grad_[3 * i2 + 2] += gz;
    }

    // Automated lead-corner guide spring smoothly draws silk right through center of the 24k gold ring!
    if (auto_pulling_ && pull_phase_ < 1.0f) {
        const float tx = -0.14f + pull_phase_ * 1.62f;
        const float ty = ring_y_ + 0.04f * std::sin(pull_phase_ * 3.14159f);
        const float tz = 0.0f;
        const float k_pull = 95.0f;
        const int32_t lv = lead_vertex_;
        grad_[3 * lv + 0] += k_pull * (x_[3 * lv + 0] - tx);
        grad_[3 * lv + 1] += k_pull * (x_[3 * lv + 1] - ty);
        grad_[3 * lv + 2] += k_pull * (x_[3 * lv + 2] - tz);
        // Gentle hold on neighbor corners so the lead tip threads smoothly without bunching
        if (lv - 1 >= 0) {
            grad_[3 * (lv - 1) + 0] += 35.0f * (x_[3 * (lv - 1) + 0] - (tx - 0.03f));
            grad_[3 * (lv - 1) + 1] += 35.0f * (x_[3 * (lv - 1) + 1] - ty);
            grad_[3 * (lv - 1) + 2] += 35.0f * (x_[3 * (lv - 1) + 2] - tz);
        }
    }

    if (grab_vertex_ >= 0 && !grab_cluster_.empty()) {
        for (const auto& gw : grab_cluster_) {
            if (gw.vid < 0 || gw.vid >= num_verts_) continue;
            const float kg = grab_stiffness_ * gw.w;
            grad_[3 * gw.vid + 0] += kg * (x_[3 * gw.vid + 0] - static_cast<float>(grab_target_local_.x + gw.offset.x));
            grad_[3 * gw.vid + 1] += kg * (x_[3 * gw.vid + 1] - static_cast<float>(grab_target_local_.y + gw.offset.y));
            grad_[3 * gw.vid + 2] += kg * (x_[3 * gw.vid + 2] - static_cast<float>(grab_target_local_.z + gw.offset.z));
        }
    }

    // Exact 24k Gold Torus Ring SDF contact (axis = X, lies in YZ plane at center (0, ring_y_, 0)) + floor!
    constexpr float k_ring = 4200.0f;
    const float r_pad = ring_tube_r_ + 0.022f;
    constexpr float k_floor = 420.0f;
    const float f_pad = floor_y_ + 0.022f;

    for (size_t i = 0; i < n; ++i) {
        const float px = x_[3 * i + 0];
        const float py = x_[3 * i + 1];
        const float pz = x_[3 * i + 2];

        // Torus SDF
        const float ry = py - ring_y_;
        const float q_yz = std::sqrt(ry * ry + pz * pz + 1e-10f);
        const float dr = q_yz - ring_major_r_;
        const float d_tube = std::sqrt(px * px + dr * dr + 1e-10f);
        if (d_tube < r_pad) {
            const float pen = r_pad - d_tube;
            const float inv_dtube = 1.0f / d_tube;
            const float nx = px * inv_dtube;
            const float n_rad = dr * inv_dtube;
            const float ny = n_rad * (ry / q_yz);
            const float nz = n_rad * (pz / q_yz);
            grad_[3 * i + 0] -= k_ring * pen * nx;
            grad_[3 * i + 1] -= k_ring * pen * ny;
            grad_[3 * i + 2] -= k_ring * pen * nz;
        }

        // Gentle plinth floor landing with friction
        if (py < f_pad) {
            const float pen = f_pad - py;
            const float vy = (py - x_prev_[3 * i + 1]) * inv_dt;
            grad_[3 * i + 1] -= k_floor * pen;
            if (vy < 0.0f) grad_[3 * i + 1] += 2.0f * vy;
            grad_[3 * i + 0] += 1.4f * (px - x_prev_[3 * i + 0]) * inv_dt;
            grad_[3 * i + 2] += 1.4f * (pz - x_prev_[3 * i + 2]) * inv_dt;
        }
    }
}

void LimbaSilkRingMesh::step_simulation(float dt_frame) {
    if (!opt_ || num_verts_ <= 0) return;
    if (dt_frame <= 0.0f) dt_frame = 1.0f / 60.0f;
    dt_frame = std::min(dt_frame, 1.0f / 30.0f);

    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = static_cast<size_t>(num_verts_);
    const float dt = dt_frame / static_cast<float>(substeps_);
    const int32_t iters_per_sub = std::max(4, solver_iterations_ / substeps_);
    const float hard_tube = ring_tube_r_ + 0.015f;
    const float hard_fl = floor_y_ + 0.014f;

    if (auto_pulling_) {
        pull_phase_ += dt_frame * 0.20f;
        if (pull_phase_ >= 1.0f) {
            pull_phase_ = 1.0f;
            auto_pulling_ = false; // Releases the silk to bloom & drape gracefully onto the plinth!
        }
    }

    for (int32_t sub = 0; sub < substeps_; ++sub) {
        x_prev_ = x_;
        for (size_t i = 0; i < n; ++i) {
            x_tilde_[3 * i + 0] = x_[3 * i + 0] + dt * v_[3 * i + 0];
            x_tilde_[3 * i + 1] = x_[3 * i + 1] + dt * v_[3 * i + 1] - dt * dt * 9.81f;
            x_tilde_[3 * i + 2] = x_[3 * i + 2] + dt * v_[3 * i + 2];
            x_[3 * i + 0] = x_tilde_[3 * i + 0];
            x_[3 * i + 1] = std::max(x_tilde_[3 * i + 1], hard_fl);
            x_[3 * i + 2] = x_tilde_[3 * i + 2];
        }

        opt_->begin_step();
        for (int32_t it = 0; it < iters_per_sub; ++it) {
            eval_gradient(dt);
            opt_->iterate(grad_.data(), it > 0 ? prev_delta_.data() : nullptr, delta_.data());

            for (size_t i = 0; i < n; ++i) {
                const float ox = x_[3 * i + 0], oy = x_[3 * i + 1], oz = x_[3 * i + 2];
                float nx = ox + delta_[3 * i + 0];
                float ny = std::max(oy + delta_[3 * i + 1], hard_fl);
                float nz = oz + delta_[3 * i + 2];

                // Hard torus ring clearance projection (zero clipping through the 24k gold ring!)
                const float ry = ny - ring_y_;
                const float q_yz = std::sqrt(ry * ry + nz * nz + 1e-10f);
                const float dr = q_yz - ring_major_r_;
                const float d_tube = std::sqrt(nx * nx + dr * dr + 1e-10f);
                if (d_tube < hard_tube) {
                    const float push = hard_tube - d_tube;
                    const float inv_dtube = 1.0f / d_tube;
                    nx += push * (nx * inv_dtube);
                    const float n_rad = dr * inv_dtube;
                    ny += push * n_rad * (ry / q_yz);
                    nz += push * n_rad * (nz / q_yz);
                }

                x_[3 * i + 0] = nx; x_[3 * i + 1] = ny; x_[3 * i + 2] = nz;
                prev_delta_[3 * i + 0] = nx - ox;
                prev_delta_[3 * i + 1] = ny - oy;
                prev_delta_[3 * i + 2] = nz - oz;
            }
        }

        const float inv_dt = 1.0f / dt;
        for (size_t i = 0; i < n; ++i) {
            float vx = (x_[3 * i + 0] - x_prev_[3 * i + 0]) * inv_dt;
            float vy = (x_[3 * i + 1] - x_prev_[3 * i + 1]) * inv_dt;
            float vz = (x_[3 * i + 2] - x_prev_[3 * i + 2]) * inv_dt;
            if (x_[3 * i + 1] <= hard_fl + 0.008f) {
                if (vy < 0.0f) vy = 0.0f;
                vx *= 0.85f;
                vz *= 0.85f;
            }
            v_[3 * i + 0] = vx; v_[3 * i + 1] = vy; v_[3 * i + 2] = vz;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    last_step_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++step_count_;

    update_mesh_geometry();
}

void LimbaSilkRingMesh::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint()) return;
    step_simulation(static_cast<float>(delta));
}

int32_t LimbaSilkRingMesh::grab_nearest_vertex(Vector3 ray_origin_world, Vector3 ray_dir_world, float max_dist) {
    if (num_verts_ <= 0) return -1;
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    const Vector3 ro = inv_xform.xform(ray_origin_world);
    const Vector3 rd = inv_xform.basis.xform(ray_dir_world).normalized();

    int32_t best_idx = -1;
    float best_d2 = max_dist * max_dist;
    for (int32_t i = 0; i < num_verts_; ++i) {
        const Vector3 p(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
        const float t = (p - ro).dot(rd);
        if (t < 0.0f) continue;
        const float d2 = (p - (ro + rd * t)).length_squared();
        if (d2 < best_d2) { best_d2 = d2; best_idx = i; }
    }
    if (best_idx >= 0) {
        auto_pulling_ = false; // Hand off control seamlessly to user drag!
        grab_vertex_ = best_idx;
        const Vector3 anchor(x_[3 * best_idx + 0], x_[3 * best_idx + 1], x_[3 * best_idx + 2]);
        grab_target_local_ = anchor;
        grab_cluster_.clear();
        float w_sum = 0.0f;
        for (int32_t i = 0; i < num_verts_; ++i) {
            const Vector3 p(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
            const Vector3 diff = p - anchor;
            const float d2 = diff.length_squared();
            if (d2 <= 0.18f * 0.18f) {
                const float w = std::exp(-d2 / (2.0f * 0.09f * 0.09f));
                grab_cluster_.push_back(GrabWeight{i, w, diff});
                w_sum += w;
            }
        }
        if (w_sum > 1e-6f) for (auto& gw : grab_cluster_) gw.w /= w_sum;
    }
    return best_idx;
}

void LimbaSilkRingMesh::update_grab_target(Vector3 target_world) {
    if (grab_vertex_ < 0) return;
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    Vector3 loc = inv_xform.xform(target_world);
    loc.y = std::max(static_cast<float>(loc.y), floor_y_ + 0.05f);
    grab_target_local_ = loc;
}

void LimbaSilkRingMesh::release_grab() {
    grab_vertex_ = -1;
    grab_cluster_.clear();
}

Vector3 LimbaSilkRingMesh::get_vertex_world_position(int32_t index) const {
    if (index < 0 || index >= num_verts_) return Vector3();
    const Vector3 p(x_[3 * index + 0], x_[3 * index + 1], x_[3 * index + 2]);
    return is_inside_tree() ? get_global_transform().xform(p) : p;
}

void LimbaSilkRingMesh::update_mesh_geometry() {
    mesh_verts_.resize(num_verts_);
    mesh_normals_.resize(num_verts_);
    mesh_colors_.resize(num_verts_);
    Vector3* vw = mesh_verts_.ptrw();
    Vector3* nw = mesh_normals_.ptrw();
    Color*   cw = mesh_colors_.ptrw();

    for (int32_t i = 0; i < num_verts_; ++i) {
        vw[i] = Vector3(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
        nw[i] = Vector3(0.0f, 0.0f, 0.0f);
        cw[i] = Color(vert_strain_vis_[i], 0.0f, 0.0f, 1.0f);
    }
    for (size_t ti = 0; ti + 2 < tris_.size(); ti += 3) {
        const int32_t a = tris_[ti], b = tris_[ti + 1], c = tris_[ti + 2];
        const Vector3 n = (vw[b] - vw[a]).cross(vw[c] - vw[a]);
        nw[a] += n; nw[b] += n; nw[c] += n;
    }
    for (int32_t i = 0; i < num_verts_; ++i) {
        const float len = nw[i].length();
        nw[i] = (len > 1e-8f) ? (nw[i] / len) : Vector3(0.0f, 1.0f, 0.0f);
    }

    mesh_indices_.resize(static_cast<int64_t>(tris_.size()));
    int32_t* iw = mesh_indices_.ptrw();
    for (size_t ti = 0; ti + 2 < tris_.size(); ti += 3) {
        iw[ti + 0] = tris_[ti + 0];
        iw[ti + 1] = tris_[ti + 2];
        iw[ti + 2] = tris_[ti + 1];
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
