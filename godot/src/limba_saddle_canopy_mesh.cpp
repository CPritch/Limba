/*
 * Limba Godot 4 GDExtension — Prestressed Saddle Canopy + Ball Launcher
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 */
#include "limba_saddle_canopy_mesh.h"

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

void LimbaSaddleCanopyMesh::_bind_methods() {
    ClassDB::bind_method(D_METHOD("reset_canopy"), &LimbaSaddleCanopyMesh::reset_canopy);
    ClassDB::bind_method(D_METHOD("launch_ball", "target_world", "use_world_target"),
                         &LimbaSaddleCanopyMesh::launch_ball, DEFVAL(Vector3(0.0f, 0.0f, 0.0f)), DEFVAL(false));
    ClassDB::bind_method(D_METHOD("clear_balls"), &LimbaSaddleCanopyMesh::clear_balls);
    ClassDB::bind_method(D_METHOD("step_simulation", "dt"), &LimbaSaddleCanopyMesh::step_simulation);

    ClassDB::bind_method(D_METHOD("grab_nearest_vertex", "ray_origin_world", "ray_dir_world", "max_dist"),
                         &LimbaSaddleCanopyMesh::grab_nearest_vertex, DEFVAL(0.38f));
    ClassDB::bind_method(D_METHOD("update_grab_target", "target_world"), &LimbaSaddleCanopyMesh::update_grab_target);
    ClassDB::bind_method(D_METHOD("release_grab"), &LimbaSaddleCanopyMesh::release_grab);
    ClassDB::bind_method(D_METHOD("get_vertex_world_position", "index"), &LimbaSaddleCanopyMesh::get_vertex_world_position);

    ClassDB::bind_method(D_METHOD("get_ball_positions"), &LimbaSaddleCanopyMesh::get_ball_positions);
    ClassDB::bind_method(D_METHOD("get_active_ball_count"), &LimbaSaddleCanopyMesh::get_active_ball_count);
    ClassDB::bind_method(D_METHOD("get_ball_radius"), &LimbaSaddleCanopyMesh::get_ball_radius);
    ClassDB::bind_method(D_METHOD("get_last_step_ms"), &LimbaSaddleCanopyMesh::get_last_step_ms);
    ClassDB::bind_method(D_METHOD("get_num_vertices"), &LimbaSaddleCanopyMesh::get_num_vertices);
}

void LimbaSaddleCanopyMesh::_ready() {
    build_canopy();
    set_physics_process(true);
}

void LimbaSaddleCanopyMesh::reset_canopy() {
    grab_vertex_ = -1;
    grab_cluster_.clear();
    build_canopy();
}

void LimbaSaddleCanopyMesh::clear_balls() {
    for (auto& b : balls_) b.active = false;
    next_ball_slot_ = 0;
}

void LimbaSaddleCanopyMesh::launch_ball(Vector3 target_world, bool use_world_target) {
    float lx = 0.0f, lz = 0.0f;
    if (use_world_target && is_inside_tree()) {
        const Vector3 loc = get_global_transform().affine_inverse().xform(target_world);
        lx = clampf(static_cast<float>(loc.x), -0.68f, 0.68f);
        lz = clampf(static_cast<float>(loc.z), -0.68f, 0.68f);
    } else {
        const float ang = static_cast<float>(next_ball_slot_) * 2.1f + 0.35f;
        const float r = (next_ball_slot_ % 2 == 0) ? 0.05f : 0.20f;
        lx = std::cos(ang) * r;
        lz = std::sin(ang) * r;
    }

    auto& b = balls_[static_cast<size_t>(next_ball_slot_ % kMaxBalls)];
    b.pos = Vector3(lx, 2.48f, lz);
    b.vel = Vector3(-lx * 0.45f, -1.6f, -lz * 0.45f);
    b.radius = 0.145f;
    b.mass = 0.68f;
    b.active = true;
    next_ball_slot_ = (next_ball_slot_ + 1) % kMaxBalls;
}

void LimbaSaddleCanopyMesh::build_canopy() {
    const int32_t N = grid_n_;
    num_verts_ = N * N;
    const size_t n = static_cast<size_t>(num_verts_);

    x_.assign(3u * n, 0.0f);
    x_prev_.assign(3u * n, 0.0f);
    x_tilde_.assign(3u * n, 0.0f);
    v_.assign(3u * n, 0.0f);
    vert_mass_.assign(n, total_mass_ / static_cast<float>(n));
    vert_wave_vis_.assign(n, 0.0f);
    pin_mask_.assign(n, 0);
    grad_.assign(3u * n, 0.0f);
    delta_.assign(3u * n, 0.0f);
    prev_delta_.assign(3u * n, 0.0f);
    springs_.clear();
    tris_.clear();
    clear_balls();

    mesh_uvs_.resize(num_verts_);
    Vector2* uw = mesh_uvs_.ptrw();

    for (int32_t iz = 0; iz < N; ++iz) {
        const float w = static_cast<float>(iz) / static_cast<float>(N - 1);
        const float sw = 2.0f * w - 1.0f;
        for (int32_t ix = 0; ix < N; ++ix) {
            const float u = static_cast<float>(ix) / static_cast<float>(N - 1);
            const float su = 2.0f * u - 1.0f;
            const int32_t vi = iz * N + ix;
            x_[3 * vi + 0] = su * (span_ * 0.5f);
            x_[3 * vi + 1] = y_mid_ + y_saddle_ * su * sw;
            x_[3 * vi + 2] = sw * (span_ * 0.5f);
            uw[vi] = Vector2(u, w);

            // Pin the 4 corner anchor grommets (2x2 corner patches for clean mast tension)
            const bool c_x = (ix <= 1 || ix >= N - 2);
            const bool c_z = (iz <= 1 || iz >= N - 2);
            if (c_x && c_z) {
                pin_mask_[static_cast<size_t>(vi)] = 1;
            }
        }
    }
    x_prev_ = x_;

    auto add_spring = [&](int32_t a, int32_t b, uint8_t kind) {
        const float dx = x_[3 * b + 0] - x_[3 * a + 0];
        const float dy = x_[3 * b + 1] - x_[3 * a + 1];
        const float dz = x_[3 * b + 2] - x_[3 * a + 2];
        const float L0 = std::sqrt(dx * dx + dy * dy + dz * dz);
        // Border cables are 6x stiffer architectural steel tension cables!
        const int32_t ax = a % N, az = a / N, bx = b % N, bz = b / N;
        const bool is_cable = (kind == 0) &&
            ((ax == 0 && bx == 0) || (ax == N - 1 && bx == N - 1) || (az == 0 && bz == 0) || (az == N - 1 && bz == N - 1));
        float k = is_cable ? (stiffness_ * 6.0f) : stiffness_;
        float rest = L0 * (is_cable ? 0.90f : prestress_ratio_);
        if (kind == 1) { k *= 0.45f; rest = L0 * prestress_ratio_; }
        if (kind == 2) { k *= 0.020f; rest = L0; }
        springs_.push_back(Spring{a, b, rest, k, kind});
    };

    std::vector<int32_t> graph_edges;
    graph_edges.reserve(n * 8u);
    for (int32_t iz = 0; iz < N; ++iz) {
        for (int32_t ix = 0; ix < N; ++ix) {
            const int32_t v = iz * N + ix;
            if (ix + 1 < N) { add_spring(v, v + 1, 0); graph_edges.push_back(v); graph_edges.push_back(v + 1); }
            if (iz + 1 < N) { add_spring(v, v + N, 0); graph_edges.push_back(v); graph_edges.push_back(v + N); }
            if (ix + 1 < N && iz + 1 < N) {
                add_spring(v, v + N + 1, 1);
                add_spring(v + 1, v + N, 1);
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
            if (ix + 2 < N) add_spring(v, v + 2, 2);
            if (iz + 2 < N) add_spring(v, v + 2 * N, 2);
        }
    }

    const float dt_nom = (1.0f / 60.0f) / static_cast<float>(substeps_);
    LimbaConfig cfg = limba_substep_config(dt_nom);
    cfg.max_step = 0.048f;
    auto opt = limba::Optimizer::from_edges(num_verts_, graph_edges.data(), static_cast<int32_t>(graph_edges.size() / 2u), pin_mask_.data(), &cfg);
    opt_ = std::make_unique<limba::Optimizer>(std::move(opt));

    // Drop 1 gleaming starter sphere right onto the prestressed saddle so it's alive on entry!
    launch_ball(Vector3(0.0f, 0.0f, 0.0f), false);

    array_mesh_.instantiate();
    set_mesh(array_mesh_);
    if (get_material_override().is_null()) {
        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_albedo(Color(0.92f, 0.90f, 0.86f));
        mat->set_roughness(0.45f);
        mat->set_cull_mode(BaseMaterial3D::CULL_DISABLED);
        set_material_override(mat);
    }

    step_count_ = 0;
    update_mesh_geometry();
}

void LimbaSaddleCanopyMesh::eval_gradient(float dt, std::array<Vector3, kMaxBalls>& out_ball_forces) {
    const size_t n = static_cast<size_t>(num_verts_);
    const float inv_h2 = 1.0f / (dt * dt);
    const float inv_dt = 1.0f / dt;
    out_ball_forces.fill(Vector3(0.0f, 0.0f, 0.0f));

    for (size_t i = 0; i < n; ++i) {
        const float m_inv_h2 = vert_mass_[i] * inv_h2;
        grad_[3 * i + 0] = m_inv_h2 * (x_[3 * i + 0] - x_tilde_[3 * i + 0]);
        grad_[3 * i + 1] = m_inv_h2 * (x_[3 * i + 1] - x_tilde_[3 * i + 1]);
        grad_[3 * i + 2] = m_inv_h2 * (x_[3 * i + 2] - x_tilde_[3 * i + 2]);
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
    }

    // Light normal aerodynamic air drag (0% global tangential damping -> crisp traveling anticlastic waves!)
    constexpr float aero = 0.28f;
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
        const float dm = (aero / 3.0f) * area * vn;
        const float gx = dm * unx, gy = dm * uny, gz = dm * unz;
        grad_[3 * i0 + 0] += gx; grad_[3 * i0 + 1] += gy; grad_[3 * i0 + 2] += gz;
        grad_[3 * i1 + 0] += gx; grad_[3 * i1 + 1] += gy; grad_[3 * i1 + 2] += gz;
        grad_[3 * i2 + 0] += gx; grad_[3 * i2 + 1] += gy; grad_[3 * i2 + 2] += gz;
    }

    if (grab_vertex_ >= 0 && !grab_cluster_.empty()) {
        for (const auto& gw : grab_cluster_) {
            if (gw.vid < 0 || gw.vid >= num_verts_ || pin_mask_[gw.vid]) continue;
            const float kg = grab_stiffness_ * gw.w;
            grad_[3 * gw.vid + 0] += kg * (x_[3 * gw.vid + 0] - static_cast<float>(grab_target_local_.x + gw.offset.x));
            grad_[3 * gw.vid + 1] += kg * (x_[3 * gw.vid + 1] - static_cast<float>(grab_target_local_.y + gw.offset.y));
            grad_[3 * gw.vid + 2] += kg * (x_[3 * gw.vid + 2] - static_cast<float>(grab_target_local_.z + gw.offset.z));
        }
    }

    // Two-way Newton's 3rd-law sphere-membrane contact
    constexpr float k_ball = 3600.0f;
    for (size_t bi = 0; bi < static_cast<size_t>(kMaxBalls); ++bi) {
        const auto& b = balls_[bi];
        if (!b.active) continue;
        const float r_pad = b.radius + 0.032f;
        const float r_pad2 = r_pad * r_pad;
        const float bx = static_cast<float>(b.pos.x);
        const float by = static_cast<float>(b.pos.y);
        const float bz = static_cast<float>(b.pos.z);
        for (size_t i = 0; i < n; ++i) {
            if (pin_mask_[i]) continue;
            const float dx = x_[3 * i + 0] - bx;
            const float dy = x_[3 * i + 1] - by;
            const float dz = x_[3 * i + 2] - bz;
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= r_pad2 || d2 < 1e-10f) continue;
            const float d = std::sqrt(d2);
            const float pen = r_pad - d;
            const float sc = k_ball * pen / d;
            const float fx = sc * dx, fy = sc * dy, fz = sc * dz;
            // Force on cloth vertex is +f (pushing cloth outward from sphere) -> grad -= f
            grad_[3 * i + 0] -= fx;
            grad_[3 * i + 1] -= fy;
            grad_[3 * i + 2] -= fz;
            // Equal and opposite force on sphere is -f (bouncing ball back up!)
            out_ball_forces[bi].x -= fx;
            out_ball_forces[bi].y -= fy;
            out_ball_forces[bi].z -= fz;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        if (pin_mask_[i]) {
            grad_[3 * i + 0] = grad_[3 * i + 1] = grad_[3 * i + 2] = 0.0f;
        }
    }
}

void LimbaSaddleCanopyMesh::step_simulation(float dt_frame) {
    if (!opt_ || num_verts_ <= 0) return;
    if (dt_frame <= 0.0f) dt_frame = 1.0f / 60.0f;
    dt_frame = std::min(dt_frame, 1.0f / 30.0f);

    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = static_cast<size_t>(num_verts_);
    const float dt = dt_frame / static_cast<float>(substeps_);
    const int32_t iters_per_sub = std::max(4, solver_iterations_ / substeps_);

    std::array<Vector3, kMaxBalls> ball_forces;

    for (int32_t sub = 0; sub < substeps_; ++sub) {
        x_prev_ = x_;
        for (size_t i = 0; i < n; ++i) {
            if (pin_mask_[i]) {
                x_tilde_[3 * i + 0] = x_[3 * i + 0];
                x_tilde_[3 * i + 1] = x_[3 * i + 1];
                x_tilde_[3 * i + 2] = x_[3 * i + 2];
            } else {
                x_tilde_[3 * i + 0] = x_[3 * i + 0] + dt * v_[3 * i + 0];
                x_tilde_[3 * i + 1] = x_[3 * i + 1] + dt * v_[3 * i + 1] - dt * dt * 9.81f;
                x_tilde_[3 * i + 2] = x_[3 * i + 2] + dt * v_[3 * i + 2];
                x_[3 * i + 0] = x_tilde_[3 * i + 0];
                x_[3 * i + 1] = x_tilde_[3 * i + 1];
                x_[3 * i + 2] = x_tilde_[3 * i + 2];
            }
        }

        opt_->begin_step();
        for (int32_t it = 0; it < iters_per_sub; ++it) {
            eval_gradient(dt, ball_forces);
            opt_->iterate(grad_.data(), it > 0 ? prev_delta_.data() : nullptr, delta_.data());

            for (size_t i = 0; i < n; ++i) {
                if (pin_mask_[i]) {
                    prev_delta_[3 * i + 0] = prev_delta_[3 * i + 1] = prev_delta_[3 * i + 2] = 0.0f;
                    continue;
                }
                const float ox = x_[3 * i + 0], oy = x_[3 * i + 1], oz = x_[3 * i + 2];
                float nx = ox + delta_[3 * i + 0];
                float ny = std::max(oy + delta_[3 * i + 1], 0.08f);
                float nz = oz + delta_[3 * i + 2];

                // Hard sphere clearance so balls never poke through the thin membrane
                for (const auto& b : balls_) {
                    if (!b.active) continue;
                    const float hr = b.radius + 0.018f;
                    const float rx = nx - static_cast<float>(b.pos.x);
                    const float ry = ny - static_cast<float>(b.pos.y);
                    const float rz = nz - static_cast<float>(b.pos.z);
                    const float d2 = rx * rx + ry * ry + rz * rz;
                    if (d2 < hr * hr && d2 > 1e-10f) {
                        const float sc = hr / std::sqrt(d2);
                        nx = static_cast<float>(b.pos.x) + rx * sc;
                        ny = static_cast<float>(b.pos.y) + ry * sc;
                        nz = static_cast<float>(b.pos.z) + rz * sc;
                    }
                }

                x_[3 * i + 0] = nx; x_[3 * i + 1] = ny; x_[3 * i + 2] = nz;
                prev_delta_[3 * i + 0] = nx - ox;
                prev_delta_[3 * i + 1] = ny - oy;
                prev_delta_[3 * i + 2] = nz - oz;
            }
        }

        // Integrate rigid spheres with their coupled membrane reaction force
        for (size_t bi = 0; bi < static_cast<size_t>(kMaxBalls); ++bi) {
            auto& b = balls_[bi];
            if (!b.active) continue;
            // Clamp reaction impulse slightly for unconditional stability
            Vector3 f = ball_forces[bi];
            const float flen = f.length();
            if (flen > 220.0f) f *= (220.0f / flen);
            b.vel += (f / b.mass + Vector3(0.0f, -9.81f, 0.0f)) * dt;
            b.pos += b.vel * dt;

            // Keep balls inside the canopy bay curb (bouncy brass rim around r = 1.48 m)
            const float fl_y = b.radius + 0.02f;
            if (b.pos.y < fl_y) {
                b.pos.y = fl_y;
                if (b.vel.y < 0.0f) b.vel.y = -b.vel.y * 0.55f;
                b.vel.x *= 0.96f;
                b.vel.z *= 0.96f;
            }
            const float r_xz = std::sqrt(b.pos.x * b.pos.x + b.pos.z * b.pos.z);
            if (r_xz > 1.38f) {
                const float inv_r = 1.0f / r_xz;
                const float nx = static_cast<float>(b.pos.x) * inv_r;
                const float nz = static_cast<float>(b.pos.z) * inv_r;
                b.pos.x = nx * 1.38f;
                b.pos.z = nz * 1.38f;
                const float vn = static_cast<float>(b.vel.x) * nx + static_cast<float>(b.vel.z) * nz;
                if (vn > 0.0f) {
                    b.vel.x -= 1.6f * vn * nx;
                    b.vel.z -= 1.6f * vn * nz;
                }
            }
        }

        const float inv_dt = 1.0f / dt;
        for (size_t i = 0; i < n; ++i) {
            if (pin_mask_[i]) {
                v_[3 * i + 0] = v_[3 * i + 1] = v_[3 * i + 2] = 0.0f;
            } else {
                v_[3 * i + 0] = (x_[3 * i + 0] - x_prev_[3 * i + 0]) * inv_dt;
                v_[3 * i + 1] = (x_[3 * i + 1] - x_prev_[3 * i + 1]) * inv_dt;
                v_[3 * i + 2] = (x_[3 * i + 2] - x_prev_[3 * i + 2]) * inv_dt;
            }
        }
    }

    // Track live vertical wave speed for [H] wave/energy heatmap
    for (size_t i = 0; i < n; ++i) {
        const float spd = std::sqrt(v_[3 * i + 0] * v_[3 * i + 0] + v_[3 * i + 1] * v_[3 * i + 1] + v_[3 * i + 2] * v_[3 * i + 2]);
        vert_wave_vis_[i] = clampf(spd * 0.45f, 0.0f, 1.0f);
    }

    const auto t1 = std::chrono::steady_clock::now();
    last_step_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++step_count_;

    update_mesh_geometry();
}

void LimbaSaddleCanopyMesh::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint()) return;
    step_simulation(static_cast<float>(delta));
}

int32_t LimbaSaddleCanopyMesh::grab_nearest_vertex(Vector3 ray_origin_world, Vector3 ray_dir_world, float max_dist) {
    if (num_verts_ <= 0) return -1;
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    const Vector3 ro = inv_xform.xform(ray_origin_world);
    const Vector3 rd = inv_xform.basis.xform(ray_dir_world).normalized();

    int32_t best_idx = -1;
    float best_d2 = max_dist * max_dist;
    for (int32_t i = 0; i < num_verts_; ++i) {
        if (pin_mask_[i]) continue;
        const Vector3 p(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
        const float t = (p - ro).dot(rd);
        if (t < 0.0f) continue;
        const float d2 = (p - (ro + rd * t)).length_squared();
        if (d2 < best_d2) {
            best_d2 = d2;
            best_idx = i;
        }
    }
    if (best_idx >= 0) {
        grab_vertex_ = best_idx;
        const Vector3 anchor(x_[3 * best_idx + 0], x_[3 * best_idx + 1], x_[3 * best_idx + 2]);
        grab_target_local_ = anchor;
        grab_cluster_.clear();
        float w_sum = 0.0f;
        for (int32_t i = 0; i < num_verts_; ++i) {
            if (pin_mask_[i]) continue;
            const Vector3 p(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
            const Vector3 diff = p - anchor;
            const float d2 = diff.length_squared();
            if (d2 <= 0.25f * 0.25f) {
                const float w = std::exp(-d2 / (2.0f * 0.12f * 0.12f));
                grab_cluster_.push_back(GrabWeight{i, w, diff});
                w_sum += w;
            }
        }
        if (w_sum > 1e-6f) {
            for (auto& gw : grab_cluster_) gw.w /= w_sum;
        }
    }
    return best_idx;
}

void LimbaSaddleCanopyMesh::update_grab_target(Vector3 target_world) {
    if (grab_vertex_ < 0) return;
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    Vector3 loc = inv_xform.xform(target_world);
    loc.y = clampf(static_cast<float>(loc.y), 0.35f, 2.5f);
    grab_target_local_ = loc;
}

void LimbaSaddleCanopyMesh::release_grab() {
    grab_vertex_ = -1;
    grab_cluster_.clear();
}

Vector3 LimbaSaddleCanopyMesh::get_vertex_world_position(int32_t index) const {
    if (index < 0 || index >= num_verts_) return Vector3();
    const Vector3 p(x_[3 * index + 0], x_[3 * index + 1], x_[3 * index + 2]);
    return is_inside_tree() ? get_global_transform().xform(p) : p;
}

PackedVector3Array LimbaSaddleCanopyMesh::get_ball_positions() const {
    PackedVector3Array out;
    out.resize(kMaxBalls);
    for (int32_t i = 0; i < kMaxBalls; ++i) {
        out.set(i, balls_[i].active ? balls_[i].pos : Vector3(0.0f, -100.0f, 0.0f));
    }
    return out;
}

int32_t LimbaSaddleCanopyMesh::get_active_ball_count() const {
    int32_t c = 0;
    for (const auto& b : balls_) if (b.active) ++c;
    return c;
}

void LimbaSaddleCanopyMesh::update_mesh_geometry() {
    mesh_verts_.resize(num_verts_);
    mesh_normals_.resize(num_verts_);
    mesh_colors_.resize(num_verts_);
    Vector3* vw = mesh_verts_.ptrw();
    Vector3* nw = mesh_normals_.ptrw();
    Color*   cw = mesh_colors_.ptrw();

    for (int32_t i = 0; i < num_verts_; ++i) {
        vw[i] = Vector3(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
        nw[i] = Vector3(0.0f, 0.0f, 0.0f);
        cw[i] = Color(vert_wave_vis_[i], 0.0f, 0.0f, 1.0f);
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
