/*
 * Limba Godot 4 GDExtension — Thermal Phase-Change Forged Steel Bar
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 */
#include "limba_thermal_bar_mesh.h"

#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/core/class_db.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <map>

using namespace godot;

namespace {

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline bool mat3_inv_col(const float m[9], float inv[9], float& out_det) {
    const float c00 =  (m[4] * m[8] - m[7] * m[5]);
    const float c01 = -(m[1] * m[8] - m[7] * m[2]);
    const float c02 =  (m[1] * m[5] - m[4] * m[2]);
    const float det = m[0] * c00 + m[3] * c01 + m[6] * c02;
    out_det = det;
    if (std::abs(det) < 1e-10f) return false;
    const float id = 1.0f / det;
    inv[0] =  c00 * id;
    inv[1] =  c01 * id;
    inv[2] =  c02 * id;
    inv[3] = -(m[3] * m[8] - m[6] * m[5]) * id;
    inv[4] =  (m[0] * m[8] - m[6] * m[2]) * id;
    inv[5] = -(m[0] * m[5] - m[3] * m[2]) * id;
    inv[6] =  (m[3] * m[7] - m[6] * m[4]) * id;
    inv[7] = -(m[0] * m[7] - m[6] * m[1]) * id;
    inv[8] =  (m[0] * m[4] - m[3] * m[1]) * id;
    return true;
}

inline void mat3_mul_col(const float A[9], const float B[9], float C[9]) {
    for (int col = 0; col < 3; ++col) {
        for (int row = 0; row < 3; ++row) {
            C[3 * col + row] =
                A[0 + row] * B[3 * col + 0] +
                A[3 + row] * B[3 * col + 1] +
                A[6 + row] * B[3 * col + 2];
        }
    }
}

struct FaceKey3 {
    int32_t a, b, c;
    bool operator<(const FaceKey3& o) const {
        if (a != o.a) return a < o.a;
        if (b != o.b) return b < o.b;
        return c < o.c;
    }
};

inline FaceKey3 make_fk(int32_t i, int32_t j, int32_t k) {
    if (i > j) std::swap(i, j);
    if (j > k) std::swap(j, k);
    if (i > j) std::swap(i, j);
    return FaceKey3{i, j, k};
}

} // namespace

void LimbaThermalBarMesh::_bind_methods() {
    ClassDB::bind_method(D_METHOD("reset_bar"), &LimbaThermalBarMesh::reset_bar);
    ClassDB::bind_method(D_METHOD("trigger_quench"), &LimbaThermalBarMesh::trigger_quench);
    ClassDB::bind_method(D_METHOD("step_simulation", "dt"), &LimbaThermalBarMesh::step_simulation);

    ClassDB::bind_method(D_METHOD("grab_nearest_vertex", "ray_origin_world", "ray_dir_world", "max_dist"),
                         &LimbaThermalBarMesh::grab_nearest_vertex, DEFVAL(0.35f));
    ClassDB::bind_method(D_METHOD("update_grab_target", "target_world"), &LimbaThermalBarMesh::update_grab_target);
    ClassDB::bind_method(D_METHOD("release_grab"), &LimbaThermalBarMesh::release_grab);
    ClassDB::bind_method(D_METHOD("get_vertex_world_position", "index"), &LimbaThermalBarMesh::get_vertex_world_position);

    ClassDB::bind_method(D_METHOD("get_last_step_ms"), &LimbaThermalBarMesh::get_last_step_ms);
    ClassDB::bind_method(D_METHOD("get_num_vertices"), &LimbaThermalBarMesh::get_num_vertices);
    ClassDB::bind_method(D_METHOD("get_num_tets"), &LimbaThermalBarMesh::get_num_tets);
    ClassDB::bind_method(D_METHOD("get_temperature"), &LimbaThermalBarMesh::get_temperature);
    ClassDB::bind_method(D_METHOD("get_modulus_ratio"), &LimbaThermalBarMesh::get_modulus_ratio);

    ClassDB::bind_method(D_METHOD("set_heating", "v"), &LimbaThermalBarMesh::set_heating);
    ClassDB::bind_method(D_METHOD("get_heating"), &LimbaThermalBarMesh::get_heating);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "heating"), "set_heating", "get_heating");
}

void LimbaThermalBarMesh::_ready() {
    build_bar();
    set_physics_process(true);
}

void LimbaThermalBarMesh::reset_bar() {
    grab_vertex_ = -1;
    grab_cluster_.clear();
    heating_ = false;
    global_temp_ = 0.0f;
    quench_pending_ = false;
    build_bar();
}

void LimbaThermalBarMesh::set_heating(bool v) {
    if (heating_ && !v && global_temp_ > 0.35f) {
        quench_pending_ = true;
    }
    heating_ = v;
}

void LimbaThermalBarMesh::trigger_quench() {
    heating_ = false;
    if (global_temp_ > 0.20f) {
        quench_pending_ = true;
    }
}

float LimbaThermalBarMesh::get_modulus_ratio() const {
    const float t_eff = clampf(global_temp_, 0.0f, 1.0f);
    const float log_e = (1.0f - t_eff) * std::log(e_cold_) + t_eff * std::log(e_hot_);
    return e_cold_ / std::exp(log_e);
}

void LimbaThermalBarMesh::build_bar() {
    constexpr int32_t nx = 15;
    constexpr int32_t ny = 4;
    constexpr int32_t nz = 4;
    num_verts_ = nx * ny * nz;
    const size_t n = static_cast<size_t>(num_verts_);

    x_.assign(3u * n, 0.0f);
    x_prev_.assign(3u * n, 0.0f);
    x_tilde_.assign(3u * n, 0.0f);
    v_.assign(3u * n, 0.0f);
    vert_mass_.assign(n, 0.0f);
    vert_temp_.assign(n, 0.0f);
    vert_strain_vis_.assign(n, 0.0f);
    pin_mask_.assign(n, 0);
    grad_.assign(3u * n, 0.0f);
    delta_.assign(3u * n, 0.0f);
    prev_delta_.assign(3u * n, 0.0f);

    auto vid = [&](int32_t ix, int32_t iy, int32_t iz) -> int32_t {
        return (iz * ny + iy) * nx + ix;
    };

    mesh_uvs_.resize(num_verts_);
    Vector2* uw = mesh_uvs_.ptrw();

    for (int32_t iz = 0; iz < nz; ++iz) {
        const float wz = static_cast<float>(iz) / static_cast<float>(nz - 1);
        const float pz = (wz - 0.5f) * bar_width_;
        for (int32_t iy = 0; iy < ny; ++iy) {
            const float wy = static_cast<float>(iy) / static_cast<float>(ny - 1);
            const float py = anvil_y_ + wy * bar_height_;
            for (int32_t ix = 0; ix < nx; ++ix) {
                const float wx = static_cast<float>(ix) / static_cast<float>(nx - 1);
                const float px = (wx - 0.5f) * bar_len_;
                const int32_t i = vid(ix, iy, iz);
                x_[3 * i + 0] = px;
                x_[3 * i + 1] = py;
                x_[3 * i + 2] = pz;
                uw[i] = Vector2(wx * 4.0f, (wy + wz) * 1.2f);
                // Lightly clamp the very outer tips onto the twin forge vise jaws so center spans & sags cleanly!
                if (ix == 0 || ix == nx - 1) {
                    pin_mask_[static_cast<size_t>(i)] = 1;
                }
            }
        }
    }
    x_prev_ = x_;

    tets_.clear();
    tets_.reserve(static_cast<size_t>((nx - 1) * (ny - 1) * (nz - 1) * 5));
    constexpr float rho = 650.0f;
    const float half_len = bar_len_ * 0.5f;

    for (int32_t iz = 0; iz < nz - 1; ++iz) {
        for (int32_t iy = 0; iy < ny - 1; ++iy) {
            for (int32_t ix = 0; ix < nx - 1; ++ix) {
                const int32_t c000 = vid(ix,     iy,     iz);
                const int32_t c100 = vid(ix + 1, iy,     iz);
                const int32_t c010 = vid(ix,     iy + 1, iz);
                const int32_t c110 = vid(ix + 1, iy + 1, iz);
                const int32_t c001 = vid(ix,     iy,     iz + 1);
                const int32_t c101 = vid(ix + 1, iy,     iz + 1);
                const int32_t c011 = vid(ix,     iy + 1, iz + 1);
                const int32_t c111 = vid(ix + 1, iy + 1, iz + 1);

                std::array<std::array<int32_t, 4>, 5> ct;
                if (((ix + iy + iz) & 1) == 0) {
                    ct = {{
                        {c000, c110, c101, c011},
                        {c100, c000, c110, c101},
                        {c010, c000, c011, c110},
                        {c001, c000, c101, c011},
                        {c111, c110, c011, c101},
                    }};
                } else {
                    ct = {{
                        {c100, c010, c001, c111},
                        {c000, c100, c010, c001},
                        {c110, c100, c111, c010},
                        {c101, c100, c001, c111},
                        {c011, c010, c111, c001},
                    }};
                }

                for (auto t : ct) {
                    const float dm[9] = {
                        x_[3 * t[1] + 0] - x_[3 * t[0] + 0], x_[3 * t[1] + 1] - x_[3 * t[0] + 1], x_[3 * t[1] + 2] - x_[3 * t[0] + 2],
                        x_[3 * t[2] + 0] - x_[3 * t[0] + 0], x_[3 * t[2] + 1] - x_[3 * t[0] + 1], x_[3 * t[2] + 2] - x_[3 * t[0] + 2],
                        x_[3 * t[3] + 0] - x_[3 * t[0] + 0], x_[3 * t[3] + 1] - x_[3 * t[0] + 1], x_[3 * t[3] + 2] - x_[3 * t[0] + 2]
                    };
                    float inv[9], det = 0.0f;
                    if (!mat3_inv_col(dm, inv, det)) continue;
                    if (det < 0.0f) {
                        std::swap(t[2], t[3]);
                        const float dm2[9] = {
                            x_[3 * t[1] + 0] - x_[3 * t[0] + 0], x_[3 * t[1] + 1] - x_[3 * t[0] + 1], x_[3 * t[1] + 2] - x_[3 * t[0] + 2],
                            x_[3 * t[2] + 0] - x_[3 * t[0] + 0], x_[3 * t[2] + 1] - x_[3 * t[0] + 1], x_[3 * t[2] + 2] - x_[3 * t[0] + 2],
                            x_[3 * t[3] + 0] - x_[3 * t[0] + 0], x_[3 * t[3] + 1] - x_[3 * t[0] + 1], x_[3 * t[3] + 2] - x_[3 * t[0] + 2]
                        };
                        if (!mat3_inv_col(dm2, inv, det) || det <= 1e-8f) continue;
                    }
                    Tet tet;
                    for (int k = 0; k < 4; ++k) tet.v[k] = t[k];
                    for (int k = 0; k < 9; ++k) tet.dm_inv[k] = inv[k];
                    tet.rest_vol = det / 6.0f;
                    const float cx = 0.25f * (x_[3 * t[0]] + x_[3 * t[1]] + x_[3 * t[2]] + x_[3 * t[3]]);
                    tet.x_center_norm = clampf(std::abs(cx) / std::max(half_len, 0.1f), 0.0f, 1.0f);
                    tets_.push_back(tet);

                    const float dm_v = rho * tet.rest_vol * 0.25f;
                    for (int k = 0; k < 4; ++k) vert_mass_[t[k]] += dm_v;
                }
            }
        }
    }

    // Extract outward boundary surface triangles
    struct FRec { int32_t a, b, c; };
    std::map<FaceKey3, std::vector<FRec>> fmap;
    std::vector<int32_t> tet_idx;
    tet_idx.reserve(tets_.size() * 4u);
    for (const auto& t : tets_) {
        for (int k = 0; k < 4; ++k) tet_idx.push_back(t.v[k]);
        const int32_t fs[4][3] = {
            {t.v[1], t.v[2], t.v[3]},
            {t.v[0], t.v[3], t.v[2]},
            {t.v[0], t.v[1], t.v[3]},
            {t.v[0], t.v[2], t.v[1]},
        };
        for (int f = 0; f < 4; ++f) {
            fmap[make_fk(fs[f][0], fs[f][1], fs[f][2])].push_back(FRec{fs[f][0], fs[f][1], fs[f][2]});
        }
    }
    surf_tris_.clear();
    for (const auto& kv : fmap) {
        if (kv.second.size() == 1u) {
            surf_tris_.push_back(SurfTri{kv.second[0].a, kv.second[0].b, kv.second[0].c});
        }
    }

    const float dt_nom = (1.0f / 60.0f) / static_cast<float>(substeps_);
    LimbaConfig cfg = limba_substep_config(dt_nom);
    cfg.max_step = 0.040f;
    auto opt = limba::Optimizer::from_tets(num_verts_, tet_idx.data(), static_cast<int32_t>(tets_.size()), pin_mask_.data(), &cfg);
    opt_ = std::make_unique<limba::Optimizer>(std::move(opt));

    array_mesh_.instantiate();
    set_mesh(array_mesh_);
    if (get_material_override().is_null()) {
        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_albedo(Color(0.28f, 0.30f, 0.34f));
        mat->set_metallic(0.85f);
        mat->set_roughness(0.32f);
        set_material_override(mat);
    }

    step_count_ = 0;
    update_mesh_geometry();
}

void LimbaThermalBarMesh::lock_current_shape_as_rest() {
    // Quench-lock: freeze the current molten/sculpted geometry as the new solid rest state!
    for (auto& t : tets_) {
        const int32_t v0 = t.v[0], v1 = t.v[1], v2 = t.v[2], v3 = t.v[3];
        const float ds[9] = {
            x_[3 * v1 + 0] - x_[3 * v0 + 0], x_[3 * v1 + 1] - x_[3 * v0 + 1], x_[3 * v1 + 2] - x_[3 * v0 + 2],
            x_[3 * v2 + 0] - x_[3 * v0 + 0], x_[3 * v2 + 1] - x_[3 * v0 + 1], x_[3 * v2 + 2] - x_[3 * v0 + 2],
            x_[3 * v3 + 0] - x_[3 * v0 + 0], x_[3 * v3 + 1] - x_[3 * v0 + 1], x_[3 * v3 + 2] - x_[3 * v0 + 2]
        };
        float inv[9], det = 0.0f;
        if (mat3_inv_col(ds, inv, det) && det > t.rest_vol * 1.2f) { // det = 6*V > 0.2*6*V0
            for (int k = 0; k < 9; ++k) t.dm_inv[k] = inv[k];
            t.rest_vol = det / 6.0f;
        }
    }
    // Calm velocity cleanly on quench shock
    for (float& vi : v_) vi *= 0.25f;
}

void LimbaThermalBarMesh::eval_gradient(float dt) {
    const size_t n = static_cast<size_t>(num_verts_);
    const float inv_h2 = 1.0f / (dt * dt);
    const float inv_dt = 1.0f / dt;
    const float log_cold = std::log(e_cold_);
    const float log_hot  = std::log(e_hot_);

    for (size_t i = 0; i < n; ++i) {
        const float m_inv_h2 = vert_mass_[i] * inv_h2;
        grad_[3 * i + 0] = m_inv_h2 * (x_[3 * i + 0] - x_tilde_[3 * i + 0]);
        grad_[3 * i + 1] = m_inv_h2 * (x_[3 * i + 1] - x_tilde_[3 * i + 1]);
        grad_[3 * i + 2] = m_inv_h2 * (x_[3 * i + 2] - x_tilde_[3 * i + 2]);
        vert_strain_vis_[i] = 0.0f;
    }

    for (const auto& t : tets_) {
        // Induction heat concentrates across central 78% of bar while vise ends stay cooler
        const float heat_profile = clampf(1.0f - std::pow(t.x_center_norm, 3.0f), 0.12f, 1.0f);
        const float local_t = clampf(global_temp_ * heat_profile, 0.0f, 1.0f);
        const float E = std::exp((1.0f - local_t) * log_cold + local_t * log_hot);
        const float mu = E / (2.0f * (1.0f + poissons_ratio_));
        const float lam = (E * poissons_ratio_) / ((1.0f + poissons_ratio_) * (1.0f - 2.0f * poissons_ratio_));
        const float visc = 12.0f + 48.0f * local_t; // Thick syrupy molten honey viscosity when hot

        const int32_t v0 = t.v[0], v1 = t.v[1], v2 = t.v[2], v3 = t.v[3];
        const float ds[9] = {
            x_[3 * v1 + 0] - x_[3 * v0 + 0], x_[3 * v1 + 1] - x_[3 * v0 + 1], x_[3 * v1 + 2] - x_[3 * v0 + 2],
            x_[3 * v2 + 0] - x_[3 * v0 + 0], x_[3 * v2 + 1] - x_[3 * v0 + 1], x_[3 * v2 + 2] - x_[3 * v0 + 2],
            x_[3 * v3 + 0] - x_[3 * v0 + 0], x_[3 * v3 + 1] - x_[3 * v0 + 1], x_[3 * v3 + 2] - x_[3 * v0 + 2]
        };
        const float ds_dot[9] = {
            (ds[0] - (x_prev_[3 * v1 + 0] - x_prev_[3 * v0 + 0])) * inv_dt,
            (ds[1] - (x_prev_[3 * v1 + 1] - x_prev_[3 * v0 + 1])) * inv_dt,
            (ds[2] - (x_prev_[3 * v1 + 2] - x_prev_[3 * v0 + 2])) * inv_dt,
            (ds[3] - (x_prev_[3 * v2 + 0] - x_prev_[3 * v0 + 0])) * inv_dt,
            (ds[4] - (x_prev_[3 * v2 + 1] - x_prev_[3 * v0 + 1])) * inv_dt,
            (ds[5] - (x_prev_[3 * v2 + 2] - x_prev_[3 * v0 + 2])) * inv_dt,
            (ds[6] - (x_prev_[3 * v3 + 0] - x_prev_[3 * v0 + 0])) * inv_dt,
            (ds[7] - (x_prev_[3 * v3 + 1] - x_prev_[3 * v0 + 1])) * inv_dt,
            (ds[8] - (x_prev_[3 * v3 + 2] - x_prev_[3 * v0 + 2])) * inv_dt
        };

        float F[9], F_dot[9];
        mat3_mul_col(ds, t.dm_inv, F);
        mat3_mul_col(ds_dot, t.dm_inv, F_dot);

        const float dJ[9] = {
            F[4] * F[8] - F[5] * F[7], F[5] * F[6] - F[3] * F[8], F[3] * F[7] - F[4] * F[6],
            F[7] * F[2] - F[8] * F[1], F[8] * F[0] - F[6] * F[2], F[6] * F[1] - F[7] * F[0],
            F[1] * F[5] - F[2] * F[4], F[2] * F[3] - F[0] * F[5], F[0] * F[4] - F[1] * F[3]
        };
        const float J = F[0] * dJ[0] + F[1] * dJ[1] + F[2] * dJ[2];
        const float c_vol = lam * (J - 1.0f) - mu;

        float P[9];
        for (int k = 0; k < 9; ++k) P[k] = mu * F[k] + c_vol * dJ[k] + visc * F_dot[k];

        const float V0 = t.rest_vol;
        float H[9];
        for (int col = 0; col < 3; ++col) {
            for (int row = 0; row < 3; ++row) {
                H[3 * col + row] = V0 * (
                    P[0 + row] * t.dm_inv[0 + col] +
                    P[3 + row] * t.dm_inv[3 + col] +
                    P[6 + row] * t.dm_inv[6 + col]
                );
            }
        }

        grad_[3 * v1 + 0] += H[0]; grad_[3 * v1 + 1] += H[1]; grad_[3 * v1 + 2] += H[2];
        grad_[3 * v2 + 0] += H[3]; grad_[3 * v2 + 1] += H[4]; grad_[3 * v2 + 2] += H[5];
        grad_[3 * v3 + 0] += H[6]; grad_[3 * v3 + 1] += H[7]; grad_[3 * v3 + 2] += H[8];
        grad_[3 * v0 + 0] -= (H[0] + H[3] + H[6]);
        grad_[3 * v0 + 1] -= (H[1] + H[4] + H[7]);
        grad_[3 * v0 + 2] -= (H[2] + H[5] + H[8]);

        // Log-normalized stiffness for [H] heatmap (1 = solid cold steel, 0 = soft molten)
        const float stiff_vis = 1.0f - local_t;
        for (int k = 0; k < 4; ++k) vert_strain_vis_[t.v[k]] = stiff_vis;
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

    // Hearth bed floor contact so deeply sagging molten bar drapes cleanly onto the forge hearth
    constexpr float k_hearth = 900.0f;
    for (size_t i = 0; i < n; ++i) {
        if (pin_mask_[i]) {
            grad_[3 * i + 0] = grad_[3 * i + 1] = grad_[3 * i + 2] = 0.0f;
            continue;
        }
        if (x_[3 * i + 1] < hearth_y_) {
            const float pen = hearth_y_ - x_[3 * i + 1];
            const float vy = (x_[3 * i + 1] - x_prev_[3 * i + 1]) * inv_dt;
            grad_[3 * i + 1] -= k_hearth * pen;
            if (vy < 0.0f) grad_[3 * i + 1] += 3.0f * vy;
        }
    }
}

void LimbaThermalBarMesh::step_simulation(float dt_frame) {
    if (!opt_ || num_verts_ <= 0) return;
    if (dt_frame <= 0.0f) dt_frame = 1.0f / 60.0f;
    dt_frame = std::min(dt_frame, 1.0f / 30.0f);

    const auto t0 = std::chrono::steady_clock::now();

    // Update induction temperature smoothly
    if (heating_) {
        global_temp_ = clampf(global_temp_ + dt_frame * 0.58f, 0.0f, 1.0f);
    } else {
        if (quench_pending_ && global_temp_ > 0.15f) {
            lock_current_shape_as_rest();
            quench_pending_ = false;
        }
        global_temp_ = clampf(global_temp_ - dt_frame * 1.45f, 0.0f, 1.0f);
    }

    const size_t n = static_cast<size_t>(num_verts_);
    const float half_len = bar_len_ * 0.5f;
    for (size_t i = 0; i < n; ++i) {
        const float xn = clampf(std::abs(x_[3 * i + 0]) / half_len, 0.0f, 1.0f);
        vert_temp_[i] = clampf(global_temp_ * (1.0f - std::pow(xn, 2.8f)), 0.0f, 1.0f);
    }

    const float dt = dt_frame / static_cast<float>(substeps_);
    const int32_t iters_per_sub = std::max(4, solver_iterations_ / substeps_);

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
                x_[3 * i + 1] = std::max(x_tilde_[3 * i + 1], hearth_y_ - 0.01f);
                x_[3 * i + 2] = x_tilde_[3 * i + 2];
            }
        }

        opt_->begin_step();
        for (int32_t it = 0; it < iters_per_sub; ++it) {
            eval_gradient(dt);
            opt_->iterate(grad_.data(), it > 0 ? prev_delta_.data() : nullptr, delta_.data());
            for (size_t i = 0; i < n; ++i) {
                if (pin_mask_[i]) {
                    prev_delta_[3 * i + 0] = prev_delta_[3 * i + 1] = prev_delta_[3 * i + 2] = 0.0f;
                    continue;
                }
                const float ox = x_[3 * i + 0], oy = x_[3 * i + 1], oz = x_[3 * i + 2];
                const float nx = ox + delta_[3 * i + 0];
                const float ny = std::max(oy + delta_[3 * i + 1], hearth_y_ - 0.01f);
                const float nz = oz + delta_[3 * i + 2];
                x_[3 * i + 0] = nx; x_[3 * i + 1] = ny; x_[3 * i + 2] = nz;
                prev_delta_[3 * i + 0] = nx - ox;
                prev_delta_[3 * i + 1] = ny - oy;
                prev_delta_[3 * i + 2] = nz - oz;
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

    const auto t1 = std::chrono::steady_clock::now();
    last_step_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++step_count_;

    update_mesh_geometry();
}

void LimbaThermalBarMesh::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint()) return;
    step_simulation(static_cast<float>(delta));
}

int32_t LimbaThermalBarMesh::grab_nearest_vertex(Vector3 ray_origin_world, Vector3 ray_dir_world, float max_dist) {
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
            if (d2 <= 0.24f * 0.24f) {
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

void LimbaThermalBarMesh::update_grab_target(Vector3 target_world) {
    if (grab_vertex_ < 0) return;
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    Vector3 loc = inv_xform.xform(target_world);
    loc.y = std::max(static_cast<float>(loc.y), hearth_y_ + 0.05f);
    grab_target_local_ = loc;
}

void LimbaThermalBarMesh::release_grab() {
    grab_vertex_ = -1;
    grab_cluster_.clear();
}

Vector3 LimbaThermalBarMesh::get_vertex_world_position(int32_t index) const {
    if (index < 0 || index >= num_verts_) return Vector3();
    const Vector3 p(x_[3 * index + 0], x_[3 * index + 1], x_[3 * index + 2]);
    return is_inside_tree() ? get_global_transform().xform(p) : p;
}

void LimbaThermalBarMesh::update_mesh_geometry() {
    mesh_verts_.resize(num_verts_);
    mesh_normals_.resize(num_verts_);
    mesh_colors_.resize(num_verts_);
    Vector3* vw = mesh_verts_.ptrw();
    Vector3* nw = mesh_normals_.ptrw();
    Color*   cw = mesh_colors_.ptrw();

    for (int32_t i = 0; i < num_verts_; ++i) {
        vw[i] = Vector3(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
        nw[i] = Vector3(0.0f, 0.0f, 0.0f);
        cw[i] = Color(vert_strain_vis_[i], vert_temp_[i], 0.0f, 1.0f);
    }
    for (const auto& t : surf_tris_) {
        const Vector3 n = (vw[t.b] - vw[t.a]).cross(vw[t.c] - vw[t.a]);
        nw[t.a] += n; nw[t.b] += n; nw[t.c] += n;
    }
    for (int32_t i = 0; i < num_verts_; ++i) {
        const float len = nw[i].length();
        nw[i] = (len > 1e-8f) ? (nw[i] / len) : Vector3(0.0f, 1.0f, 0.0f);
    }

    mesh_indices_.resize(static_cast<int64_t>(surf_tris_.size() * 3u));
    int32_t* iw = mesh_indices_.ptrw();
    for (size_t ti = 0; ti < surf_tris_.size(); ++ti) {
        iw[3 * ti + 0] = surf_tris_[ti].a;
        iw[3 * ti + 1] = surf_tris_[ti].c;
        iw[3 * ti + 2] = surf_tris_[ti].b;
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
