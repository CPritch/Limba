/*
 * Limba Godot 4 GDExtension — Sliceable Torsion-Buckling Towel Rig
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 */
#include "limba_torsion_towel_mesh.h"

#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/core/class_db.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <queue>

using namespace godot;

namespace {

constexpr float kPi = 3.14159265358979323846f;

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

struct EKey {
    int32_t u, v;
    bool operator<(const EKey& o) const {
        return (u < o.u) || (u == o.u && v < o.v);
    }
};

inline uint32_t h_cell(int32_t cx, int32_t cy, int32_t cz, int32_t buckets) {
    const uint32_t h = static_cast<uint32_t>(cx) * 73856093u
                     ^ static_cast<uint32_t>(cy) * 19349663u
                     ^ static_cast<uint32_t>(cz) * 83492791u;
    return h & static_cast<uint32_t>(buckets - 1);
}

} // namespace

void LimbaTorsionTowelMesh::_bind_methods() {
    ClassDB::bind_method(D_METHOD("reset_towel"), &LimbaTorsionTowelMesh::reset_towel);
    ClassDB::bind_method(D_METHOD("set_twist_mode", "mode"), &LimbaTorsionTowelMesh::set_twist_mode);
    ClassDB::bind_method(D_METHOD("get_twist_mode"), &LimbaTorsionTowelMesh::get_twist_mode);
    ClassDB::bind_method(D_METHOD("get_twist_angle"), &LimbaTorsionTowelMesh::get_twist_angle);
    ClassDB::bind_method(D_METHOD("get_end_half_span"), &LimbaTorsionTowelMesh::get_end_half_span);
    ClassDB::bind_method(D_METHOD("step_simulation", "dt"), &LimbaTorsionTowelMesh::step_simulation);

    ClassDB::bind_method(D_METHOD("grab_nearest_vertex", "ray_origin_world", "ray_dir_world", "max_dist"),
                         &LimbaTorsionTowelMesh::grab_nearest_vertex, DEFVAL(0.35f));
    ClassDB::bind_method(D_METHOD("update_grab_target", "target_world"), &LimbaTorsionTowelMesh::update_grab_target);
    ClassDB::bind_method(D_METHOD("release_grab"), &LimbaTorsionTowelMesh::release_grab);
    ClassDB::bind_method(D_METHOD("slice_by_screen_sweep", "cam_origin_world", "ray_prev_world", "ray_curr_world", "max_reach"),
                         &LimbaTorsionTowelMesh::slice_by_screen_sweep, DEFVAL(11.0f));
    ClassDB::bind_method(D_METHOD("get_vertex_world_position", "index"), &LimbaTorsionTowelMesh::get_vertex_world_position);

    ClassDB::bind_method(D_METHOD("get_last_step_ms"), &LimbaTorsionTowelMesh::get_last_step_ms);
    ClassDB::bind_method(D_METHOD("get_num_vertices"), &LimbaTorsionTowelMesh::get_num_vertices);
    ClassDB::bind_method(D_METHOD("get_cut_count"), &LimbaTorsionTowelMesh::get_cut_count);
}

void LimbaTorsionTowelMesh::_ready() {
    build_towel();
    set_physics_process(true);
}

void LimbaTorsionTowelMesh::reset_towel() {
    grab_vertex_ = -1;
    grab_cluster_.clear();
    twist_angle_ = 0.0f;
    twist_dir_ = 1;
    build_towel();
}

void LimbaTorsionTowelMesh::set_twist_mode(int32_t mode) {
    twist_dir_ = mode < 0 ? -1 : (mode > 0 ? 1 : 0);
}

float LimbaTorsionTowelMesh::get_end_half_span() const {
    // Allow subtle axial inward travel as twist climbs so genuine plectoneme supercoils buckle cleanly!
    const float frac = clampf(std::abs(twist_angle_) / max_twist_, 0.0f, 1.0f);
    return (towel_len_ * 0.5f) - 0.14f * frac * frac;
}

void LimbaTorsionTowelMesh::build_towel() {
    num_verts_ = n_x_ * n_th_;
    initial_verts_ = num_verts_;
    cut_count_ = 0;
    const size_t n = static_cast<size_t>(num_verts_);

    x_.assign(3u * n, 0.0f);
    x_prev_.assign(3u * n, 0.0f);
    x_tilde_.assign(3u * n, 0.0f);
    v_.assign(3u * n, 0.0f);
    v_impulse_.assign(3u * n, 0.0f);
    vert_mass_.assign(n, total_mass_ / static_cast<float>(n));
    vert_s_.assign(n, 0.0f);
    vert_th0_.assign(n, 0.0f);
    end_side_.assign(n, 0);
    pin_mask_.assign(n, 0);
    vert_strain_vis_.assign(n, 0.0f);
    tris_.clear();
    severed_tri_pairs_.clear();

    for (int32_t ix = 0; ix < n_x_; ++ix) {
        const float s = static_cast<float>(ix) / static_cast<float>(n_x_ - 1);
        const float px = (s - 0.5f) * towel_len_;
        for (int32_t it = 0; it < n_th_; ++it) {
            const int32_t vi = ix * n_th_ + it;
            const float th = (2.0f * kPi * static_cast<float>(it)) / static_cast<float>(n_th_);
            // Subtle micro-imperfection breaks exact rotational symmetry so Yoshimura diamonds buckle organically!
            const float imp = 0.003f * std::sin(3.0f * th + 4.0f * kPi * s);
            const float r = towel_radius_ + imp;
            x_[3 * vi + 0] = px;
            x_[3 * vi + 1] = axis_y_ + r * std::sin(th);
            x_[3 * vi + 2] = r * std::cos(th);
            vert_s_[vi] = s;
            vert_th0_[vi] = th;
            if (ix == 0) {
                end_side_[vi] = -1;
                pin_mask_[vi] = 1;
            } else if (ix == n_x_ - 1) {
                end_side_[vi] = +1;
                pin_mask_[vi] = 1;
            }
        }
    }
    x_prev_ = x_;

    int32_t qid = 0;
    for (int32_t ix = 0; ix < n_x_ - 1; ++ix) {
        for (int32_t it = 0; it < n_th_; ++it) {
            const int32_t it_n = (it + 1) % n_th_;
            const int32_t v00 = ix * n_th_ + it;
            const int32_t v10 = (ix + 1) * n_th_ + it;
            const int32_t v01 = ix * n_th_ + it_n;
            const int32_t v11 = (ix + 1) * n_th_ + it_n;
            // Outward radial normal: (+X) x (+dth) = (1,0,0) x (0, cos, -sin) = (0, sin, cos) = radially outward!
            if (((ix + it) & 1) == 0) {
                tris_.push_back(Tri{v00, v10, v11, qid});
                tris_.push_back(Tri{v00, v11, v01, qid});
            } else {
                tris_.push_back(Tri{v00, v10, v01, qid});
                tris_.push_back(Tri{v10, v11, v01, qid});
            }
            ++qid;
        }
    }

    hash_head_.assign(kHashBuckets, -1);
    rebuild_springs_and_optimizer();

    array_mesh_.instantiate();
    set_mesh(array_mesh_);
    if (get_material_override().is_null()) {
        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_albedo(Color(0.84f, 0.78f, 0.68f));
        mat->set_roughness(0.75f);
        mat->set_cull_mode(BaseMaterial3D::CULL_DISABLED);
        set_material_override(mat);
    }

    step_count_ = 0;
    update_mesh_geometry();
}

void LimbaTorsionTowelMesh::rebuild_springs_and_optimizer() {
    const size_t n = static_cast<size_t>(num_verts_);
    grad_.assign(3u * n, 0.0f);
    delta_.assign(3u * n, 0.0f);
    prev_delta_.assign(3u * n, 0.0f);
    hash_next_.assign(n, -1);

    // Analytical cylindrical rest distance between any two vertices from (vert_s_, vert_th0_)
    auto cyl_rest_dist = [&](int32_t a, int32_t b) -> float {
        const float dx = (vert_s_[b] - vert_s_[a]) * towel_len_;
        float dth = std::abs(vert_th0_[b] - vert_th0_[a]);
        if (dth > kPi) dth = 2.0f * kPi - dth;
        const float chord = 2.0f * towel_radius_ * std::sin(0.5f * dth);
        return std::max(std::sqrt(dx * dx + chord * chord), 1e-5f);
    };

    vert_mass_.assign(n, total_mass_ / static_cast<float>(std::max<int32_t>(initial_verts_, 1)));

    std::map<EKey, uint8_t> sp_map;
    auto add_sp = [&](int32_t u, int32_t v, uint8_t kind) {
        if (u == v) return;
        EKey key = (u < v) ? EKey{u, v} : EKey{v, u};
        auto it = sp_map.find(key);
        if (it == sp_map.end() || kind < it->second) sp_map[key] = kind;
    };

    struct TriOpp { int32_t ti; int32_t opp; };
    std::map<EKey, std::vector<TriOpp>> edge_tris;

    for (size_t ti = 0; ti < tris_.size(); ++ti) {
        const auto& t = tris_[ti];
        const std::array<std::array<int32_t, 3>, 3> es = {{{t.a, t.b, t.c}, {t.b, t.c, t.a}, {t.c, t.a, t.b}}};
        for (const auto& e : es) {
            const int32_t u = e[0], v = e[1], opp = e[2];
            const bool is_diag = (std::abs(vert_s_[u] - vert_s_[v]) > 1e-4f) && (std::abs(vert_th0_[u] - vert_th0_[v]) > 1e-4f);
            add_sp(u, v, is_diag ? 1 : 0);
            EKey key = (u < v) ? EKey{u, v} : EKey{v, u};
            edge_tris[key].push_back(TriOpp{static_cast<int32_t>(ti), opp});
        }
    }

    for (const auto& kv : edge_tris) {
        if (kv.second.size() == 2u) {
            const int32_t t0 = kv.second[0].ti, t1 = kv.second[1].ti;
            if (severed_tri_pairs_.count(pack_pair(t0, t1)) > 0u) continue;
            const int32_t o0 = kv.second[0].opp, o1 = kv.second[1].opp;
            if (tris_[t0].quad_id == tris_[t1].quad_id) {
                add_sp(o0, o1, 1);
            } else {
                add_sp(o0, o1, 2);
            }
        }
    }

    springs_.clear();
    springs_.reserve(sp_map.size());
    std::vector<int32_t> graph_edges;
    graph_edges.reserve(sp_map.size() * 2u);

    for (const auto& kv : sp_map) {
        const int32_t a = kv.first.u, b = kv.first.v;
        const uint8_t kind = kv.second;
        float k = stiffness_;
        if (kind == 1) k *= 0.48f;
        if (kind == 2) k *= 0.022f; // Crisp woven terry bending stiffness
        springs_.push_back(Spring{a, b, cyl_rest_dist(a, b), k, kind});
        if (kind <= 1) {
            graph_edges.push_back(a);
            graph_edges.push_back(b);
        }
    }

    const float dt_nom = (1.0f / 60.0f) / static_cast<float>(substeps_);
    LimbaConfig cfg = limba_substep_config(dt_nom);
    cfg.max_step = 0.045f;
    auto opt = limba::Optimizer::from_edges(num_verts_, graph_edges.data(), static_cast<int32_t>(graph_edges.size() / 2u), pin_mask_.data(), &cfg);
    opt_ = std::make_unique<limba::Optimizer>(std::move(opt));
}

int32_t LimbaTorsionTowelMesh::split_severed_vertices(const std::vector<int32_t>& candidate_verts) {
    if (candidate_verts.empty()) return 0;

    std::vector<std::vector<int32_t>> vert_tris(static_cast<size_t>(num_verts_));
    for (size_t ti = 0; ti < tris_.size(); ++ti) {
        vert_tris[tris_[ti].a].push_back(static_cast<int32_t>(ti));
        vert_tris[tris_[ti].b].push_back(static_cast<int32_t>(ti));
        vert_tris[tris_[ti].c].push_back(static_cast<int32_t>(ti));
    }

    std::vector<int32_t> uverts = candidate_verts;
    std::sort(uverts.begin(), uverts.end());
    uverts.erase(std::unique(uverts.begin(), uverts.end()), uverts.end());

    int32_t splits = 0;
    for (int32_t w : uverts) {
        if (w < 0 || w >= static_cast<int32_t>(vert_tris.size())) continue;
        const auto& inc = vert_tris[w];
        const size_t k = inc.size();
        if (k <= 1u) continue;

        auto connected = [&](int32_t ta, int32_t tb) -> bool {
            if (severed_tri_pairs_.count(pack_pair(ta, tb)) > 0u) return false;
            const auto& A = tris_[ta];
            const auto& B = tris_[tb];
            const int32_t av[3] = {A.a, A.b, A.c};
            const int32_t bv[3] = {B.a, B.b, B.c};
            int32_t shared = 0;
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) if (av[i] == bv[j]) ++shared;
            return shared >= 2;
        };

        std::vector<int32_t> comp(k, -1);
        int32_t nc = 0;
        for (size_t s = 0; s < k; ++s) {
            if (comp[s] >= 0) continue;
            std::queue<size_t> q;
            q.push(s);
            comp[s] = nc;
            while (!q.empty()) {
                const size_t cur = q.front();
                q.pop();
                for (size_t nxt = 0; nxt < k; ++nxt) {
                    if (comp[nxt] < 0 && connected(inc[cur], inc[nxt])) {
                        comp[nxt] = nc;
                        q.push(nxt);
                    }
                }
            }
            ++nc;
        }
        if (nc <= 1) continue;

        for (int32_t c = 1; c < nc; ++c) {
            const int32_t w_new = num_verts_++;
            ++splits;
            x_.push_back(x_[3 * w + 0]); x_.push_back(x_[3 * w + 1]); x_.push_back(x_[3 * w + 2]);
            x_prev_.push_back(x_prev_[3 * w + 0]); x_prev_.push_back(x_prev_[3 * w + 1]); x_prev_.push_back(x_prev_[3 * w + 2]);
            x_tilde_.push_back(x_tilde_[3 * w + 0]); x_tilde_.push_back(x_tilde_[3 * w + 1]); x_tilde_.push_back(x_tilde_[3 * w + 2]);
            v_.push_back(v_[3 * w + 0]); v_.push_back(v_[3 * w + 1]); v_.push_back(v_[3 * w + 2]);
            v_impulse_.push_back(0.0f); v_impulse_.push_back(0.0f); v_impulse_.push_back(0.0f);
            vert_mass_.push_back(vert_mass_[w]);
            vert_s_.push_back(vert_s_[w]);
            vert_th0_.push_back(vert_th0_[w]);
            end_side_.push_back(end_side_[w]);
            pin_mask_.push_back(pin_mask_[w]);
            vert_strain_vis_.push_back(vert_strain_vis_[w]);

            for (size_t i = 0; i < k; ++i) {
                if (comp[i] != c) continue;
                auto& t = tris_[inc[i]];
                if (t.a == w) t.a = w_new;
                if (t.b == w) t.b = w_new;
                if (t.c == w) t.c = w_new;
            }
        }
    }
    return splits;
}

int32_t LimbaTorsionTowelMesh::slice_by_screen_sweep(
    Vector3 cam_origin_world, Vector3 ray_prev_world, Vector3 ray_curr_world, float max_reach
) {
    if (num_verts_ <= 0 || tris_.empty()) return 0;
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    const Vector3 cam = inv_xform.xform(cam_origin_world);
    const Vector3 rd_p = inv_xform.basis.xform(ray_prev_world).normalized();
    const Vector3 rd_c = inv_xform.basis.xform(ray_curr_world).normalized();
    const Vector3 cross_pc = rd_p.cross(rd_c);
    if (cross_pc.length_squared() < 1e-10f) return 0;

    const Vector3 plane_n = cross_pc.normalized();
    const Vector3 side_a = plane_n.cross(rd_p).normalized();
    const Vector3 side_b = rd_c.cross(plane_n).normalized();
    const Vector3 mid_rd = (rd_p + rd_c).normalized();

    std::map<EKey, std::vector<int32_t>> edge_tris;
    for (size_t ti = 0; ti < tris_.size(); ++ti) {
        const auto& t = tris_[ti];
        const std::array<std::pair<int32_t, int32_t>, 3> es = {{{t.a, t.b}, {t.b, t.c}, {t.c, t.a}}};
        for (const auto& e : es) {
            EKey key = (e.first < e.second) ? EKey{e.first, e.second} : EKey{e.second, e.first};
            edge_tris[key].push_back(static_cast<int32_t>(ti));
        }
    }

    std::vector<int32_t> affected;
    int32_t newly_severed = 0;

    for (const auto& kv : edge_tris) {
        if (kv.second.size() != 2u) continue;
        const int32_t t0 = kv.second[0], t1 = kv.second[1];
        const uint64_t pk = pack_pair(t0, t1);
        if (severed_tri_pairs_.count(pk) > 0u) continue;

        const int32_t u = kv.first.u, v = kv.first.v;
        const Vector3 pu(x_[3 * u + 0], x_[3 * u + 1], x_[3 * u + 2]);
        const Vector3 pv(x_[3 * v + 0], x_[3 * v + 1], x_[3 * v + 2]);
        const float d0 = (pu - cam).dot(plane_n);
        const float d1 = (pv - cam).dot(plane_n);
        if (d0 * d1 > 0.0f) continue;
        const float denom = d0 - d1;
        if (std::abs(denom) < 1e-7f) continue;

        const Vector3 q = pu + (pv - pu) * clampf(d0 / denom, 0.0f, 1.0f);
        const Vector3 rel = q - cam;
        const float dist = rel.length();
        if (dist > max_reach || rel.dot(mid_rd) <= 0.0f) continue;
        if (rel.dot(side_a) < -0.02f * dist || rel.dot(side_b) < -0.02f * dist) continue;

        severed_tri_pairs_.insert(pk);
        affected.push_back(u);
        affected.push_back(v);
        ++newly_severed;
    }

    if (newly_severed > 0) {
        cut_count_ += newly_severed;
        split_severed_vertices(affected);
        rebuild_springs_and_optimizer();
        update_mesh_geometry();
    }
    return newly_severed;
}

void LimbaTorsionTowelMesh::update_clamped_rings() {
    const float half_span = get_end_half_span();
    for (int32_t i = 0; i < num_verts_; ++i) {
        if (end_side_[i] == 0) continue;
        const float side = static_cast<float>(end_side_[i]);
        const float th = vert_th0_[i] + side * twist_angle_;
        x_[3 * i + 0] = side * half_span;
        x_[3 * i + 1] = axis_y_ + towel_radius_ * std::sin(th);
        x_[3 * i + 2] = towel_radius_ * std::cos(th);
    }
}

void LimbaTorsionTowelMesh::eval_gradient(float dt) {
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
            const float st = clampf(std::abs(dist - s.rest_len) / std::max(s.rest_len, 1e-4f) * 6.5f, 0.0f, 1.0f);
            if (st > vert_strain_vis_[s.a]) vert_strain_vis_[s.a] = st;
            if (st > vert_strain_vis_[s.b]) vert_strain_vis_[s.b] = st;
        }
    }

    // Normal aerodynamic drag (0% global tangential damping)
    constexpr float aero = 0.65f;
    for (const auto& t : tris_) {
        const int32_t i0 = t.a, i1 = t.b, i2 = t.c;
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

    // Spatial-hash cloth self-contact so wrung supercoil folds stay thick & chunky (never collapse to 0-radius)
    constexpr float cell = 0.055f;
    constexpr float inv_cell = 1.0f / cell;
    constexpr float r_self = 0.044f;
    constexpr float r_self2 = r_self * r_self;
    constexpr float k_self = 360.0f;

    std::fill(hash_head_.begin(), hash_head_.end(), -1);
    for (int32_t i = 0; i < num_verts_; ++i) {
        const uint32_t b = h_cell(
            static_cast<int32_t>(std::floor(x_[3 * i + 0] * inv_cell)),
            static_cast<int32_t>(std::floor(x_[3 * i + 1] * inv_cell)),
            static_cast<int32_t>(std::floor(x_[3 * i + 2] * inv_cell)),
            kHashBuckets
        );
        hash_next_[i] = hash_head_[b];
        hash_head_[b] = i;
    }

    for (int32_t i = 0; i < num_verts_; ++i) {
        if (pin_mask_[i]) continue;
        const float xi = x_[3 * i + 0], yi = x_[3 * i + 1], zi = x_[3 * i + 2];
        const int32_t cx = static_cast<int32_t>(std::floor(xi * inv_cell));
        const int32_t cy = static_cast<int32_t>(std::floor(yi * inv_cell));
        const int32_t cz = static_cast<int32_t>(std::floor(zi * inv_cell));
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const uint32_t b = h_cell(cx + dx, cy + dy, cz + dz, kHashBuckets);
                    for (int32_t j = hash_head_[b]; j >= 0; j = hash_next_[j]) {
                        if (j <= i) continue;
                        // Skip immediate rest neighbors along cylinder
                        if (std::abs(vert_s_[i] - vert_s_[j]) < 0.085f) {
                            float dth = std::abs(vert_th0_[i] - vert_th0_[j]);
                            if (dth > kPi) dth = 2.0f * kPi - dth;
                            if (dth < 0.72f) continue;
                        }
                        const float rx = xi - x_[3 * j + 0];
                        const float ry = yi - x_[3 * j + 1];
                        const float rz = zi - x_[3 * j + 2];
                        const float d2 = rx * rx + ry * ry + rz * rz;
                        if (d2 >= r_self2 || d2 < 1e-10f) continue;
                        const float d = std::sqrt(d2);
                        const float f = k_self * (r_self - d) / d;
                        grad_[3 * i + 0] -= f * rx; grad_[3 * i + 1] -= f * ry; grad_[3 * i + 2] -= f * rz;
                        if (!pin_mask_[j]) {
                            grad_[3 * j + 0] += f * rx; grad_[3 * j + 1] += f * ry; grad_[3 * j + 2] += f * rz;
                        }
                    }
                }
            }
        }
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

    // Gentle floor landing for sliced halves
    for (size_t i = 0; i < n; ++i) {
        if (pin_mask_[i]) {
            grad_[3 * i + 0] = grad_[3 * i + 1] = grad_[3 * i + 2] = 0.0f;
            continue;
        }
        if (x_[3 * i + 1] < 0.04f) {
            grad_[3 * i + 1] -= 420.0f * (0.04f - x_[3 * i + 1]);
            const float vy = (x_[3 * i + 1] - x_prev_[3 * i + 1]) * inv_dt;
            if (vy < 0.0f) grad_[3 * i + 1] += 2.0f * vy;
        }
    }
}

void LimbaTorsionTowelMesh::step_simulation(float dt_frame) {
    if (!opt_ || num_verts_ <= 0) return;
    if (dt_frame <= 0.0f) dt_frame = 1.0f / 60.0f;
    dt_frame = std::min(dt_frame, 1.0f / 30.0f);

    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = static_cast<size_t>(num_verts_);
    const float dt = dt_frame / static_cast<float>(substeps_);
    const int32_t iters_per_sub = std::max(4, solver_iterations_ / substeps_);

    for (size_t i = 0; i < n; ++i) {
        if (!pin_mask_[i]) {
            v_[3 * i + 0] += v_impulse_[3 * i + 0];
            v_[3 * i + 1] += v_impulse_[3 * i + 1];
            v_[3 * i + 2] += v_impulse_[3 * i + 2];
        }
        v_impulse_[3 * i + 0] = v_impulse_[3 * i + 1] = v_impulse_[3 * i + 2] = 0.0f;
    }

    for (int32_t sub = 0; sub < substeps_; ++sub) {
        // Advance motorized end rings smoothly (pause automatically at peak supercoil or zero!)
        if (twist_dir_ > 0 && twist_angle_ < max_twist_) {
            twist_angle_ = std::min(max_twist_, twist_angle_ + twist_speed_ * dt);
        } else if (twist_dir_ < 0 && twist_angle_ > 0.0f) {
            twist_angle_ = std::max(0.0f, twist_angle_ - twist_speed_ * 1.4f * dt);
        }

        x_prev_ = x_;
        update_clamped_rings();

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
                x_[3 * i + 1] = std::max(x_tilde_[3 * i + 1], 0.02f);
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
                const float ny = std::max(oy + delta_[3 * i + 1], 0.02f);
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

void LimbaTorsionTowelMesh::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint()) return;
    step_simulation(static_cast<float>(delta));
}

int32_t LimbaTorsionTowelMesh::grab_nearest_vertex(Vector3 ray_origin_world, Vector3 ray_dir_world, float max_dist) {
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
        if (d2 < best_d2) { best_d2 = d2; best_idx = i; }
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

void LimbaTorsionTowelMesh::update_grab_target(Vector3 target_world) {
    if (grab_vertex_ < 0) return;
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    grab_target_local_ = inv_xform.xform(target_world);
}

void LimbaTorsionTowelMesh::release_grab() {
    grab_vertex_ = -1;
    grab_cluster_.clear();
}

Vector3 LimbaTorsionTowelMesh::get_vertex_world_position(int32_t index) const {
    if (index < 0 || index >= num_verts_) return Vector3();
    const Vector3 p(x_[3 * index + 0], x_[3 * index + 1], x_[3 * index + 2]);
    return is_inside_tree() ? get_global_transform().xform(p) : p;
}

void LimbaTorsionTowelMesh::update_mesh_geometry() {
    mesh_verts_.resize(num_verts_);
    mesh_normals_.resize(num_verts_);
    mesh_uvs_.resize(num_verts_);
    mesh_colors_.resize(num_verts_);
    Vector3* vw = mesh_verts_.ptrw();
    Vector3* nw = mesh_normals_.ptrw();
    Vector2* uw = mesh_uvs_.ptrw();
    Color*   cw = mesh_colors_.ptrw();

    for (int32_t i = 0; i < num_verts_; ++i) {
        vw[i] = Vector3(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
        nw[i] = Vector3(0.0f, 0.0f, 0.0f);
        // Seamless rest-space striping coords: UV.x = axial s, UV.y = cos(th0)
        uw[i] = Vector2(vert_s_[i], vert_th0_[i] / (2.0f * kPi));
        cw[i] = Color(vert_strain_vis_[i], std::sin(vert_th0_[i]) * 0.5f + 0.5f, std::cos(vert_th0_[i]) * 0.5f + 0.5f, 1.0f);
    }

    for (const auto& t : tris_) {
        const Vector3 n = (vw[t.b] - vw[t.a]).cross(vw[t.c] - vw[t.a]);
        nw[t.a] += n; nw[t.b] += n; nw[t.c] += n;
    }
    for (int32_t i = 0; i < num_verts_; ++i) {
        const float len = nw[i].length();
        nw[i] = (len > 1e-8f) ? (nw[i] / len) : Vector3(0.0f, 1.0f, 0.0f);
    }

    mesh_indices_.resize(static_cast<int64_t>(tris_.size() * 3u));
    int32_t* iw = mesh_indices_.ptrw();
    for (size_t ti = 0; ti < tris_.size(); ++ti) {
        iw[3 * ti + 0] = tris_[ti].a;
        iw[3 * ti + 1] = tris_[ti].c;
        iw[3 * ti + 2] = tris_[ti].b;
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
