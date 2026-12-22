/*
 * Limba Godot 4 GDExtension — Destructible, Sliceable Multi-Material Woven Banner
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 */
#include "limba_tear_banner_mesh.h"

#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/core/class_db.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <queue>
#include <unordered_map>

using namespace godot;

namespace {

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

struct EdgeKey {
    int32_t u;
    int32_t v;
    bool operator<(const EdgeKey& o) const {
        return (u < o.u) || (u == o.u && v < o.v);
    }
};

} // namespace

void LimbaTearBannerMesh::_bind_methods() {
    ClassDB::bind_method(D_METHOD("reset_banner"), &LimbaTearBannerMesh::reset_banner);
    ClassDB::bind_method(D_METHOD("step_simulation", "dt"), &LimbaTearBannerMesh::step_simulation);

    ClassDB::bind_method(D_METHOD("grab_nearest_vertex", "ray_origin_world", "ray_dir_world", "max_dist"),
                         &LimbaTearBannerMesh::grab_nearest_vertex, DEFVAL(0.35f));
    ClassDB::bind_method(D_METHOD("update_grab_target", "target_world"), &LimbaTearBannerMesh::update_grab_target);
    ClassDB::bind_method(D_METHOD("release_grab"), &LimbaTearBannerMesh::release_grab);
    ClassDB::bind_method(D_METHOD("apply_world_impulse", "hit_world", "impulse_world", "radius"),
                         &LimbaTearBannerMesh::apply_world_impulse, DEFVAL(0.45f));
    ClassDB::bind_method(D_METHOD("slice_by_screen_sweep", "cam_origin_world", "ray_prev_world", "ray_curr_world", "max_reach"),
                         &LimbaTearBannerMesh::slice_by_screen_sweep, DEFVAL(10.0f));
    ClassDB::bind_method(D_METHOD("get_vertex_world_position", "index"), &LimbaTearBannerMesh::get_vertex_world_position);

    ClassDB::bind_method(D_METHOD("get_last_step_ms"), &LimbaTearBannerMesh::get_last_step_ms);
    ClassDB::bind_method(D_METHOD("get_num_vertices"), &LimbaTearBannerMesh::get_num_vertices);
    ClassDB::bind_method(D_METHOD("get_initial_vertices"), &LimbaTearBannerMesh::get_initial_vertices);
    ClassDB::bind_method(D_METHOD("get_cut_count"), &LimbaTearBannerMesh::get_cut_count);
    ClassDB::bind_method(D_METHOD("get_step_count"), &LimbaTearBannerMesh::get_step_count);

    ClassDB::bind_method(D_METHOD("set_grid_x", "v"), &LimbaTearBannerMesh::set_grid_x);
    ClassDB::bind_method(D_METHOD("get_grid_x"), &LimbaTearBannerMesh::get_grid_x);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "grid_x", PROPERTY_HINT_RANGE, "8,48,1"), "set_grid_x", "get_grid_x");

    ClassDB::bind_method(D_METHOD("set_grid_z", "v"), &LimbaTearBannerMesh::set_grid_z);
    ClassDB::bind_method(D_METHOD("get_grid_z"), &LimbaTearBannerMesh::get_grid_z);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "grid_z", PROPERTY_HINT_RANGE, "8,64,1"), "set_grid_z", "get_grid_z");

    ClassDB::bind_method(D_METHOD("set_banner_width", "v"), &LimbaTearBannerMesh::set_banner_width);
    ClassDB::bind_method(D_METHOD("get_banner_width"), &LimbaTearBannerMesh::get_banner_width);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "banner_width", PROPERTY_HINT_RANGE, "0.5,4.0,0.05"), "set_banner_width", "get_banner_width");

    ClassDB::bind_method(D_METHOD("set_banner_height", "v"), &LimbaTearBannerMesh::set_banner_height);
    ClassDB::bind_method(D_METHOD("get_banner_height"), &LimbaTearBannerMesh::get_banner_height);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "banner_height", PROPERTY_HINT_RANGE, "0.5,5.0,0.05"), "set_banner_height", "get_banner_height");

    ClassDB::bind_method(D_METHOD("set_top_y", "v"), &LimbaTearBannerMesh::set_top_y);
    ClassDB::bind_method(D_METHOD("get_top_y"), &LimbaTearBannerMesh::get_top_y);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "top_y", PROPERTY_HINT_RANGE, "0.5,5.0,0.05"), "set_top_y", "get_top_y");

    ClassDB::bind_method(D_METHOD("set_banner_style", "v"), &LimbaTearBannerMesh::set_banner_style);
    ClassDB::bind_method(D_METHOD("get_banner_style"), &LimbaTearBannerMesh::get_banner_style);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "banner_style", PROPERTY_HINT_ENUM, "Crimson Gold Sigil,Indigo Silver Crest"), "set_banner_style", "get_banner_style");

    ClassDB::bind_method(D_METHOD("set_stiffness_contrast", "v"), &LimbaTearBannerMesh::set_stiffness_contrast);
    ClassDB::bind_method(D_METHOD("get_stiffness_contrast"), &LimbaTearBannerMesh::get_stiffness_contrast);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "stiffness_contrast", PROPERTY_HINT_RANGE, "1.0,500.0,1.0"), "set_stiffness_contrast", "get_stiffness_contrast");

    ClassDB::bind_method(D_METHOD("set_wind_force", "v"), &LimbaTearBannerMesh::set_wind_force);
    ClassDB::bind_method(D_METHOD("get_wind_force"), &LimbaTearBannerMesh::get_wind_force);
    ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "wind_force"), "set_wind_force", "get_wind_force");

    ClassDB::bind_method(D_METHOD("set_tearing_enabled", "v"), &LimbaTearBannerMesh::set_tearing_enabled);
    ClassDB::bind_method(D_METHOD("get_tearing_enabled"), &LimbaTearBannerMesh::get_tearing_enabled);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "tearing_enabled"), "set_tearing_enabled", "get_tearing_enabled");
}

void LimbaTearBannerMesh::_ready() {
    build_banner();
    set_physics_process(true);
}

void LimbaTearBannerMesh::reset_banner() {
    grab_vertex_ = -1;
    grab_cluster_.clear();
    build_banner();
}

float LimbaTearBannerMesh::compute_sigil_weight(float u, float w) const {
    // Outer woven brocade border frame
    const bool border = (u < 0.085f || u > 0.915f || w < 0.055f || w > 0.945f);
    if (border) return 1.0f;

    if (banner_style_ == 0) {
        // Style 0: Venetian Crimson + Thick Woven Gold Limba Diamond & Geometric L-Crest
        const float du = (u - 0.50f) / 0.28f;
        const float dw = (w - 0.44f) / 0.20f;
        const float diamond = std::abs(du) + std::abs(dw);
        const bool shield_ring = (diamond >= 0.78f && diamond <= 1.06f);

        // Bold geometric L-monogram inside the diamond shield
        const bool l_stem = (std::abs(u - 0.445f) < 0.042f) && (w >= 0.34f && w <= 0.525f);
        const bool l_foot = (std::abs(w - 0.505f) < 0.028f) && (u >= 0.405f && u <= 0.595f);

        // Woven lower decorative hem bar
        const bool hem_bar = (w >= 0.84f && w <= 0.885f);

        return (shield_ring || l_stem || l_foot || hem_bar) ? 1.0f : 0.0f;
    } else {
        // Style 1: Midnight Indigo + Thick Woven Silver Sunburst Medallion & Spine
        const float du = (u - 0.50f) / 0.25f;
        const float dw = (w - 0.44f) / 0.175f;
        const float r = std::sqrt(du * du + dw * dw);
        const bool ring = (r >= 0.76f && r <= 1.04f);

        // 4-point compass star + center boss
        const bool star_v = (std::abs(du) < 0.16f) && (std::abs(dw) < 0.78f);
        const bool star_h = (std::abs(dw) < 0.16f) && (std::abs(du) < 0.78f);
        const bool boss = (r < 0.28f);

        // Upper & lower woven architectural bands
        const bool bands = (w >= 0.125f && w <= 0.16f) || (w >= 0.84f && w <= 0.88f);

        return (ring || star_v || star_h || boss || bands) ? 1.0f : 0.0f;
    }
}

void LimbaTearBannerMesh::build_banner() {
    const int32_t nx = grid_x_;
    const int32_t nz = grid_z_;
    num_verts_ = nx * nz;
    initial_verts_ = num_verts_;
    cut_count_ = 0;
    sim_time_ = 0.0f;

    const size_t n = static_cast<size_t>(num_verts_);
    x_.assign(3u * n, 0.0f);
    x_prev_.assign(3u * n, 0.0f);
    x_tilde_.assign(3u * n, 0.0f);
    v_.assign(3u * n, 0.0f);
    v_impulse_.assign(3u * n, 0.0f);
    vert_mass_.assign(n, 0.0f);
    vert_u_.assign(n, 0.0f);
    vert_w_.assign(n, 0.0f);
    stiff_weight_.assign(n, 0.0f);
    pin_mask_.assign(n, 0);
    tris_.clear();
    severed_tri_pairs_.clear();

    for (int32_t iz = 0; iz < nz; ++iz) {
        const float w = static_cast<float>(iz) / static_cast<float>(nz - 1);
        const float py = top_y_ - w * banner_height_;
        for (int32_t ix = 0; ix < nx; ++ix) {
            const int32_t vi = iz * nx + ix;
            const float u = static_cast<float>(ix) / static_cast<float>(nx - 1);
            const float px = (u - 0.5f) * banner_width_;
            const float ripple = 0.012f * std::sin(u * 9.0f) * std::sin(w * 6.0f);

            x_[3 * vi + 0] = px;
            x_[3 * vi + 1] = py;
            x_[3 * vi + 2] = ripple;
            vert_u_[static_cast<size_t>(vi)] = u;
            vert_w_[static_cast<size_t>(vi)] = w;
            stiff_weight_[static_cast<size_t>(vi)] = compute_sigil_weight(u, w);

            // Hang cleanly from top gantry clasps along iz == 0
            if (iz == 0) {
                if (ix <= 2 || ix >= nx - 3 || std::abs(ix - nx / 2) <= 1 || std::abs(ix - nx / 4) <= 1 || std::abs(ix - (3 * nx) / 4) <= 1) {
                    pin_mask_[static_cast<size_t>(vi)] = 1;
                }
            }
        }
    }
    x_prev_ = x_;

    // Alternating quad triangulation (consistent outward +Z normal: (b - a) x (c - a))
    tris_.reserve(static_cast<size_t>((nx - 1) * (nz - 1) * 2));
    int32_t qid = 0;
    for (int32_t iz = 0; iz < nz - 1; ++iz) {
        for (int32_t ix = 0; ix < nx - 1; ++ix) {
            const int32_t v00 = iz * nx + ix;
            const int32_t v10 = v00 + 1;
            const int32_t v01 = v00 + nx;
            const int32_t v11 = v01 + 1;
            // v10 is +X, v01 is -Y -> (v01 - v00) x (v10 - v00) = (0,-1,0) x (1,0,0) = (0,0,+1)
            if (((ix + iz) & 1) == 0) {
                tris_.push_back(Tri{v00, v01, v11, qid});
                tris_.push_back(Tri{v00, v11, v10, qid});
            } else {
                tris_.push_back(Tri{v00, v01, v10, qid});
                tris_.push_back(Tri{v10, v01, v11, qid});
            }
            ++qid;
        }
    }

    rebuild_springs_and_optimizer();

    array_mesh_.instantiate();
    set_mesh(array_mesh_);

    if (get_material_override().is_null()) {
        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_albedo(banner_style_ == 0 ? Color(0.62f, 0.10f, 0.14f) : Color(0.12f, 0.18f, 0.36f));
        mat->set_roughness(0.55f);
        mat->set_cull_mode(BaseMaterial3D::CULL_DISABLED);
        set_material_override(mat);
    }

    step_count_ = 0;
    update_mesh_geometry();
}

void LimbaTearBannerMesh::rebuild_springs_and_optimizer() {
    const size_t n = static_cast<size_t>(num_verts_);
    grad_.assign(3u * n, 0.0f);
    delta_.assign(3u * n, 0.0f);
    prev_delta_.assign(3u * n, 0.0f);

    // 1. Recompute exact lumped vertex masses from current triangles (1.8x areal mass on woven sigil)
    const float base_rho = total_mass_ / std::max(banner_width_ * banner_height_, 0.1f);
    vert_mass_.assign(n, 0.0f);
    for (const auto& t : tris_) {
        const float u0 = vert_u_[t.a] * banner_width_,  w0 = vert_w_[t.a] * banner_height_;
        const float u1 = vert_u_[t.b] * banner_width_,  w1 = vert_w_[t.b] * banner_height_;
        const float u2 = vert_u_[t.c] * banner_width_,  w2 = vert_w_[t.c] * banner_height_;
        const float area = 0.5f * std::abs((u1 - u0) * (w2 - w0) - (u2 - u0) * (w1 - w0));
        const float sw = (stiff_weight_[t.a] + stiff_weight_[t.b] + stiff_weight_[t.c]) / 3.0f;
        const float rho = base_rho * (1.0f + 0.8f * sw); // 1.8x heavier thick woven brocade sigil
        const float dm = (rho * std::max(area, 1e-7f)) / 3.0f;
        vert_mass_[t.a] += dm;
        vert_mass_[t.b] += dm;
        vert_mass_[t.c] += dm;
    }
    for (size_t i = 0; i < n; ++i) {
        if (vert_mass_[i] < 1e-4f) vert_mass_[i] = 1e-4f;
    }

    // 2. Build deduplicated structural, shear, and dihedral bending springs from current topology
    struct SpringBuild {
        float   k;
        float   break_force;
        uint8_t kind;
    };
    std::map<EdgeKey, SpringBuild> sp_map;

    auto add_spring = [&](int32_t u, int32_t v, uint8_t kind) {
        if (u == v) return;
        EdgeKey key = (u < v) ? EdgeKey{u, v} : EdgeKey{v, u};
        const bool is_stiff = (stiff_weight_[static_cast<size_t>(u)] > 0.5f) && (stiff_weight_[static_cast<size_t>(v)] > 0.5f);
        const bool touch_stiff = (stiff_weight_[static_cast<size_t>(u)] > 0.5f) || (stiff_weight_[static_cast<size_t>(v)] > 0.5f);
        float k = base_stiffness_;
        if (is_stiff) {
            k *= stiffness_contrast_;
        } else if (touch_stiff) {
            k *= std::sqrt(stiffness_contrast_);
        }
        if (kind == 1) k *= 0.45f;
        if (kind == 2) k *= (is_stiff ? 0.085f : 0.015f);

        // Tensile breaking force (N): thick woven brocade is ~2.4x stronger than silk,
        // so moderate pulls deflect tears around the sigil while a fierce yank can still rip it.
        const float bf = is_stiff ? sigil_break_force_ : (touch_stiff ? (soft_break_force_ * 1.15f) : soft_break_force_);

        auto it = sp_map.find(key);
        if (it == sp_map.end()) {
            sp_map.emplace(key, SpringBuild{k, bf, kind});
        } else if (kind < it->second.kind) {
            it->second = SpringBuild{k, bf, kind};
        }
    };

    // Map shared edges -> incident (tri_idx, opposite_vert)
    struct TriOpp {
        int32_t tri_idx;
        int32_t opp;
    };
    std::map<EdgeKey, std::vector<TriOpp>> edge_tris;

    for (size_t ti = 0; ti < tris_.size(); ++ti) {
        const auto& t = tris_[ti];
        const std::array<std::array<int32_t, 3>, 3> triples = {
            {{t.a, t.b, t.c}, {t.b, t.c, t.a}, {t.c, t.a, t.b}}
        };
        for (const auto& tr : triples) {
            const int32_t u = tr[0], v = tr[1], opp = tr[2];
            const bool is_diag = (std::abs(vert_u_[u] - vert_u_[v]) > 1e-4f) &&
                                 (std::abs(vert_w_[u] - vert_w_[v]) > 1e-4f);
            add_spring(u, v, is_diag ? 1 : 0);

            EdgeKey key = (u < v) ? EdgeKey{u, v} : EdgeKey{v, u};
            edge_tris[key].push_back(TriOpp{static_cast<int32_t>(ti), opp});
        }
    }

    // Add cross-quad shear diagonals and 1-hop dihedral bending across intact shared edges
    for (const auto& kv : edge_tris) {
        if (kv.second.size() == 2u) {
            const int32_t t0 = kv.second[0].tri_idx;
            const int32_t t1 = kv.second[1].tri_idx;
            if (severed_tri_pairs_.count(pack_pair(t0, t1)) > 0u) continue;
            const int32_t o0 = kv.second[0].opp;
            const int32_t o1 = kv.second[1].opp;
            if (tris_[t0].quad_id == tris_[t1].quad_id) {
                add_spring(o0, o1, 1); // Complete 8-connected quad shear
            } else {
                add_spring(o0, o1, 2); // 1-hop dihedral bending
            }
        }
    }

    springs_.clear();
    springs_.reserve(sp_map.size());
    std::vector<int32_t> graph_edges;
    graph_edges.reserve(sp_map.size() * 2u);

    for (const auto& kv : sp_map) {
        const int32_t a = kv.first.u;
        const int32_t b = kv.first.v;
        const float du = (vert_u_[b] - vert_u_[a]) * banner_width_;
        const float dw = (vert_w_[b] - vert_w_[a]) * banner_height_;
        const float L0 = std::max(std::sqrt(du * du + dw * dw), 1e-5f);
        springs_.push_back(Spring{a, b, L0, kv.second.k, kv.second.break_force, kv.second.kind});
        if (kv.second.kind <= 1) {
            graph_edges.push_back(a);
            graph_edges.push_back(b);
        }
    }

    const float dt_nom = (1.0f / 60.0f) / static_cast<float>(substeps_);
    LimbaConfig cfg = limba_substep_config(dt_nom);
    cfg.max_step = 0.052f;

    auto opt = limba::Optimizer::from_edges(
        num_verts_,
        graph_edges.data(),
        static_cast<int32_t>(graph_edges.size() / 2u),
        pin_mask_.data(),
        &cfg
    );
    opt_ = std::make_unique<limba::Optimizer>(std::move(opt));
}

int32_t LimbaTearBannerMesh::split_severed_vertices(const std::vector<int32_t>& candidate_verts) {
    if (candidate_verts.empty()) return 0;

    // Build incident triangle lists for all vertices once
    std::vector<std::vector<int32_t>> vert_tris(static_cast<size_t>(num_verts_));
    for (size_t ti = 0; ti < tris_.size(); ++ti) {
        vert_tris[static_cast<size_t>(tris_[ti].a)].push_back(static_cast<int32_t>(ti));
        vert_tris[static_cast<size_t>(tris_[ti].b)].push_back(static_cast<int32_t>(ti));
        vert_tris[static_cast<size_t>(tris_[ti].c)].push_back(static_cast<int32_t>(ti));
    }

    std::vector<int32_t> unique_verts = candidate_verts;
    std::sort(unique_verts.begin(), unique_verts.end());
    unique_verts.erase(std::unique(unique_verts.begin(), unique_verts.end()), unique_verts.end());

    int32_t total_splits = 0;

    for (int32_t w : unique_verts) {
        if (w < 0 || w >= static_cast<int32_t>(vert_tris.size())) continue;
        const auto& inc = vert_tris[static_cast<size_t>(w)];
        const size_t k = inc.size();
        if (k <= 1u) continue;

        // Connected-component BFS over triangles incident to vertex w
        std::vector<int32_t> comp(k, -1);
        int32_t num_comp = 0;

        auto tri_shares_edge_at_w = [&](int32_t ta, int32_t tb) -> bool {
            if (severed_tri_pairs_.count(pack_pair(ta, tb)) > 0u) return false;
            const auto& A = tris_[static_cast<size_t>(ta)];
            const auto& B = tris_[static_cast<size_t>(tb)];
            int32_t shared = 0;
            const int32_t av[3] = {A.a, A.b, A.c};
            const int32_t bv[3] = {B.a, B.b, B.c};
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    if (av[i] == bv[j]) ++shared;
                }
            }
            return shared >= 2;
        };

        for (size_t s = 0; s < k; ++s) {
            if (comp[s] >= 0) continue;
            std::queue<size_t> q;
            q.push(s);
            comp[s] = num_comp;
            while (!q.empty()) {
                const size_t cur = q.front();
                q.pop();
                for (size_t nxt = 0; nxt < k; ++nxt) {
                    if (comp[nxt] >= 0) continue;
                    if (tri_shares_edge_at_w(inc[cur], inc[nxt])) {
                        comp[nxt] = num_comp;
                        q.push(nxt);
                    }
                }
            }
            ++num_comp;
        }

        if (num_comp <= 1) continue;

        // Keep component 0 on vertex w; allocate a clean new vertex for each extra fan component
        for (int32_t c = 1; c < num_comp; ++c) {
            const int32_t w_new = num_verts_++;
            ++total_splits;

            // Compute subtle centroid nudge so newly opened razor slit immediately shows clean separation
            float cx = 0.0f, cy = 0.0f, cz = 0.0f;
            int32_t cnt = 0;
            for (size_t i = 0; i < k; ++i) {
                if (comp[i] != c) continue;
                const auto& t = tris_[static_cast<size_t>(inc[i])];
                cx += (x_[3 * t.a + 0] + x_[3 * t.b + 0] + x_[3 * t.c + 0]) / 3.0f;
                cy += (x_[3 * t.a + 1] + x_[3 * t.b + 1] + x_[3 * t.c + 1]) / 3.0f;
                cz += (x_[3 * t.a + 2] + x_[3 * t.b + 2] + x_[3 * t.c + 2]) / 3.0f;
                ++cnt;
            }
            float nx = 0.0f, ny = 0.0f, nz = 0.0f;
            if (cnt > 0) {
                nx = cx / static_cast<float>(cnt) - x_[3 * w + 0];
                ny = cy / static_cast<float>(cnt) - x_[3 * w + 1];
                nz = cz / static_cast<float>(cnt) - x_[3 * w + 2];
                const float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (nlen > 1e-6f) {
                    const float nudge = 0.0018f / nlen;
                    nx *= nudge; ny *= nudge; nz *= nudge;
                } else {
                    nx = ny = nz = 0.0f;
                }
            }

            const float wx = x_[3 * w + 0], wy = x_[3 * w + 1], wz = x_[3 * w + 2];
            x_.push_back(wx + nx);
            x_.push_back(wy + ny);
            x_.push_back(wz + nz);
            x_prev_.push_back(x_prev_[3 * w + 0] + nx);
            x_prev_.push_back(x_prev_[3 * w + 1] + ny);
            x_prev_.push_back(x_prev_[3 * w + 2] + nz);
            x_tilde_.push_back(x_tilde_[3 * w + 0] + nx);
            x_tilde_.push_back(x_tilde_[3 * w + 1] + ny);
            x_tilde_.push_back(x_tilde_[3 * w + 2] + nz);
            v_.push_back(v_[3 * w + 0]);
            v_.push_back(v_[3 * w + 1]);
            v_.push_back(v_[3 * w + 2]);
            v_impulse_.push_back(0.0f);
            v_impulse_.push_back(0.0f);
            v_impulse_.push_back(0.0f);
            vert_mass_.push_back(vert_mass_[static_cast<size_t>(w)]);
            vert_u_.push_back(vert_u_[static_cast<size_t>(w)]);
            vert_w_.push_back(vert_w_[static_cast<size_t>(w)]);
            stiff_weight_.push_back(stiff_weight_[static_cast<size_t>(w)]);
            pin_mask_.push_back(pin_mask_[static_cast<size_t>(w)]);

            for (size_t i = 0; i < k; ++i) {
                if (comp[i] != c) continue;
                auto& t = tris_[static_cast<size_t>(inc[i])];
                if (t.a == w) t.a = w_new;
                if (t.b == w) t.b = w_new;
                if (t.c == w) t.c = w_new;
            }
        }
    }

    return total_splits;
}

int32_t LimbaTearBannerMesh::slice_by_screen_sweep(
    Vector3 cam_origin_world,
    Vector3 ray_prev_world,
    Vector3 ray_curr_world,
    float max_reach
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

    // Fast O(1) bounding-sphere reject so non-hit banners exit in <1 us without building edge_tris!
    const Vector3 b_center(0.0f, banner_height_ * 0.5f, 0.0f);
    const float b_rad = std::sqrt(banner_width_ * banner_width_ + banner_height_ * banner_height_) * 0.65f + 0.35f;
    const Vector3 to_c = b_center - cam;
    const float proj_c = to_c.dot(mid_rd);
    if (proj_c < -b_rad || proj_c > max_reach + b_rad) return 0;
    if (std::abs(to_c.dot(plane_n)) > b_rad) return 0;

    // Collect shared triangle edges
    std::map<EdgeKey, std::vector<int32_t>> edge_tris;
    for (size_t ti = 0; ti < tris_.size(); ++ti) {
        const auto& t = tris_[ti];
        const std::array<std::pair<int32_t, int32_t>, 3> es = {{{t.a, t.b}, {t.b, t.c}, {t.c, t.a}}};
        for (const auto& e : es) {
            EdgeKey key = (e.first < e.second) ? EdgeKey{e.first, e.second} : EdgeKey{e.second, e.first};
            edge_tris[key].push_back(static_cast<int32_t>(ti));
        }
    }

    std::vector<int32_t> affected_verts;
    int32_t newly_severed = 0;

    for (const auto& kv : edge_tris) {
        if (kv.second.size() != 2u) continue;
        const int32_t t0 = kv.second[0];
        const int32_t t1 = kv.second[1];
        const uint64_t pair_key = pack_pair(t0, t1);
        if (severed_tri_pairs_.count(pair_key) > 0u) continue;

        const int32_t u = kv.first.u;
        const int32_t v = kv.first.v;
        const Vector3 pu(x_[3 * u + 0], x_[3 * u + 1], x_[3 * u + 2]);
        const Vector3 pv(x_[3 * v + 0], x_[3 * v + 1], x_[3 * v + 2]);

        const float d0 = (pu - cam).dot(plane_n);
        const float d1 = (pv - cam).dot(plane_n);
        if (d0 * d1 > 0.0f) continue;
        const float denom = d0 - d1;
        if (std::abs(denom) < 1e-7f) continue;

        const float alpha = clampf(d0 / denom, 0.0f, 1.0f);
        const Vector3 q = pu + (pv - pu) * alpha;
        const Vector3 rel = q - cam;
        const float dist = rel.length();
        if (dist > max_reach || rel.dot(mid_rd) <= 0.0f) continue;

        // Slight angular pad so rapid drags never leave 1-edge bridges
        if (rel.dot(side_a) < -0.015f * dist || rel.dot(side_b) < -0.015f * dist) continue;

        severed_tri_pairs_.insert(pair_key);
        affected_verts.push_back(u);
        affected_verts.push_back(v);
        ++newly_severed;

        // Gentle separation impulse as blade parts the fabric (no violent scatter)
        const float s0 = (d0 >= 0.0f) ? 0.14f : -0.14f;
        const float s1 = -s0;
        if (!pin_mask_[static_cast<size_t>(u)]) {
            v_impulse_[3 * u + 0] += static_cast<float>(plane_n.x) * s0;
            v_impulse_[3 * u + 1] += static_cast<float>(plane_n.y) * s0;
            v_impulse_[3 * u + 2] += static_cast<float>(plane_n.z) * s0;
        }
        if (!pin_mask_[static_cast<size_t>(v)]) {
            v_impulse_[3 * v + 0] += static_cast<float>(plane_n.x) * s1;
            v_impulse_[3 * v + 1] += static_cast<float>(plane_n.y) * s1;
            v_impulse_[3 * v + 2] += static_cast<float>(plane_n.z) * s1;
        }
    }

    if (newly_severed > 0) {
        cut_count_ += newly_severed;
        split_severed_vertices(affected_verts);
        rebuild_springs_and_optimizer();
        update_mesh_geometry();
    }
    return newly_severed;
}

bool LimbaTearBannerMesh::check_strain_tearing() {
    if (!tearing_enabled_ || grab_vertex_ < 0) return false;

    // Physical tensile-force fracture (Griffith-style F = k * (L - L0) > break_force):
    //   - Gravity & gentle drags (~0.2-8 N) stay far below threshold -> zero accidental shredding.
    //   - Medium yank (> 18 N) rips silk cleanly and routes around the tougher woven sigil.
    //   - Fierce yank (> 44 N) can tear right through the thick woven sigil too.
    // Restrict check to a generous radius around the active grab/pull zone so distant cloth never self-destructs.
    const float gx = x_[3 * grab_vertex_ + 0];
    const float gy = x_[3 * grab_vertex_ + 1];
    const float gz = x_[3 * grab_vertex_ + 2];

    std::map<EdgeKey, std::vector<int32_t>> edge_tris;
    for (size_t ti = 0; ti < tris_.size(); ++ti) {
        const auto& t = tris_[ti];
        const std::array<std::pair<int32_t, int32_t>, 3> es = {{{t.a, t.b}, {t.b, t.c}, {t.c, t.a}}};
        for (const auto& e : es) {
            EdgeKey key = (e.first < e.second) ? EdgeKey{e.first, e.second} : EdgeKey{e.second, e.first};
            edge_tris[key].push_back(static_cast<int32_t>(ti));
        }
    }

    struct TearCand {
        float ratio;
        int32_t u;
        int32_t v;
        int32_t t0;
        int32_t t1;
    };
    std::vector<TearCand> cands;

    for (const auto& s : springs_) {
        if (s.kind > 1) continue;
        // Skip springs very far from the active yank unless already near a tear tip
        const float mx = 0.5f * (x_[3 * s.a + 0] + x_[3 * s.b + 0]) - gx;
        const float my = 0.5f * (x_[3 * s.a + 1] + x_[3 * s.b + 1]) - gy;
        const float mz = 0.5f * (x_[3 * s.a + 2] + x_[3 * s.b + 2]) - gz;
        if (mx * mx + my * my + mz * mz > 1.35f * 1.35f) continue;

        const float dx = x_[3 * s.b + 0] - x_[3 * s.a + 0];
        const float dy = x_[3 * s.b + 1] - x_[3 * s.a + 1];
        const float dz = x_[3 * s.b + 2] - x_[3 * s.a + 2];
        const float L = std::sqrt(dx * dx + dy * dy + dz * dz);
        const float stretch = L - s.rest_len;
        if (stretch <= 0.0f) continue;

        const float tension_n = s.k * stretch;
        if (tension_n <= s.break_force) continue;

        EdgeKey key = (s.a < s.b) ? EdgeKey{s.a, s.b} : EdgeKey{s.b, s.a};
        auto it = edge_tris.find(key);
        if (it == edge_tris.end() || it->second.size() != 2u) continue;
        const int32_t t0 = it->second[0];
        const int32_t t1 = it->second[1];
        if (severed_tri_pairs_.count(pack_pair(t0, t1)) > 0u) continue;

        cands.push_back(TearCand{tension_n / s.break_force, s.a, s.b, t0, t1});
    }

    if (cands.empty()) return false;

    std::sort(cands.begin(), cands.end(), [](const TearCand& a, const TearCand& b) {
        return a.ratio > b.ratio;
    });

    // Tear at most 2 highest-stress edges per frame so rips unzip smoothly and visibly
    const size_t max_per_frame = std::min<size_t>(cands.size(), 2u);
    std::vector<int32_t> affected_verts;
    int32_t newly_severed = 0;

    for (size_t i = 0; i < max_per_frame; ++i) {
        const auto& c = cands[i];
        const uint64_t pk = pack_pair(c.t0, c.t1);
        if (severed_tri_pairs_.count(pk) > 0u) continue;
        severed_tri_pairs_.insert(pk);
        affected_verts.push_back(c.u);
        affected_verts.push_back(c.v);
        ++newly_severed;
    }

    if (newly_severed > 0) {
        cut_count_ += newly_severed;
        split_severed_vertices(affected_verts);
        rebuild_springs_and_optimizer();
        return true;
    }
    return false;
}

void LimbaTearBannerMesh::eval_gradient(float dt) {
    const size_t n = static_cast<size_t>(num_verts_);
    const float inv_h2 = 1.0f / (dt * dt);
    const float inv_dt = 1.0f / dt;

    for (size_t i = 0; i < n; ++i) {
        const float m_inv_h2 = vert_mass_[i] * inv_h2;
        grad_[3 * i + 0] = m_inv_h2 * (x_[3 * i + 0] - x_tilde_[3 * i + 0]);
        grad_[3 * i + 1] = m_inv_h2 * (x_[3 * i + 1] - x_tilde_[3 * i + 1]);
        grad_[3 * i + 2] = m_inv_h2 * (x_[3 * i + 2] - x_tilde_[3 * i + 2]);
    }

    for (const auto& s : springs_) {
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

    // Physical normal-direction aerodynamic air drag (0% global tangential velocity damping)
    constexpr float aero_drag = 0.72f;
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
        const float inv_area = 1.0f / area;
        const float unx = nx * inv_area, uny = ny * inv_area, unz = nz * inv_area;

        const float vx = ((ax - x_prev_[3 * i0 + 0]) + (bx - x_prev_[3 * i1 + 0]) + (cx - x_prev_[3 * i2 + 0])) * (inv_dt / 3.0f);
        const float vy = ((ay - x_prev_[3 * i0 + 1]) + (by - x_prev_[3 * i1 + 1]) + (cy - x_prev_[3 * i2 + 1])) * (inv_dt / 3.0f);
        const float vz = ((az - x_prev_[3 * i0 + 2]) + (bz - x_prev_[3 * i1 + 2]) + (cz - x_prev_[3 * i2 + 2])) * (inv_dt / 3.0f);
        const float vn = vx * unx + vy * uny + vz * unz;
        const float d_mag = (aero_drag / 3.0f) * area * vn * (0.65f + 0.35f * std::abs(vn));
        const float gx = d_mag * unx, gy = d_mag * uny, gz = d_mag * unz;

        grad_[3 * i0 + 0] += gx; grad_[3 * i0 + 1] += gy; grad_[3 * i0 + 2] += gz;
        grad_[3 * i1 + 0] += gx; grad_[3 * i1 + 1] += gy; grad_[3 * i1 + 2] += gz;
        grad_[3 * i2 + 0] += gx; grad_[3 * i2 + 1] += gy; grad_[3 * i2 + 2] += gz;
    }

    // Soft-cluster interactive grab springs
    if (grab_vertex_ >= 0 && !grab_cluster_.empty()) {
        for (const auto& gw : grab_cluster_) {
            if (gw.vid < 0 || gw.vid >= num_verts_ || pin_mask_[static_cast<size_t>(gw.vid)]) continue;
            const float kg = grab_stiffness_ * gw.w;
            grad_[3 * gw.vid + 0] += kg * (x_[3 * gw.vid + 0] - static_cast<float>(grab_target_local_.x + gw.offset.x));
            grad_[3 * gw.vid + 1] += kg * (x_[3 * gw.vid + 1] - static_cast<float>(grab_target_local_.y + gw.offset.y));
            grad_[3 * gw.vid + 2] += kg * (x_[3 * gw.vid + 2] - static_cast<float>(grab_target_local_.z + gw.offset.z));
        }
    }

    // Gallery floor contact: gentle barrier + approaching-normal contact damping + Coulomb-like floor friction
    // (0% global air damping, zero popcorn bouncing when detached strips land!)
    constexpr float k_floor = 420.0f;
    const float f_pad = floor_y_ + 0.020f;
    for (size_t i = 0; i < n; ++i) {
        if (pin_mask_[i]) {
            grad_[3 * i + 0] = 0.0f;
            grad_[3 * i + 1] = 0.0f;
            grad_[3 * i + 2] = 0.0f;
            continue;
        }
        if (x_[3 * i + 1] < f_pad) {
            const float pen = f_pad - x_[3 * i + 1];
            const float vy_now = (x_[3 * i + 1] - x_prev_[3 * i + 1]) * inv_dt;
            const float vx_now = (x_[3 * i + 0] - x_prev_[3 * i + 0]) * inv_dt;
            const float vz_now = (x_[3 * i + 2] - x_prev_[3 * i + 2]) * inv_dt;
            grad_[3 * i + 1] -= k_floor * pen;
            // Approaching-normal contact damping absorbs landing impact without adding bounce
            if (vy_now < 0.0f) {
                grad_[3 * i + 1] += 2.2f * vy_now;
            }
            // Tangential floor sliding friction so fallen cloth settles cleanly in place
            grad_[3 * i + 0] += 1.6f * vx_now;
            grad_[3 * i + 2] += 1.6f * vz_now;
        }
    }
}

void LimbaTearBannerMesh::step_simulation(float dt_frame) {
    if (!opt_ || num_verts_ <= 0) return;
    if (dt_frame <= 0.0f) dt_frame = 1.0f / 60.0f;
    dt_frame = std::min(dt_frame, 1.0f / 30.0f);

    const auto t0 = std::chrono::steady_clock::now();
    const float dt = dt_frame / static_cast<float>(substeps_);
    const int32_t iters_per_sub = std::max(4, solver_iterations_ / substeps_);

    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    const Vector3 local_wind = inv_xform.basis.xform(wind_force_);
    const float hard_fl = floor_y_ + 0.015f;

    // Inject pending velocity impulses once per frame
    const size_t n_start = static_cast<size_t>(num_verts_);
    for (size_t i = 0; i < n_start; ++i) {
        if (!pin_mask_[i]) {
            v_[3 * i + 0] += v_impulse_[3 * i + 0];
            v_[3 * i + 1] += v_impulse_[3 * i + 1];
            v_[3 * i + 2] += v_impulse_[3 * i + 2];
        }
        v_impulse_[3 * i + 0] = 0.0f;
        v_impulse_[3 * i + 1] = 0.0f;
        v_impulse_[3 * i + 2] = 0.0f;
    }

    for (int32_t sub = 0; sub < substeps_; ++sub) {
        sim_time_ += dt;
        const size_t n = static_cast<size_t>(num_verts_);
        x_prev_ = x_;

        for (size_t i = 0; i < n; ++i) {
            if (pin_mask_[i]) {
                x_tilde_[3 * i + 0] = x_[3 * i + 0];
                x_tilde_[3 * i + 1] = x_[3 * i + 1];
                x_tilde_[3 * i + 2] = x_[3 * i + 2];
            } else {
                const float gust = 1.0f + 0.40f * std::sin(sim_time_ * 2.6f + x_[3 * i + 0] * 2.8f + x_[3 * i + 1] * 1.9f);
                const float ax = static_cast<float>(local_wind.x) * gust;
                const float ay = -9.81f + static_cast<float>(local_wind.y) * gust;
                const float az = static_cast<float>(local_wind.z) * gust;

                x_tilde_[3 * i + 0] = x_[3 * i + 0] + dt * v_[3 * i + 0] + dt * dt * ax;
                x_tilde_[3 * i + 1] = x_[3 * i + 1] + dt * v_[3 * i + 1] + dt * dt * ay;
                x_tilde_[3 * i + 2] = x_[3 * i + 2] + dt * v_[3 * i + 2] + dt * dt * az;

                x_[3 * i + 0] = x_tilde_[3 * i + 0];
                x_[3 * i + 1] = std::max(x_tilde_[3 * i + 1], hard_fl);
                x_[3 * i + 2] = x_tilde_[3 * i + 2];
            }
        }

        opt_->begin_step();
        for (int32_t it = 0; it < iters_per_sub; ++it) {
            eval_gradient(dt);
            opt_->iterate(grad_.data(), it > 0 ? prev_delta_.data() : nullptr, delta_.data());

            for (size_t i = 0; i < n; ++i) {
                if (pin_mask_[i]) {
                    prev_delta_[3 * i + 0] = 0.0f;
                    prev_delta_[3 * i + 1] = 0.0f;
                    prev_delta_[3 * i + 2] = 0.0f;
                    continue;
                }
                const float ox = x_[3 * i + 0], oy = x_[3 * i + 1], oz = x_[3 * i + 2];
                float nx = ox + delta_[3 * i + 0];
                float ny = std::max(oy + delta_[3 * i + 1], hard_fl);
                float nz = oz + delta_[3 * i + 2];
                x_[3 * i + 0] = nx;
                x_[3 * i + 1] = ny;
                x_[3 * i + 2] = nz;
                prev_delta_[3 * i + 0] = nx - ox;
                prev_delta_[3 * i + 1] = ny - oy;
                prev_delta_[3 * i + 2] = nz - oz;
            }
        }

        const float inv_dt = 1.0f / dt;
        const float settle_y = floor_y_ + 0.024f;
        for (size_t i = 0; i < n; ++i) {
            if (pin_mask_[i]) {
                v_[3 * i + 0] = 0.0f;
                v_[3 * i + 1] = 0.0f;
                v_[3 * i + 2] = 0.0f;
            } else {
                float vx = (x_[3 * i + 0] - x_prev_[3 * i + 0]) * inv_dt;
                float vy = (x_[3 * i + 1] - x_prev_[3 * i + 1]) * inv_dt;
                float vz = (x_[3 * i + 2] - x_prev_[3 * i + 2]) * inv_dt;
                // Inelastic floor contact: kill residual vertical bounce & apply floor friction when resting on floor
                if (x_[3 * i + 1] <= settle_y) {
                    if (vy < 0.0f) vy = 0.0f;
                    else vy *= 0.25f;
                    vx *= 0.82f;
                    vz *= 0.82f;
                }
                v_[3 * i + 0] = vx;
                v_[3 * i + 1] = vy;
                v_[3 * i + 2] = vz;
            }
        }
    }

    // Check organic strain tearing when the user yanks hard
    check_strain_tearing();

    const auto t1 = std::chrono::steady_clock::now();
    last_step_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++step_count_;

    update_mesh_geometry();
}

void LimbaTearBannerMesh::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint()) return;
    step_simulation(static_cast<float>(delta));
}

int32_t LimbaTearBannerMesh::grab_nearest_vertex(Vector3 ray_origin_world, Vector3 ray_dir_world, float max_dist) {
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
        const Vector3 anchor(x_[3 * best_idx + 0], x_[3 * best_idx + 1], x_[3 * best_idx + 2]);
        grab_target_local_ = anchor;
        grab_cluster_.clear();
        constexpr float r_grab = 0.18f;
        constexpr float inv_2r2 = 1.0f / (2.0f * 0.09f * 0.09f);
        float w_sum = 0.0f;
        for (int32_t i = 0; i < num_verts_; ++i) {
            if (pin_mask_[static_cast<size_t>(i)]) continue;
            const Vector3 p(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
            const Vector3 diff = p - anchor;
            const float d2 = diff.length_squared();
            if (d2 <= r_grab * r_grab) {
                const float w = std::exp(-d2 * inv_2r2);
                grab_cluster_.push_back(GrabWeight{i, w, diff});
                w_sum += w;
            }
        }
        if (w_sum > 1e-6f) {
            for (auto& gw : grab_cluster_) {
                gw.w /= w_sum;
            }
        }
    }
    return best_idx;
}

void LimbaTearBannerMesh::update_grab_target(Vector3 target_world) {
    if (grab_vertex_ < 0) return;
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    grab_target_local_ = inv_xform.xform(target_world);
}

void LimbaTearBannerMesh::release_grab() {
    grab_vertex_ = -1;
    grab_cluster_.clear();
}

bool LimbaTearBannerMesh::apply_world_impulse(Vector3 hit_world, Vector3 impulse_world, float radius) {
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

Vector3 LimbaTearBannerMesh::get_vertex_world_position(int32_t index) const {
    if (index < 0 || index >= num_verts_) return Vector3();
    const Vector3 p(x_[3 * index + 0], x_[3 * index + 1], x_[3 * index + 2]);
    return is_inside_tree() ? get_global_transform().xform(p) : p;
}

void LimbaTearBannerMesh::update_mesh_geometry() {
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
        uw[i] = Vector2(vert_u_[static_cast<size_t>(i)], vert_w_[static_cast<size_t>(i)]);
        const float sw = stiff_weight_[static_cast<size_t>(i)];
        // COLOR.r = normalized stiffness for shared heatmap shader, COLOR.g = woven sigil mask
        cw[i] = Color(sw > 0.5f ? 0.96f : 0.12f, sw, static_cast<float>(banner_style_), 1.0f);
    }

    // Accumulate +Z outward normals: (b - a) x (c - a)
    for (const auto& t : tris_) {
        const Vector3 n = (vw[t.b] - vw[t.a]).cross(vw[t.c] - vw[t.a]);
        nw[t.a] += n;
        nw[t.b] += n;
        nw[t.c] += n;
    }
    for (int32_t i = 0; i < num_verts_; ++i) {
        const float len = nw[i].length();
        nw[i] = (len > 1e-8f) ? (nw[i] / len) : Vector3(0.0f, 0.0f, 1.0f);
    }

    // CW front-facing order for Godot 4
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
