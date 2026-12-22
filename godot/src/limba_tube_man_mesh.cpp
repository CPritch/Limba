/*
 * Limba Godot 4 GDExtension — Inflatable Tube Man Implementation
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 */
#include "limba_tube_man_mesh.h"

#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/core/class_db.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <utility>

using namespace godot;

namespace {

constexpr float kPi = 3.14159265358979323846f;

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

struct EdgeVal {
    float   k_lo;
    float   k_hi;
    float   s;
    int32_t part;
};

} // namespace

void LimbaTubeManMesh::_bind_methods() {
    ClassDB::bind_method(D_METHOD("reset_tube_man"), &LimbaTubeManMesh::reset_tube_man);
    ClassDB::bind_method(D_METHOD("trigger_pressure_dip"), &LimbaTubeManMesh::trigger_pressure_dip);
    ClassDB::bind_method(D_METHOD("step_simulation", "dt"), &LimbaTubeManMesh::step_simulation);

    ClassDB::bind_method(D_METHOD("grab_nearest_vertex", "ray_origin_world", "ray_dir_world", "max_dist"),
                         &LimbaTubeManMesh::grab_nearest_vertex, DEFVAL(0.35f));
    ClassDB::bind_method(D_METHOD("update_grab_target", "target_world"), &LimbaTubeManMesh::update_grab_target);
    ClassDB::bind_method(D_METHOD("release_grab"), &LimbaTubeManMesh::release_grab);
    ClassDB::bind_method(D_METHOD("apply_world_impulse", "hit_world", "impulse_world", "radius"),
                         &LimbaTubeManMesh::apply_world_impulse, DEFVAL(0.42f));
    ClassDB::bind_method(D_METHOD("get_vertex_world_position", "index"), &LimbaTubeManMesh::get_vertex_world_position);

    ClassDB::bind_method(D_METHOD("get_last_step_ms"), &LimbaTubeManMesh::get_last_step_ms);
    ClassDB::bind_method(D_METHOD("get_num_vertices"), &LimbaTubeManMesh::get_num_vertices);
    ClassDB::bind_method(D_METHOD("get_num_springs"), &LimbaTubeManMesh::get_num_springs);
    ClassDB::bind_method(D_METHOD("get_step_count"), &LimbaTubeManMesh::get_step_count);
    ClassDB::bind_method(D_METHOD("get_fan_power"), &LimbaTubeManMesh::get_fan_power);
    ClassDB::bind_method(D_METHOD("get_sim_time"), &LimbaTubeManMesh::get_sim_time);

    ClassDB::bind_method(D_METHOD("set_blower_enabled", "v"), &LimbaTubeManMesh::set_blower_enabled);
    ClassDB::bind_method(D_METHOD("get_blower_enabled"), &LimbaTubeManMesh::get_blower_enabled);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "blower_enabled"), "set_blower_enabled", "get_blower_enabled");

    ClassDB::bind_method(D_METHOD("set_auto_dip_enabled", "v"), &LimbaTubeManMesh::set_auto_dip_enabled);
    ClassDB::bind_method(D_METHOD("get_auto_dip_enabled"), &LimbaTubeManMesh::get_auto_dip_enabled);
    ADD_PROPERTY(PropertyInfo(Variant::BOOL, "auto_dip_enabled"), "set_auto_dip_enabled", "get_auto_dip_enabled");

    ClassDB::bind_method(D_METHOD("set_pressure_scale", "v"), &LimbaTubeManMesh::set_pressure_scale);
    ClassDB::bind_method(D_METHOD("get_pressure_scale"), &LimbaTubeManMesh::get_pressure_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "pressure_scale", PROPERTY_HINT_RANGE, "0.0,2.0,0.05"), "set_pressure_scale", "get_pressure_scale");

    ClassDB::bind_method(D_METHOD("set_substeps", "v"), &LimbaTubeManMesh::set_substeps);
    ClassDB::bind_method(D_METHOD("get_substeps"), &LimbaTubeManMesh::get_substeps);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "substeps", PROPERTY_HINT_RANGE, "1,8,1"), "set_substeps", "get_substeps");

    ClassDB::bind_method(D_METHOD("set_solver_iterations", "v"), &LimbaTubeManMesh::set_solver_iterations);
    ClassDB::bind_method(D_METHOD("get_solver_iterations"), &LimbaTubeManMesh::get_solver_iterations);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "solver_iterations", PROPERTY_HINT_RANGE, "2,24,1"), "set_solver_iterations", "get_solver_iterations");
}

void LimbaTubeManMesh::_ready() {
    build_tube_man();
    set_physics_process(true);
}

void LimbaTubeManMesh::reset_tube_man() {
    grab_vertex_ = -1;
    grab_cluster_.clear();
    blower_enabled_ = true;
    was_blower_on_ = true;
    sim_time_ = 0.0f;
    manual_off_time_ = -100.0f;
    manual_on_time_ = -100.0f;
    dip_start_time_ = -100.0f;
    dip_end_time_ = -100.0f;
    auto_dip_timer_ = 4.2f;
    last_fan_power_ = 1.0f;
    build_tube_man();
}

void LimbaTubeManMesh::set_blower_enabled(bool v) {
    if (v == blower_enabled_) return;
    blower_enabled_ = v;
    if (!v) {
        manual_off_time_ = sim_time_;
    } else {
        manual_on_time_ = sim_time_;
        // Reset next auto-dip so manual rocket blast-up gets clean air time
        auto_dip_timer_ = sim_time_ + 6.5f;
        dip_start_time_ = -100.0f;
        dip_end_time_ = -100.0f;
    }
    was_blower_on_ = v;
}

void LimbaTubeManMesh::trigger_pressure_dip() {
    if (!blower_enabled_) {
        set_blower_enabled(true);
        return;
    }
    dip_start_time_ = sim_time_;
    dip_end_time_ = sim_time_ + 0.42f;
    auto_dip_timer_ = sim_time_ + 7.0f;
}

void LimbaTubeManMesh::build_tube_man() {
    constexpr int32_t n_th = 20;
    constexpr int32_t n_h  = 46;
    constexpr float y_base = 0.22f;
    constexpr float H_body = 2.02f;
    constexpr float R_body = 0.175f;

    pedestal_y_ = y_base;
    pedestal_radius_ = 0.185f;

    std::vector<std::array<float, 3>> raw_verts;
    std::vector<float> raw_s;
    std::vector<int32_t> raw_part;
    std::vector<int32_t> torso_grid(static_cast<size_t>(n_h * n_th), -1);

    raw_verts.reserve(1700);
    raw_s.reserve(1700);
    raw_part.reserve(1700);

    for (int32_t ih = 0; ih < n_h; ++ih) {
        const float s = static_cast<float>(ih) / static_cast<float>(n_h - 1);
        const float y = y_base + H_body * s;
        const float taper = std::max(0.0f, (s - 0.85f) / 0.15f);
        const float r = R_body * (1.0f - 0.07f * taper);
        for (int32_t it = 0; it < n_th; ++it) {
            const float th = (2.0f * kPi * static_cast<float>(it)) / static_cast<float>(n_th);
            const float vx = r * std::cos(th);
            const float vz = r * std::sin(th);
            torso_grid[static_cast<size_t>(ih * n_th + it)] = static_cast<int32_t>(raw_verts.size());
            raw_verts.push_back({vx, y, vz});
            raw_s.push_back(s);
            raw_part.push_back(0);
        }
    }

    auto is_hole_quad = [](int32_t ih, int32_t it) -> bool {
        if (ih < 28 || ih > 30) return false;
        const bool right_h = (it == 19 || it == 0 || it == 1);
        const bool left_h  = (it == 9 || it == 10 || it == 11);
        return right_h || left_h;
    };

    struct RawQuad {
        int32_t v[4];
        int32_t part;
        float   s;
    };
    std::vector<RawQuad> raw_quads;
    raw_quads.reserve(1600);

    // Torso quads: [v00, v01, v11, v10] -> (v01 - v00) x (v11 - v00) points radially outward
    for (int32_t ih = 0; ih < n_h - 1; ++ih) {
        const float s_mid = (static_cast<float>(ih) + 0.5f) / static_cast<float>(n_h - 1);
        for (int32_t it = 0; it < n_th; ++it) {
            if (is_hole_quad(ih, it)) continue;
            const int32_t it_n = (it + 1) % n_th;
            const int32_t v00 = torso_grid[static_cast<size_t>(ih * n_th + it)];
            const int32_t v10 = torso_grid[static_cast<size_t>(ih * n_th + it_n)];
            const int32_t v11 = torso_grid[static_cast<size_t>((ih + 1) * n_th + it_n)];
            const int32_t v01 = torso_grid[static_cast<size_t>((ih + 1) * n_th + it)];
            raw_quads.push_back({{v00, v01, v11, v10}, 0, s_mid});
        }
    }

    auto build_arm = [&](int32_t side, int32_t part_id) {
        std::array<std::pair<int32_t, int32_t>, 12> loop_coords;
        if (side > 0) {
            loop_coords = {{
                {28, 2}, {28, 1}, {28, 0}, {28, 19},
                {29, 19}, {30, 19}, {31, 19},
                {31, 0}, {31, 1}, {31, 2},
                {30, 2}, {29, 2},
            }};
        } else {
            loop_coords = {{
                {28, 9}, {28, 10}, {28, 11}, {28, 12},
                {29, 12}, {30, 12}, {31, 12},
                {31, 11}, {31, 10}, {31, 9},
                {30, 9}, {29, 9},
            }};
        }

        std::array<int32_t, 12> ring0;
        std::array<std::array<float, 3>, 12> p0;
        float c0[3] = {0.0f, 0.0f, 0.0f};
        for (int k = 0; k < 12; ++k) {
            const int32_t vid = torso_grid[static_cast<size_t>(loop_coords[k].first * n_th + loop_coords[k].second)];
            ring0[k] = vid;
            p0[k] = raw_verts[static_cast<size_t>(vid)];
            c0[0] += p0[k][0];
            c0[1] += p0[k][1];
            c0[2] += p0[k][2];
        }
        c0[0] /= 12.0f;
        c0[1] /= 12.0f;
        c0[2] /= 12.0f;

        std::array<float, 12> ang0;
        for (int k = 0; k < 12; ++k) {
            const float dy = p0[k][1] - c0[1];
            const float dz = (p0[k][2] - c0[2]) * static_cast<float>(-side);
            ang0[k] = std::atan2(dy, dz);
        }

        constexpr int32_t n_arm_rings = 24;
        constexpr float L_arm = 0.96f;
        constexpr float R_arm = 0.068f;
        std::array<int32_t, 12> prev_ring = ring0;

        for (int32_t ir = 1; ir <= n_arm_rings; ++ir) {
            const float sa = static_cast<float>(ir) / static_cast<float>(n_arm_rings);
            const float blend = std::min(1.0f, static_cast<float>(ir) / 3.0f);
            const float r_cur = R_arm * (1.0f - 0.14f * sa);
            const float cx = c0[0] + static_cast<float>(side) * (0.02f + L_arm * sa);
            const float cy = c0[1] + 0.14f * std::pow(sa, 1.15f);
            const float cz = c0[2] + 0.03f * std::sin(kPi * sa);

            std::array<int32_t, 12> cur_ring;
            for (int k = 0; k < 12; ++k) {
                const float ty = cy + r_cur * std::sin(ang0[k]);
                const float tz = cz + static_cast<float>(-side) * r_cur * std::cos(ang0[k]);
                const float py = (1.0f - blend) * (p0[k][1] + 0.02f * static_cast<float>(ir)) + blend * ty;
                const float pz = (1.0f - blend) * p0[k][2] + blend * tz;
                const int32_t vid = static_cast<int32_t>(raw_verts.size());
                raw_verts.push_back({cx, py, pz});
                raw_s.push_back(sa);
                raw_part.push_back(part_id);
                cur_ring[k] = vid;
            }

            const float s_mid = (static_cast<float>(ir) - 0.5f) / static_cast<float>(n_arm_rings);
            for (int k = 0; k < 12; ++k) {
                const int kn = (k + 1) % 12;
                raw_quads.push_back({{prev_ring[k], cur_ring[k], cur_ring[kn], prev_ring[kn]}, part_id, s_mid});
            }
            prev_ring = cur_ring;
        }
    };

    build_arm(+1, 1); // Right arm (+X)
    build_arm(-1, 2); // Left arm (-X)

    // 10 fluttering top exhaust hair/fringe strips around top rim
    constexpr int32_t n_fringe_h = 4;
    constexpr float L_fringe = 0.18f;
    for (int32_t it = 0; it < n_th; it += 2) {
        const int32_t it_n = (it + 1) % n_th;
        const int32_t v_b0 = torso_grid[static_cast<size_t>((n_h - 1) * n_th + it)];
        const int32_t v_b1 = torso_grid[static_cast<size_t>((n_h - 1) * n_th + it_n)];
        const auto p_b0 = raw_verts[static_cast<size_t>(v_b0)];
        const auto p_b1 = raw_verts[static_cast<size_t>(v_b1)];
        int32_t prev0 = v_b0;
        int32_t prev1 = v_b1;
        for (int32_t jf = 1; jf <= n_fringe_h; ++jf) {
            const float sf = static_cast<float>(jf) / static_cast<float>(n_fringe_h);
            const float taper = 1.0f - 0.45f * sf;
            const float mx = 0.5f * (p_b0[0] + p_b1[0]);
            const float my = 0.5f * (p_b0[1] + p_b1[1]);
            const float mz = 0.5f * (p_b0[2] + p_b1[2]);
            const float mlen = std::max(std::sqrt(mx * mx + mz * mz), 1e-6f);
            const float ox = (mx / mlen) * 0.035f * sf;
            const float oz = (mz / mlen) * 0.035f * sf;

            const std::array<float, 3> q0 = {
                mx + taper * (p_b0[0] - mx) + ox,
                my + taper * (p_b0[1] - my) + L_fringe * sf,
                mz + taper * (p_b0[2] - mz) + oz
            };
            const std::array<float, 3> q1 = {
                mx + taper * (p_b1[0] - mx) + ox,
                my + taper * (p_b1[1] - my) + L_fringe * sf,
                mz + taper * (p_b1[2] - mz) + oz
            };
            const int32_t vid0 = static_cast<int32_t>(raw_verts.size());
            raw_verts.push_back(q0);
            raw_s.push_back(sf);
            raw_part.push_back(3);

            const int32_t vid1 = static_cast<int32_t>(raw_verts.size());
            raw_verts.push_back(q1);
            raw_s.push_back(sf);
            raw_part.push_back(3);

            raw_quads.push_back({{prev0, vid0, vid1, prev1}, 3, sf});
            prev0 = vid0;
            prev1 = vid1;
        }
    }

    // Compact away the 8 unused interior armhole vertices
    std::vector<int32_t> old_to_new(raw_verts.size(), -1);
    for (const auto& q : raw_quads) {
        for (int k = 0; k < 4; ++k) {
            old_to_new[static_cast<size_t>(q.v[k])] = 1;
        }
    }
    int32_t compacted = 0;
    for (size_t i = 0; i < old_to_new.size(); ++i) {
        if (old_to_new[i] > 0) {
            old_to_new[i] = compacted++;
        }
    }

    num_verts_ = compacted;
    const size_t n = static_cast<size_t>(num_verts_);
    x0_.assign(3u * n, 0.0f);
    vert_s_.assign(n, 0.0f);
    vert_part_.assign(n, 0);
    vert_front_z_.assign(n, 0.0f);
    vert_stiff_vis_.assign(n, 1.0f);

    for (size_t old_i = 0; old_i < raw_verts.size(); ++old_i) {
        const int32_t ni = old_to_new[old_i];
        if (ni < 0) continue;
        x0_[3u * ni + 0u] = raw_verts[old_i][0];
        x0_[3u * ni + 1u] = raw_verts[old_i][1];
        x0_[3u * ni + 2u] = raw_verts[old_i][2];
        vert_s_[static_cast<size_t>(ni)] = raw_s[old_i];
        vert_part_[static_cast<size_t>(ni)] = raw_part[old_i];
        if (raw_part[old_i] == 0 && raw_verts[old_i][2] > 0.0f) {
            vert_front_z_[static_cast<size_t>(ni)] = clampf(raw_verts[old_i][2] / R_body, 0.0f, 1.0f);
        } else {
            vert_front_z_[static_cast<size_t>(ni)] = 0.0f;
        }
    }

    // Remap quads and build triangles + lumped nylon vertex masses
    constexpr float rho_nylon = 0.085f;
    vert_mass_.assign(n, 0.0f);
    tris_.clear();
    tris_.reserve(raw_quads.size() * 2u);

    std::vector<RawQuad> quads = raw_quads;
    for (auto& q : quads) {
        for (int k = 0; k < 4; ++k) {
            q.v[k] = old_to_new[static_cast<size_t>(q.v[k])];
        }
    }

    for (size_t qi = 0; qi < quads.size(); ++qi) {
        const auto& q = quads[qi];
        const int32_t a = q.v[0], b = q.v[1], c = q.v[2], d = q.v[3];
        std::array<std::array<int32_t, 3>, 2> tlist;
        if ((qi & 1u) == 0u) {
            tlist = {{{a, b, c}, {a, c, d}}};
        } else {
            tlist = {{{a, b, d}, {b, c, d}}};
        }
        for (const auto& t : tlist) {
            tris_.push_back(Tri{t[0], t[1], t[2], q.s, q.part});
            const float abx = x0_[3 * t[1] + 0] - x0_[3 * t[0] + 0];
            const float aby = x0_[3 * t[1] + 1] - x0_[3 * t[0] + 1];
            const float abz = x0_[3 * t[1] + 2] - x0_[3 * t[0] + 2];
            const float acx = x0_[3 * t[2] + 0] - x0_[3 * t[0] + 0];
            const float acy = x0_[3 * t[2] + 1] - x0_[3 * t[0] + 1];
            const float acz = x0_[3 * t[2] + 2] - x0_[3 * t[0] + 2];
            const float nx = aby * acz - abz * acy;
            const float ny = abz * acx - abx * acz;
            const float nz = abx * acy - aby * acx;
            const float area = 0.5f * std::sqrt(nx * nx + ny * ny + nz * nz);
            const float dm = (rho_nylon * std::max(area, 1e-8f)) / 3.0f;
            vert_mass_[static_cast<size_t>(t[0])] += dm;
            vert_mass_[static_cast<size_t>(t[1])] += dm;
            vert_mass_[static_cast<size_t>(t[2])] += dm;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (vert_mass_[i] < 1e-4f) vert_mass_[i] = 1e-4f;
    }

    // Verify outward normals on arms (flip if inward so radial pressure inflates outward)
    for (int32_t pid : {1, 2}) {
        double dot_sum = 0.0;
        int32_t cnt = 0;
        for (const auto& t : tris_) {
            if (t.part != pid) continue;
            const float ax = x0_[3 * t.a + 0], ay = x0_[3 * t.a + 1], az = x0_[3 * t.a + 2];
            const float bx = x0_[3 * t.b + 0], by = x0_[3 * t.b + 1], bz = x0_[3 * t.b + 2];
            const float cx = x0_[3 * t.c + 0], cy = x0_[3 * t.c + 1], cz = x0_[3 * t.c + 2];
            const float abx = bx - ax, aby = by - ay, abz = bz - az;
            const float acx = cx - ax, acy = cy - ay, acz = cz - az;
            const float nx = aby * acz - abz * acy;
            const float ny = abz * acx - abx * acz;
            const float nz = abx * acy - aby * acx;
            const float nlen = std::max(std::sqrt(nx * nx + ny * ny + nz * nz), 1e-8f);
            const float cent_y = (ay + by + cy) / 3.0f - 1.56f;
            const float cent_z = (az + bz + cz) / 3.0f;
            dot_sum += (ny * cent_y + nz * cent_z) / nlen;
            ++cnt;
        }
        if (cnt > 0 && dot_sum < 0.0) {
            for (auto& t : tris_) {
                if (t.part == pid) std::swap(t.b, t.c);
            }
        }
    }

    // Build deduplicated dynamic springs: structural, shear, and 1-hop dihedral bending
    std::map<EdgeKey, EdgeVal> edge_map;
    auto add_edge = [&](int32_t u, int32_t v, float k_lo, float k_hi) {
        if (u == v) return;
        EdgeKey key = (u < v) ? EdgeKey{u, v} : EdgeKey{v, u};
        const float es = 0.5f * (vert_s_[static_cast<size_t>(u)] + vert_s_[static_cast<size_t>(v)]);
        const int32_t ep = std::max(vert_part_[static_cast<size_t>(u)], vert_part_[static_cast<size_t>(v)]);
        auto it = edge_map.find(key);
        if (it == edge_map.end()) {
            edge_map.emplace(key, EdgeVal{k_lo, k_hi, es, ep});
        } else {
            it->second.k_lo = std::max(it->second.k_lo, k_lo);
            it->second.k_hi = std::max(it->second.k_hi, k_hi);
        }
    };

    for (const auto& q : quads) {
        float ks_lo, ks_hi, sh_lo, sh_hi;
        if (q.part == 0) {
            ks_lo = 42.0f; ks_hi = 320.0f;
            sh_lo = 14.0f; sh_hi = 115.0f;
        } else if (q.part == 1 || q.part == 2) {
            ks_lo = 28.0f; ks_hi = 210.0f;
            sh_lo = 9.0f;  sh_hi = 75.0f;
        } else {
            ks_lo = 90.0f; ks_hi = 90.0f;
            sh_lo = 30.0f; sh_hi = 30.0f;
        }
        add_edge(q.v[0], q.v[1], ks_lo, ks_hi);
        add_edge(q.v[1], q.v[2], ks_lo, ks_hi);
        add_edge(q.v[2], q.v[3], ks_lo, ks_hi);
        add_edge(q.v[3], q.v[0], ks_lo, ks_hi);
        add_edge(q.v[0], q.v[2], sh_lo, sh_hi);
        add_edge(q.v[1], q.v[3], sh_lo, sh_hi);
    }

    // 1-hop dihedral bending springs across shared triangle edges
    std::map<EdgeKey, std::vector<int32_t>> edge_opp;
    for (const auto& t : tris_) {
        const std::array<std::array<int32_t, 3>, 3> pairs = {{{t.a, t.b, t.c}, {t.b, t.c, t.a}, {t.c, t.a, t.b}}};
        for (const auto& p : pairs) {
            EdgeKey key = (p[0] < p[1]) ? EdgeKey{p[0], p[1]} : EdgeKey{p[1], p[0]};
            edge_opp[key].push_back(p[2]);
        }
    }
    for (const auto& kv : edge_opp) {
        if (kv.second.size() == 2u) {
            const int32_t o0 = kv.second[0];
            const int32_t o1 = kv.second[1];
            const int32_t p_max = std::max(vert_part_[static_cast<size_t>(o0)], vert_part_[static_cast<size_t>(o1)]);
            if (p_max == 0) {
                add_edge(o0, o1, 0.25f, 34.0f);  // 135x torso flexural swing
            } else if (p_max == 1 || p_max == 2) {
                add_edge(o0, o1, 0.09f, 6.8f);   // 75x arm flexural swing
            } else {
                add_edge(o0, o1, 0.15f, 0.35f);
            }
        }
    }

    springs_.clear();
    springs_.reserve(edge_map.size());
    std::vector<int32_t> graph_edges;
    graph_edges.reserve(edge_map.size() * 2u);
    for (const auto& kv : edge_map) {
        const int32_t a = kv.first.u;
        const int32_t b = kv.first.v;
        const float dx = x0_[3 * b + 0] - x0_[3 * a + 0];
        const float dy = x0_[3 * b + 1] - x0_[3 * a + 1];
        const float dz = x0_[3 * b + 2] - x0_[3 * a + 2];
        const float L0 = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 1e-5f);
        springs_.push_back(DynSpring{a, b, L0, kv.second.k_lo, kv.second.k_hi, kv.second.s, kv.second.part});
        graph_edges.push_back(a);
        graph_edges.push_back(b);
    }

    // Base pinned ring (ih == 0, clamped onto blower nozzle collar)
    pin_mask_.assign(n, 0);
    for (int32_t it = 0; it < n_th; ++it) {
        const int32_t ni = old_to_new[static_cast<size_t>(torso_grid[static_cast<size_t>(it)])];
        if (ni >= 0) pin_mask_[static_cast<size_t>(ni)] = 1;
    }

    // Live torso spine rings (every 3rd ring -> 15 centroids for arm-vs-torso collider)
    spine_rings_.clear();
    for (int32_t ih = 2; ih < n_h; ih += 3) {
        std::vector<int32_t> ring_vs;
        for (int32_t it = 0; it < n_th; ++it) {
            const int32_t old_v = torso_grid[static_cast<size_t>(ih * n_th + it)];
            const int32_t ni = old_to_new[static_cast<size_t>(old_v)];
            if (ni >= 0) ring_vs.push_back(ni);
        }
        if (ring_vs.size() >= 8u) {
            spine_rings_.push_back(std::move(ring_vs));
        }
    }
    spine_pts_.assign(spine_rings_.size() * 3u, 0.0f);

    // Initialize simulation vectors
    x_ = x0_;
    x_prev_ = x0_;
    x_tilde_ = x0_;
    v_.assign(3u * n, 0.0f);
    v_impulse_.assign(3u * n, 0.0f);
    grad_.assign(3u * n, 0.0f);
    delta_.assign(3u * n, 0.0f);
    prev_delta_.assign(3u * n, 0.0f);
    spring_k_eff_.assign(springs_.size(), 0.0f);
    tri_p_base_.assign(tris_.size(), 0.0f);
    vert_ext_force_.assign(3u * n, 0.0f);
    grab_cluster_.clear();

    const float dt_nom = (1.0f / 60.0f) / static_cast<float>(substeps_);
    LimbaConfig cfg = limba_substep_config(dt_nom);
    cfg.max_step = 0.040f;

    auto opt = limba::Optimizer::from_edges(
        num_verts_,
        graph_edges.data(),
        static_cast<int32_t>(graph_edges.size() / 2u),
        pin_mask_.data(),
        &cfg
    );
    opt_ = std::make_unique<limba::Optimizer>(std::move(opt));

    // Prepare Godot mesh arrays
    // UV  = (rest_x, rest_z) for seamless 3D rest-pose ripstop micro-weave
    // UV2 = front upper torso face decal coordinates ([-62 deg, +62 deg] around +Z, y in [1.62, 2.16])
    mesh_verts_.resize(num_verts_);
    mesh_normals_.resize(num_verts_);
    mesh_uvs_.resize(num_verts_);
    mesh_uv2s_.resize(num_verts_);
    mesh_colors_.resize(num_verts_);

    Vector2* uv_w  = mesh_uvs_.ptrw();
    Vector2* uv2_w = mesh_uv2s_.ptrw();
    constexpr float az_span = 62.0f * (kPi / 180.0f);
    constexpr float y_lo = 1.62f;
    constexpr float y_hi = 2.16f;

    for (int32_t i = 0; i < num_verts_; ++i) {
        const float vx = x0_[3 * i + 0];
        const float vy = x0_[3 * i + 1];
        const float vz = x0_[3 * i + 2];
        uv_w[i] = Vector2(vx, vz);

        if (vert_part_[static_cast<size_t>(i)] == 0 && vz > 0.001f) {
            const float az = std::atan2(vx, vz);
            const float u_f = 0.5f + az / (2.0f * az_span);
            const float v_f = (vy - y_lo) / (y_hi - y_lo);
            uv2_w[i] = Vector2(u_f, v_f);
        } else {
            uv2_w[i] = Vector2(-2.0f, -2.0f);
        }
    }

    // Godot 4 uses CW front-face winding; swap (b, c) so outside of nylon is FRONT_FACING
    mesh_indices_.resize(static_cast<int64_t>(tris_.size() * 3u));
    int32_t* idx_w = mesh_indices_.ptrw();
    for (size_t ti = 0; ti < tris_.size(); ++ti) {
        idx_w[3 * ti + 0] = tris_[ti].a;
        idx_w[3 * ti + 1] = tris_[ti].c;
        idx_w[3 * ti + 2] = tris_[ti].b;
    }

    array_mesh_.instantiate();
    set_mesh(array_mesh_);

    if (get_material_override().is_null()) {
        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_albedo(Color(0.84f, 0.14f, 0.08f));
        mat->set_roughness(0.30f);
        mat->set_cull_mode(BaseMaterial3D::CULL_DISABLED);
        set_material_override(mat);
    }

    step_count_ = 0;
    update_mesh_geometry();
}

void LimbaTubeManMesh::compute_wave_state(
    float t, float s, int32_t part,
    float& out_soft, float& out_dip_mask, float& out_surge_env
) const {
    float dip_mask = 0.0f;
    float surge_env = 0.0f;

    if (!blower_enabled_) {
        // Manual blower cut: rapidly lose all pressure & stiffness so he flops completely limp
        dip_mask = clampf((t - manual_off_time_) / 0.18f, 0.0f, 1.0f);
        surge_env = 0.0f;
    } else {
        // Check manual recovery shockwave after turning blower back ON
        if (manual_on_time_ > -50.0f) {
            const float t_rec = t - (manual_on_time_ + 0.22f * s);
            const float rec_up = clampf(t_rec / 0.10f, 0.0f, 1.0f);
            dip_mask = std::max(dip_mask, 1.0f - rec_up);
            const float s_env = rec_up * std::max(1.0f - std::max(t_rec - 0.08f, 0.0f) / 0.45f, 0.0f);
            surge_env = std::max(surge_env, s_env);
        }
        // Check periodic auto-dip or triggered pressure dip
        if (dip_start_time_ > -50.0f) {
            const float drop_in = clampf((t - dip_start_time_) / 0.12f, 0.0f, 1.0f);
            const float t_rec = t - (dip_end_time_ + 0.22f * s);
            const float rec_up = clampf(t_rec / 0.10f, 0.0f, 1.0f);
            dip_mask = std::max(dip_mask, drop_in * (1.0f - rec_up));
            const float s_env = rec_up * std::max(1.0f - std::max(t_rec - 0.08f, 0.0f) / 0.45f, 0.0f);
            surge_env = std::max(surge_env, s_env);
        }
    }

    float soft = 0.0f;
    const float dip_soft = blower_enabled_ ? (0.92f * dip_mask) : (0.98f * dip_mask);
    if (part == 0) {
        const float wb = 0.5f + 0.5f * std::cos(6.8f * t - 5.2f * s);
        float sb = wb * wb * wb * wb;
        sb = std::max(sb, dip_soft);
        const float base_guard = blower_enabled_ ? 0.14f : 0.04f;
        const float base_ramp  = blower_enabled_ ? 0.10f : 0.06f;
        if (s < base_guard) {
            sb = 0.0f;
        } else if (s < base_guard + base_ramp) {
            sb *= (s - base_guard) / base_ramp;
        }
        soft = sb;
    } else if (part == 1) {
        const float wr = 0.5f + 0.5f * std::cos(9.4f * t - 5.6f * s - 0.6f);
        soft = std::max(wr * wr * wr, dip_soft);
    } else if (part == 2) {
        const float wl = 0.5f + 0.5f * std::cos(8.6f * t - 5.4f * s + 2.1f);
        soft = std::max(wl * wl * wl, dip_soft);
    } else {
        soft = 0.0f;
    }

    out_soft = soft;
    out_dip_mask = dip_mask;
    out_surge_env = surge_env;
}

void LimbaTubeManMesh::prepare_substep_wave(float t_sim) {
    // Precompute dynamic stiffness k_eff, triangle pressure P(s,t), and external blower airflow once per substep
    for (size_t e = 0; e < springs_.size(); ++e) {
        const auto& sp = springs_[e];
        float soft, dip_mask, surge_env;
        compute_wave_state(t_sim, sp.s, sp.part, soft, dip_mask, surge_env);
        const float stiff_fac = 1.0f - soft;
        spring_k_eff_[e] = sp.k_lo + (sp.k_hi - sp.k_lo) * (stiff_fac * stiff_fac);
    }

    const float p_hi_body = 58.0f * pressure_scale_;
    const float p_hi_arm  = 42.0f * pressure_scale_;
    for (size_t ti = 0; ti < tris_.size(); ++ti) {
        const auto& tri = tris_[ti];
        float soft, dip_mask, surge_env;
        compute_wave_state(t_sim, tri.s, tri.part, soft, dip_mask, surge_env);
        const float p_boost = 1.0f + 0.35f * surge_env;
        const float off_cut = blower_enabled_ ? 1.0f : (1.0f - dip_mask);
        if (tri.part == 0) {
            tri_p_base_[ti] = p_hi_body * p_boost * off_cut * (0.12f + 0.88f * (1.0f - soft));
        } else if (tri.part == 1 || tri.part == 2) {
            tri_p_base_[ti] = p_hi_arm * p_boost * off_cut * (0.14f + 0.86f * (1.0f - soft));
        } else {
            tri_p_base_[ti] = 0.0f;
        }
    }

    const size_t n = static_cast<size_t>(num_verts_);
    for (size_t i = 0; i < n; ++i) {
        if (pin_mask_[i]) {
            vert_ext_force_[3 * i + 0] = 0.0f;
            vert_ext_force_[3 * i + 1] = 0.0f;
            vert_ext_force_[3 * i + 2] = 0.0f;
            continue;
        }
        const float s = vert_s_[i];
        const int32_t part = vert_part_[i];
        const float m = vert_mass_[i];

        float soft, dip_mask, surge_env;
        compute_wave_state(t_sim, s, part, soft, dip_mask, surge_env);
        const float dip_atten = blower_enabled_ ? (1.0f - 0.90f * dip_mask) : (1.0f - dip_mask);
        const float lift_env = pressure_scale_ * dip_atten * (1.0f + 1.45f * surge_env);

        float a_up = 0.0f;
        float arm_out_x = 0.0f;
        float sway_w = 0.0f;
        if (part == 0) {
            a_up = 40.0f * lift_env * (0.16f + 0.84f * (1.0f - soft)) * (0.45f + 0.95f * s);
            sway_w = s * s;
        } else if (part == 1) {
            const float wr = 0.5f + 0.5f * std::cos(9.4f * t_sim - 5.6f * s - 0.6f);
            a_up = 23.0f * lift_env * (0.28f + 0.95f * (1.0f - wr * wr)) * (0.35f + 0.85f * s);
            arm_out_x = 10.5f * lift_env * (0.3f + 0.7f * (1.0f - wr * wr));
            sway_w = 0.75f + 0.65f * s;
        } else if (part == 2) {
            const float wl = 0.5f + 0.5f * std::cos(8.6f * t_sim - 5.4f * s + 2.1f);
            a_up = 23.0f * lift_env * (0.28f + 0.95f * (1.0f - wl * wl)) * (0.35f + 0.85f * s);
            arm_out_x = -10.5f * lift_env * (0.3f + 0.7f * (1.0f - wl * wl));
            sway_w = 0.75f + 0.65f * s;
        } else {
            a_up = 34.0f * lift_env * (0.6f + 0.4f * std::sin(14.0f * t_sim + 6.0f * s));
            sway_w = 0.75f + 0.65f * s;
        }

        const float vortex_scale = std::max(0.25f, 1.0f - 0.70f * dip_mask - 0.55f * surge_env) * (blower_enabled_ ? 1.0f : 0.15f);
        const float vortex_x = vortex_scale * (17.5f * std::sin(3.45f * t_sim - 1.9f * s) + 7.2f * std::cos(5.3f * t_sim - 3.1f * s + 0.8f));
        const float vortex_z = vortex_scale * (1.5f * std::cos(2.75f * t_sim - 1.5f * s + 0.4f));

        vert_ext_force_[3 * i + 0] = m * (vortex_x * sway_w + arm_out_x);
        vert_ext_force_[3 * i + 1] = m * a_up;
        vert_ext_force_[3 * i + 2] = m * (vortex_z * sway_w);
    }
}

void LimbaTubeManMesh::eval_gradient(float dt) {
    const size_t n = static_cast<size_t>(num_verts_);
    const float inv_h2 = 1.0f / (dt * dt);
    const float inv_dt = 1.0f / dt;

    // 1. Inertia gradient
    for (size_t i = 0; i < n; ++i) {
        const float m_inv_h2 = vert_mass_[i] * inv_h2;
        grad_[3 * i + 0] = m_inv_h2 * (x_[3 * i + 0] - x_tilde_[3 * i + 0]) - vert_ext_force_[3 * i + 0];
        grad_[3 * i + 1] = m_inv_h2 * (x_[3 * i + 1] - x_tilde_[3 * i + 1]) - vert_ext_force_[3 * i + 1];
        grad_[3 * i + 2] = m_inv_h2 * (x_[3 * i + 2] - x_tilde_[3 * i + 2]) - vert_ext_force_[3 * i + 2];
    }

    // 2. Dynamic runtime stiffness springs (135x torso / 75x arm live swing, 0 re-factorization)
    for (size_t e = 0; e < springs_.size(); ++e) {
        const auto& sp = springs_[e];
        const int32_t i = sp.a;
        const int32_t j = sp.b;
        const float dx = x_[3 * j + 0] - x_[3 * i + 0];
        const float dy = x_[3 * j + 1] - x_[3 * i + 1];
        const float dz = x_[3 * j + 2] - x_[3 * i + 2];
        const float L = std::sqrt(dx * dx + dy * dy + dz * dz + 1e-14f);

        const float sc = spring_k_eff_[e] * (L - sp.rest_len) / L;
        const float fx = sc * dx;
        const float fy = sc * dy;
        const float fz = sc * dz;

        grad_[3 * i + 0] -= fx;
        grad_[3 * i + 1] -= fy;
        grad_[3 * i + 2] -= fz;
        grad_[3 * j + 0] += fx;
        grad_[3 * j + 1] += fy;
        grad_[3 * j + 2] += fz;
    }

    // 3. Internal radial blower inflation pressure + normal aerodynamic air drag
    constexpr float aero_drag = 0.65f;
    for (size_t ti = 0; ti < tris_.size(); ++ti) {
        const auto& tri = tris_[ti];
        const int32_t i0 = tri.a;
        const int32_t i1 = tri.b;
        const int32_t i2 = tri.c;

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
        const float unx = nx * inv_area;
        const float uny = ny * inv_area;
        const float unz = nz * inv_area;

        const float p_third = tri_p_base_[ti] / 3.0f;
        const float fx_p = p_third * nx;
        const float fy_p = p_third * ny;
        const float fz_p = p_third * nz;

        const float vx = ((ax - x_prev_[3 * i0 + 0]) + (bx - x_prev_[3 * i1 + 0]) + (cx - x_prev_[3 * i2 + 0])) * (inv_dt / 3.0f);
        const float vy = ((ay - x_prev_[3 * i0 + 1]) + (by - x_prev_[3 * i1 + 1]) + (cy - x_prev_[3 * i2 + 1])) * (inv_dt / 3.0f);
        const float vz = ((az - x_prev_[3 * i0 + 2]) + (bz - x_prev_[3 * i1 + 2]) + (cz - x_prev_[3 * i2 + 2])) * (inv_dt / 3.0f);
        const float vn = vx * unx + vy * uny + vz * unz;
        const float d_mag = (aero_drag / 3.0f) * area * vn * (0.65f + 0.30f * std::abs(vn));

        const float gx = d_mag * unx - fx_p;
        const float gy = d_mag * uny - fy_p;
        const float gz = d_mag * unz - fz_p;

        grad_[3 * i0 + 0] += gx; grad_[3 * i0 + 1] += gy; grad_[3 * i0 + 2] += gz;
        grad_[3 * i1 + 0] += gx; grad_[3 * i1 + 1] += gy; grad_[3 * i1 + 2] += gz;
        grad_[3 * i2 + 0] += gx; grad_[3 * i2 + 1] += gy; grad_[3 * i2 + 2] += gz;
    }

    // 4. Interactive soft-cluster grab springs (feels like grabbing an inflated tube, not a single vertex pinch)
    if (grab_vertex_ >= 0 && !grab_cluster_.empty()) {
        for (const auto& gw : grab_cluster_) {
            const int32_t v = gw.vid;
            const float k_g = grab_stiffness_ * gw.w;
            const float tx = static_cast<float>(grab_target_local_.x + gw.offset.x);
            const float ty = static_cast<float>(grab_target_local_.y + gw.offset.y);
            const float tz = static_cast<float>(grab_target_local_.z + gw.offset.z);
            grad_[3 * v + 0] += k_g * (x_[3 * v + 0] - tx);
            grad_[3 * v + 1] += k_g * (x_[3 * v + 1] - ty);
            grad_[3 * v + 2] += k_g * (x_[3 * v + 2] - tz);
        }
    }

    // 5. Floor/pedestal contact + live arm-vs-torso spine collider
    const size_t n_spine = spine_rings_.size();
    constexpr float k_floor = 1800.0f;
    constexpr float k_arm_c = 1200.0f;
    constexpr float torso_rad = 0.215f;

    for (size_t i = 0; i < n; ++i) {
        if (pin_mask_[i]) {
            grad_[3 * i + 0] = 0.0f;
            grad_[3 * i + 1] = 0.0f;
            grad_[3 * i + 2] = 0.0f;
            continue;
        }

        const float px = x_[3 * i + 0];
        const float py = x_[3 * i + 1];
        const float pz = x_[3 * i + 2];
        const float s = vert_s_[i];
        const int32_t part = vert_part_[i];

        float gx = grad_[3 * i + 0];
        float gy = grad_[3 * i + 1];
        float gz = grad_[3 * i + 2];

        const float pen_f = (floor_y_ + 0.015f) - py;
        if (pen_f > 0.0f) {
            gy -= k_floor * pen_f;
        }

        if (py < pedestal_y_ - 0.005f && s > 0.03f) {
            const float r_xz = std::sqrt(px * px + pz * pz + 1e-10f);
            const float ped_pad = 0.245f;
            if (r_xz < ped_pad) {
                const float sc_p = k_floor * (ped_pad - r_xz) / r_xz;
                gx -= sc_p * px;
                gz -= sc_p * pz;
            }
        }

        if ((part == 1 || part == 2) && s > 0.18f) {
            for (size_t sp = 0; sp < n_spine; ++sp) {
                const float dx = px - spine_pts_[3 * sp + 0];
                const float dy = py - spine_pts_[3 * sp + 1];
                const float dz = pz - spine_pts_[3 * sp + 2];
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < torso_rad * torso_rad) {
                    const float dist = std::sqrt(d2 + 1e-10f);
                    const float fn = k_arm_c * (torso_rad - dist) / dist;
                    gx -= fn * dx;
                    gy -= fn * dy;
                    gz -= fn * dz;
                }
            }
        }

        grad_[3 * i + 0] = gx;
        grad_[3 * i + 1] = gy;
        grad_[3 * i + 2] = gz;
    }
}

void LimbaTubeManMesh::step_simulation(float dt_frame) {
    if (!opt_ || num_verts_ <= 0) return;
    if (dt_frame <= 0.0f) dt_frame = 1.0f / 60.0f;
    dt_frame = std::min(dt_frame, 1.0f / 30.0f);

    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = static_cast<size_t>(num_verts_);
    const float dt = dt_frame / static_cast<float>(substeps_);

    // Trigger periodic organic pressure dips when blower & auto-dip are active
    if (blower_enabled_ && auto_dip_enabled_ && sim_time_ >= auto_dip_timer_) {
        dip_start_time_ = sim_time_;
        dip_end_time_ = sim_time_ + 0.42f;
        auto_dip_timer_ = sim_time_ + 7.2f;
    }

    // Inject any pending user world-impulse into velocity once per frame
    for (size_t i = 0; i < n; ++i) {
        if (!pin_mask_[i]) {
            v_[3 * i + 0] += v_impulse_[3 * i + 0];
            v_[3 * i + 1] += v_impulse_[3 * i + 1];
            v_[3 * i + 2] += v_impulse_[3 * i + 2];
        }
        v_impulse_[3 * i + 0] = 0.0f;
        v_impulse_[3 * i + 1] = 0.0f;
        v_impulse_[3 * i + 2] = 0.0f;
    }

    constexpr float grav_y = -9.81f;

    for (int32_t sub = 0; sub < substeps_; ++sub) {
        sim_time_ += dt;
        x_prev_ = x_;

        // Predictive inertial target (0% global artificial velocity damping)
        for (size_t i = 0; i < n; ++i) {
            if (pin_mask_[i]) {
                x_tilde_[3 * i + 0] = x0_[3 * i + 0];
                x_tilde_[3 * i + 1] = x0_[3 * i + 1];
                x_tilde_[3 * i + 2] = x0_[3 * i + 2];
                x_[3 * i + 0] = x0_[3 * i + 0];
                x_[3 * i + 1] = x0_[3 * i + 1];
                x_[3 * i + 2] = x0_[3 * i + 2];
            } else {
                x_tilde_[3 * i + 0] = x_[3 * i + 0] + dt * v_[3 * i + 0];
                x_tilde_[3 * i + 1] = x_[3 * i + 1] + dt * v_[3 * i + 1] + dt * dt * grav_y;
                x_tilde_[3 * i + 2] = x_[3 * i + 2] + dt * v_[3 * i + 2];
                x_[3 * i + 0] = x_tilde_[3 * i + 0];
                x_[3 * i + 1] = x_tilde_[3 * i + 1];
                x_[3 * i + 2] = x_tilde_[3 * i + 2];
            }
        }

        // Update live torso spine centroids
        for (size_t sp = 0; sp < spine_rings_.size(); ++sp) {
            const auto& ring = spine_rings_[sp];
            float sx = 0.0f, sy = 0.0f, sz = 0.0f;
            for (int32_t vi : ring) {
                sx += x_[3 * vi + 0];
                sy += x_[3 * vi + 1];
                sz += x_[3 * vi + 2];
            }
            const float inv_c = 1.0f / static_cast<float>(ring.size());
            spine_pts_[3 * sp + 0] = sx * inv_c;
            spine_pts_[3 * sp + 1] = sy * inv_c;
            spine_pts_[3 * sp + 2] = sz * inv_c;
        }

        prepare_substep_wave(sim_time_);
        opt_->begin_step();
        for (int32_t it = 0; it < solver_iterations_; ++it) {
            eval_gradient(dt);
            opt_->iterate(grad_.data(), it > 0 ? prev_delta_.data() : nullptr, delta_.data());

            for (size_t i = 0; i < n; ++i) {
                if (pin_mask_[i]) {
                    x_[3 * i + 0] = x0_[3 * i + 0];
                    x_[3 * i + 1] = x0_[3 * i + 1];
                    x_[3 * i + 2] = x0_[3 * i + 2];
                    prev_delta_[3 * i + 0] = 0.0f;
                    prev_delta_[3 * i + 1] = 0.0f;
                    prev_delta_[3 * i + 2] = 0.0f;
                } else {
                    const float ox = x_[3 * i + 0];
                    const float oy = x_[3 * i + 1];
                    const float oz = x_[3 * i + 2];

                    float nx = ox + delta_[3 * i + 0];
                    float ny = oy + delta_[3 * i + 1];
                    float nz = oz + delta_[3 * i + 2];

                    // Hard collision projection against central stone plinth (r <= 1.19, y <= floor_y + 0.016)
                    // and gallery floor (y = -0.125), preventing nylon from ever getting dragged into the plinth.
                    const float plinth_top_y = floor_y_ + 0.016f;
                    const float gallery_floor_y = floor_y_ - 0.125f;
                    const float plinth_rad = 1.19f;
                    float r_xz = std::sqrt(nx * nx + nz * nz);
                    if (ny < gallery_floor_y) {
                        ny = gallery_floor_y;
                    }
                    if (ny < plinth_top_y && r_xz < plinth_rad) {
                        const float d_up = plinth_top_y - ny;
                        const float d_out = plinth_rad - r_xz;
                        if (d_up <= d_out || oy >= plinth_top_y - 0.02f) {
                            ny = plinth_top_y;
                        } else if (r_xz > 1e-5f) {
                            const float sc = plinth_rad / r_xz;
                            nx *= sc;
                            nz *= sc;
                            r_xz = plinth_rad;
                        } else {
                            nx = plinth_rad;
                            nz = 0.0f;
                            r_xz = plinth_rad;
                        }
                    }

                    // Hard collision projection against blower pedestal cylinder (r <= 0.245, y <= pedestal_y + 0.004)
                    const float ped_rad = 0.245f;
                    const float ped_top_y = pedestal_y_ + 0.004f;
                    const float s = vert_s_[i];
                    if (s > 0.03f && ny < ped_top_y && r_xz < ped_rad) {
                        const float d_up = ped_top_y - ny;
                        const float d_out = ped_rad - r_xz;
                        if (s < 0.12f || d_up <= d_out) {
                            ny = ped_top_y;
                        } else if (r_xz > 1e-5f) {
                            const float sc = ped_rad / r_xz;
                            nx *= sc;
                            nz *= sc;
                        } else {
                            nx = ped_rad;
                            nz = 0.0f;
                        }
                    }

                    x_[3 * i + 0] = nx;
                    x_[3 * i + 1] = ny;
                    x_[3 * i + 2] = nz;
                    prev_delta_[3 * i + 0] = nx - ox;
                    prev_delta_[3 * i + 1] = ny - oy;
                    prev_delta_[3 * i + 2] = nz - oz;
                }
            }
        }

        const float inv_dt = 1.0f / dt;
        for (size_t i = 0; i < n; ++i) {
            if (pin_mask_[i]) {
                v_[3 * i + 0] = 0.0f;
                v_[3 * i + 1] = 0.0f;
                v_[3 * i + 2] = 0.0f;
            } else {
                float vx = (x_[3 * i + 0] - x_prev_[3 * i + 0]) * inv_dt;
                float vy = (x_[3 * i + 1] - x_prev_[3 * i + 1]) * inv_dt;
                float vz = (x_[3 * i + 2] - x_prev_[3 * i + 2]) * inv_dt;
                const float v2 = vx * vx + vy * vy + vz * vz;
                constexpr float kMaxVel = 18.0f;
                if (v2 > kMaxVel * kMaxVel) {
                    const float sc = kMaxVel / std::sqrt(v2);
                    vx *= sc; vy *= sc; vz *= sc;
                }
                v_[3 * i + 0] = vx;
                v_[3 * i + 1] = vy;
                v_[3 * i + 2] = vz;
            }
        }
    }

    // Update live per-vertex stiffness visualization channel + blower fan readout
    float soft_base, dip_base, surge_base;
    compute_wave_state(sim_time_, 0.25f, 0, soft_base, dip_base, surge_base);
    last_fan_power_ = clampf(pressure_scale_ * (1.0f - 0.90f * dip_base) * (1.0f + 0.45f * surge_base), 0.0f, 1.5f);

    for (size_t i = 0; i < n; ++i) {
        float soft, dm, se;
        compute_wave_state(sim_time_, vert_s_[i], vert_part_[i], soft, dm, se);
        const float sf = 1.0f - soft;
        vert_stiff_vis_[i] = clampf(sf * sf, 0.0f, 1.0f);
    }

    const auto t1 = std::chrono::steady_clock::now();
    last_step_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++step_count_;

    update_mesh_geometry();
}

void LimbaTubeManMesh::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint()) return;
    step_simulation(static_cast<float>(delta));
}

int32_t LimbaTubeManMesh::grab_nearest_vertex(Vector3 ray_origin_world, Vector3 ray_dir_world, float max_dist) {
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
        for (int32_t i = 0; i < num_verts_; ++i) {
            if (pin_mask_[static_cast<size_t>(i)]) continue;
            const Vector3 p(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
            const Vector3 diff = p - anchor;
            const float d2 = diff.length_squared();
            if (d2 <= r_grab * r_grab) {
                const float w = std::exp(-d2 * inv_2r2);
                grab_cluster_.push_back(GrabWeight{i, w, diff});
            }
        }
    }
    return best_idx;
}

void LimbaTubeManMesh::update_grab_target(Vector3 target_world) {
    if (grab_vertex_ < 0) return;
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    Vector3 tgt = inv_xform.xform(target_world);
    // Keep grab target cleanly outside the central plinth and blower pedestal
    const float min_y = floor_y_ + 0.05f;
    if (tgt.y < min_y) {
        tgt.y = min_y;
    }
    const float r_xz = std::sqrt(static_cast<float>(tgt.x * tgt.x + tgt.z * tgt.z));
    constexpr float ped_clear_r = 0.27f;
    const float ped_clear_y = pedestal_y_ + 0.04f;
    if (tgt.y < ped_clear_y && r_xz < ped_clear_r) {
        if (r_xz > 0.04f) {
            const float sc = ped_clear_r / r_xz;
            tgt.x *= sc;
            tgt.z *= sc;
        } else {
            tgt.y = ped_clear_y;
        }
    }
    grab_target_local_ = tgt;
}

void LimbaTubeManMesh::release_grab() {
    grab_vertex_ = -1;
    grab_cluster_.clear();
}

bool LimbaTubeManMesh::apply_world_impulse(Vector3 hit_world, Vector3 impulse_world, float radius) {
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

Vector3 LimbaTubeManMesh::get_vertex_world_position(int32_t index) const {
    if (index < 0 || index >= num_verts_) return Vector3();
    const Vector3 p(x_[3 * index + 0], x_[3 * index + 1], x_[3 * index + 2]);
    return is_inside_tree() ? get_global_transform().xform(p) : p;
}

void LimbaTubeManMesh::update_mesh_geometry() {
    Vector3* vw = mesh_verts_.ptrw();
    Vector3* nw = mesh_normals_.ptrw();
    Color*   cw = mesh_colors_.ptrw();

    for (int32_t i = 0; i < num_verts_; ++i) {
        vw[i] = Vector3(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
        nw[i] = Vector3(0.0f, 0.0f, 0.0f);
        const float rest_y_norm = clampf(x0_[3 * i + 1] / 2.6f, 0.0f, 1.0f);
        cw[i] = Color(vert_stiff_vis_[static_cast<size_t>(i)], vert_front_z_[static_cast<size_t>(i)], rest_y_norm, 1.0f);
    }

    // Accumulate outward area-weighted normals: (b - a) x (c - a)
    for (const auto& t : tris_) {
        const Vector3 n = (vw[t.b] - vw[t.a]).cross(vw[t.c] - vw[t.a]);
        nw[t.a] += n;
        nw[t.b] += n;
        nw[t.c] += n;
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
    arrays[Mesh::ARRAY_TEX_UV2] = mesh_uv2s_;
    arrays[Mesh::ARRAY_COLOR]  = mesh_colors_;
    arrays[Mesh::ARRAY_INDEX]  = mesh_indices_;

    array_mesh_->clear_surfaces();
    array_mesh_->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);
}
