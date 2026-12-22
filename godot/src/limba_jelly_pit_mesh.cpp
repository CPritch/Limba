/*
 * Limba Godot 4 GDExtension — Volumetric SNH Jelly Bunny Forcefield Pit
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 */
#include "limba_jelly_pit_mesh.h"

#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/core/class_db.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <queue>
#include <tuple>
#include <unordered_map>

using namespace godot;

namespace {

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline float smin(float a, float b, float k) {
    const float h = clampf(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
    return b + (a - b) * h - k * h * (1.0f - h);
}

inline float smax(float a, float b, float k) {
    return -smin(-a, -b, k);
}

inline float sd_ellipsoid(float x, float y, float z, float cx, float cy, float cz, float rx, float ry, float rz) {
    const float px = (x - cx) / rx;
    const float py = (y - cy) / ry;
    const float pz = (z - cz) / rz;
    const float k0 = std::sqrt(px * px + py * py + pz * pz);
    if (k0 < 1e-8f) return -std::min(rx, std::min(ry, rz));
    const float qx = px / rx, qy = py / ry, qz = pz / rz;
    const float k1 = std::sqrt(qx * qx + qy * qy + qz * qz);
    return k0 * (k0 - 1.0f) / std::max(k1, 1e-8f);
}

inline float sd_capsule(
    float x, float y, float z,
    float ax, float ay, float az,
    float bx, float by, float bz,
    float ra, float rb
) {
    const float pax = x - ax, pay = y - ay, paz = z - az;
    const float bax = bx - ax, bay = by - ay, baz = bz - az;
    const float ba2 = std::max(bax * bax + bay * bay + baz * baz, 1e-8f);
    const float h = clampf((pax * bax + pay * bay + paz * baz) / ba2, 0.0f, 1.0f);
    const float dx = pax - bax * h;
    const float dy = pay - bay * h;
    const float dz = paz - baz * h;
    const float r = ra + (rb - ra) * h;
    return std::sqrt(dx * dx + dy * dy + dz * dz) - r;
}

inline float mat3_det(const float m[9]) {
    // Column-major 3x3: col c is m[3*c + 0..2]
    return m[0] * (m[4] * m[8] - m[7] * m[5])
         - m[3] * (m[1] * m[8] - m[7] * m[2])
         + m[6] * (m[1] * m[5] - m[4] * m[2]);
}

inline bool mat3_inv(const float m[9], float inv[9], float& out_det) {
    // Column-major 3x3: m[3*col + row]. inv = adj(m) / det = cofactor(m)^T / det.
    const float c00 =  (m[4] * m[8] - m[7] * m[5]); // C(0,0) -> inv(0,0) = inv[0]
    const float c01 = -(m[1] * m[8] - m[7] * m[2]); // C(0,1) -> inv(1,0) = inv[1]
    const float c02 =  (m[1] * m[5] - m[4] * m[2]); // C(0,2) -> inv(2,0) = inv[2]
    const float det = m[0] * c00 + m[3] * c01 + m[6] * c02;
    out_det = det;
    if (std::abs(det) < 1e-10f) return false;
    const float id = 1.0f / det;
    inv[0] =  c00 * id;
    inv[1] =  c01 * id;
    inv[2] =  c02 * id;
    inv[3] = -(m[3] * m[8] - m[6] * m[5]) * id;     // C(1,0) -> inv(0,1) = inv[3]
    inv[4] =  (m[0] * m[8] - m[6] * m[2]) * id;     // C(1,1) -> inv(1,1) = inv[4]
    inv[5] = -(m[0] * m[5] - m[3] * m[2]) * id;     // C(1,2) -> inv(2,1) = inv[5]
    inv[6] =  (m[3] * m[7] - m[6] * m[4]) * id;     // C(2,0) -> inv(0,2) = inv[6]
    inv[7] = -(m[0] * m[7] - m[6] * m[1]) * id;     // C(2,1) -> inv(1,2) = inv[7]
    inv[8] =  (m[0] * m[4] - m[3] * m[1]) * id;     // C(2,2) -> inv(2,2) = inv[8]
    return true;
}

inline void mat3_mul(const float A[9], const float B[9], float C[9]) {
    for (int col = 0; col < 3; ++col) {
        for (int row = 0; row < 3; ++row) {
            C[3 * col + row] =
                A[0 + row] * B[3 * col + 0] +
                A[3 + row] * B[3 * col + 1] +
                A[6 + row] * B[3 * col + 2];
        }
    }
}

struct FaceKey {
    int32_t a, b, c; // sorted ascending
    bool operator<(const FaceKey& o) const {
        if (a != o.a) return a < o.a;
        if (b != o.b) return b < o.b;
        return c < o.c;
    }
};

inline FaceKey make_face_key(int32_t i, int32_t j, int32_t k) {
    if (i > j) std::swap(i, j);
    if (j > k) std::swap(j, k);
    if (i > j) std::swap(i, j);
    return FaceKey{i, j, k};
}

inline uint32_t hash_cell(int32_t cx, int32_t cy, int32_t cz, int32_t buckets) {
    const uint32_t h = static_cast<uint32_t>(cx) * 73856093u
                     ^ static_cast<uint32_t>(cy) * 19349663u
                     ^ static_cast<uint32_t>(cz) * 83492791u;
    return h & static_cast<uint32_t>(buckets - 1);
}

} // namespace

void LimbaJellyPitMesh::_bind_methods() {
    ClassDB::bind_method(D_METHOD("reset_pit"), &LimbaJellyPitMesh::reset_pit);
    ClassDB::bind_method(D_METHOD("pop_bunnies", "strength"), &LimbaJellyPitMesh::pop_bunnies, DEFVAL(5.2f));
    ClassDB::bind_method(D_METHOD("step_simulation", "dt"), &LimbaJellyPitMesh::step_simulation);
    ClassDB::bind_method(D_METHOD("build_forcefield_mesh"), &LimbaJellyPitMesh::build_forcefield_mesh);

    ClassDB::bind_method(D_METHOD("grab_nearest_vertex", "ray_origin_world", "ray_dir_world", "max_dist"),
                         &LimbaJellyPitMesh::grab_nearest_vertex, DEFVAL(0.35f));
    ClassDB::bind_method(D_METHOD("update_grab_target", "target_world"), &LimbaJellyPitMesh::update_grab_target);
    ClassDB::bind_method(D_METHOD("release_grab"), &LimbaJellyPitMesh::release_grab);
    ClassDB::bind_method(D_METHOD("apply_world_impulse", "hit_world", "impulse_world", "radius"),
                         &LimbaJellyPitMesh::apply_world_impulse, DEFVAL(0.45f));
    ClassDB::bind_method(D_METHOD("slice_by_screen_sweep", "cam_origin_world", "ray_prev_world", "ray_curr_world", "max_reach"),
                         &LimbaJellyPitMesh::slice_by_screen_sweep, DEFVAL(11.0f));
    ClassDB::bind_method(D_METHOD("get_vertex_world_position", "index"), &LimbaJellyPitMesh::get_vertex_world_position);
    ClassDB::bind_method(D_METHOD("get_forcefield_ripples"), &LimbaJellyPitMesh::get_forcefield_ripples);

    ClassDB::bind_method(D_METHOD("get_last_step_ms"), &LimbaJellyPitMesh::get_last_step_ms);
    ClassDB::bind_method(D_METHOD("get_num_vertices"), &LimbaJellyPitMesh::get_num_vertices);
    ClassDB::bind_method(D_METHOD("get_num_tets"), &LimbaJellyPitMesh::get_num_tets);
    ClassDB::bind_method(D_METHOD("get_cut_count"), &LimbaJellyPitMesh::get_cut_count);
    ClassDB::bind_method(D_METHOD("get_num_pieces"), &LimbaJellyPitMesh::get_num_pieces);
    ClassDB::bind_method(D_METHOD("get_step_count"), &LimbaJellyPitMesh::get_step_count);

    ClassDB::bind_method(D_METHOD("set_num_bunnies", "v"), &LimbaJellyPitMesh::set_num_bunnies);
    ClassDB::bind_method(D_METHOD("get_num_bunnies"), &LimbaJellyPitMesh::get_num_bunnies);
    ADD_PROPERTY(PropertyInfo(Variant::INT, "num_bunnies", PROPERTY_HINT_RANGE, "1,8,1"), "set_num_bunnies", "get_num_bunnies");

    ClassDB::bind_method(D_METHOD("set_field_scale", "v"), &LimbaJellyPitMesh::set_field_scale);
    ClassDB::bind_method(D_METHOD("get_field_scale"), &LimbaJellyPitMesh::get_field_scale);
    ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "field_scale", PROPERTY_HINT_RANGE, "1.2,4.0,0.05"), "set_field_scale", "get_field_scale");
}

// Canonical Stanford-pose seated bunny SDF (height ~1.02, facing +Z, seated flat at y = 0.02)
float LimbaJellyPitMesh::bunny_sdf(float x, float y, float z) {
    // 1. Plump crouched torso + rounded haunches
    float d = sd_ellipsoid(x, y, z, 0.0f, 0.27f, -0.04f, 0.27f, 0.25f, 0.35f);
    const float d_rump = sd_ellipsoid(x, y, z, 0.0f, 0.23f, -0.22f, 0.25f, 0.22f, 0.24f);
    d = smin(d, d_rump, 0.11f);

    // 2. Fluffy pom-pom tail at rear (-Z)
    const float d_tail = sd_ellipsoid(x, y, z, 0.0f, 0.17f, -0.45f, 0.115f, 0.115f, 0.115f);
    d = smin(d, d_tail, 0.045f);

    // 3. Arched chest/neck + rounded head + cute snout (+Z)
    const float d_neck = sd_capsule(x, y, z, 0.0f, 0.29f, 0.12f, 0.0f, 0.51f, 0.22f, 0.165f, 0.155f);
    d = smin(d, d_neck, 0.09f);

    const float d_head = sd_ellipsoid(x, y, z, 0.0f, 0.58f, 0.24f, 0.175f, 0.165f, 0.20f);
    d = smin(d, d_head, 0.065f);

    const float d_snout = sd_ellipsoid(x, y, z, 0.0f, 0.54f, 0.40f, 0.105f, 0.095f, 0.11f);
    d = smin(d, d_snout, 0.055f);

    // 4. Two iconic swept-back slightly splayed Stanford Bunny ears
    const float ax = std::abs(x);
    const float d_ear = sd_capsule(
        ax, y, z,
        0.088f, 0.69f, 0.18f,
        0.155f, 1.01f, -0.09f,
        0.072f, 0.058f
    );
    d = smin(d, d_ear, 0.045f);

    // 5. Flat seated tummy/paw base at y = 0.02
    d = smax(d, 0.02f - y, 0.035f);
    return d;
}

Vector3 LimbaJellyPitMesh::bunny_sdf_grad(float x, float y, float z) {
    constexpr float eps = 0.004f;
    const float gx = bunny_sdf(x + eps, y, z) - bunny_sdf(x - eps, y, z);
    const float gy = bunny_sdf(x, y + eps, z) - bunny_sdf(x, y - eps, z);
    const float gz = bunny_sdf(x, y, z + eps) - bunny_sdf(x, y, z - eps);
    const float len = std::sqrt(gx * gx + gy * gy + gz * gz);
    if (len < 1e-8f) return Vector3(0.0f, 1.0f, 0.0f);
    return Vector3(gx / len, gy / len, gz / len);
}

// Clear blown-glass enclosure SDF: medium sphere at left (-1.06, 0.84, 0, R=0.62)
// connected by a long slender glass tube (R=0.145, ~1.18m clear span) to a smaller sphere at right (+1.14, 0.84, 0, R=0.40).
float LimbaJellyPitMesh::enclosure_sdf(float x, float y, float z) {
    constexpr float y_c = 0.84f;
    constexpr float x_l = -1.06f, r_l = 0.62f;
    constexpr float x_r =  1.14f, r_r = 0.40f;
    constexpr float r_t =  0.145f;

    const float dy = y - y_c;
    const float r_yz2 = dy * dy + z * z;

    const float dxl = x - x_l;
    const float d_left = std::sqrt(dxl * dxl + r_yz2) - r_l;

    const float dxr = x - x_r;
    const float d_right = std::sqrt(dxr * dxr + r_yz2) - r_r;

    const float cx = clampf(x, x_l, x_r);
    const float dxt = x - cx;
    const float d_tube = std::sqrt(dxt * dxt + r_yz2) - r_t;

    float d = smin(d_left, d_tube, 0.08f);
    d = smin(d, d_right, 0.07f);
    return d;
}

Vector3 LimbaJellyPitMesh::enclosure_sdf_grad(float x, float y, float z) {
    constexpr float eps = 0.002f;
    const float gx = enclosure_sdf(x + eps, y, z) - enclosure_sdf(x - eps, y, z);
    const float gy = enclosure_sdf(x, y + eps, z) - enclosure_sdf(x, y - eps, z);
    const float gz = enclosure_sdf(x, y, z + eps) - enclosure_sdf(x, y, z - eps);
    const float len = std::sqrt(gx * gx + gy * gy + gz * gz);
    if (len < 1e-8f) return Vector3(0.0f, 1.0f, 0.0f);
    return Vector3(gx / len, gy / len, gz / len);
}

void LimbaJellyPitMesh::build_bunny_template(
    std::vector<std::array<float, 3>>& out_verts,
    std::vector<std::array<int32_t, 4>>& out_tets
) const {
    // Regular 5-tet-per-cube conforming lattice (~185 verts / ~480 tets per bunny -> fast & smooth!)
    constexpr float h = 0.122f;
    constexpr float x_min = -0.32f, x_max = 0.32f;
    constexpr float y_min =  0.00f, y_max = 1.08f;
    constexpr float z_min = -0.60f, z_max = 0.56f;

    const int32_t nx = static_cast<int32_t>(std::ceil((x_max - x_min) / h)) + 1;
    const int32_t ny = static_cast<int32_t>(std::ceil((y_max - y_min) / h)) + 1;
    const int32_t nz = static_cast<int32_t>(std::ceil((z_max - z_min) / h)) + 1;

    auto gid = [&](int32_t ix, int32_t iy, int32_t iz) -> int32_t {
        return (iz * ny + iy) * nx + ix;
    };

    std::vector<std::array<float, 3>> grid_pts(static_cast<size_t>(nx * ny * nz));
    for (int32_t iz = 0; iz < nz; ++iz) {
        for (int32_t iy = 0; iy < ny; ++iy) {
            for (int32_t ix = 0; ix < nx; ++ix) {
                grid_pts[static_cast<size_t>(gid(ix, iy, iz))] = {
                    x_min + ix * h,
                    y_min + iy * h,
                    z_min + iz * h
                };
            }
        }
    }

    std::vector<std::array<int32_t, 4>> raw_tets;
    raw_tets.reserve(2500);

    for (int32_t iz = 0; iz < nz - 1; ++iz) {
        for (int32_t iy = 0; iy < ny - 1; ++iy) {
            for (int32_t ix = 0; ix < nx - 1; ++ix) {
                const int32_t c000 = gid(ix,     iy,     iz);
                const int32_t c100 = gid(ix + 1, iy,     iz);
                const int32_t c010 = gid(ix,     iy + 1, iz);
                const int32_t c110 = gid(ix + 1, iy + 1, iz);
                const int32_t c001 = gid(ix,     iy,     iz + 1);
                const int32_t c101 = gid(ix + 1, iy,     iz + 1);
                const int32_t c011 = gid(ix,     iy + 1, iz + 1);
                const int32_t c111 = gid(ix + 1, iy + 1, iz + 1);

                std::array<std::array<int32_t, 4>, 5> cube_tets;
                if (((ix + iy + iz) & 1) == 0) {
                    cube_tets = {{
                        {c000, c110, c101, c011},
                        {c100, c000, c110, c101},
                        {c010, c000, c011, c110},
                        {c001, c000, c101, c011},
                        {c111, c110, c011, c101},
                    }};
                } else {
                    cube_tets = {{
                        {c100, c010, c001, c111},
                        {c000, c100, c010, c001},
                        {c110, c100, c111, c010},
                        {c101, c100, c001, c111},
                        {c011, c010, c111, c001},
                    }};
                }

                for (const auto& t : cube_tets) {
                    const float cx = 0.25f * (grid_pts[t[0]][0] + grid_pts[t[1]][0] + grid_pts[t[2]][0] + grid_pts[t[3]][0]);
                    const float cy = 0.25f * (grid_pts[t[0]][1] + grid_pts[t[1]][1] + grid_pts[t[2]][1] + grid_pts[t[3]][1]);
                    const float cz = 0.25f * (grid_pts[t[0]][2] + grid_pts[t[1]][2] + grid_pts[t[2]][2] + grid_pts[t[3]][2]);
                    if (bunny_sdf(cx, cy, cz) <= 0.012f) {
                        raw_tets.push_back(t);
                    }
                }
            }
        }
    }

    // Compact active vertices
    std::vector<int32_t> remap(grid_pts.size(), -1);
    out_verts.clear();
    for (const auto& t : raw_tets) {
        for (int k = 0; k < 4; ++k) {
            if (remap[t[k]] < 0) {
                remap[t[k]] = static_cast<int32_t>(out_verts.size());
                out_verts.push_back(grid_pts[t[k]]);
            }
        }
    }
    out_tets.clear();
    out_tets.reserve(raw_tets.size());
    for (const auto& t : raw_tets) {
        out_tets.push_back({remap[t[0]], remap[t[1]], remap[t[2]], remap[t[3]]});
    }

    // Identify boundary vertices & smooth-project them cleanly onto bunny_sdf == 0
    const size_t nv = out_verts.size();
    std::map<FaceKey, int32_t> face_cnt;
    for (const auto& t : out_tets) {
        face_cnt[make_face_key(t[1], t[2], t[3])]++;
        face_cnt[make_face_key(t[0], t[3], t[2])]++;
        face_cnt[make_face_key(t[0], t[1], t[3])]++;
        face_cnt[make_face_key(t[0], t[2], t[1])]++;
    }
    std::vector<uint8_t> is_bndry(nv, 0);
    for (const auto& kv : face_cnt) {
        if (kv.second == 1) {
            is_bndry[kv.first.a] = 1;
            is_bndry[kv.first.b] = 1;
            is_bndry[kv.first.c] = 1;
        }
    }

    // Build adjacency for gentle interior & tangential smoothing
    std::vector<std::vector<int32_t>> nbrs(nv);
    for (const auto& t : out_tets) {
        for (int a = 0; a < 4; ++a) {
            for (int b = a + 1; b < 4; ++b) {
                nbrs[t[a]].push_back(t[b]);
                nbrs[t[b]].push_back(t[a]);
            }
        }
    }
    for (auto& nb : nbrs) {
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }

    for (int pass = 0; pass < 3; ++pass) {
        auto next_v = out_verts;
        for (size_t i = 0; i < nv; ++i) {
            if (is_bndry[i]) {
                // Tangential smoothing among boundary neighbors + gentle SDF projection
                float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                int32_t cnt = 0;
                for (int32_t j : nbrs[i]) {
                    if (is_bndry[j]) {
                        sx += out_verts[j][0];
                        sy += out_verts[j][1];
                        sz += out_verts[j][2];
                        ++cnt;
                    }
                }
                float px = out_verts[i][0], py = out_verts[i][1], pz = out_verts[i][2];
                if (cnt > 0) {
                    px = 0.72f * px + 0.28f * (sx / static_cast<float>(cnt));
                    py = 0.72f * py + 0.28f * (sy / static_cast<float>(cnt));
                    pz = 0.72f * pz + 0.28f * (sz / static_cast<float>(cnt));
                }
                const float d = bunny_sdf(px, py, pz);
                const Vector3 g = bunny_sdf_grad(px, py, pz);
                const float step = clampf(d * 0.65f, -0.04f, 0.04f);
                next_v[i] = {px - step * static_cast<float>(g.x), py - step * static_cast<float>(g.y), pz - step * static_cast<float>(g.z)};
            } else if (!nbrs[i].empty()) {
                float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                for (int32_t j : nbrs[i]) {
                    sx += out_verts[j][0];
                    sy += out_verts[j][1];
                    sz += out_verts[j][2];
                }
                const float inv_c = 1.0f / static_cast<float>(nbrs[i].size());
                next_v[i] = {
                    0.70f * out_verts[i][0] + 0.30f * sx * inv_c,
                    0.70f * out_verts[i][1] + 0.30f * sy * inv_c,
                    0.70f * out_verts[i][2] + 0.30f * sz * inv_c
                };
            }
        }
        // Only accept moves that preserve strictly positive volume on all tets
        bool ok = true;
        for (const auto& t : out_tets) {
            const auto& p0 = next_v[t[0]];
            const auto& p1 = next_v[t[1]];
            const auto& p2 = next_v[t[2]];
            const auto& p3 = next_v[t[3]];
            const float dm[9] = {
                p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2],
                p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2],
                p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]
            };
            if (std::abs(mat3_det(dm)) < 1e-6f) {
                ok = false;
                break;
            }
        }
        if (ok) out_verts = std::move(next_v);
    }

    // Ensure every tet has strictly positive orientation det(Dm) > 0
    std::vector<std::array<int32_t, 4>> clean_tets;
    clean_tets.reserve(out_tets.size());
    for (auto t : out_tets) {
        const auto& p0 = out_verts[t[0]];
        const auto& p1 = out_verts[t[1]];
        const auto& p2 = out_verts[t[2]];
        const auto& p3 = out_verts[t[3]];
        const float dm[9] = {
            p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2],
            p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2],
            p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]
        };
        const float det = mat3_det(dm);
        if (std::abs(det) < 1e-7f) continue;
        if (det < 0.0f) std::swap(t[2], t[3]);
        clean_tets.push_back(t);
    }
    out_tets = std::move(clean_tets);
}

// Builds a glass-smooth revolved ArrayMesh matching the exact twin-sphere + connecting tube SDF
Ref<ArrayMesh> LimbaJellyPitMesh::build_forcefield_mesh() const {
    constexpr float y_c = 0.84f;
    constexpr float wall_offset = 0.012f; // Render glass shell slightly outside inner physics wall (zero clipping!)
    constexpr float x_min = -1.06f - 0.62f - wall_offset;
    constexpr float x_max =  1.14f + 0.40f + wall_offset;
    constexpr int32_t n_rings = 160;
    constexpr int32_t n_seg = 64;
    constexpr float kPi = 3.14159265358979323846f;

    std::vector<Vector3> verts;
    std::vector<Vector3> norms;
    std::vector<int32_t> indices;
    verts.reserve(static_cast<size_t>((n_rings + 1) * n_seg + 2));
    norms.reserve(static_cast<size_t>((n_rings + 1) * n_seg + 2));

    // Pole vertices at left & right ends
    const int32_t left_pole = 0;
    verts.push_back(Vector3(x_min, y_c, 0.0f));
    norms.push_back(Vector3(-1.0f, 0.0f, 0.0f));

    const int32_t right_pole = 1;
    verts.push_back(Vector3(x_max, y_c, 0.0f));
    norms.push_back(Vector3(1.0f, 0.0f, 0.0f));

    // Bisect exact radial profile r(x) where enclosure_sdf(x, y_c + r, 0) == wall_offset
    std::vector<int32_t> ring_start;
    ring_start.reserve(static_cast<size_t>(n_rings));

    for (int32_t ri = 1; ri < n_rings; ++ri) {
        const float t = static_cast<float>(ri) / static_cast<float>(n_rings);
        const float u = 0.5f * (1.0f - std::cos(kPi * t)); // Dense sampling near spherical poles!
        const float x = x_min + u * (x_max - x_min);

        float lo = 0.0f, hi = 0.90f;
        for (int iter = 0; iter < 24; ++iter) {
            const float mid = 0.5f * (lo + hi);
            if (enclosure_sdf(x, y_c + mid, 0.0f) < wall_offset) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const float r = 0.5f * (lo + hi);
        if (r < 1e-4f) continue;

        ring_start.push_back(static_cast<int32_t>(verts.size()));
        for (int32_t si = 0; si < n_seg; ++si) {
            const float ang = (2.0f * kPi * static_cast<float>(si)) / static_cast<float>(n_seg);
            const float ca = std::cos(ang);
            const float sa = std::sin(ang);
            const float py = y_c + r * ca;
            const float pz = r * sa;
            verts.push_back(Vector3(x, py, pz));
            norms.push_back(enclosure_sdf_grad(x, py, pz));
        }
    }

    auto emit_tri = [&](int32_t a, int32_t b, int32_t c) {
        // Godot 4 uses CW front-face winding: (b - a).cross(c - a) points INWARD for CW, OUTWARD for CCW
        const Vector3 n_out = (norms[a] + norms[b] + norms[c]).normalized();
        const Vector3 ccw_n = (verts[b] - verts[a]).cross(verts[c] - verts[a]);
        if (ccw_n.dot(n_out) >= 0.0f) {
            indices.push_back(a); indices.push_back(c); indices.push_back(b);
        } else {
            indices.push_back(a); indices.push_back(b); indices.push_back(c);
        }
    };

    const int32_t num_valid_rings = static_cast<int32_t>(ring_start.size());
    if (num_valid_rings >= 2) {
        // Left cap fan
        const int32_t r0 = ring_start.front();
        for (int32_t si = 0; si < n_seg; ++si) {
            const int32_t sn = (si + 1) % n_seg;
            emit_tri(left_pole, r0 + si, r0 + sn);
        }
        // Tube & sphere body quads
        for (int32_t ri = 0; ri + 1 < num_valid_rings; ++ri) {
            const int32_t ra = ring_start[static_cast<size_t>(ri)];
            const int32_t rb = ring_start[static_cast<size_t>(ri + 1)];
            for (int32_t si = 0; si < n_seg; ++si) {
                const int32_t sn = (si + 1) % n_seg;
                emit_tri(ra + si, rb + si, rb + sn);
                emit_tri(ra + si, rb + sn, ra + sn);
            }
        }
        // Right cap fan
        const int32_t rl = ring_start.back();
        for (int32_t si = 0; si < n_seg; ++si) {
            const int32_t sn = (si + 1) % n_seg;
            emit_tri(right_pole, rl + sn, rl + si);
        }
    }

    PackedVector3Array pv, pn;
    PackedInt32Array pi;
    pv.resize(static_cast<int64_t>(verts.size()));
    pn.resize(static_cast<int64_t>(norms.size()));
    pi.resize(static_cast<int64_t>(indices.size()));
    for (size_t i = 0; i < verts.size(); ++i) { pv.set(i, verts[i]); pn.set(i, norms[i]); }
    for (size_t i = 0; i < indices.size(); ++i) pi.set(i, indices[i]);

    Ref<ArrayMesh> mesh;
    mesh.instantiate();
    Array arrays;
    arrays.resize(Mesh::ARRAY_MAX);
    arrays[Mesh::ARRAY_VERTEX] = pv;
    arrays[Mesh::ARRAY_NORMAL] = pn;
    arrays[Mesh::ARRAY_INDEX]  = pi;
    mesh->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);
    return mesh;
}

void LimbaJellyPitMesh::_ready() {
    build_pit();
    set_physics_process(true);
}

void LimbaJellyPitMesh::reset_pit() {
    grab_vertex_ = -1;
    grab_piece_ = -1;
    grab_cluster_.clear();
    build_pit();
}

void LimbaJellyPitMesh::build_pit() {
    std::vector<std::array<float, 3>> tpl_verts;
    std::vector<std::array<int32_t, 4>> tpl_tets;
    build_bunny_template(tpl_verts, tpl_tets);

    x_.clear();
    x_prev_.clear();
    x_tilde_.clear();
    v_.clear();
    v_impulse_.clear();
    vert_mass_.clear();
    vert_bunny_id_.clear();
    vert_piece_id_.clear();
    vert_is_surface_.clear();
    vert_strain_vis_.clear();
    tets_.clear();
    severed_tet_pairs_.clear();
    ripples_.fill(Vector4(0.0f, 0.0f, 0.0f, 0.0f));
    cut_count_ = 0;

    // Place 4 colorful jewel-toned jelly bunnies inside the medium left glass sphere
    // and 1 already resting inside the smaller right sphere connected by the glass tube!
    struct SpawnPose {
        Vector3 pos;
        float   yaw;
    };
    static const SpawnPose kSpawns[8] = {
        {Vector3(-1.26f, 0.36f,  0.18f),  1.15f}, // Left bulb front-left (Strawberry Ruby)
        {Vector3(-0.84f, 0.38f,  0.16f), -1.10f}, // Left bulb front-right (Lime Emerald)
        {Vector3(-1.22f, 0.38f, -0.18f),  0.75f}, // Left bulb rear-left (Mango Amber)
        {Vector3( 1.14f, 0.52f,  0.00f), -1.35f}, // Right small bulb! (Blueberry Sapphire)
        {Vector3(-1.00f, 0.76f, -0.02f),  1.00f}, // Left bulb upper near tube mouth (Grape Amethyst)
        {Vector3(-0.90f, 0.74f,  0.14f), -0.55f},
        {Vector3(-1.14f, 0.74f,  0.14f),  0.55f},
        {Vector3(-1.06f, 0.36f, -0.24f),  3.14f},
    };

    constexpr float jelly_rho = 420.0f; // Light bouncy gummy density so bunnies hold tall upright ears & silhouette!

    for (int32_t bi = 0; bi < num_bunnies_; ++bi) {
        const SpawnPose& sp = kSpawns[bi % 8];
        const float cy = std::cos(sp.yaw);
        const float sy = std::sin(sp.yaw);
        const int32_t v_base = static_cast<int32_t>(x_.size() / 3u);

        for (const auto& p : tpl_verts) {
            const float sx = p[0] * bunny_scale_;
            const float sy_p = p[1] * bunny_scale_;
            const float sz = p[2] * bunny_scale_;
            const float wx = sp.pos.x + (cy * sx + sy * sz);
            const float wy = sp.pos.y + sy_p;
            const float wz = sp.pos.z + (-sy * sx + cy * sz);
            x_.push_back(wx); x_.push_back(wy); x_.push_back(wz);
            x_prev_.push_back(wx); x_prev_.push_back(wy); x_prev_.push_back(wz);
            x_tilde_.push_back(wx); x_tilde_.push_back(wy); x_tilde_.push_back(wz);
            v_.push_back(0.0f); v_.push_back(0.0f); v_.push_back(0.0f);
            v_impulse_.push_back(0.0f); v_impulse_.push_back(0.0f); v_impulse_.push_back(0.0f);
            vert_mass_.push_back(0.0f);
            vert_bunny_id_.push_back(bi);
            vert_piece_id_.push_back(bi);
            vert_is_surface_.push_back(0);
            vert_strain_vis_.push_back(0.0f);
        }

        for (const auto& tt : tpl_tets) {
            const int32_t v0 = v_base + tt[0];
            const int32_t v1 = v_base + tt[1];
            const int32_t v2 = v_base + tt[2];
            const int32_t v3 = v_base + tt[3];
            const float dm[9] = {
                x_[3 * v1 + 0] - x_[3 * v0 + 0], x_[3 * v1 + 1] - x_[3 * v0 + 1], x_[3 * v1 + 2] - x_[3 * v0 + 2],
                x_[3 * v2 + 0] - x_[3 * v0 + 0], x_[3 * v2 + 1] - x_[3 * v0 + 1], x_[3 * v2 + 2] - x_[3 * v0 + 2],
                x_[3 * v3 + 0] - x_[3 * v0 + 0], x_[3 * v3 + 1] - x_[3 * v0 + 1], x_[3 * v3 + 2] - x_[3 * v0 + 2]
            };
            Tet tet;
            tet.v[0] = v0; tet.v[1] = v1; tet.v[2] = v2; tet.v[3] = v3;
            tet.bunny_id = bi;
            float det = 0.0f;
            if (!mat3_inv(dm, tet.dm_inv, det) || det <= 1e-8f) continue;
            tet.rest_vol = det / 6.0f;
            tets_.push_back(tet);

            const float m_tet = jelly_rho * tet.rest_vol * 0.25f;
            vert_mass_[v0] += m_tet;
            vert_mass_[v1] += m_tet;
            vert_mass_[v2] += m_tet;
            vert_mass_[v3] += m_tet;
        }
    }

    num_verts_ = static_cast<int32_t>(x_.size() / 3u);
    initial_verts_ = num_verts_;
    for (int32_t i = 0; i < num_verts_; ++i) {
        if (vert_mass_[i] < 1e-4f) vert_mass_[i] = 1e-4f;
    }

    hash_head_.assign(kHashBuckets, -1);
    rebuild_surface_pieces_and_optimizer();

    array_mesh_.instantiate();
    set_mesh(array_mesh_);

    if (get_material_override().is_null()) {
        Ref<StandardMaterial3D> mat;
        mat.instantiate();
        mat->set_flag(BaseMaterial3D::FLAG_ALBEDO_FROM_VERTEX_COLOR, true);
        mat->set_roughness(0.10f);
        set_material_override(mat);
    }

    step_count_ = 0;
    update_mesh_geometry();
}

void LimbaJellyPitMesh::rebuild_surface_pieces_and_optimizer() {
    const size_t n = static_cast<size_t>(num_verts_);
    grad_.assign(3u * n, 0.0f);
    delta_.assign(3u * n, 0.0f);
    prev_delta_.assign(3u * n, 0.0f);
    hash_next_.assign(n, -1);

    // 1. Recompute exact lumped vertex masses from current tetrahedra
    constexpr float jelly_rho = 420.0f;
    vert_mass_.assign(n, 0.0f);
    for (const auto& t : tets_) {
        const float dm = jelly_rho * t.rest_vol * 0.25f;
        for (int k = 0; k < 4; ++k) vert_mass_[t.v[k]] += dm;
    }
    for (size_t i = 0; i < n; ++i) {
        if (vert_mass_[i] < 1e-4f) vert_mass_[i] = 1e-4f;
    }

    // 2. Extract boundary surface triangles (automatically includes freshly exposed solid slice cross-sections!)
    struct FaceRec {
        int32_t a, b, c; // outward-oriented CCW
        int32_t tet_idx;
    };
    std::map<FaceKey, std::vector<FaceRec>> face_map;
    for (size_t ti = 0; ti < tets_.size(); ++ti) {
        const auto& t = tets_[ti];
        const int32_t faces[4][3] = {
            {t.v[1], t.v[2], t.v[3]}, // opp v0
            {t.v[0], t.v[3], t.v[2]}, // opp v1
            {t.v[0], t.v[1], t.v[3]}, // opp v2
            {t.v[0], t.v[2], t.v[1]}, // opp v3
        };
        for (int f = 0; f < 4; ++f) {
            FaceKey fk = make_face_key(faces[f][0], faces[f][1], faces[f][2]);
            face_map[fk].push_back(FaceRec{faces[f][0], faces[f][1], faces[f][2], static_cast<int32_t>(ti)});
        }
    }

    surf_tris_.clear();
    vert_is_surface_.assign(n, 0);
    for (const auto& kv : face_map) {
        if (kv.second.size() == 1u) {
            const auto& fr = kv.second[0];
            surf_tris_.push_back(SurfTri{fr.a, fr.b, fr.c, 0});
            vert_is_surface_[fr.a] = 1;
            vert_is_surface_[fr.b] = 1;
            vert_is_surface_[fr.c] = 1;
        } else if (kv.second.size() == 2u) {
            const int32_t t0 = kv.second[0].tet_idx;
            const int32_t t1 = kv.second[1].tet_idx;
            if (severed_tet_pairs_.count(pack_pair(t0, t1)) > 0u) {
                for (const auto& fr : kv.second) {
                    surf_tris_.push_back(SurfTri{fr.a, fr.b, fr.c, 1});
                    vert_is_surface_[fr.a] = 1;
                    vert_is_surface_[fr.b] = 1;
                    vert_is_surface_[fr.c] = 1;
                }
            }
        }
    }

    // 3. Recompute connected piece IDs (for piece-to-piece soft collision & grab piece tracking)
    std::vector<std::vector<int32_t>> adj(n);
    std::vector<int32_t> tet_indices;
    tet_indices.reserve(tets_.size() * 4u);
    for (const auto& t : tets_) {
        for (int k = 0; k < 4; ++k) tet_indices.push_back(t.v[k]);
        for (int a = 0; a < 4; ++a) {
            for (int b = a + 1; b < 4; ++b) {
                adj[t.v[a]].push_back(t.v[b]);
                adj[t.v[b]].push_back(t.v[a]);
            }
        }
    }
    vert_piece_id_.assign(n, -1);
    int32_t pid = 0;
    for (size_t i = 0; i < n; ++i) {
        if (vert_piece_id_[i] >= 0) continue;
        std::queue<int32_t> q;
        q.push(static_cast<int32_t>(i));
        vert_piece_id_[i] = pid;
        while (!q.empty()) {
            const int32_t cur = q.front();
            q.pop();
            for (int32_t nb : adj[cur]) {
                if (vert_piece_id_[nb] < 0) {
                    vert_piece_id_[nb] = pid;
                    q.push(nb);
                }
            }
        }
        ++pid;
    }
    num_pieces_ = pid;

    // 4. Rebuild Limba tetrahedral optimizer cleanly
    const float dt_nom = (1.0f / 60.0f) / static_cast<float>(substeps_);
    LimbaConfig cfg = limba_substep_config(dt_nom);
    cfg.max_step = 0.045f;

    auto opt = limba::Optimizer::from_tets(
        num_verts_,
        tet_indices.data(),
        static_cast<int32_t>(tets_.size()),
        nullptr,
        &cfg
    );
    opt_ = std::make_unique<limba::Optimizer>(std::move(opt));
}

int32_t LimbaJellyPitMesh::split_severed_vertices(const std::vector<int32_t>& candidate_verts) {
    if (candidate_verts.empty()) return 0;

    std::vector<std::vector<int32_t>> vert_tets(static_cast<size_t>(num_verts_));
    for (size_t ti = 0; ti < tets_.size(); ++ti) {
        for (int k = 0; k < 4; ++k) {
            vert_tets[static_cast<size_t>(tets_[ti].v[k])].push_back(static_cast<int32_t>(ti));
        }
    }

    std::vector<int32_t> uverts = candidate_verts;
    std::sort(uverts.begin(), uverts.end());
    uverts.erase(std::unique(uverts.begin(), uverts.end()), uverts.end());

    int32_t total_splits = 0;

    for (int32_t w : uverts) {
        if (w < 0 || w >= static_cast<int32_t>(vert_tets.size())) continue;
        const auto& inc = vert_tets[static_cast<size_t>(w)];
        const size_t k = inc.size();
        if (k <= 1u) continue;

        auto tets_share_face = [&](int32_t ta, int32_t tb) -> bool {
            if (severed_tet_pairs_.count(pack_pair(ta, tb)) > 0u) return false;
            const auto& A = tets_[static_cast<size_t>(ta)];
            const auto& B = tets_[static_cast<size_t>(tb)];
            int32_t shared = 0;
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    if (A.v[i] == B.v[j]) ++shared;
                }
            }
            return shared >= 3;
        };

        std::vector<int32_t> comp(k, -1);
        int32_t num_comp = 0;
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
                    if (tets_share_face(inc[cur], inc[nxt])) {
                        comp[nxt] = num_comp;
                        q.push(nxt);
                    }
                }
            }
            ++num_comp;
        }

        if (num_comp <= 1) continue;

        for (int32_t c = 1; c < num_comp; ++c) {
            const int32_t w_new = num_verts_++;
            ++total_splits;

            float cx = 0.0f, cy = 0.0f, cz = 0.0f;
            int32_t cnt = 0;
            for (size_t i = 0; i < k; ++i) {
                if (comp[i] != c) continue;
                const auto& t = tets_[static_cast<size_t>(inc[i])];
                for (int m = 0; m < 4; ++m) {
                    cx += x_[3 * t.v[m] + 0];
                    cy += x_[3 * t.v[m] + 1];
                    cz += x_[3 * t.v[m] + 2];
                }
                cnt += 4;
            }
            float nx = 0.0f, ny = 0.0f, nz = 0.0f;
            if (cnt > 0) {
                nx = cx / static_cast<float>(cnt) - x_[3 * w + 0];
                ny = cy / static_cast<float>(cnt) - x_[3 * w + 1];
                nz = cz / static_cast<float>(cnt) - x_[3 * w + 2];
                const float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (nlen > 1e-6f) {
                    const float nudge = 0.002f / nlen;
                    nx *= nudge; ny *= nudge; nz *= nudge;
                } else {
                    nx = ny = nz = 0.0f;
                }
            }

            x_.push_back(x_[3 * w + 0] + nx);
            x_.push_back(x_[3 * w + 1] + ny);
            x_.push_back(x_[3 * w + 2] + nz);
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
            vert_bunny_id_.push_back(vert_bunny_id_[static_cast<size_t>(w)]);
            vert_piece_id_.push_back(vert_piece_id_[static_cast<size_t>(w)]);
            vert_is_surface_.push_back(1);
            vert_strain_vis_.push_back(vert_strain_vis_[static_cast<size_t>(w)]);

            for (size_t i = 0; i < k; ++i) {
                if (comp[i] != c) continue;
                auto& t = tets_[static_cast<size_t>(inc[i])];
                for (int m = 0; m < 4; ++m) {
                    if (t.v[m] == w) t.v[m] = w_new;
                }
            }
        }
    }

    return total_splits;
}

int32_t LimbaJellyPitMesh::slice_by_screen_sweep(
    Vector3 cam_origin_world,
    Vector3 ray_prev_world,
    Vector3 ray_curr_world,
    float max_reach
) {
    if (num_verts_ <= 0 || tets_.empty()) return 0;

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

    // Map shared triangular faces between adjacent tetrahedra
    std::map<FaceKey, std::vector<int32_t>> face_tets;
    for (size_t ti = 0; ti < tets_.size(); ++ti) {
        const auto& t = tets_[ti];
        face_tets[make_face_key(t.v[1], t.v[2], t.v[3])].push_back(static_cast<int32_t>(ti));
        face_tets[make_face_key(t.v[0], t.v[3], t.v[2])].push_back(static_cast<int32_t>(ti));
        face_tets[make_face_key(t.v[0], t.v[1], t.v[3])].push_back(static_cast<int32_t>(ti));
        face_tets[make_face_key(t.v[0], t.v[2], t.v[1])].push_back(static_cast<int32_t>(ti));
    }

    // Compute signed distance of each tet centroid to blade plane
    std::vector<float> tet_dist(tets_.size(), 0.0f);
    std::vector<Vector3> tet_cent(tets_.size());
    for (size_t ti = 0; ti < tets_.size(); ++ti) {
        const auto& t = tets_[ti];
        Vector3 c(0.0f, 0.0f, 0.0f);
        for (int k = 0; k < 4; ++k) {
            c.x += x_[3 * t.v[k] + 0];
            c.y += x_[3 * t.v[k] + 1];
            c.z += x_[3 * t.v[k] + 2];
        }
        c *= 0.25f;
        tet_cent[ti] = c;
        tet_dist[ti] = (c - cam).dot(plane_n);
    }

    std::vector<int32_t> affected_verts;
    int32_t newly_severed = 0;

    for (const auto& kv : face_tets) {
        if (kv.second.size() != 2u) continue;
        const int32_t t0 = kv.second[0];
        const int32_t t1 = kv.second[1];
        const uint64_t pk = pack_pair(t0, t1);
        if (severed_tet_pairs_.count(pk) > 0u) continue;

        // Sever shared face when adjacent tetrahedra lie on opposite sides of the 3D blade plane inside the sweep wedge!
        const float d0 = tet_dist[static_cast<size_t>(t0)];
        const float d1 = tet_dist[static_cast<size_t>(t1)];
        if (d0 * d1 > 0.0f) continue;

        const Vector3 fc = (tet_cent[static_cast<size_t>(t0)] + tet_cent[static_cast<size_t>(t1)]) * 0.5f;
        const Vector3 rel = fc - cam;
        const float dist = rel.length();
        if (dist > max_reach || rel.dot(mid_rd) <= 0.0f) continue;
        if (rel.dot(side_a) < -0.025f * dist || rel.dot(side_b) < -0.025f * dist) continue;

        severed_tet_pairs_.insert(pk);
        affected_verts.push_back(kv.first.a);
        affected_verts.push_back(kv.first.b);
        affected_verts.push_back(kv.first.c);
        ++newly_severed;
    }

    if (newly_severed > 0) {
        cut_count_ += newly_severed;
        const int32_t old_nv = num_verts_;
        split_severed_vertices(affected_verts);
        rebuild_surface_pieces_and_optimizer();

        // Give newly sliced halves a crisp gentle parting pop along blade normal so slices open visibly!
        for (int32_t i = old_nv; i < num_verts_; ++i) {
            const Vector3 p(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
            const float sign = ((p - cam).dot(plane_n) >= 0.0f) ? 0.55f : -0.55f;
            v_impulse_[3 * i + 0] += static_cast<float>(plane_n.x) * sign;
            v_impulse_[3 * i + 1] += static_cast<float>(plane_n.y) * sign + 0.25f;
            v_impulse_[3 * i + 2] += static_cast<float>(plane_n.z) * sign;
        }
        update_mesh_geometry();
    }
    return newly_severed;
}

void LimbaJellyPitMesh::pop_bunnies(float strength) {
    if (num_verts_ <= 0) return;
    // Launch every piece upward with slight radial swirl so they visibly bounce off the invisible giant bunny ears!
    for (int32_t i = 0; i < num_verts_; ++i) {
        const int32_t pid = vert_piece_id_[static_cast<size_t>(i)];
        const float ang = static_cast<float>(pid) * 1.9f + 0.4f;
        const float lat = 0.85f * strength * 0.25f;
        v_impulse_[3 * i + 0] += std::cos(ang) * lat;
        v_impulse_[3 * i + 1] += strength * (0.85f + 0.25f * std::sin(static_cast<float>(pid) * 2.3f));
        v_impulse_[3 * i + 2] += std::sin(ang) * lat;
    }
}

void LimbaJellyPitMesh::eval_gradient(float dt) {
    const size_t n = static_cast<size_t>(num_verts_);
    const float inv_h2 = 1.0f / (dt * dt);
    const float inv_dt = 1.0f / dt;

    // 1. Inertia gradient
    for (size_t i = 0; i < n; ++i) {
        const float m_inv_h2 = vert_mass_[i] * inv_h2;
        grad_[3 * i + 0] = m_inv_h2 * (x_[3 * i + 0] - x_tilde_[3 * i + 0]);
        grad_[3 * i + 1] = m_inv_h2 * (x_[3 * i + 1] - x_tilde_[3 * i + 1]);
        grad_[3 * i + 2] = m_inv_h2 * (x_[3 * i + 2] - x_tilde_[3 * i + 2]);
        vert_strain_vis_[i] = 0.0f;
    }

    // 2. Volumetric Stable Neo-Hookean (SNH) hyperelastic FEM energy + internal viscoelasticity
    const float mu = youngs_modulus_ / (2.0f * (1.0f + poissons_ratio_));
    const float lam = (youngs_modulus_ * poissons_ratio_) / ((1.0f + poissons_ratio_) * (1.0f - 2.0f * poissons_ratio_));

    for (const auto& t : tets_) {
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
        mat3_mul(ds, t.dm_inv, F);
        mat3_mul(ds_dot, t.dm_inv, F_dot);

        // Cofactor matrix dJ/dF = [f1 x f2, f2 x f0, f0 x f1]
        const float dJ[9] = {
            F[4] * F[8] - F[5] * F[7], F[5] * F[6] - F[3] * F[8], F[3] * F[7] - F[4] * F[6],
            F[7] * F[2] - F[8] * F[1], F[8] * F[0] - F[6] * F[2], F[6] * F[1] - F[7] * F[0],
            F[1] * F[5] - F[2] * F[4], F[2] * F[3] - F[0] * F[5], F[0] * F[4] - F[1] * F[3]
        };
        const float J = F[0] * dJ[0] + F[1] * dJ[1] + F[2] * dJ[2];
        const float c_vol = lam * (J - 1.0f) - mu;

        float P[9];
        for (int k = 0; k < 9; ++k) {
            P[k] = mu * F[k] + c_vol * dJ[k] + visc_beta_ * F_dot[k];
        }

        // H = V0 * P * Dm_inv^T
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

        // Track volumetric deformation magnitude for live [H] strain heatmap
        const float strain_vis = clampf(std::abs(J - 1.0f) * 3.8f, 0.0f, 1.0f);
        for (int k = 0; k < 4; ++k) {
            if (strain_vis > vert_strain_vis_[t.v[k]]) vert_strain_vis_[t.v[k]] = strain_vis;
        }
    }

    // 3. Soft whole-body + local cluster interactive grab (saturated force so bunnies squish plumply through the glass tube without needle spikes!)
    if (grab_vertex_ >= 0 && grab_piece_ >= 0 && !grab_cluster_.empty()) {
        // Compute current center of mass of the grabbed bunny piece for smooth whole-body follow
        float com_x = 0.0f, com_y = 0.0f, com_z = 0.0f;
        int32_t piece_cnt = 0;
        for (int32_t i = 0; i < num_verts_; ++i) {
            if (vert_piece_id_[static_cast<size_t>(i)] == grab_piece_) {
                com_x += x_[3 * i + 0];
                com_y += x_[3 * i + 1];
                com_z += x_[3 * i + 2];
                ++piece_cnt;
            }
        }
        if (piece_cnt > 0) {
            const float inv_pc = 1.0f / static_cast<float>(piece_cnt);
            com_x *= inv_pc; com_y *= inv_pc; com_z *= inv_pc;
            float bdx = com_x - static_cast<float>(grab_target_local_.x);
            float bdy = com_y - static_cast<float>(grab_target_local_.y);
            float bdz = com_z - static_cast<float>(grab_target_local_.z);
            const float blen = std::sqrt(bdx * bdx + bdy * bdy + bdz * bdz);
            const float bsat = (blen > 0.34f) ? (0.34f / blen) : 1.0f;
            const float kb = (grab_stiffness_ * 0.65f) * inv_pc * bsat;
            for (int32_t i = 0; i < num_verts_; ++i) {
                if (vert_piece_id_[static_cast<size_t>(i)] == grab_piece_) {
                    grad_[3 * i + 0] += kb * bdx;
                    grad_[3 * i + 1] += kb * bdy;
                    grad_[3 * i + 2] += kb * bdz;
                }
            }
        }
        // Local steering pull around the grabbed vertex (force-saturated so ears/noses never spike!)
        for (const auto& gw : grab_cluster_) {
            if (gw.vid < 0 || gw.vid >= num_verts_) continue;
            const float dx = x_[3 * gw.vid + 0] - static_cast<float>(grab_target_local_.x);
            const float dy = x_[3 * gw.vid + 1] - static_cast<float>(grab_target_local_.y);
            const float dz = x_[3 * gw.vid + 2] - static_cast<float>(grab_target_local_.z);
            const float dlen = std::sqrt(dx * dx + dy * dy + dz * dz);
            const float sat = (dlen > 0.22f) ? (0.22f / dlen) : 1.0f;
            const float kg = (grab_stiffness_ * 0.35f) * gw.w * sat;
            grad_[3 * gw.vid + 0] += kg * dx;
            grad_[3 * gw.vid + 1] += kg * dy;
            grad_[3 * gw.vid + 2] += kg * dz;
        }
    }

    // 4. Bunny-to-bunny & piece-to-piece soft volumetric contact via zero-alloc spatial hash
    constexpr float cell_size = 0.085f;
    constexpr float inv_cell = 1.0f / cell_size;
    constexpr float r_col = 0.072f;
    constexpr float r_col2 = r_col * r_col;
    constexpr float k_pair = 420.0f;

    std::fill(hash_head_.begin(), hash_head_.end(), -1);
    for (int32_t i = 0; i < num_verts_; ++i) {
        if (!vert_is_surface_[i]) continue;
        const int32_t cx = static_cast<int32_t>(std::floor(x_[3 * i + 0] * inv_cell));
        const int32_t cy = static_cast<int32_t>(std::floor(x_[3 * i + 1] * inv_cell));
        const int32_t cz = static_cast<int32_t>(std::floor(x_[3 * i + 2] * inv_cell));
        const uint32_t b = hash_cell(cx, cy, cz, kHashBuckets);
        hash_next_[i] = hash_head_[b];
        hash_head_[b] = i;
    }

    for (int32_t i = 0; i < num_verts_; ++i) {
        if (!vert_is_surface_[i]) continue;
        const float xi = x_[3 * i + 0], yi = x_[3 * i + 1], zi = x_[3 * i + 2];
        const int32_t pi = vert_piece_id_[i];
        const int32_t cx = static_cast<int32_t>(std::floor(xi * inv_cell));
        const int32_t cy = static_cast<int32_t>(std::floor(yi * inv_cell));
        const int32_t cz = static_cast<int32_t>(std::floor(zi * inv_cell));

        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const uint32_t b = hash_cell(cx + dx, cy + dy, cz + dz, kHashBuckets);
                    for (int32_t j = hash_head_[b]; j >= 0; j = hash_next_[j]) {
                        if (j <= i || vert_piece_id_[j] == pi) continue;
                        const float rx = xi - x_[3 * j + 0];
                        const float ry = yi - x_[3 * j + 1];
                        const float rz = zi - x_[3 * j + 2];
                        const float d2 = rx * rx + ry * ry + rz * rz;
                        if (d2 >= r_col2 || d2 < 1e-10f) continue;
                        const float d = std::sqrt(d2);
                        const float pen = r_col - d;
                        const float inv_d = 1.0f / d;
                        const float nx = rx * inv_d, ny = ry * inv_d, nz = rz * inv_d;
                        // Approaching-normal contact damping between colliding jelly chunks
                        const float rvx = ((xi - x_prev_[3 * i + 0]) - (x_[3 * j + 0] - x_prev_[3 * j + 0])) * inv_dt;
                        const float rvy = ((yi - x_prev_[3 * i + 1]) - (x_[3 * j + 1] - x_prev_[3 * j + 1])) * inv_dt;
                        const float rvz = ((zi - x_prev_[3 * i + 2]) - (x_[3 * j + 2] - x_prev_[3 * j + 2])) * inv_dt;
                        const float vn = rvx * nx + rvy * ny + rvz * nz;
                        const float damp_n = (vn < 0.0f) ? (-1.8f * vn) : 0.0f;
                        const float f = k_pair * pen + damp_n;
                        grad_[3 * i + 0] -= f * nx; grad_[3 * i + 1] -= f * ny; grad_[3 * i + 2] -= f * nz;
                        grad_[3 * j + 0] += f * nx; grad_[3 * j + 1] += f * ny; grad_[3 * j + 2] += f * nz;
                    }
                }
            }
        }
    }

    // 5. Clear Glass Twin-Sphere + Connecting Tube Enclosure Containment
    constexpr float k_field = 1400.0f;
    constexpr float field_pad = 0.020f;

    for (size_t i = 0; i < n; ++i) {
        if (!vert_is_surface_[i]) continue;
        const float px = x_[3 * i + 0];
        const float py = x_[3 * i + 1];
        const float pz = x_[3 * i + 2];
        const float d = enclosure_sdf(px, py, pz);
        if (d > -field_pad) {
            const float pen = d + field_pad;
            const Vector3 n_out = enclosure_sdf_grad(px, py, pz);
            const float vx = (px - x_prev_[3 * i + 0]) * inv_dt;
            const float vy = (py - x_prev_[3 * i + 1]) * inv_dt;
            const float vz = (pz - x_prev_[3 * i + 2]) * inv_dt;
            const float vn = vx * static_cast<float>(n_out.x) + vy * static_cast<float>(n_out.y) + vz * static_cast<float>(n_out.z);
            const float damp_n = (vn > 0.0f) ? (2.2f * vn) : 0.0f;
            const float f = k_field * pen + damp_n;
            grad_[3 * i + 0] += f * static_cast<float>(n_out.x);
            grad_[3 * i + 1] += f * static_cast<float>(n_out.y);
            grad_[3 * i + 2] += f * static_cast<float>(n_out.z);
            // Gentle bottom-glass friction so settled bunnies rest cleanly inside either sphere
            if (n_out.y < -0.55f) {
                grad_[3 * i + 0] += 0.65f * vx;
                grad_[3 * i + 2] += 0.65f * vz;
            }
        }
    }
}

void LimbaJellyPitMesh::step_simulation(float dt_frame) {
    if (!opt_ || num_verts_ <= 0) return;
    if (dt_frame <= 0.0f) dt_frame = 1.0f / 60.0f;
    dt_frame = std::min(dt_frame, 1.0f / 30.0f);

    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = static_cast<size_t>(num_verts_);
    const float dt = dt_frame / static_cast<float>(substeps_);
    const int32_t iters_per_sub = std::max(4, solver_iterations_ / substeps_);

    // Inject pending user impulses once per frame
    for (size_t i = 0; i < n; ++i) {
        v_[3 * i + 0] += v_impulse_[3 * i + 0];
        v_[3 * i + 1] += v_impulse_[3 * i + 1];
        v_[3 * i + 2] += v_impulse_[3 * i + 2];
        v_impulse_[3 * i + 0] = 0.0f;
        v_impulse_[3 * i + 1] = 0.0f;
        v_impulse_[3 * i + 2] = 0.0f;
    }

    for (int32_t sub = 0; sub < substeps_; ++sub) {
        x_prev_ = x_;
        for (size_t i = 0; i < n; ++i) {
            x_tilde_[3 * i + 0] = x_[3 * i + 0] + dt * v_[3 * i + 0];
            x_tilde_[3 * i + 1] = x_[3 * i + 1] + dt * v_[3 * i + 1] - dt * dt * 9.81f;
            x_tilde_[3 * i + 2] = x_[3 * i + 2] + dt * v_[3 * i + 2];
            x_[3 * i + 0] = x_tilde_[3 * i + 0];
            x_[3 * i + 1] = x_tilde_[3 * i + 1];
            x_[3 * i + 2] = x_tilde_[3 * i + 2];
        }

        opt_->begin_step();
        for (int32_t it = 0; it < iters_per_sub; ++it) {
            eval_gradient(dt);
            opt_->iterate(grad_.data(), it > 0 ? prev_delta_.data() : nullptr, delta_.data());

            for (size_t i = 0; i < n; ++i) {
                const float ox = x_[3 * i + 0], oy = x_[3 * i + 1], oz = x_[3 * i + 2];
                float nx = ox + delta_[3 * i + 0];
                float ny = oy + delta_[3 * i + 1];
                float nz = oz + delta_[3 * i + 2];

                // Hard safety projection against glass enclosure so even fierce drags never clip outside glass!
                if (vert_is_surface_[i]) {
                    const float d = enclosure_sdf(nx, ny, nz);
                    if (d > -0.006f) {
                        const Vector3 g = enclosure_sdf_grad(nx, ny, nz);
                        const float push = d + 0.006f;
                        nx -= push * static_cast<float>(g.x);
                        ny -= push * static_cast<float>(g.y);
                        nz -= push * static_cast<float>(g.z);
                    }
                }

                x_[3 * i + 0] = nx; x_[3 * i + 1] = ny; x_[3 * i + 2] = nz;
                prev_delta_[3 * i + 0] = nx - ox;
                prev_delta_[3 * i + 1] = ny - oy;
                prev_delta_[3 * i + 2] = nz - oz;
            }
        }

        const float inv_dt = 1.0f / dt;
        for (size_t i = 0; i < n; ++i) {
            v_[3 * i + 0] = (x_[3 * i + 0] - x_prev_[3 * i + 0]) * inv_dt;
            v_[3 * i + 1] = (x_[3 * i + 1] - x_prev_[3 * i + 1]) * inv_dt;
            v_[3 * i + 2] = (x_[3 * i + 2] - x_prev_[3 * i + 2]) * inv_dt;
        }
    }

    // Subtle glass contact sheen where bunnies squish into the glass tube or upper walls
    for (auto& r : ripples_) {
        r.w = std::max(0.0f, r.w - dt_frame * 2.5f);
    }
    int32_t next_slot = 0;
    for (int32_t s = 0; s < kMaxRipples; ++s) {
        if (ripples_[s].w < ripples_[next_slot].w) next_slot = s;
    }
    float best_impact = 0.0f;
    Vector3 best_pos(0.0f, 0.0f, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        if (!vert_is_surface_[i]) continue;
        const float px = x_[3 * i + 0], py = x_[3 * i + 1], pz = x_[3 * i + 2];
        const float d = enclosure_sdf(px, py, pz);
        if (d > -0.032f) {
            const float spd = std::sqrt(v_[3 * i + 0] * v_[3 * i + 0] + v_[3 * i + 1] * v_[3 * i + 1] + v_[3 * i + 2] * v_[3 * i + 2]);
            const float imp = clampf((d + 0.032f) * 20.0f + spd * 0.24f, 0.0f, 1.0f);
            if (imp > best_impact) {
                best_impact = imp;
                best_pos = Vector3(px, py, pz);
            }
        }
    }
    if (best_impact > 0.22f) {
        ripples_[next_slot] = Vector4(best_pos.x, best_pos.y, best_pos.z, best_impact);
    }

    const auto t1 = std::chrono::steady_clock::now();
    last_step_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++step_count_;

    update_mesh_geometry();
}

void LimbaJellyPitMesh::_physics_process(double delta) {
    if (Engine::get_singleton()->is_editor_hint()) return;
    step_simulation(static_cast<float>(delta));
}

int32_t LimbaJellyPitMesh::grab_nearest_vertex(Vector3 ray_origin_world, Vector3 ray_dir_world, float max_dist) {
    if (num_verts_ <= 0) return -1;
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    const Vector3 ro = inv_xform.xform(ray_origin_world);
    const Vector3 rd = inv_xform.basis.xform(ray_dir_world).normalized();

    int32_t best_idx = -1;
    float best_cam_t = 1e9f;
    for (int32_t i = 0; i < num_verts_; ++i) {
        if (!vert_is_surface_[i]) continue;
        const Vector3 p(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
        const Vector3 ap = p - ro;
        const float t = ap.dot(rd);
        if (t < 0.0f) continue;
        const float d2 = (p - (ro + rd * t)).length_squared();
        if (d2 < max_dist * max_dist && t < best_cam_t) {
            best_cam_t = t;
            best_idx = i;
        }
    }
    if (best_idx >= 0) {
        grab_vertex_ = best_idx;
        grab_piece_ = vert_piece_id_[static_cast<size_t>(best_idx)];
        const Vector3 anchor(x_[3 * best_idx + 0], x_[3 * best_idx + 1], x_[3 * best_idx + 2]);
        grab_target_local_ = anchor;
        grab_cluster_.clear();
        constexpr float r_grab = 0.28f;
        constexpr float inv_2r2 = 1.0f / (2.0f * 0.14f * 0.14f);
        float w_sum = 0.0f;
        for (int32_t i = 0; i < num_verts_; ++i) {
            if (vert_piece_id_[static_cast<size_t>(i)] != grab_piece_) continue;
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
            for (auto& gw : grab_cluster_) gw.w /= w_sum;
        }
    }
    return best_idx;
}

void LimbaJellyPitMesh::update_grab_target(Vector3 target_world) {
    if (grab_vertex_ < 0) return;
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    Vector3 loc = inv_xform.xform(target_world);
    // Keep drag target inside glass twin-sphere enclosure so dragging smoothly guides bunnies through the tube
    const float d = enclosure_sdf(loc.x, loc.y, loc.z);
    if (d > -0.05f) {
        const Vector3 g = enclosure_sdf_grad(loc.x, loc.y, loc.z);
        loc -= g * (d + 0.05f);
    }
    grab_target_local_ = loc;
}

void LimbaJellyPitMesh::release_grab() {
    grab_vertex_ = -1;
    grab_piece_ = -1;
    grab_cluster_.clear();
}

bool LimbaJellyPitMesh::apply_world_impulse(Vector3 hit_world, Vector3 impulse_world, float radius) {
    if (num_verts_ <= 0 || radius <= 0.0f) return false;
    const Transform3D inv_xform = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
    const Vector3 hit_l = inv_xform.xform(hit_world);
    const Vector3 imp_l = inv_xform.basis.xform(impulse_world);
    const float inv_2r2 = 1.0f / (2.0f * radius * radius);

    bool touched = false;
    for (int32_t i = 0; i < num_verts_; ++i) {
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

Vector3 LimbaJellyPitMesh::get_vertex_world_position(int32_t index) const {
    if (index < 0 || index >= num_verts_) return Vector3();
    const Vector3 p(x_[3 * index + 0], x_[3 * index + 1], x_[3 * index + 2]);
    return is_inside_tree() ? get_global_transform().xform(p) : p;
}

PackedVector4Array LimbaJellyPitMesh::get_forcefield_ripples() const {
    PackedVector4Array arr;
    arr.resize(kMaxRipples);
    for (int32_t i = 0; i < kMaxRipples; ++i) {
        arr.set(i, ripples_[i]);
    }
    return arr;
}

void LimbaJellyPitMesh::update_mesh_geometry() {
    // 5 deep jewel-toned gummy colors (rich ruby, emerald, tangerine, sapphire, grape — zero pastel washout)
    static const Color kJellyPalette[5] = {
        Color(0.76f, 0.045f, 0.09f, 1.0f), // Strawberry Ruby
        Color(0.04f, 0.54f, 0.14f, 1.0f),  // Lime Emerald
        Color(0.88f, 0.36f, 0.02f, 1.0f),  // Mango Tangerine
        Color(0.04f, 0.28f, 0.80f, 1.0f),  // Blueberry Sapphire
        Color(0.42f, 0.06f, 0.72f, 1.0f),  // Grape Amethyst
    };

    mesh_verts_.resize(num_verts_);
    mesh_normals_.resize(num_verts_);
    mesh_colors_.resize(num_verts_);

    Vector3* vw = mesh_verts_.ptrw();
    Vector3* nw = mesh_normals_.ptrw();
    Color*   cw = mesh_colors_.ptrw();

    for (int32_t i = 0; i < num_verts_; ++i) {
        vw[i] = Vector3(x_[3 * i + 0], x_[3 * i + 1], x_[3 * i + 2]);
        nw[i] = Vector3(0.0f, 0.0f, 0.0f);
        const Color base = kJellyPalette[vert_bunny_id_[static_cast<size_t>(i)] % 5];
        // Alpha channel carries live volumetric strain for [H] heatmap mode!
        cw[i] = Color(base.r, base.g, base.b, vert_strain_vis_[static_cast<size_t>(i)]);
    }

    for (const auto& t : surf_tris_) {
        const Vector3 n = (vw[t.b] - vw[t.a]).cross(vw[t.c] - vw[t.a]);
        nw[t.a] += n;
        nw[t.b] += n;
        nw[t.c] += n;
    }
    for (int32_t i = 0; i < num_verts_; ++i) {
        const float len = nw[i].length();
        nw[i] = (len > 1e-8f) ? (nw[i] / len) : Vector3(0.0f, 1.0f, 0.0f);
    }

    // CW front-facing order for Godot 4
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
    arrays[Mesh::ARRAY_COLOR]  = mesh_colors_;
    arrays[Mesh::ARRAY_INDEX]  = mesh_indices_;

    array_mesh_->clear_surfaces();
    array_mesh_->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);
}
