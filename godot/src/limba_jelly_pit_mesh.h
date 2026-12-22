/*
 * Limba Godot 4 GDExtension — Volumetric SNH Jelly Bunny Forcefield Pit
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 *
 * Features:
 *   - 5 jewel-toned volumetric tetrahedral jelly bunnies simulated simultaneously
 *     using Stable Neo-Hookean (SNH) hyperelastic FEM via limba::Optimizer::from_tets.
 *   - Analytical Stanford-pose Bunny SDF builds BOTH the regular 5-tet-per-cube
 *     volumetric bunny meshes AND the scaled-up giant invisible bunny-shaped
 *     containment forcefield around the pit.
 *   - True 3D volumetric razor slicing: severs shared tetrahedron faces and splits
 *     vertex fans dynamically, automatically exposing solid flat interior jelly
 *     cross-sections and rebuilding Limba's tet graph live in <0.15 ms.
 *   - Spatial-hash soft collision between bunnies & severed chunks + live contact
 *     ripple points reported to the forcefield shader.
 */
#pragma once

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/variant/packed_vector4_array.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include <limba/limba.hpp>
#include <array>
#include <cstdint>
#include <memory>
#include <unordered_set>
#include <vector>

namespace godot {

class LimbaJellyPitMesh : public MeshInstance3D {
    GDCLASS(LimbaJellyPitMesh, MeshInstance3D)

private:
    struct Tet {
        int32_t v[4];
        float   dm_inv[9]; // Column-major 3x3 inverse of rest edge matrix Dm
        float   rest_vol;
        int32_t bunny_id;
    };

    struct SurfTri {
        int32_t a;
        int32_t b;
        int32_t c;
        uint8_t is_cut_face; // 1 if freshly exposed internal slice cross-section
    };

    struct GrabWeight {
        int32_t vid;
        float   w;
        Vector3 offset;
    };

    // Configurable parameters
    int32_t num_bunnies_        = 5;
    float   bunny_scale_        = 0.46f;  // ~0.46 m chunky gummy bunnies -> noticeably squish through 0.42 m glass tube!
    float   field_scale_        = 1.0f;   // Kept for property compatibility
    float   youngs_modulus_     = 16500.0f;
    float   poissons_ratio_     = 0.36f;
    float   visc_beta_          = 6.0f;   // Rotation-invariant internal jelly viscoelasticity (0% global drag)
    int32_t substeps_           = 2;
    int32_t solver_iterations_  = 12;     // 2 x 6 iters/frame (fast & crisp for volumetric SNH)

    // Interactive grab state (local space)
    int32_t grab_vertex_        = -1;
    int32_t grab_piece_         = -1;
    Vector3 grab_target_local_  = Vector3(0.0f, 0.0f, 0.0f);
    float   grab_stiffness_     = 480.0f;
    std::vector<GrabWeight> grab_cluster_;

    // Simulation state (local space of the pit)
    int32_t num_verts_          = 0;
    int32_t initial_verts_      = 0;
    int32_t cut_count_          = 0;
    int32_t num_pieces_         = 0;

    std::vector<float>   x_;
    std::vector<float>   x_prev_;
    std::vector<float>   x_tilde_;
    std::vector<float>   v_;
    std::vector<float>   v_impulse_;
    std::vector<float>   vert_mass_;
    std::vector<int32_t> vert_bunny_id_;
    std::vector<int32_t> vert_piece_id_;
    std::vector<uint8_t> vert_is_surface_;
    std::vector<float>   vert_strain_vis_; // Live volumetric stretch/compression for [H] heatmap

    std::vector<float>   grad_;
    std::vector<float>   delta_;
    std::vector<float>   prev_delta_;

    std::vector<Tet>     tets_;
    std::vector<SurfTri> surf_tris_;
    std::unordered_set<uint64_t> severed_tet_pairs_;

    // Live forcefield contact ripple points: (local_x, local_y, local_z, intensity)
    static constexpr int32_t kMaxRipples = 8;
    std::array<Vector4, kMaxRipples> ripples_;

    // Spatial hash scratch buffers (zero per-frame allocations)
    static constexpr int32_t kHashBuckets = 2048;
    std::vector<int32_t> hash_head_;
    std::vector<int32_t> hash_next_;

    std::unique_ptr<limba::Optimizer> opt_;
    Ref<ArrayMesh>     array_mesh_;
    PackedVector3Array mesh_verts_;
    PackedVector3Array mesh_normals_;
    PackedColorArray   mesh_colors_;
    PackedInt32Array   mesh_indices_;

    double  last_step_ms_       = 0.0;
    int64_t step_count_         = 0;

    static inline uint64_t pack_pair(int32_t a, int32_t b) {
        const uint32_t lo = static_cast<uint32_t>(a < b ? a : b);
        const uint32_t hi = static_cast<uint32_t>(a < b ? b : a);
        return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    }

    static float   bunny_sdf(float x, float y, float z);
    static Vector3 bunny_sdf_grad(float x, float y, float z);
    static float   enclosure_sdf(float x, float y, float z);
    static Vector3 enclosure_sdf_grad(float x, float y, float z);

    void build_bunny_template(
        std::vector<std::array<float, 3>>& out_verts,
        std::vector<std::array<int32_t, 4>>& out_tets
    ) const;
    void build_pit();
    void rebuild_surface_pieces_and_optimizer();
    int32_t split_severed_vertices(const std::vector<int32_t>& candidate_verts);
    void eval_gradient(float dt);
    void update_mesh_geometry();

protected:
    static void _bind_methods();

public:
    LimbaJellyPitMesh() = default;
    ~LimbaJellyPitMesh() override = default;

    void _ready() override;
    void _physics_process(double delta) override;

    void reset_pit();
    void pop_bunnies(float strength = 5.2f);
    void step_simulation(float dt_frame);

    // Build a smooth Godot ArrayMesh matching the exact invisible giant bunny forcefield SDF
    Ref<ArrayMesh> build_forcefield_mesh() const;

    // Interactive playpen API (world-space arguments)
    int32_t grab_nearest_vertex(Vector3 ray_origin_world, Vector3 ray_dir_world, float max_dist = 0.35f);
    void    update_grab_target(Vector3 target_world);
    void    release_grab();
    bool    apply_world_impulse(Vector3 hit_world, Vector3 impulse_world, float radius = 0.45f);
    int32_t slice_by_screen_sweep(Vector3 cam_origin_world, Vector3 ray_prev_world, Vector3 ray_curr_world, float max_reach = 11.0f);
    Vector3 get_vertex_world_position(int32_t index) const;
    PackedVector4Array get_forcefield_ripples() const;

    // Telemetry
    double  get_last_step_ms() const { return last_step_ms_; }
    int32_t get_num_vertices() const { return num_verts_; }
    int32_t get_num_tets() const { return static_cast<int32_t>(tets_.size()); }
    int32_t get_cut_count() const { return cut_count_; }
    int32_t get_num_pieces() const { return num_pieces_; }
    int64_t get_step_count() const { return step_count_; }

    // Properties
    void set_num_bunnies(int32_t v) { num_bunnies_ = v < 1 ? 1 : (v > 8 ? 8 : v); }
    int32_t get_num_bunnies() const { return num_bunnies_; }

    void set_field_scale(float v) { field_scale_ = v < 1.2f ? 1.2f : (v > 4.0f ? 4.0f : v); }
    float get_field_scale() const { return field_scale_; }
};

} // namespace godot
