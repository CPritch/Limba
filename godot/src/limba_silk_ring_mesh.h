/*
 * Limba Godot 4 GDExtension — Emerald Silk Through a 24k Gold Ring
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 *
 * Features:
 *   - 24x24 (576-vert) iridescent emerald charmeuse silk sheet poised beside
 *     a suspended 24k gold torus ring (exact torus SDF barrier + hard clearance).
 *   - Grab any corner to manually draw the silk through the tight ring and
 *     watch it cinch & bloom on exit, or tap PULL for an automated draw-through.
 *   - 0% global velocity damping (realistic normal aerodynamic air drag).
 */
#pragma once

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include <limba/limba.hpp>
#include <cstdint>
#include <memory>
#include <vector>

namespace godot {

class LimbaSilkRingMesh : public MeshInstance3D {
    GDCLASS(LimbaSilkRingMesh, MeshInstance3D)

private:
    struct Spring {
        int32_t a, b;
        float   rest_len;
        float   k;
        uint8_t kind; // 0 = structural, 1 = shear, 2 = bend
    };

    struct GrabWeight {
        int32_t vid;
        float   w;
        Vector3 offset;
    };

    int32_t grid_n_             = 24;
    float   silk_size_          = 1.12f;
    float   ring_y_             = 1.38f;
    float   ring_major_r_       = 0.225f;
    float   ring_tube_r_        = 0.032f;
    float   floor_y_            = 0.10f;
    float   total_mass_         = 0.24f;
    float   stiffness_          = 780.0f;
    int32_t substeps_           = 3;
    int32_t solver_iterations_  = 18;

    // Automated draw-through state
    bool    auto_pulling_       = false;
    float   pull_phase_         = 0.0f;
    int32_t lead_vertex_        = 0;

    // Interactive grab state
    int32_t grab_vertex_        = -1;
    Vector3 grab_target_local_  = Vector3(0.0f, 0.0f, 0.0f);
    float   grab_stiffness_     = 220.0f;
    std::vector<GrabWeight> grab_cluster_;

    int32_t num_verts_          = 0;
    std::vector<float>   x_;
    std::vector<float>   x_prev_;
    std::vector<float>   x_tilde_;
    std::vector<float>   v_;
    std::vector<float>   vert_mass_;
    std::vector<float>   vert_strain_vis_;
    std::vector<uint8_t> pin_mask_;

    std::vector<float>   grad_;
    std::vector<float>   delta_;
    std::vector<float>   prev_delta_;

    std::vector<Spring>  springs_;
    std::vector<int32_t> tris_;

    std::unique_ptr<limba::Optimizer> opt_;
    Ref<ArrayMesh>     array_mesh_;
    PackedVector3Array mesh_verts_;
    PackedVector3Array mesh_normals_;
    PackedVector2Array mesh_uvs_;
    PackedColorArray   mesh_colors_;
    PackedInt32Array   mesh_indices_;

    double  last_step_ms_       = 0.0;
    int64_t step_count_         = 0;

    void build_silk();
    void eval_gradient(float dt);
    void update_mesh_geometry();

protected:
    static void _bind_methods();

public:
    LimbaSilkRingMesh() = default;
    ~LimbaSilkRingMesh() override = default;

    void _ready() override;
    void _physics_process(double delta) override;

    void reset_silk();
    void trigger_pull();
    bool is_pulling() const { return auto_pulling_; }
    void step_simulation(float dt_frame);

    int32_t grab_nearest_vertex(Vector3 ray_origin_world, Vector3 ray_dir_world, float max_dist = 0.36f);
    void    update_grab_target(Vector3 target_world);
    void    release_grab();
    Vector3 get_vertex_world_position(int32_t index) const;

    double  get_last_step_ms() const { return last_step_ms_; }
    int32_t get_num_vertices() const { return num_verts_; }
};

} // namespace godot
