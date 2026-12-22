/*
 * Limba Godot 4 GDExtension — Prestressed Saddle Canopy + Interactive Ball Launcher
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 *
 * Features:
 *   - 24x24 (576-vert) pre-tensioned hyperbolic-paraboloid architectural membrane
 *     anchored to 4 alternating high/low bronze masts.
 *   - Two-way coupled dynamic metallic spheres: launch balls onto the saddle to
 *     watch crisp anticlastic waves rebound with 0% global velocity damping.
 *   - Interactive Left-Drag plucking and Right-Click aimed ball drops.
 */
#pragma once

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include <limba/limba.hpp>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace godot {

class LimbaSaddleCanopyMesh : public MeshInstance3D {
    GDCLASS(LimbaSaddleCanopyMesh, MeshInstance3D)

private:
    struct Spring {
        int32_t a, b;
        float   rest_len;
        float   k;
        uint8_t kind; // 0 = structural, 1 = shear, 2 = bend
    };

    struct Ball {
        Vector3 pos;
        Vector3 vel;
        float   radius;
        float   mass;
        bool    active;
    };

    struct GrabWeight {
        int32_t vid;
        float   w;
        Vector3 offset;
    };

    static constexpr int32_t kMaxBalls = 6;

    int32_t grid_n_             = 24;
    float   span_               = 2.38f;
    float   y_mid_              = 1.48f;
    float   y_saddle_           = 0.56f; // High corners at 2.04m, low corners at 0.92m
    float   prestress_ratio_    = 0.92f; // 8% tensile prestress creates taut anticlastic waves!
    float   total_mass_         = 0.55f;
    float   stiffness_          = 1600.0f;
    int32_t substeps_           = 3;
    int32_t solver_iterations_  = 18;

    int32_t grab_vertex_        = -1;
    Vector3 grab_target_local_  = Vector3(0.0f, 0.0f, 0.0f);
    float   grab_stiffness_     = 320.0f;
    std::vector<GrabWeight> grab_cluster_;

    int32_t num_verts_          = 0;
    std::vector<float>   x_;
    std::vector<float>   x_prev_;
    std::vector<float>   x_tilde_;
    std::vector<float>   v_;
    std::vector<float>   vert_mass_;
    std::vector<float>   vert_wave_vis_;
    std::vector<uint8_t> pin_mask_;
    std::vector<float>   grad_;
    std::vector<float>   delta_;
    std::vector<float>   prev_delta_;

    std::vector<Spring>  springs_;
    std::vector<int32_t> tris_;
    std::array<Ball, kMaxBalls> balls_;
    int32_t next_ball_slot_     = 0;

    std::unique_ptr<limba::Optimizer> opt_;
    Ref<ArrayMesh>     array_mesh_;
    PackedVector3Array mesh_verts_;
    PackedVector3Array mesh_normals_;
    PackedVector2Array mesh_uvs_;
    PackedColorArray   mesh_colors_;
    PackedInt32Array   mesh_indices_;

    double  last_step_ms_       = 0.0;
    int64_t step_count_         = 0;

    void build_canopy();
    void eval_gradient(float dt, std::array<Vector3, kMaxBalls>& out_ball_forces);
    void update_mesh_geometry();

protected:
    static void _bind_methods();

public:
    LimbaSaddleCanopyMesh() = default;
    ~LimbaSaddleCanopyMesh() override = default;

    void _ready() override;
    void _physics_process(double delta) override;

    void reset_canopy();
    void launch_ball(Vector3 target_world = Vector3(0.0f, 0.0f, 0.0f), bool use_world_target = false);
    void clear_balls();
    void step_simulation(float dt_frame);

    int32_t grab_nearest_vertex(Vector3 ray_origin_world, Vector3 ray_dir_world, float max_dist = 0.38f);
    void    update_grab_target(Vector3 target_world);
    void    release_grab();
    Vector3 get_vertex_world_position(int32_t index) const;

    PackedVector3Array get_ball_positions() const;
    int32_t get_active_ball_count() const;
    float   get_ball_radius() const { return 0.145f; }
    double  get_last_step_ms() const { return last_step_ms_; }
    int32_t get_num_vertices() const { return num_verts_; }
};

} // namespace godot
