/*
 * Limba Godot 4 GDExtension — Inflatable Tube Man (Dynamic Runtime Stiffness)
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 *
 * Port of Limba's real-time dynamic runtime stiffness showcase:
 *   - Single watertight manifold ripstop-nylon mesh (~1,580 verts):
 *     hollow torso (20x46), seamless 12-gon branching hollow arms (2 x 12x24),
 *     and 10 fluttering top exhaust fringe ribbons.
 *   - Live traveling collapse / re-pressurization stiffness wave (135x torso
 *     bending swing, 75x arm bending swing, 8x structural/shear swing) evaluated
 *     every substep with zero matrix re-factorization.
 *   - Coupled internal radial blower pressure, upward blower airflow, lateral
 *     vortex shedding, aerodynamic normal drag (0% global velocity damping),
 *     pedestal/floor contact, and live torso-spine collider for arms.
 */
#pragma once

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include <limba/limba.hpp>
#include <memory>
#include <vector>

namespace godot {

class LimbaTubeManMesh : public MeshInstance3D {
    GDCLASS(LimbaTubeManMesh, MeshInstance3D)

private:
    struct DynSpring {
        int32_t a;
        int32_t b;
        float   rest_len;
        float   k_lo;
        float   k_hi;
        float   s;
        int32_t part; // 0 = torso, 1 = right arm, 2 = left arm, 3 = fringe
    };

    struct Tri {
        int32_t a;
        int32_t b;
        int32_t c;
        float   s;
        int32_t part;
    };

    // Configurable parameters
    bool    blower_enabled_     = true;
    bool    auto_dip_enabled_   = true;
    float   pressure_scale_     = 1.0f;
    int32_t substeps_           = 4;
    int32_t solver_iterations_  = 6;
    float   pedestal_y_         = 0.22f;
    float   pedestal_radius_    = 0.185f;
    float   floor_y_            = 0.0f;

    // Interactive blower dip / recovery state
    float   sim_time_           = 0.0f;
    float   manual_off_time_    = -100.0f;
    float   manual_on_time_     = -100.0f;
    bool    was_blower_on_      = true;
    float   auto_dip_timer_     = 4.2f;    // First auto-dip happens a few seconds after start
    float   dip_start_time_     = -100.0f;
    float   dip_end_time_       = -100.0f;
    float   last_fan_power_     = 1.0f;

    // Interactive grab state (local space)
    struct GrabWeight {
        int32_t vid;
        float   w;
        Vector3 offset;
    };
    int32_t grab_vertex_        = -1;
    Vector3 grab_target_local_  = Vector3(0.0f, 0.0f, 0.0f);
    float   grab_stiffness_     = 140.0f;
    std::vector<GrabWeight> grab_cluster_;

    // Precomputed per-substep dynamic wave cache (avoids redundant trig in inner iterations)
    std::vector<float> spring_k_eff_;
    std::vector<float> tri_p_base_;
    std::vector<float> vert_ext_force_;

    // Mesh & simulation state (local space)
    int32_t num_verts_ = 0;
    std::vector<float>   x0_;
    std::vector<float>   x_;
    std::vector<float>   x_prev_;
    std::vector<float>   x_tilde_;
    std::vector<float>   v_;
    std::vector<float>   v_impulse_;
    std::vector<float>   vert_mass_;
    std::vector<float>   vert_s_;
    std::vector<int32_t> vert_part_;
    std::vector<float>   vert_front_z_;
    std::vector<float>   vert_stiff_vis_;
    std::vector<uint8_t> pin_mask_;

    std::vector<float>   grad_;
    std::vector<float>   delta_;
    std::vector<float>   prev_delta_;

    std::vector<DynSpring> springs_;
    std::vector<Tri>       tris_;
    std::vector<std::vector<int32_t>> spine_rings_;
    std::vector<float>     spine_pts_; // 3 * spine_rings_.size()

    std::unique_ptr<limba::Optimizer> opt_;
    Ref<ArrayMesh>     array_mesh_;
    PackedVector3Array mesh_verts_;
    PackedVector3Array mesh_normals_;
    PackedVector2Array mesh_uvs_;
    PackedVector2Array mesh_uv2s_;
    PackedColorArray   mesh_colors_;
    PackedInt32Array   mesh_indices_;

    double  last_step_ms_      = 0.0;
    int64_t step_count_        = 0;

    void build_tube_man();
    void compute_wave_state(float t, float s, int32_t part, float& out_soft, float& out_dip_mask, float& out_surge_env) const;
    void prepare_substep_wave(float t_sim);
    void eval_gradient(float dt);
    void update_mesh_geometry();

protected:
    static void _bind_methods();

public:
    LimbaTubeManMesh() = default;
    ~LimbaTubeManMesh() override = default;

    void _ready() override;
    void _physics_process(double delta) override;

    void reset_tube_man();
    void trigger_pressure_dip();
    void step_simulation(float dt_frame);

    // Interactive playpen API (world-space arguments)
    int32_t grab_nearest_vertex(Vector3 ray_origin_world, Vector3 ray_dir_world, float max_dist = 0.35f);
    void    update_grab_target(Vector3 target_world);
    void    release_grab();
    bool    apply_world_impulse(Vector3 hit_world, Vector3 impulse_world, float radius = 0.42f);
    Vector3 get_vertex_world_position(int32_t index) const;

    // Telemetry
    double  get_last_step_ms() const { return last_step_ms_; }
    int32_t get_num_vertices() const { return num_verts_; }
    int32_t get_num_springs() const { return static_cast<int32_t>(springs_.size()); }
    int64_t get_step_count() const { return step_count_; }
    float   get_fan_power() const { return last_fan_power_; }
    float   get_sim_time() const { return sim_time_; }

    // Properties
    void set_blower_enabled(bool v);
    bool get_blower_enabled() const { return blower_enabled_; }

    void set_auto_dip_enabled(bool v) { auto_dip_enabled_ = v; }
    bool get_auto_dip_enabled() const { return auto_dip_enabled_; }

    void set_pressure_scale(float v) { pressure_scale_ = v < 0.0f ? 0.0f : (v > 2.0f ? 2.0f : v); }
    float get_pressure_scale() const { return pressure_scale_; }

    void set_substeps(int32_t v) { substeps_ = v < 1 ? 1 : (v > 8 ? 8 : v); }
    int32_t get_substeps() const { return substeps_; }

    void set_solver_iterations(int32_t v) { solver_iterations_ = v < 2 ? 2 : (v > 24 ? 24 : v); }
    int32_t get_solver_iterations() const { return solver_iterations_; }
};

} // namespace godot
