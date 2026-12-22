/*
 * Limba Godot 4 GDExtension — Thermal Phase-Change Forged Steel Bar
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 *
 * Showcases 394x live Stable Neo-Hookean modulus modulation with zero matrix
 * re-factorization + interactive molten sculpting & quench-locking:
 *   - 15x4x4 volumetric tetrahedral steel ingot resting across twin forge anvils.
 *   - HEAT ramps induction temperature T: 0 -> 1, dropping SNH modulus 394x so
 *     the glowing bar sags like molten taffy and can be grabbed/bent freely.
 *   - QUENCH flash-cools back to rigid forged steel and locks the deformed shape
 *     permanently into the rest state (Dm_inv), holding your hand-sculpted bend.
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

class LimbaThermalBarMesh : public MeshInstance3D {
    GDCLASS(LimbaThermalBarMesh, MeshInstance3D)

private:
    struct Tet {
        int32_t v[4];
        float   dm_inv[9];
        float   rest_vol;
        float   x_center_norm; // |x| / half_len in [0, 1] for induction coil heat profile
    };

    struct SurfTri {
        int32_t a, b, c;
    };

    struct GrabWeight {
        int32_t vid;
        float   w;
        Vector3 offset;
    };

    // Physical parameters
    float   bar_len_            = 1.56f;
    float   bar_width_          = 0.16f;
    float   bar_height_         = 0.14f;
    float   anvil_y_            = 0.68f;
    float   anvil_x_            = 0.56f;
    float   hearth_y_           = 0.18f;
    float   e_cold_             = 2955000.0f; // Rigid forged steel (exact 394x stiffer than molten!)
    float   e_hot_              = 7500.0f;    // Glowing molten sag (bows cleanly above hearth)
    float   poissons_ratio_     = 0.36f;
    int32_t substeps_           = 3;
    int32_t solver_iterations_  = 18;

    // Live thermal & quench-lock state
    bool    heating_            = false;
    float   global_temp_        = 0.0f;      // 0 = cool solid steel, 1 = blazing molten
    bool    quench_pending_     = false;

    // Interactive grab state
    int32_t grab_vertex_        = -1;
    Vector3 grab_target_local_  = Vector3(0.0f, 0.0f, 0.0f);
    float   grab_stiffness_     = 420.0f;
    std::vector<GrabWeight> grab_cluster_;

    int32_t num_verts_          = 0;
    std::vector<float>   x_;
    std::vector<float>   x_prev_;
    std::vector<float>   x_tilde_;
    std::vector<float>   v_;
    std::vector<float>   vert_mass_;
    std::vector<float>   vert_temp_;
    std::vector<float>   vert_strain_vis_;
    std::vector<uint8_t> pin_mask_;

    std::vector<float>   grad_;
    std::vector<float>   delta_;
    std::vector<float>   prev_delta_;

    std::vector<Tet>     tets_;
    std::vector<SurfTri> surf_tris_;

    std::unique_ptr<limba::Optimizer> opt_;
    Ref<ArrayMesh>     array_mesh_;
    PackedVector3Array mesh_verts_;
    PackedVector3Array mesh_normals_;
    PackedVector2Array mesh_uvs_;
    PackedColorArray   mesh_colors_;
    PackedInt32Array   mesh_indices_;

    double  last_step_ms_       = 0.0;
    int64_t step_count_         = 0;

    void build_bar();
    void lock_current_shape_as_rest();
    void eval_gradient(float dt);
    void update_mesh_geometry();

protected:
    static void _bind_methods();

public:
    LimbaThermalBarMesh() = default;
    ~LimbaThermalBarMesh() override = default;

    void _ready() override;
    void _physics_process(double delta) override;

    void reset_bar();
    void set_heating(bool v);
    bool get_heating() const { return heating_; }
    void trigger_quench();
    void step_simulation(float dt_frame);

    int32_t grab_nearest_vertex(Vector3 ray_origin_world, Vector3 ray_dir_world, float max_dist = 0.35f);
    void    update_grab_target(Vector3 target_world);
    void    release_grab();
    Vector3 get_vertex_world_position(int32_t index) const;

    double  get_last_step_ms() const { return last_step_ms_; }
    int32_t get_num_vertices() const { return num_verts_; }
    int32_t get_num_tets() const { return static_cast<int32_t>(tets_.size()); }
    float   get_temperature() const { return global_temp_; }
    float   get_modulus_ratio() const;
};

} // namespace godot
