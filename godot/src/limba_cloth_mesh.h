/*
 * Limba Godot 4 GDExtension — Multi-Material Interactive Cloth Node (LimbaClothMesh)
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 *
 * Features:
 *   - 8-connected mesh graph + alternating quad triangulation (eliminates grid/checkerboard modes)
 *   - Chord-sagitta skin clearance + post-step Displacement-Aware sphere projection (zero ball poke-through)
 *   - Built-in vertex-colored multi-material patterns (Armored Gold Banner, Ringed Canopy, Ribbed Sail)
 *   - Real-time mouse interaction: raycast vertex grabbing and localized 3D force impulses
 *   - Live solver toggle between Limba (Compact L-BFGS + Whitened Neumann) and vanilla Gradient Descent
 */
#pragma once

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include <limba/limba.hpp>
#include <memory>
#include <vector>

namespace godot {

class LimbaClothMesh : public MeshInstance3D {
    GDCLASS(LimbaClothMesh, MeshInstance3D)

private:
    struct Spring {
        int32_t a;
        int32_t b;
        float   rest_len;
        float   k;
        uint8_t kind; // 0 = structural, 1 = shear, 2 = bend
    };

    // Inspector-configurable simulation parameters
    int32_t grid_x_              = 28;
    int32_t grid_z_              = 28;
    float   cloth_width_         = 1.8f;
    float   cloth_height_        = 1.8f;
    float   total_mass_          = 0.40f;
    float   base_stiffness_      = 500.0f;
    float   stiffness_contrast_  = 500.0f; // 500:1 mixed-material stiffness contrast
    float   damping_             = 0.990f;
    float   gravity_y_           = -9.81f;
    int32_t solver_iterations_   = 15;
    int32_t substeps_            = 2;
    int32_t layout_mode_         = 0;      // 0: Horizontal Drape, 1: Vertical Hanging Banner, 2: Vertical Sail (2 corners)
    int32_t material_pattern_    = 0;      // 0: Gold Border+Ring Canopy, 1: Armored Crimson Banner, 2: Copper-Ribbed Teal, 3: Framed Linen Sail
    float   layer_offset_        = 0.0f;   // Extra collision clearance for stacked multi-layer cloths
    bool    use_limba_           = true;
    Vector3 sphere_center_       = Vector3(0.0f, 0.72f, 0.0f);
    float   sphere_radius_       = 0.0f;   // 0 disables sphere collider on this cloth
    float   floor_y_             = 0.0f;
    Vector3 wind_force_          = Vector3(0.0f, 0.0f, 0.0f);

    // Interactive grab state (local space)
    int32_t grab_vertex_         = -1;
    Vector3 grab_target_local_   = Vector3(0.0f, 0.0f, 0.0f);
    float   grab_stiffness_      = 6000.0f;

    // Simulation state (local space of this MeshInstance3D)
    int32_t num_verts_ = 0;
    std::vector<float>   x_;
    std::vector<float>   x_prev_;
    std::vector<float>   x_tilde_;
    std::vector<float>   v_impulse_;
    std::vector<float>   vert_mass_;
    std::vector<float>   grad_;
    std::vector<float>   delta_;
    std::vector<float>   actual_delta_;
    std::vector<uint8_t> pin_mask_;
    std::vector<uint8_t> stiff_mask_;
    std::vector<Spring>  springs_;
    std::vector<int32_t> tri_indices_;

    std::unique_ptr<limba::Optimizer> opt_;
    Ref<ArrayMesh>     array_mesh_;
    PackedVector3Array mesh_verts_;
    PackedVector3Array mesh_normals_;
    PackedVector2Array mesh_uvs_;
    PackedColorArray   mesh_colors_;
    PackedInt32Array   mesh_indices_;

    double  last_step_ms_      = 0.0;
    double  last_grad_norm_    = 0.0;
    double  last_stretch_pct_  = 0.0;
    int64_t step_count_        = 0;

    void build_cloth();
    void eval_gradient(float dt, Vector3 local_sphere, float local_floor_y);
    void update_mesh_geometry();

protected:
    static void _bind_methods();

public:
    LimbaClothMesh() = default;
    ~LimbaClothMesh() override = default;

    void _ready() override;
    void _physics_process(double delta) override;

    void reset_cloth();
    void step_simulation(float dt);

    // Interactive playpen API (world-space arguments)
    int32_t grab_nearest_vertex(Vector3 ray_origin_world, Vector3 ray_dir_world, float max_dist = 0.35f);
    void    update_grab_target(Vector3 target_world);
    void    release_grab();
    bool    apply_world_impulse(Vector3 hit_world, Vector3 impulse_world, float radius = 0.45f);
    Vector3 get_vertex_world_position(int32_t index) const;

    // Telemetry
    double  get_last_step_ms() const { return last_step_ms_; }
    double  get_last_grad_norm() const { return last_grad_norm_; }
    double  get_last_stretch_pct() const { return last_stretch_pct_; }
    int64_t get_step_count() const { return step_count_; }
    int32_t get_num_vertices() const { return num_verts_; }

    // Properties
    void set_grid_x(int32_t v) { grid_x_ = v < 6 ? 6 : v; }
    int32_t get_grid_x() const { return grid_x_; }

    void set_grid_z(int32_t v) { grid_z_ = v < 6 ? 6 : v; }
    int32_t get_grid_z() const { return grid_z_; }

    void set_cloth_width(float v) { cloth_width_ = v; }
    float get_cloth_width() const { return cloth_width_; }

    void set_cloth_height(float v) { cloth_height_ = v; }
    float get_cloth_height() const { return cloth_height_; }

    void set_total_mass(float v) { total_mass_ = v > 0.01f ? v : 0.01f; }
    float get_total_mass() const { return total_mass_; }

    void set_base_stiffness(float v) { base_stiffness_ = v; }
    float get_base_stiffness() const { return base_stiffness_; }

    void set_stiffness_contrast(float v) { stiffness_contrast_ = v < 1.0f ? 1.0f : v; }
    float get_stiffness_contrast() const { return stiffness_contrast_; }

    void set_solver_iterations(int32_t v) { solver_iterations_ = v < 1 ? 1 : v; }
    int32_t get_solver_iterations() const { return solver_iterations_; }

    void set_substeps(int32_t v) { substeps_ = v < 1 ? 1 : (v > 6 ? 6 : v); }
    int32_t get_substeps() const { return substeps_; }

    void set_layout_mode(int32_t v) { layout_mode_ = v; }
    int32_t get_layout_mode() const { return layout_mode_; }

    void set_material_pattern(int32_t v) { material_pattern_ = v; }
    int32_t get_material_pattern() const { return material_pattern_; }

    void set_layer_offset(float v) { layer_offset_ = v; }
    float get_layer_offset() const { return layer_offset_; }

    void set_use_limba(bool v) { use_limba_ = v; }
    bool get_use_limba() const { return use_limba_; }

    void set_sphere_center(Vector3 v) { sphere_center_ = v; }
    Vector3 get_sphere_center() const { return sphere_center_; }

    void set_sphere_radius(float v) { sphere_radius_ = v; }
    float get_sphere_radius() const { return sphere_radius_; }

    void set_wind_force(Vector3 v) { wind_force_ = v; }
    Vector3 get_wind_force() const { return wind_force_; }
};

} // namespace godot
