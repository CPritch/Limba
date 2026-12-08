/*
 * Limba Godot 4 GDExtension — Real-Time Variational Cloth Demo Node (LimbaClothMesh)
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 *
 * Demonstrates Hessian-free implicit backward-Euler deformable cloth simulation
 * with heterogeneous stiffness stripes (up to 100:1+) and analytic sphere/floor
 * collision barriers, solved in real time by Limba's C++17 SIMD/OpenMP core.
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
    };

    // Inspector-configurable simulation parameters
    int32_t grid_x_              = 28;
    int32_t grid_z_              = 28;
    float   cloth_size_          = 2.4f;
    float   base_stiffness_      = 1200.0f;
    float   stiffness_contrast_  = 100.0f; // 100:1 heterogeneous stiffness stripes
    float   bend_ratio_          = 0.08f;
    float   vertex_mass_         = 0.012f;
    float   damping_             = 0.992f;
    float   gravity_y_           = -9.81f;
    int32_t solver_iterations_   = 15;
    int32_t pin_mode_            = 2;      // 0: 2 corners, 1: top edge, 2: free drape on sphere
    bool    use_limba_           = true;
    Vector3 sphere_center_       = Vector3(0.0f, 0.75f, 0.0f);
    float   sphere_radius_       = 0.52f;
    float   floor_y_             = 0.0f;

    // State
    int32_t num_verts_ = 0;
    std::vector<float>   x_;
    std::vector<float>   x_prev_;
    std::vector<float>   x_tilde_;
    std::vector<float>   grad_;
    std::vector<float>   delta_;
    std::vector<float>   actual_delta_;
    std::vector<uint8_t> pin_mask_;
    std::vector<Spring>  springs_;
    std::vector<int32_t> tri_indices_;

    std::unique_ptr<limba::Optimizer> opt_;
    Ref<ArrayMesh> array_mesh_;
    PackedVector3Array mesh_verts_;
    PackedVector3Array mesh_normals_;
    PackedVector2Array mesh_uvs_;
    PackedInt32Array   mesh_indices_;

    double last_step_ms_   = 0.0;
    double last_grad_norm_ = 0.0;
    int64_t step_count_    = 0;

    void build_cloth();
    void eval_gradient(float dt);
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

    double  get_last_step_ms() const { return last_step_ms_; }
    double  get_last_grad_norm() const { return last_grad_norm_; }
    int64_t get_step_count() const { return step_count_; }
    int32_t get_num_vertices() const { return num_verts_; }

    void set_grid_x(int32_t v) { grid_x_ = v < 4 ? 4 : v; }
    int32_t get_grid_x() const { return grid_x_; }

    void set_grid_z(int32_t v) { grid_z_ = v < 4 ? 4 : v; }
    int32_t get_grid_z() const { return grid_z_; }

    void set_cloth_size(float v) { cloth_size_ = v; }
    float get_cloth_size() const { return cloth_size_; }

    void set_base_stiffness(float v) { base_stiffness_ = v; }
    float get_base_stiffness() const { return base_stiffness_; }

    void set_stiffness_contrast(float v) { stiffness_contrast_ = v < 1.0f ? 1.0f : v; }
    float get_stiffness_contrast() const { return stiffness_contrast_; }

    void set_solver_iterations(int32_t v) { solver_iterations_ = v < 1 ? 1 : v; }
    int32_t get_solver_iterations() const { return solver_iterations_; }

    void set_pin_mode(int32_t v) { pin_mode_ = v; }
    int32_t get_pin_mode() const { return pin_mode_; }

    void set_use_limba(bool v) { use_limba_ = v; }
    bool get_use_limba() const { return use_limba_; }

    void set_sphere_center(Vector3 v) { sphere_center_ = v; }
    Vector3 get_sphere_center() const { return sphere_center_; }

    void set_sphere_radius(float v) { sphere_radius_ = v; }
    float get_sphere_radius() const { return sphere_radius_; }
};

} // namespace godot
