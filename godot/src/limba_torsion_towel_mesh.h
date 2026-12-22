/*
 * Limba Godot 4 GDExtension — Sliceable Torsion-Buckling Towel Rig
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 *
 * Features:
 *   - 20x28 (560-vert) hollow woven linen/terry towel sleeve clamped between
 *     two motorized rotating bronze end-rings.
 *   - Winds past bifurcation into crisp Yoshimura diamond buckling creases and
 *     self-contacting wrung supercoils (0% global velocity damping).
 *   - True dynamic topological razor slicing: slice right through the towel
 *     under peak twist tension to watch the severed halves snap and whip back!
 */
#pragma once

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include <limba/limba.hpp>
#include <cstdint>
#include <memory>
#include <unordered_set>
#include <vector>

namespace godot {

class LimbaTorsionTowelMesh : public MeshInstance3D {
    GDCLASS(LimbaTorsionTowelMesh, MeshInstance3D)

private:
    struct Spring {
        int32_t a, b;
        float   rest_len;
        float   k;
        uint8_t kind; // 0 = structural, 1 = shear, 2 = bend
    };

    struct Tri {
        int32_t a, b, c;
        int32_t quad_id;
    };

    struct GrabWeight {
        int32_t vid;
        float   w;
        Vector3 offset;
    };

    int32_t n_th_               = 20;
    int32_t n_x_                = 28;
    float   towel_len_          = 1.84f;
    float   towel_radius_       = 0.195f;
    float   axis_y_             = 1.42f;
    float   total_mass_         = 0.48f;
    float   stiffness_          = 1150.0f;
    int32_t substeps_           = 3;
    int32_t solver_iterations_  = 18;

    // Motorized end-ring torsion state
    int32_t twist_dir_          = 1;     // +1 = twisting, 0 = hold, -1 = unwinding
    float   twist_angle_        = 0.0f;  // Opposite rotation +-twist_angle_ on ends (radians)
    float   max_twist_          = 14.5f; // ~2.3 full opposite turns -> rich supercoiling!
    float   twist_speed_        = 1.65f; // rad/s per end

    // Interactive grab state
    int32_t grab_vertex_        = -1;
    Vector3 grab_target_local_  = Vector3(0.0f, 0.0f, 0.0f);
    float   grab_stiffness_     = 190.0f;
    std::vector<GrabWeight> grab_cluster_;

    int32_t num_verts_          = 0;
    int32_t initial_verts_      = 0;
    int32_t cut_count_          = 0;

    std::vector<float>   x_;
    std::vector<float>   x_prev_;
    std::vector<float>   x_tilde_;
    std::vector<float>   v_;
    std::vector<float>   v_impulse_;
    std::vector<float>   vert_mass_;
    std::vector<float>   vert_s_;     // axial [0, 1]
    std::vector<float>   vert_th0_;   // rest azimuth angle
    std::vector<int8_t>  end_side_;   // -1 = left clamp, +1 = right clamp, 0 = free
    std::vector<uint8_t> pin_mask_;
    std::vector<float>   vert_strain_vis_;

    std::vector<float>   grad_;
    std::vector<float>   delta_;
    std::vector<float>   prev_delta_;

    std::vector<Tri>     tris_;
    std::vector<Spring>  springs_;
    std::unordered_set<uint64_t> severed_tri_pairs_;

    static constexpr int32_t kHashBuckets = 1024;
    std::vector<int32_t> hash_head_;
    std::vector<int32_t> hash_next_;

    std::unique_ptr<limba::Optimizer> opt_;
    Ref<ArrayMesh>     array_mesh_;
    PackedVector3Array mesh_verts_;
    PackedVector3Array mesh_normals_;
    PackedVector2Array mesh_uvs_;
    PackedColorArray   mesh_colors_;
    PackedInt32Array   mesh_indices_;

    double  last_step_ms_       = 0.0;
    int64_t step_count_         = 0;

    static inline uint64_t pack_pair(int32_t a, int32_t b) {
        const uint32_t lo = static_cast<uint32_t>(a < b ? a : b);
        const uint32_t hi = static_cast<uint32_t>(a < b ? b : a);
        return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    }

    void build_towel();
    void rebuild_springs_and_optimizer();
    int32_t split_severed_vertices(const std::vector<int32_t>& candidate_verts);
    void update_clamped_rings();
    void eval_gradient(float dt);
    void update_mesh_geometry();

protected:
    static void _bind_methods();

public:
    LimbaTorsionTowelMesh() = default;
    ~LimbaTorsionTowelMesh() override = default;

    void _ready() override;
    void _physics_process(double delta) override;

    void reset_towel();
    void set_twist_mode(int32_t mode); // +1 twist, 0 hold, -1 unwind
    int32_t get_twist_mode() const { return twist_dir_; }
    float get_twist_angle() const { return twist_angle_; }
    float get_end_half_span() const;
    void step_simulation(float dt_frame);

    int32_t grab_nearest_vertex(Vector3 ray_origin_world, Vector3 ray_dir_world, float max_dist = 0.35f);
    void    update_grab_target(Vector3 target_world);
    void    release_grab();
    int32_t slice_by_screen_sweep(Vector3 cam_origin_world, Vector3 ray_prev_world, Vector3 ray_curr_world, float max_reach = 11.0f);
    Vector3 get_vertex_world_position(int32_t index) const;

    double  get_last_step_ms() const { return last_step_ms_; }
    int32_t get_num_vertices() const { return num_verts_; }
    int32_t get_cut_count() const { return cut_count_; }
};

} // namespace godot
