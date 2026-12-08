# Limba Godot 4 GDExtension Reference Plugin

A turnkey Godot 4.5+ / 4.7 GDExtension exposing both:
- **`LimbaOptimizer`** (`RefCounted`) — solver-agnostic GDScript / C# API for any variational physics energy.
- **`LimbaClothMesh`** (`MeshInstance3D`) — interactive implicit cloth demo with **100:1 heterogeneous stiffness stripes** and sphere/floor collision barriers running on Limba's C++17 SIMD/OpenMP core.

## Build Instructions

```bash
# 1. Clone godot-cpp (4.5 branch is ABI-compatible with Godot 4.5, 4.6, and 4.7+)
git clone --branch 4.5 --depth 1 https://github.com/godotengine/godot-cpp.git godot/godot-cpp

# 2. Configure & build the GDExtension shared library into godot/demo/bin/
cmake -S godot -B godot/build -DCMAKE_BUILD_TYPE=Release
cmake --build godot/build -j

# 3. Open godot/demo/project.godot in Godot 4.5+ / 4.7+ and press Play!
```

## GDScript Usage (`LimbaOptimizer`)

```gdscript
var opt := LimbaOptimizer.new()
opt.setup_from_triangles(num_verts, triangle_indices, pinned_indices)

# Inside _physics_process(dt):
opt.begin_step()
var actual_delta := PackedVector3Array()
for iter in 15:
    var grad: PackedVector3Array = compute_my_energy_gradient(x)
    var step := opt.iterate(grad, actual_delta)
    # Apply step (with optional CCD / collision projection) and record actual displacement
    actual_delta = apply_and_clamp(x, step)
```
