# Limba Godot 4 GDExtension Reference Plugin

A Godot 4.5+ / 4.7 GDExtension exposing:
- **`LimbaOptimizer`** (`RefCounted`): solver-agnostic GDScript / C# API for any variational physics energy.
- **`LimbaClothMesh`** (`MeshInstance3D`): multi-material implicit cloth node with 8-connected graph preconditioning, Displacement-Aware sphere collision clearance, vertex-colored stiffness zones, and mouse grab/impulse interaction.

## Playpen Demo (`godot/demo/`)

The included playpen simulates **4 multi-material cloths simultaneously (~2,920 vertices)** on CPU:
- **Left**: Armored Crimson Banner (500:1 rigid gold trim + crest stitched to soft silk)
- **Center**: Dual-Layer Multi-Material Canopy (copper-ribbed teal + 500:1 gold-ringed royal cobalt) draping over a draggable metallic sphere
- **Right**: Steel-Framed Linen Sail pinned by its top corners

### Interactive Controls
- **Left-Click & Drag**: grab and pull any cloth vertex in 3D, or drag the metallic sphere underneath the draped canopies
- **Right-Click**: fire a 3D force blast into any cloth to send ripples across stiff-to-soft seams
- **Middle-Click Drag / Scroll / `WASD` / `Q` `E`**: orbit and zoom camera
- **`Space`**: live toggle between **Limba** and **Gradient Descent**
- **`W`**: toggle wind gusts | **`H`**: toggle 500:1 mixed materials vs. 1:1 uniform | **`R`**: reset

## Build & Run

```bash
# 1. Clone godot-cpp (4.5 branch is ABI-compatible with Godot 4.5, 4.6, and 4.7+)
git clone --branch 4.5 --depth 1 https://github.com/godotengine/godot-cpp.git godot/godot-cpp

# 2. Build liblimba_godot into godot/demo/bin/
cmake -S godot -B godot/build -DCMAKE_BUILD_TYPE=Release
cmake --build godot/build -j

# 3. Launch the interactive playpen
godot --path godot/demo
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
    actual_delta = apply_and_clamp(x, step)
```
