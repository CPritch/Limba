# Limba Godot 4 GDExtension

A Godot 4 GDExtension (built against `godot-cpp` 4.5, verified on **Godot 4.8-stable**) exposing:
- **`LimbaOptimizer`** (`RefCounted`): GDScript wrapper around Limba's C API (`setup_from_edges`, `setup_from_triangles`, `setup_from_tets`, `set_pinned`, `begin_step`, `iterate`, `reset_all`, `memory_m` up to `8`).
- **`LimbaTubeManMesh`** (`MeshInstance3D`): 1,568-vertex inflatable ripstop-nylon tube man with live traveling dynamic stiffness (`135×` torso / `75×` arm bending swing, zero matrix re-factorization), internal radial blower pressure, normal aerodynamic drag (0% global velocity damping), live torso-spine arm collision, and interactive grab / air-slap / blower power controls.
- **`LimbaTearBannerMesh`** (`MeshInstance3D`): destructible, sliceable, restorable multi-material banner with dynamic topological seam splitting (zero deleted-triangle holes), `1.8×` heavier / `25:1` stiffer / `2.4×` stronger woven brocade sigil and border trim (tensile-force fracture), and normal aerodynamic drag.
- **`LimbaJellyPitMesh`** (`MeshInstance3D`): 5 jewel-toned volumetric tetrahedral jelly bunnies driven by Stable Neo-Hookean (SNH) hyperelastic FEM (`limba::Optimizer::from_tets`), soft piece-to-piece collision, a clear blown-glass twin-sphere enclosure joined by a long slender glass tube, and 3D volumetric razor slicing.
- **`LimbaThermalBarMesh`** (`MeshInstance3D`): volumetric SNH forged steel ingot with `394×` live modulus swing under induction heating, interactive molten sculpting, and quench-locking of the deformed shape into the rest state (`Dm_inv`).
- **`LimbaSaddleCanopyMesh`** (`MeshInstance3D`): 4-mast prestressed hyperbolic-paraboloid membrane with `6×` stiffer architectural edge cables and two-way metallic sphere impacts.
- **`LimbaTorsionTowelMesh`** (`MeshInstance3D`): hollow woven linen sleeve mounted between motorized opposing rotary clamps that twists past Yoshimura buckling into self-contacting supercoils and can be razor-sliced under peak torsion for elastic snap-back.
- **`LimbaSilkRingMesh`** (`MeshInstance3D`): iridescent emerald charmeuse silk sheet gliding through a 24k gold torus ring with exact torus SDF barrier + hard clearance projection and zero clipping.
- **`LimbaClothMesh`** (`MeshInstance3D`): reusable multi-material implicit cloth node with 8-connected graph preconditioning, sphere/floor projection, and interactive grab/impulse APIs.

## Interactive Physics Showroom (`godot/demo/`)

The sunlit 6-spoke modern gallery runs all **7 live exhibits simultaneously** (6,003 total simulated vertices, **14.6 ms/frame full-60Hz CPU** on an AMD Ryzen AI 9 465, with smart background-bay scheduling keeping live Forward+ Vulkan rendering above 60–115 FPS). All interactions use diegetic glowing plinth buttons, 3D museum plaques with live telemetry, a minimal top station strip, and auto-fading contextual prompts:

1. **01 · Inflatable Tube Man** (center plinth): `135×` traveling stiffness wave + interactive blower power & air slaps.
2. **02 · Sliceable Woven Banners** (`-60°` spoke): Venetian Crimson & Gold Limba Sigil + Midnight Indigo & Silver Crest. Drag to rip around the tougher woven emblem, right-drag to razor-slice cleanly into ribbons, and click `RESTORE` to mend.
3. **03 · Glass Tube Jelly Bunnies** (`-120°` spoke): 5 volumetric SNH jelly bunnies housed in a clear blown-glass twin-sphere vessel joined by a long slender glass tube. Left-drag any bunny to squish it through the glass neck into the smaller sphere, right-drag to slice clean through solid jelly, or click `POP` to toss them around.
4. **04 · Thermal Phase-Change Forge** (`0°` spoke): click `HEAT` to melt the volumetric SNH steel bar `394×` softer in place, left-drag to sculpt the glowing molten bend, and click `QUENCH` to flash-cool and lock your shape solid.
5. **05 · Prestressed Saddle Canopy** (`180°` spoke): 4-mast anticlastic tensioned membrane. Click `LAUNCH` or right-click the canopy to drop chrome and brass spheres, or left-drag to pluck membrane waves.
6. **06 · Sliceable Torsion-Buckling Towel** (`+60°` spoke): motorized bronze clamps wring a hollow linen sleeve past bifurcation into tight supercoils. Right-drag straight through the twisted towel to watch the severed halves whip back.
7. **07 · Emerald Silk Through 24k Gold Ring** (`+120°` spoke): left-drag any corner of the gold-hemmed emerald silk through the tight 24k gold ring or click `PULL` to watch it cinch and bloom onto the plinth.

### Controls (Keyboard / Mouse & Gamepad)
- **`1`–`7` / `[` `]`** or **`LB` / `RB` / D-Pad Left/Right**: smooth camera glide between exhibits
- **`Tab`** or **`Start` / `Back`**: toggle **First-Person Gallery Walk Mode** (`WASD` / Left Stick walk, `Shift` / `L3` brisk walk, mouse / Right Stick look)
- **Left-Click & Drag** or **`RT` (`R2`) / `A`**: grab/sculpt/toss exhibits (D-Pad Up/Down adjusts grab depth), yank banners to rip organically, or press physical glowing plinth buttons
- **Right-Click & Drag** or **`LT` (`L2`) / `X`**: air slap on the Tube Man, aimed sphere drop on the Saddle Canopy, or **Razor Blade Slice** across Banners, Jelly Bunnies, and the Torsion Towel
- **Middle-Drag / `WASD` / `Q` `E` / Scroll** or **Left Stick / D-Pad Up/Down** (Orbit mode): smooth orbit and zoom (Right Stick moves aim reticle in Orbit mode)
- **`Space`** or **`Y`**: context action for the active exhibit (toggle blower / restore banners / pop bunnies / toggle heat / launch sphere / toggle twist / pull silk)
- **`H`** or **`R3`**: stiffness/strain heatmap overlay | **`R`** or **`B`**: reset active exhibit

## Run Prebuilt Release

Download `limba-godot-showroom-<version>.zip` from [Releases](https://github.com/CPritch/Limba/releases) (prebuilt Linux, Windows, and macOS binaries are bundled in `bin/`), unzip, and open `project.godot` in Godot 4.5+ (verified on Godot 4.8-stable), or run:

```bash
godot --path /path/to/limba-godot-showroom
```

<details>
<summary><strong>Building from source</strong></summary>

```bash
# 1. Clone godot-cpp (4.5 branch; verified ABI-compatible with Godot 4.8-stable)
git clone --branch 4.5 --depth 1 https://github.com/godotengine/godot-cpp.git godot/godot-cpp

# 2. Build the GDExtension library into godot/demo/bin/
cmake -S godot -B godot/build -DCMAKE_BUILD_TYPE=Release
cmake --build godot/build -j 8

# 3. Launch the interactive showroom
godot --path godot/demo
```

</details>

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
