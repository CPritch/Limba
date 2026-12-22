extends Node3D

const ShowroomBuilder = preload("res://showroom_builder.gd")

@onready var camera: Camera3D = $Camera3D

# All 7 radial showroom stations
var _stations: Array[Dictionary] = []
var _active_station: int = 0

# Exhibit handles
var _tube_man: LimbaTubeManMesh = null
var _nylon_mat: ShaderMaterial = null
var _fan_rotor: Node3D = null
var _tm_switch_mat: StandardMaterial3D = null
var _tm_plaque_tel: Label = null

var _banners: Array[LimbaTearBannerMesh] = []
var _banner_mats: Array[ShaderMaterial] = []
var _banner_bay_yaw: float = 0.0
var _breeze_mat: StandardMaterial3D = null
var _banner_plaque_tel: Label = null
var _breeze_enabled: bool = true

var _jelly_pit: LimbaJellyPitMesh = null
var _jelly_mat: ShaderMaterial = null
var _field_mat: ShaderMaterial = null
var _jelly_field_btn_mat: StandardMaterial3D = null
var _jelly_plaque_tel: Label = null
var _field_peek_on: bool = false
var _field_peek_mix: float = 0.0

var _thermal_bar: LimbaThermalBarMesh = null
var _thermal_mat: ShaderMaterial = null
var _coil_mat: StandardMaterial3D = null
var _thermal_heat_mat: StandardMaterial3D = null
var _thermal_plaque_tel: Label = null

var _saddle: LimbaSaddleCanopyMesh = null
var _saddle_mat: ShaderMaterial = null
var _saddle_balls: Array[MeshInstance3D] = []
var _saddle_plaque_tel: Label = null

var _towel: LimbaTorsionTowelMesh = null
var _towel_mat: ShaderMaterial = null
var _towel_clamp_l: Node3D = null
var _towel_clamp_r: Node3D = null
var _towel_plinth_h: float = 0.10
var _towel_plaque_tel: Label = null

var _silk: LimbaSilkRingMesh = null
var _silk_mat: ShaderMaterial = null
var _silk_plaque_tel: Label = null

# Secret Jelly Mode easter egg (hidden button behind Exhibit 07)
var _jelly_world_on: bool = false
var _jelly_world_shock: float = 0.0
var _jelly_egg_mat: StandardMaterial3D = null
var _jelly_saved_mats: Dictionary = {}
var _jelly_active_mats: Array[ShaderMaterial] = []
var _jelly_saved_heating: bool = false
var _jelly_saved_breeze: bool = true
var _jelly_saved_pressure: float = 1.0

# Unified diegetic plinth buttons: {pos, cap, base_y, press_anim, hover_amt, prompt, action}
var _plinth_buttons: Array[Dictionary] = []
var _hovered_btn_idx: int = -1

# Camera mode: Smooth Station Orbit vs [Tab] First-Person Gallery Walk
var _fp_mode: bool = false
var _fp_pos: Vector3 = Vector3(0.0, 1.62, 4.6)
var _fp_yaw: float = 0.0
var _fp_pitch: float = -0.06
const FP_EYE_Y: float = 1.62

var _yaw: float = 0.06
var _pitch: float = 0.18
var _dist: float = 5.35
var _target: Vector3 = Vector3(-0.14, 1.24, 0.0)
var _goal_yaw: float = 0.06
var _goal_pitch: float = 0.18
var _goal_dist: float = 5.35
var _goal_target: Vector3 = Vector3(-0.14, 1.24, 0.0)
var _orbiting: bool = false

# Interactive grab & razor-blade slice state
var _grabbed_node: Node = null
var _grab_plane_dist: float = 0.0
var _grab_marker: MeshInstance3D = null

var _slicing: bool = false
var _slice_pending: bool = false
var _slice_prev_ray: Vector3 = Vector3.ZERO
var _slice_latest_ray: Vector3 = Vector3.ZERO
var _slice_prev_screen: Vector2 = Vector2.ZERO
var _slash_segments: Array[Dictionary] = []
var _slash_canvas: Control = null

var _heatmap_on: bool = false
var _heatmap_mix: float = 0.0
var _sim_clock: float = 0.0
var _hud_timer: float = 0.0
var _sim_tick: int = 0
var _active_frame_sim_ms: float = 0.0
var _exhibit_groups: Array[Dictionary] = []
var _plaque_viewports: Array[Dictionary] = []

# Ultra-minimal "show, don't tell" UI: 1 whisper-thin nav strip + auto-fading contextual prompt
var _ui_root: Control = null
var _station_btns: Array[Button] = []
var _btn_walk: Button = null
var _lbl_mini_stats: Label = null
var _prompt_panel: PanelContainer = null
var _lbl_prompt: Label = null
var _prompt_timer: float = 0.0
var _prompt_alpha: float = 0.0
var _crosshair: Control = null

# Plug-and-play Gamepad support (Xbox / DualSense / Steam Deck / Switch Pro)
var _gamepad_mode: bool = false
var _gp_device: int = 0
var _gp_cursor: Vector2 = Vector2(640.0, 360.0)
var _gp_rt_down: bool = false
var _gp_lt_down: bool = false
var _gp_sprint: bool = false

# Mobile Touch & Web Optimization state
var _is_web: bool = false
var _touch_ui_active: bool = false
var _touch_slice_mode: bool = false
var _touch_orbiting: bool = false
var _touches: Dictionary = {} # finger_idx -> Vector2
var _touch_prev_pinch_dist: float = 0.0
var _touch_prev_mid: Vector2 = Vector2.ZERO
var _last_touch_ms: int = -10000
var _touch_bar: HBoxContainer = null
var _btn_touch_mode: Button = null

# Optional screenshot capture (--capture-shot=/path/to/dir) & GPU benchmark (--bench-gpu)
var _capture_dir: String = ""
var _capture_frame: int = 0
var _bench_gpu: bool = false
var _bench_stage: int = 0
var _bench_frame: int = 0
var _bench_prev_us: int = 0
var _bench_ft_ms: Array[float] = []
var _bench_phys_ms: Array[float] = []
var _bench_results: Array[Dictionary] = []

func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--capture-shot="):
			_capture_dir = arg.substr("--capture-shot=".length())
		elif arg == "--bench-gpu":
			_bench_gpu = true
	for arg in OS.get_cmdline_args():
		if arg.begins_with("--capture-shot="):
			_capture_dir = arg.substr("--capture-shot=".length())
		elif arg == "--bench-gpu":
			_bench_gpu = true
	_is_web = OS.has_feature("web")
	_touch_ui_active = DisplayServer.is_touchscreen_available() or OS.has_feature("web_android") or OS.has_feature("web_ios")
	if _bench_gpu and DisplayServer.get_name() != "headless":
		DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)

	ShowroomBuilder.build_gallery_architecture(self)
	if RenderingServer.get_current_rendering_method() == "gl_compatibility":
		var we := get_node_or_null("WorldEnvironment") as WorldEnvironment
		if we != null and we.environment != null:
			we.environment.tonemap_exposure = 0.72
		var sun := get_node_or_null("SunKeyLight") as DirectionalLight3D
		if sun != null:
			sun.light_energy = 0.74

	# --- 01: Central Inflatable Tube Man ---
	var s1 := ShowroomBuilder.build_tube_man_station(self)
	_tube_man = s1["tube_man"]
	_nylon_mat = s1["nylon_mat"]
	_fan_rotor = s1["fan_rotor"]
	_tm_switch_mat = s1["switch_mat"]
	_tm_plaque_tel = s1["plaque_telemetry"]
	_register_plinth_btn(s1["switch_world_pos"], s1["switch_cap"], 0.088, "Click · Toggle Blower Power", _toggle_blower)
	_stations.append({
		"name": "01 Inflatable Tube Man",
		"hint": "Drag nylon to fling · Right-click to slap · Space toggles blower · Tab walks",
		"target": Vector3(-0.14, 1.24, 0.0),
		"yaw": 0.06, "pitch": 0.18, "dist": 5.35,
	})

	# --- 02: Sliceable Woven Banners (-60 deg spoke) ---
	var s2 := ShowroomBuilder.build_banner_station(self)
	_banners = s2["banners"]
	_banner_mats = s2["banner_mats"]
	_banner_bay_yaw = s2["bay_yaw"]
	_breeze_mat = s2["breeze_mat"]
	_banner_plaque_tel = s2["plaque_telemetry"]
	_register_plinth_btn(s2["restore_world_pos"], s2["restore_cap"], 0.086, "Click · Restore Woven Banners", _restore_banners)
	_register_plinth_btn(s2["breeze_world_pos"], s2["breeze_cap"], 0.086, "Click · Toggle Gallery Breeze", _toggle_breeze)
	var x2 := Transform3D(Basis(Vector3.UP, s2["bay_yaw"]), s2["bay_pos"])
	_stations.append({
		"name": "02 Sliceable Woven Banners",
		"hint": "Drag to billow or yank hard to rip · Right-drag to razor-slice",
		"target": x2 * Vector3(-0.32, 1.42, 0.0),
		"yaw": s2["bay_yaw"], "pitch": 0.12, "dist": 5.85,
	})

	# --- 03: Glass Tube Jelly Bunnies (-120 deg spoke) ---
	var s3 := ShowroomBuilder.build_jelly_pit_station(self)
	_jelly_pit = s3["jelly_pit"]
	_jelly_mat = s3["jelly_mat"]
	_field_mat = s3["field_mat"]
	_jelly_plaque_tel = s3["plaque_telemetry"]
	_register_plinth_btn(s3["pop_world_pos"], s3["pop_cap"], 0.086, "Click · Pop Jelly Bunnies", _pop_jelly_bunnies)
	_register_plinth_btn(s3["restore_world_pos"], s3["restore_cap"], 0.086, "Click · Restore 5 Jelly Bunnies", _restore_jelly_pit)
	var x3 := Transform3D(Basis(Vector3.UP, s3["bay_yaw"]), s3["bay_pos"])
	_stations.append({
		"name": "03 Glass Tube Jelly Bunnies",
		"hint": "Drag a jelly bunny through the glass tube into the small sphere · Right-drag slices · Space pops",
		"target": x3 * Vector3(-0.04, 0.88, 0.0),
		"yaw": s3["bay_yaw"] + 0.06, "pitch": 0.16, "dist": 5.35,
	})

	# --- 04: Thermal Phase-Change Forge (0 deg spoke) ---
	var s4 := ShowroomBuilder.build_thermal_forge_station(self)
	_thermal_bar = s4["bar"]
	_thermal_mat = s4["bar_mat"]
	_coil_mat = s4["coil_mat"]
	_thermal_heat_mat = s4["heat_mat"]
	_thermal_plaque_tel = s4["plaque_telemetry"]
	_register_plinth_btn(s4["heat_world_pos"], s4["heat_cap"], 0.086, "Click · Toggle Induction Heat (394× softer)", _toggle_forge_heat)
	_register_plinth_btn(s4["quench_world_pos"], s4["quench_cap"], 0.086, "Click · Quench & Lock Sculpted Steel", _quench_forge)
	_register_plinth_btn(s4["restore_world_pos"], s4["restore_cap"], 0.086, "Click · Reset Straight Steel Ingot", _reset_forge)
	var x4 := Transform3D(Basis(Vector3.UP, s4["bay_yaw"]), s4["bay_pos"])
	_stations.append({
		"name": "04 Thermal Phase-Change Forge",
		"hint": "Space or HEAT melts steel 394× softer · Drag to sculpt · QUENCH locks your shape",
		"target": x4 * Vector3(-0.22, 0.72, 0.05),
		"yaw": s4["bay_yaw"] + 0.16, "pitch": 0.24, "dist": 4.25,
	})

	# --- 05: Prestressed Saddle Canopy (180 deg spoke) ---
	var s5 := ShowroomBuilder.build_saddle_canopy_station(self)
	_saddle = s5["canopy"]
	_saddle_mat = s5["canopy_mat"]
	_saddle_balls = s5["ball_nodes"]
	_saddle_plaque_tel = s5["plaque_telemetry"]
	_register_plinth_btn(s5["launch_world_pos"], s5["launch_cap"], 0.086, "Click · Launch Metallic Sphere", _launch_saddle_ball)
	_register_plinth_btn(s5["clear_world_pos"], s5["clear_cap"], 0.086, "Click · Clear Spheres", _clear_saddle_balls)
	var x5 := Transform3D(Basis(Vector3.UP, s5["bay_yaw"]), s5["bay_pos"])
	_stations.append({
		"name": "05 Prestressed Saddle Canopy",
		"hint": "Right-click canopy or Space to drop spheres · Drag to pluck membrane waves",
		"target": x5 * Vector3(-0.18, 1.24, 0.08),
		"yaw": s5["bay_yaw"] + 0.36, "pitch": 0.28, "dist": 5.65,
	})

	# --- 06: Sliceable Torsion-Buckling Towel (+60 deg spoke) ---
	var s6 := ShowroomBuilder.build_torsion_towel_station(self)
	_towel = s6["towel"]
	_towel_mat = s6["towel_mat"]
	_towel_clamp_l = s6["clamp_left"]
	_towel_clamp_r = s6["clamp_right"]
	_towel_plinth_h = s6["plinth_h"]
	_towel_plaque_tel = s6["plaque_telemetry"]
	_register_plinth_btn(s6["twist_world_pos"], s6["twist_cap"], 0.086, "Click · Twist Towel Past Bifurcation", func(): _towel.set_twist_mode(1))
	_register_plinth_btn(s6["unwind_world_pos"], s6["unwind_cap"], 0.086, "Click · Unwind Towel", func(): _towel.set_twist_mode(-1))
	_register_plinth_btn(s6["restore_world_pos"], s6["restore_cap"], 0.086, "Click · Restore Fresh Towel", _restore_towel)
	var x6 := Transform3D(Basis(Vector3.UP, s6["bay_yaw"]), s6["bay_pos"])
	_stations.append({
		"name": "06 Sliceable Torsion Towel",
		"hint": "Right-drag to slice while supercoiled & watch halves whip back · Space toggles twist",
		"target": x6 * Vector3(-0.22, 1.24, 0.05),
		"yaw": s6["bay_yaw"] + 0.14, "pitch": 0.18, "dist": 4.65,
	})

	# --- 07: Emerald Silk Through 24k Gold Ring (+120 deg spoke) ---
	var s7 := ShowroomBuilder.build_silk_ring_station(self)
	_silk = s7["silk"]
	_silk_mat = s7["silk_mat"]
	_silk_plaque_tel = s7["plaque_telemetry"]
	_jelly_egg_mat = s7["jelly_egg_mat"]
	_register_plinth_btn(s7["pull_world_pos"], s7["pull_cap"], 0.086, "Click · Draw Silk Through Gold Ring", _pull_silk)
	_register_plinth_btn(s7["restore_world_pos"], s7["restore_cap"], 0.086, "Click · Re-Poise Silk Sheet", _reset_silk)
	_register_plinth_btn(s7["jelly_egg_world_pos"], s7["jelly_egg_cap"], 0.086, "Click · Secret Jelly Mode", _toggle_jelly_world)
	var x7 := Transform3D(Basis(Vector3.UP, s7["bay_yaw"]), s7["bay_pos"])
	_stations.append({
		"name": "07 Silk Through 24k Gold Ring",
		"hint": "Drag any silk corner through the 24k gold ring · Space triggers auto-pull",
		"target": x7 * Vector3(-0.08, 1.18, 0.04),
		"yaw": s7["bay_yaw"] + 0.56, "pitch": 0.21, "dist": 4.15,
	})

	# Register all 7 exhibit simulation groups (untyped Node arrays to avoid TypedArray.has() type errors!)
	var banner_nodes: Array[Node] = []
	for b in _banners:
		banner_nodes.append(b)
	_exhibit_groups = [
		{"idx": 0, "pos": Vector3.ZERO, "nodes": [_tube_man]},
		{"idx": 1, "pos": s2["bay_pos"], "nodes": banner_nodes},
		{"idx": 2, "pos": s3["bay_pos"], "nodes": [_jelly_pit]},
		{"idx": 3, "pos": s4["bay_pos"], "nodes": [_thermal_bar]},
		{"idx": 4, "pos": s5["bay_pos"], "nodes": [_saddle]},
		{"idx": 5, "pos": s6["bay_pos"], "nodes": [_towel]},
		{"idx": 6, "pos": s7["bay_pos"], "nodes": [_silk]},
	]
	_plaque_viewports = [
		{"idx": 0, "pos": Vector3.ZERO, "vp": s1["plaque_viewport"]},
		{"idx": 1, "pos": s2["bay_pos"], "vp": s2["plaque_viewport"]},
		{"idx": 2, "pos": s3["bay_pos"], "vp": s3["plaque_viewport"]},
		{"idx": 3, "pos": s4["bay_pos"], "vp": s4["plaque_viewport"]},
		{"idx": 4, "pos": s5["bay_pos"], "vp": s5["plaque_viewport"]},
		{"idx": 5, "pos": s6["bay_pos"], "vp": s6["plaque_viewport"]},
		{"idx": 6, "pos": s7["bay_pos"], "vp": s7["plaque_viewport"]},
	]
	for g in _exhibit_groups:
		for n in g["nodes"]:
			if n != null:
				n.set_physics_process(false)

	_create_grab_marker()
	_build_minimal_hud()
	_apply_camera_immediate()
	_apply_banner_wind()
	_sync_nav_strip()
	_show_contextual_prompt(_stations[0]["hint"], 4.0)

	if DisplayServer.get_name() == "headless":
		_run_headless_self_test()

func _register_plinth_btn(world_pos: Vector3, cap: MeshInstance3D, base_y: float, prompt: String, action: Callable) -> void:
	_plinth_buttons.append({
		"pos": world_pos,
		"cap": cap,
		"base_y": base_y,
		"press_anim": 0.0,
		"hover_amt": 0.0,
		"prompt": prompt,
		"action": action,
	})

func _create_grab_marker() -> void:
	_grab_marker = MeshInstance3D.new()
	var sm := SphereMesh.new()
	sm.radius = 0.048
	sm.height = 0.096
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.16, 0.85, 0.52)
	mat.emission_enabled = true
	mat.emission = Color(0.14, 0.80, 0.48)
	mat.emission_energy_multiplier = 1.4
	_grab_marker.mesh = sm
	_grab_marker.material_override = mat
	_grab_marker.visible = false
	add_child(_grab_marker)

func _make_pill(bg: Color, border: Color, radius: int = 8, px: int = 10, py: int = 5) -> StyleBoxFlat:
	var sb := StyleBoxFlat.new()
	sb.bg_color = bg
	sb.border_color = border
	sb.set_border_width_all(1)
	sb.set_corner_radius_all(radius)
	sb.content_margin_left = px
	sb.content_margin_right = px
	sb.content_margin_top = py
	sb.content_margin_bottom = py
	return sb

func _style_nav_chip(btn: Button, active: bool) -> void:
	var bg := Color(0.84, 0.22, 0.12, 0.90) if active else Color(0.14, 0.14, 0.16, 0.52)
	var fg := Color(0.99, 0.98, 0.96) if active else Color(0.92, 0.90, 0.87, 0.92)
	var bd := Color(0.92, 0.34, 0.22, 0.90) if active else Color(0.55, 0.53, 0.50, 0.32)
	var normal := _make_pill(bg, bd, 14, 9, 4)
	var hover := _make_pill(bg.lightened(0.12), Color(0.95, 0.88, 0.78, 0.65), 14, 9, 4)
	btn.add_theme_stylebox_override("normal", normal)
	btn.add_theme_stylebox_override("hover", hover)
	btn.add_theme_stylebox_override("pressed", hover)
	btn.add_theme_stylebox_override("focus", hover)
	btn.add_theme_color_override("font_color", fg)
	btn.add_theme_color_override("font_hover_color", Color(1, 1, 1))
	btn.add_theme_color_override("font_pressed_color", Color(1, 1, 1))
	btn.add_theme_font_size_override("font_size", 12)
	btn.focus_mode = Control.FOCUS_NONE

func _build_minimal_hud() -> void:
	var layer := CanvasLayer.new()
	layer.name = "MinimalHUD"
	add_child(layer)

	# Full-screen lightweight 2D blade slash overlay
	_slash_canvas = Control.new()
	_slash_canvas.set_anchors_preset(Control.PRESET_FULL_RECT)
	_slash_canvas.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_slash_canvas.draw.connect(_on_draw_slash_overlay)
	layer.add_child(_slash_canvas)

	# Subtle center dot crosshair for [Tab] Walk Mode
	_crosshair = Control.new()
	_crosshair.set_anchors_preset(Control.PRESET_FULL_RECT)
	_crosshair.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_crosshair.visible = false
	_crosshair.draw.connect(_on_draw_crosshair)
	layer.add_child(_crosshair)

	_ui_root = Control.new()
	_ui_root.set_anchors_preset(Control.PRESET_FULL_RECT)
	_ui_root.mouse_filter = Control.MOUSE_FILTER_IGNORE
	layer.add_child(_ui_root)

	# Whisper-thin top-left station strip (HFlowContainer wraps cleanly on narrow portrait phone screens!)
	var strip := HFlowContainer.new()
	strip.set_anchors_preset(Control.PRESET_TOP_WIDE)
	strip.offset_left = 14
	strip.offset_top = 12
	strip.offset_right = -14
	strip.offset_bottom = 120
	strip.mouse_filter = Control.MOUSE_FILTER_IGNORE
	strip.add_theme_constant_override("h_separation", 6 if _touch_ui_active else 5)
	strip.add_theme_constant_override("v_separation", 6)
	_ui_root.add_child(strip)

	for i in range(_stations.size()):
		var b := Button.new()
		b.text = "%d" % (i + 1)
		b.tooltip_text = _stations[i]["name"]
		b.focus_mode = Control.FOCUS_NONE
		if _touch_ui_active:
			b.custom_minimum_size = Vector2(36, 36)
		var idx := i
		b.pressed.connect(func(): _focus_station(idx))
		strip.add_child(b)
		_station_btns.append(b)

	_btn_walk = Button.new()
	_btn_walk.text = "Walk [Tab]"
	_btn_walk.focus_mode = Control.FOCUS_NONE
	_btn_walk.visible = not _touch_ui_active
	_btn_walk.pressed.connect(_toggle_fp_mode)
	strip.add_child(_btn_walk)

	var stats_pill := PanelContainer.new()
	stats_pill.mouse_filter = Control.MOUSE_FILTER_IGNORE
	stats_pill.add_theme_stylebox_override(
		"panel",
		_make_pill(Color(0.12, 0.12, 0.14, 0.44), Color(0.55, 0.53, 0.50, 0.24), 14, 10, 4)
	)
	strip.add_child(stats_pill)

	_lbl_mini_stats = Label.new()
	_lbl_mini_stats.text = "01 Inflatable Tube Man · -- ms"
	_lbl_mini_stats.add_theme_font_size_override("font_size", 13 if _touch_ui_active else 12)
	_lbl_mini_stats.add_theme_color_override("font_color", Color(0.95, 0.93, 0.90, 0.90))
	stats_pill.add_child(_lbl_mini_stats)

	# Mobile / Web thumb-friendly action bar (Grab/Slice toggle, Action, Reset) — hidden on desktop until touch!
	_touch_bar = HBoxContainer.new()
	_touch_bar.set_anchors_preset(Control.PRESET_BOTTOM_RIGHT)
	_touch_bar.offset_left = -290
	_touch_bar.offset_top = -62
	_touch_bar.offset_right = -14
	_touch_bar.offset_bottom = -14
	_touch_bar.alignment = BoxContainer.ALIGNMENT_END
	_touch_bar.add_theme_constant_override("separation", 8)
	_touch_bar.visible = _touch_ui_active
	_ui_root.add_child(_touch_bar)

	_btn_touch_mode = Button.new()
	_btn_touch_mode.text = "Mode: Grab"
	_btn_touch_mode.focus_mode = Control.FOCUS_NONE
	_btn_touch_mode.custom_minimum_size = Vector2(106, 42)
	_btn_touch_mode.pressed.connect(_toggle_touch_slice_mode)
	_touch_bar.add_child(_btn_touch_mode)

	var btn_act := Button.new()
	btn_act.text = "Action"
	btn_act.focus_mode = Control.FOCUS_NONE
	btn_act.custom_minimum_size = Vector2(76, 42)
	btn_act.pressed.connect(_trigger_active_space_action)
	_style_nav_chip(btn_act, false)
	_touch_bar.add_child(btn_act)

	var btn_rst := Button.new()
	btn_rst.text = "Reset"
	btn_rst.focus_mode = Control.FOCUS_NONE
	btn_rst.custom_minimum_size = Vector2(72, 42)
	btn_rst.pressed.connect(func(): _reset_active_exhibit(false))
	_style_nav_chip(btn_rst, false)
	_touch_bar.add_child(btn_rst)

	_sync_touch_mode_btn()

	# Auto-fading bottom-center contextual micro-prompt (only appears when hovering a plinth button or switching bays!)
	var center_box := CenterContainer.new()
	center_box.set_anchors_preset(Control.PRESET_BOTTOM_WIDE)
	center_box.offset_top = -110 if _touch_ui_active else -54
	center_box.offset_bottom = -70 if _touch_ui_active else -16
	center_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_ui_root.add_child(center_box)

	_prompt_panel = PanelContainer.new()
	_prompt_panel.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_prompt_panel.modulate.a = 0.0
	_prompt_panel.add_theme_stylebox_override(
		"panel",
		_make_pill(Color(0.11, 0.115, 0.13, 0.72), Color(0.86, 0.76, 0.60, 0.38), 16, 16, 6)
	)
	center_box.add_child(_prompt_panel)

	_lbl_prompt = Label.new()
	_lbl_prompt.add_theme_font_size_override("font_size", 13)
	_lbl_prompt.add_theme_color_override("font_color", Color(0.96, 0.94, 0.90))
	_prompt_panel.add_child(_lbl_prompt)

func _show_contextual_prompt(text: String, duration: float = 3.2) -> void:
	if _lbl_prompt == null:
		return
	_lbl_prompt.text = text
	_prompt_timer = max(_prompt_timer, duration)

func _sync_nav_strip() -> void:
	for i in range(_station_btns.size()):
		_style_nav_chip(_station_btns[i], not _fp_mode and _active_station == i)
	if _btn_walk != null:
		_btn_walk.text = "Orbit [Tab]" if _fp_mode else "Walk [Tab]"
		_style_nav_chip(_btn_walk, _fp_mode)

func _toggle_touch_slice_mode() -> void:
	_end_left_action()
	_slicing = false
	_slice_pending = false
	_touch_slice_mode = not _touch_slice_mode
	_sync_touch_mode_btn()
	_show_contextual_prompt(
		"Slice / Slap mode · Drag across banners, bunnies, or towel to cut" if _touch_slice_mode else "Grab mode · Drag exhibits to play · Drag background to orbit · Pinch zooms",
		2.6
	)

func _sync_touch_mode_btn() -> void:
	if _btn_touch_mode == null:
		return
	_btn_touch_mode.text = "Mode: Slice" if _touch_slice_mode else "Mode: Grab"
	var bg := Color(0.86, 0.52, 0.12, 0.95) if _touch_slice_mode else Color(0.14, 0.145, 0.16, 0.72)
	var bdr := Color(1.0, 0.80, 0.36, 0.95) if _touch_slice_mode else Color(0.75, 0.73, 0.70, 0.36)
	var s := _make_pill(bg, bdr, 18, 14, 8)
	var sh := _make_pill(bg.lightened(0.10), bdr, 18, 14, 8)
	_btn_touch_mode.add_theme_stylebox_override("normal", s)
	_btn_touch_mode.add_theme_stylebox_override("hover", sh)
	_btn_touch_mode.add_theme_stylebox_override("pressed", sh)
	_btn_touch_mode.add_theme_font_size_override("font_size", 14)
	_btn_touch_mode.add_theme_color_override("font_color", Color(0.98, 0.97, 0.94))

func _enable_touch_ui() -> void:
	_last_touch_ms = Time.get_ticks_msec()
	if not _touch_ui_active:
		_touch_ui_active = true
		if _touch_bar != null: _touch_bar.visible = true
		if _btn_walk != null: _btn_walk.visible = false

func _on_draw_slash_overlay() -> void:
	for seg in _slash_segments:
		var a: Vector2 = seg["a"]
		var b: Vector2 = seg["b"]
		var t: float = clampf(seg["life"] / 0.24, 0.0, 1.0)
		_slash_canvas.draw_line(a, b, Color(0.98, 0.78, 0.34, 0.38 * t), 9.0 * t, true)
		_slash_canvas.draw_line(a, b, Color(1.0, 0.98, 0.92, 0.95 * t), 3.2 * t, true)

func _on_draw_crosshair() -> void:
	var c := (get_viewport().get_visible_rect().size * 0.5) if _fp_mode else _gp_cursor
	var hover := (_hovered_btn_idx >= 0)
	var ring_col := Color(0.98, 0.62, 0.22, 0.95) if hover else (Color(0.98, 0.80, 0.34, 0.95) if _slicing else Color(0.96, 0.94, 0.90, 0.85))
	var rad := 9.0 if hover else (7.5 if (_grabbed_node != null or _slicing) else 6.0)
	_crosshair.draw_arc(c, rad, 0.0, TAU, 24, ring_col, 2.0, true)
	_crosshair.draw_circle(c, 2.2, Color(0.92, 0.24, 0.14, 0.95))

func _rumble(weak: float, strong: float, duration: float) -> void:
	if _gamepad_mode and _gp_device >= 0 and Input.get_connected_joypads().has(_gp_device):
		Input.start_joy_vibration(_gp_device, weak, strong, duration)

func _gp_stick(device: int, ax_x: int, ax_y: int, deadzone: float = 0.16) -> Vector2:
	var raw := Vector2(Input.get_joy_axis(device, ax_x), Input.get_joy_axis(device, ax_y))
	var mag := raw.length()
	if mag <= deadzone:
		return Vector2.ZERO
	var scaled := clampf((mag - deadzone) / (1.0 - deadzone), 0.0, 1.0)
	return (raw / mag) * (scaled * scaled)

func _activate_gamepad(device: int) -> void:
	_gp_device = device
	if not _gamepad_mode:
		_gamepad_mode = true
		var vp_sz := get_viewport().get_visible_rect().size
		_gp_cursor = vp_sz * 0.5
		if _crosshair != null:
			_crosshair.visible = true
			_crosshair.queue_redraw()
		_show_contextual_prompt("Gamepad active · RT/A grab · LT/X slice · LB/RB exhibits · Y action · Start walks", 4.0)

# --- Exhibit Actions ---
func _toggle_blower() -> void:
	if _tube_man == null: return
	_tube_man.blower_enabled = not _tube_man.blower_enabled
	if _tm_switch_mat != null:
		var col := Color(0.14, 0.78, 0.42) if _tube_man.blower_enabled else Color(0.84, 0.18, 0.14)
		_tm_switch_mat.albedo_color = col
		_tm_switch_mat.emission = col

func _restore_banners() -> void:
	_end_left_action()
	for b in _banners: b.reset_banner()

func _toggle_breeze() -> void:
	_breeze_enabled = not _breeze_enabled
	_apply_banner_wind()
	if _breeze_mat != null:
		var col := Color(0.18, 0.66, 0.90) if _breeze_enabled else Color(0.32, 0.34, 0.38)
		_breeze_mat.albedo_color = col
		_breeze_mat.emission = col

func _apply_banner_wind() -> void:
	var bay_fwd := Vector3(sin(_banner_bay_yaw), 0.0, cos(_banner_bay_yaw))
	var bay_right := Vector3(cos(_banner_bay_yaw), 0.0, -sin(_banner_bay_yaw))
	var w := Vector3.ZERO
	if _breeze_enabled:
		w = bay_fwd * (1.85 + 1.15 * sin(_sim_clock * 1.45)) + bay_right * (0.45 * cos(_sim_clock * 0.95))
	for b in _banners: b.wind_force = w

func _pop_jelly_bunnies() -> void:
	if _jelly_pit != null: _jelly_pit.pop_bunnies(6.4)

func _toggle_field_peek() -> void:
	_field_peek_on = not _field_peek_on
	if _jelly_field_btn_mat != null:
		var col := Color(0.24, 0.92, 0.96) if _field_peek_on else Color(0.18, 0.56, 0.64)
		_jelly_field_btn_mat.albedo_color = col
		_jelly_field_btn_mat.emission = col

func _restore_jelly_pit() -> void:
	_end_left_action()
	if _jelly_pit != null: _jelly_pit.reset_pit()

func _toggle_forge_heat() -> void:
	if _thermal_bar == null: return
	_thermal_bar.heating = not _thermal_bar.heating
	if _thermal_heat_mat != null:
		var col := Color(1.0, 0.44, 0.10) if _thermal_bar.heating else Color(0.72, 0.24, 0.08)
		_thermal_heat_mat.albedo_color = col
		_thermal_heat_mat.emission = col

func _quench_forge() -> void:
	if _thermal_bar != null: _thermal_bar.trigger_quench()

func _reset_forge() -> void:
	_end_left_action()
	if _thermal_bar != null: _thermal_bar.reset_bar()

func _launch_saddle_ball() -> void:
	if _saddle != null: _saddle.launch_ball(Vector3.ZERO, false)

func _clear_saddle_balls() -> void:
	if _saddle != null: _saddle.clear_balls()

func _restore_towel() -> void:
	_end_left_action()
	if _towel != null: _towel.reset_towel()

func _pull_silk() -> void:
	if _silk != null: _silk.trigger_pull()

func _reset_silk() -> void:
	_end_left_action()
	if _silk != null: _silk.reset_silk()

func _trigger_active_space_action() -> void:
	match _active_station:
		0: _toggle_blower()
		1: _restore_banners()
		2: _pop_jelly_bunnies()
		3: _toggle_forge_heat()
		4: _launch_saddle_ball()
		5:
			if _towel != null:
				_towel.set_twist_mode(-1 if _towel.get_twist_mode() > 0 else 1)
		6: _pull_silk()

func _reset_active_exhibit(all_exhibits: bool = false) -> void:
	_end_left_action()
	if all_exhibits or _active_station == 0:
		if _tube_man != null: _tube_man.reset_tube_man()
	if all_exhibits or _active_station == 1:
		for b in _banners: b.reset_banner()
	if all_exhibits or _active_station == 2:
		if _jelly_pit != null: _jelly_pit.reset_pit()
	if all_exhibits or _active_station == 3:
		if _thermal_bar != null: _thermal_bar.reset_bar()
	if all_exhibits or _active_station == 4:
		if _saddle != null: _saddle.reset_canopy()
	if all_exhibits or _active_station == 5:
		if _towel != null: _towel.reset_towel()
	if all_exhibits or _active_station == 6:
		if _silk != null: _silk.reset_silk()

# --- Camera Control ---
func _apply_camera_immediate() -> void:
	_yaw = _goal_yaw
	_pitch = _goal_pitch
	_dist = _goal_dist
	_target = _goal_target
	_update_orbit_camera_transform()

func _update_orbit_camera_transform() -> void:
	var dir := Vector3(sin(_yaw) * cos(_pitch), sin(_pitch), cos(_yaw) * cos(_pitch))
	camera.position = _target + dir * _dist
	camera.look_at(_target, Vector3.UP)

func _update_fp_camera_transform() -> void:
	camera.position = _fp_pos
	camera.rotation = Vector3(_fp_pitch, _fp_yaw, 0.0)

func _toggle_fp_mode() -> void:
	_set_fp_mode(not _fp_mode)

func _set_fp_mode(enable: bool) -> void:
	if _fp_mode == enable: return
	_end_left_action()
	_slicing = false
	_orbiting = false
	_fp_mode = enable
	if _fp_mode:
		_fp_pos = _clamp_walk_pos(Vector3(camera.position.x, FP_EYE_Y, camera.position.z))
		var fwd := -camera.global_transform.basis.z
		_fp_yaw = atan2(-fwd.x, -fwd.z)
		_fp_pitch = clamp(asin(clamp(fwd.y, -0.95, 0.95)), -1.15, 1.15)
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED
		if _crosshair != null:
			_crosshair.visible = true
			_crosshair.queue_redraw()
		_update_fp_camera_transform()
		_show_contextual_prompt("WASD walk · Mouse look · Left-drag grab/click · Right-drag slice · Tab exits", 3.5)
	else:
		Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
		if _crosshair != null:
			_crosshair.visible = _gamepad_mode
			if _gamepad_mode:
				_gp_cursor = get_viewport().get_visible_rect().size * 0.5
				_crosshair.queue_redraw()
	_sync_nav_strip()

func _clamp_walk_pos(p: Vector3) -> Vector3:
	var out := Vector3(p.x, FP_EYE_Y, p.z)
	var r := Vector2(out.x, out.z).length()
	if r > 10.2:
		var s := 10.2 / r
		out.x *= s; out.z *= s
	r = Vector2(out.x, out.z).length()
	if r < 1.48:
		var dir := Vector2(out.x, out.z).normalized() if r > 1e-4 else Vector2(0.0, 1.0)
		out.x = dir.x * 1.48; out.z = dir.y * 1.48
	return out

func _focus_station(idx: int) -> void:
	if _stations.is_empty(): return
	if _fp_mode: _set_fp_mode(false)
	_active_station = clampi(idx, 0, _stations.size() - 1)
	var st := _stations[_active_station]
	_goal_target = st["target"]
	_goal_yaw = st["yaw"]
	_goal_pitch = st["pitch"]
	_goal_dist = st["dist"]
	_sync_nav_strip()
	_show_contextual_prompt(st["hint"], 3.6)

func _ray_sphere_hit(ro: Vector3, rd: Vector3, center: Vector3, radius: float) -> float:
	var oc := ro - center
	var b := oc.dot(rd)
	var c := oc.dot(oc) - radius * radius
	var disc := b * b - c
	if disc < 0.0: return -1.0
	var t := -b - sqrt(disc)
	return t if t > 0.0 else -1.0

func _active_pointer_pos(mouse_pos: Vector2) -> Vector2:
	if _fp_mode:
		return get_viewport().get_visible_rect().size * 0.5
	if _gamepad_mode:
		return _gp_cursor
	return mouse_pos

func _find_hovered_plinth_btn(screen_pos: Vector2, hit_radius: float = 0.16) -> int:
	var ro := camera.project_ray_origin(screen_pos)
	var rd := camera.project_ray_normal(screen_pos)
	var best_i := -1
	var best_t := 9.0
	for i in range(_plinth_buttons.size()):
		var t := _ray_sphere_hit(ro, rd, _plinth_buttons[i]["pos"], hit_radius)
		if t > 0.0 and t < best_t:
			best_t = t
			best_i = i
	return best_i

func _process(delta: float) -> void:
	_sim_clock += delta
	_apply_banner_wind()

	# Poll connected gamepad analog sticks, triggers, and D-pad zoom/depth every frame
	var joypads := Input.get_connected_joypads()
	var gp_ls := Vector2.ZERO
	var gp_rs := Vector2.ZERO
	if not joypads.is_empty():
		if not joypads.has(_gp_device):
			_gp_device = joypads[0]
		gp_ls = _gp_stick(_gp_device, JOY_AXIS_LEFT_X, JOY_AXIS_LEFT_Y)
		gp_rs = _gp_stick(_gp_device, JOY_AXIS_RIGHT_X, JOY_AXIS_RIGHT_Y)
		var rt_val := Input.get_joy_axis(_gp_device, JOY_AXIS_TRIGGER_RIGHT)
		var lt_val := Input.get_joy_axis(_gp_device, JOY_AXIS_TRIGGER_LEFT)
		if gp_ls.length_squared() > 0.001 or gp_rs.length_squared() > 0.001 or rt_val > 0.35 or lt_val > 0.35:
			_activate_gamepad(_gp_device)

		# Analog RT (R2) -> Grab / Click Plinth Button with hysteresis
		if rt_val > 0.42 and not _gp_rt_down:
			_gp_rt_down = true
			_try_begin_left_action(_active_pointer_pos(_gp_cursor))
		elif rt_val < 0.22 and _gp_rt_down:
			_gp_rt_down = false
			_end_left_action()

		# Analog LT (L2) -> Right-Click Action / Razor Blade Slice with hysteresis
		if lt_val > 0.42 and not _gp_lt_down:
			_gp_lt_down = true
			_begin_right_action(_active_pointer_pos(_gp_cursor))
		elif lt_val < 0.22 and _gp_lt_down:
			_gp_lt_down = false
			_slicing = false
			_slice_pending = false

		# D-Pad Up/Down: push/pull grab depth while holding an exhibit, or zoom in/out in Orbit mode
		var dpad_y := (1.0 if Input.is_joy_button_pressed(_gp_device, JOY_BUTTON_DPAD_UP) else 0.0) - (1.0 if Input.is_joy_button_pressed(_gp_device, JOY_BUTTON_DPAD_DOWN) else 0.0)
		if absf(dpad_y) > 0.1:
			_activate_gamepad(_gp_device)
			if _grabbed_node != null:
				_grab_plane_dist = clampf(_grab_plane_dist + dpad_y * 2.2 * delta, 1.0, 9.5)
			elif not _fp_mode:
				_goal_dist = clampf(_goal_dist - dpad_y * 3.4 * delta, 1.8, 10.0)

	if _fp_mode:
		var move_speed := 5.6 if (Input.is_key_pressed(KEY_SHIFT) or _gp_sprint) else 3.6
		var move_dir := Vector3.ZERO
		var fwd := Vector3(-sin(_fp_yaw), 0.0, -cos(_fp_yaw))
		var right := Vector3(cos(_fp_yaw), 0.0, -sin(_fp_yaw))
		if Input.is_key_pressed(KEY_W) or Input.is_key_pressed(KEY_UP): move_dir += fwd
		if Input.is_key_pressed(KEY_S) or Input.is_key_pressed(KEY_DOWN): move_dir -= fwd
		if Input.is_key_pressed(KEY_D) or Input.is_key_pressed(KEY_RIGHT): move_dir += right
		if Input.is_key_pressed(KEY_A) or Input.is_key_pressed(KEY_LEFT): move_dir -= right
		if gp_ls.length_squared() > 0.001:
			move_dir += right * gp_ls.x - fwd * gp_ls.y
		if move_dir.length_squared() > 1e-4:
			var step_vec := move_dir.normalized() * minf(move_dir.length(), 1.0)
			_fp_pos = _clamp_walk_pos(_fp_pos + step_vec * move_speed * delta)
		if gp_rs.length_squared() > 0.001:
			var look_dx := gp_rs.x * 2.35 * delta
			var look_dy := gp_rs.y * 1.85 * delta
			_fp_yaw -= look_dx
			_fp_pitch = clamp(_fp_pitch - look_dy, -1.15, 1.15)
		_update_fp_camera_transform()

		var center := get_viewport().get_visible_rect().size * 0.5
		if _grabbed_node != null:
			var ro := camera.project_ray_origin(center)
			var rd := camera.project_ray_normal(center)
			var target := ro + rd * _grab_plane_dist
			target.y = max(target.y, 0.16)
			_grabbed_node.update_grab_target(target)
			_grab_marker.global_position = target
		elif _slicing and gp_rs.length_squared() > 0.001:
			var prev_scr := center - Vector2(gp_rs.x, gp_rs.y) * 28.0
			_perform_slice_step(camera.project_ray_normal(center), prev_scr, center)
	else:
		var rot_speed := 1.45 * delta
		var zoom_speed := 3.2 * delta
		if Input.is_key_pressed(KEY_A) or Input.is_key_pressed(KEY_LEFT): _goal_yaw -= rot_speed
		if Input.is_key_pressed(KEY_D) or Input.is_key_pressed(KEY_RIGHT): _goal_yaw += rot_speed
		if Input.is_key_pressed(KEY_W) or Input.is_key_pressed(KEY_UP): _goal_pitch = clamp(_goal_pitch + rot_speed * 0.75, 0.04, 1.18)
		if Input.is_key_pressed(KEY_S) or Input.is_key_pressed(KEY_DOWN): _goal_pitch = clamp(_goal_pitch - rot_speed * 0.75, 0.04, 1.18)
		if Input.is_key_pressed(KEY_Q): _goal_dist = clamp(_goal_dist - zoom_speed, 1.8, 10.0)
		if Input.is_key_pressed(KEY_E): _goal_dist = clamp(_goal_dist + zoom_speed, 1.8, 10.0)
		if gp_ls.length_squared() > 0.001:
			_goal_yaw += gp_ls.x * 1.85 * delta
			_goal_pitch = clamp(_goal_pitch - gp_ls.y * 1.25 * delta, 0.04, 1.18)

		var k := 1.0 - exp(-10.0 * delta)
		_yaw = lerp_angle(_yaw, _goal_yaw, k)
		_pitch = lerp(_pitch, _goal_pitch, k)
		_dist = lerp(_dist, _goal_dist, k)
		_target = _target.lerp(_goal_target, k)
		_update_orbit_camera_transform()

		# Right stick drives smooth virtual aim cursor in Orbit mode (grab/drag bunnies & slice banners!)
		if _gamepad_mode:
			var vp_sz := get_viewport().get_visible_rect().size
			var prev_cur := _gp_cursor
			if gp_rs.length_squared() > 0.001:
				var cur_speed := 680.0 if _slicing else 540.0
				_gp_cursor.x = clampf(_gp_cursor.x + gp_rs.x * cur_speed * delta, 24.0, vp_sz.x - 24.0)
				_gp_cursor.y = clampf(_gp_cursor.y + gp_rs.y * cur_speed * delta, 24.0, vp_sz.y - 24.0)
				if _crosshair != null:
					_crosshair.queue_redraw()
			if _grabbed_node != null:
				var ro := camera.project_ray_origin(_gp_cursor)
				var rd := camera.project_ray_normal(_gp_cursor)
				var target := ro + rd * _grab_plane_dist
				target.y = max(target.y, 0.16)
				_grabbed_node.update_grab_target(target)
				_grab_marker.global_position = target
			elif _slicing and _gp_cursor.distance_to(prev_cur) > 1.5:
				_perform_slice_step(camera.project_ray_normal(_gp_cursor), prev_cur, _gp_cursor)

	# Hover detection for diegetic plinth buttons (show, don't tell!)
	var ptr := _active_pointer_pos(get_viewport().get_mouse_position())
	var prev_hov := _hovered_btn_idx
	_hovered_btn_idx = -1 if (_grabbed_node != null or _slicing or _orbiting) else _find_hovered_plinth_btn(ptr)
	if _hovered_btn_idx != prev_hov and _crosshair != null and (_fp_mode or _gamepad_mode):
		_crosshair.queue_redraw()

	for i in range(_plinth_buttons.size()):
		var b := _plinth_buttons[i]
		b["press_anim"] = max(0.0, b["press_anim"] - delta * 6.0)
		var target_h := 1.0 if i == _hovered_btn_idx else 0.0
		b["hover_amt"] = lerp(b["hover_amt"], target_h, 1.0 - exp(-14.0 * delta))
		var cap: MeshInstance3D = b["cap"]
		cap.position.y = b["base_y"] + 0.006 * b["hover_amt"] - 0.015 * b["press_anim"]

	# Contextual prompt fades smoothly in when hovering a button or after station switch, then disappears!
	if _hovered_btn_idx >= 0:
		_lbl_prompt.text = _plinth_buttons[_hovered_btn_idx]["prompt"]
		_prompt_alpha = lerp(_prompt_alpha, 1.0, 1.0 - exp(-14.0 * delta))
	else:
		_prompt_timer = max(0.0, _prompt_timer - delta)
		var target_a := 1.0 if _prompt_timer > 0.0 else 0.0
		_prompt_alpha = lerp(_prompt_alpha, target_a, 1.0 - exp(-6.0 * delta))
	if _prompt_panel != null:
		_prompt_panel.modulate.a = _prompt_alpha

	# Sync shared heatmap [H] across all 7 exhibits
	var target_hm := 1.0 if _heatmap_on else 0.0
	_heatmap_mix = lerp(_heatmap_mix, target_hm, 1.0 - exp(-9.0 * delta))
	if _nylon_mat != null: _nylon_mat.set_shader_parameter("heatmap_mix", _heatmap_mix)
	for bm in _banner_mats: bm.set_shader_parameter("heatmap_mix", _heatmap_mix)
	if _jelly_mat != null: _jelly_mat.set_shader_parameter("heatmap_mix", _heatmap_mix)
	if _thermal_mat != null: _thermal_mat.set_shader_parameter("heatmap_mix", _heatmap_mix)
	if _saddle_mat != null: _saddle_mat.set_shader_parameter("heatmap_mix", _heatmap_mix)
	if _towel_mat != null: _towel_mat.set_shader_parameter("heatmap_mix", _heatmap_mix)
	if _silk_mat != null: _silk_mat.set_shader_parameter("heatmap_mix", _heatmap_mix)

	# Exhibit visual animations synced directly to live C++ physics
	if _fan_rotor != null and _tube_man != null:
		var rpm := 22.0 * _tube_man.get_fan_power() if _tube_man.blower_enabled else 1.2
		_fan_rotor.rotation.y += rpm * delta

	var target_fp := 1.0 if _field_peek_on else 0.0
	_field_peek_mix = lerp(_field_peek_mix, target_fp, 1.0 - exp(-8.0 * delta))
	if _field_mat != null and _jelly_pit != null:
		_field_mat.set_shader_parameter("peek_mix", _field_peek_mix)
		var rips := _jelly_pit.get_forcefield_ripples()
		for ri in range(min(rips.size(), 8)):
			_field_mat.set_shader_parameter("ripple_%d" % ri, rips[ri])

	if _coil_mat != null and _thermal_bar != null:
		_coil_mat.emission_energy_multiplier = 2.6 * _thermal_bar.get_temperature()

	if _saddle != null and not _saddle_balls.is_empty():
		var bpos := _saddle.get_ball_positions()
		for bi in range(min(bpos.size(), _saddle_balls.size())):
			var p := bpos[bi]
			if p.y > -10.0:
				_saddle_balls[bi].visible = true
				_saddle_balls[bi].position = p
			else:
				_saddle_balls[bi].visible = false

	if _towel != null and _towel_clamp_l != null and _towel_clamp_r != null:
		var hs := _towel.get_end_half_span()
		var ang := _towel.get_twist_angle()
		_towel_clamp_l.position = Vector3(-hs, _towel_plinth_h + 1.42, 0.0)
		_towel_clamp_r.position = Vector3( hs, _towel_plinth_h + 1.42, 0.0)
		_towel_clamp_l.rotation.x = -ang
		_towel_clamp_r.rotation.x =  ang

	# Decay Jelly World wobble shockwave
	if _jelly_world_on and not _jelly_active_mats.is_empty():
		_jelly_world_shock = maxf(0.0, _jelly_world_shock - delta * 1.25)
		for jm in _jelly_active_mats:
			jm.set_shader_parameter("wobble_shock", _jelly_world_shock)

	# Decay blade slash overlay
	if not _slash_segments.is_empty():
		var kept: Array[Dictionary] = []
		for seg in _slash_segments:
			seg["life"] -= delta
			if seg["life"] > 0.0: kept.append(seg)
		_slash_segments = kept
		_slash_canvas.queue_redraw()

	# Update live museum plaques & whisper stats (5 Hz desktop, 2 Hz on Web to keep WebGL2 fast)
	_hud_timer += delta
	if _hud_timer >= (0.50 if _is_web else 0.20):
		_hud_timer = 0.0
		_update_live_plaques()

	if not _capture_dir.is_empty():
		_step_screenshot_capture()
	elif _bench_gpu:
		_step_gpu_benchmark()

func _update_live_plaques() -> void:
	var tm_ms := _tube_man.get_last_step_ms() if _tube_man else 0.0
	var bn_ms := 0.0
	var bn_v := 0
	var bn_c := 0
	for b in _banners:
		bn_ms += b.get_last_step_ms(); bn_v += b.get_num_vertices(); bn_c += b.get_cut_count()
	var jp_ms := _jelly_pit.get_last_step_ms() if _jelly_pit else 0.0
	var tf_ms := _thermal_bar.get_last_step_ms() if _thermal_bar else 0.0
	var sc_ms := _saddle.get_last_step_ms() if _saddle else 0.0
	var tw_ms := _towel.get_last_step_ms() if _towel else 0.0
	var sr_ms := _silk.get_last_step_ms() if _silk else 0.0
	var total_ms := tm_ms + bn_ms + jp_ms + tf_ms + sc_ms + tw_ms + sr_ms

	if _lbl_mini_stats != null:
		var title: String = "Gallery Walk" if _fp_mode else str(_stations[_active_station]["name"])
		_lbl_mini_stats.text = "%s  ·  %.1f ms  ·  %d FPS" % [title, _active_frame_sim_ms, Engine.get_frames_per_second()]

	if _tm_plaque_tel and _tube_man:
		_tm_plaque_tel.text = "LIVE · %d verts · %s · %.2f ms" % [
			_tube_man.get_num_vertices(), "BLOWER ON" if _tube_man.blower_enabled else "BLOWER CUT", tm_ms
		]
	if _banner_plaque_tel:
		_banner_plaque_tel.text = "LIVE · %d verts · %d cuts · %.2f ms" % [bn_v, bn_c, bn_ms]
	if _jelly_plaque_tel and _jelly_pit:
		_jelly_plaque_tel.text = "LIVE · %d tets · %d pieces · %.2f ms" % [
			_jelly_pit.get_num_tets(), _jelly_pit.get_num_pieces(), jp_ms
		]
	if _thermal_plaque_tel and _thermal_bar:
		_thermal_plaque_tel.text = "LIVE · %d tets · %.0f× swing · %.2f ms" % [
			_thermal_bar.get_num_tets(), _thermal_bar.get_modulus_ratio(), tf_ms
		]
	if _saddle_plaque_tel and _saddle:
		_saddle_plaque_tel.text = "LIVE · %d verts · %d spheres · %.2f ms" % [
			_saddle.get_num_vertices(), _saddle.get_active_ball_count(), sc_ms
		]
	if _towel_plaque_tel and _towel:
		_towel_plaque_tel.text = "LIVE · %.1f turns · %d cuts · %.2f ms" % [
			_towel.get_twist_angle() / PI, _towel.get_cut_count(), tw_ms
		]
	if _silk_plaque_tel and _silk:
		_silk_plaque_tel.text = "LIVE · %d verts · %s · %.2f ms" % [
			_silk.get_num_vertices(), "DRAWING" if _silk.is_pulling() else "FREE", sr_ms
		]

	# Refresh ONLY visible / active plaque SubViewports (avoids 7 full 840x600 2D passes every frame!)
	var cam_pos := camera.global_position
	var cam_fwd := -camera.global_transform.basis.z
	for pv in _plaque_viewports:
		var vp: SubViewport = pv["vp"]
		if vp == null: continue
		var idx: int = pv["idx"]
		var to_p: Vector3 = pv["pos"] - cam_pos
		var visible_p := (idx == _active_station and not _fp_mode) or (not _is_web and to_p.length() < 9.5 and to_p.normalized().dot(cam_fwd) > 0.20)
		if visible_p:
			vp.render_target_update_mode = SubViewport.UPDATE_ONCE

func _physics_process(delta: float) -> void:
	if DisplayServer.get_name() == "headless":
		return
	_sim_tick += 1
	var cam_pos := camera.global_position
	var cam_fwd := -camera.global_transform.basis.z

	# 1. Execute at most ONE coalesced razor-blade slice sweep per physics tick,
	#    culled strictly to sliceable exhibits in front of the camera (eliminates mouse-polling rebuild spikes!).
	var sliced_idx := -1
	if _slice_pending:
		_slice_pending = false
		if _slice_latest_ray.cross(_slice_prev_ray).length_squared() >= 1e-7:
			var mid_ray := (_slice_prev_ray + _slice_latest_ray).normalized()
			# Banners (idx 1)
			var to_b: Vector3 = _exhibit_groups[1]["pos"] - cam_pos
			if to_b.length() < 11.5 and to_b.normalized().dot(mid_ray) > 0.55:
				for b in _banners:
					if b.slice_by_screen_sweep(cam_pos, _slice_prev_ray, _slice_latest_ray, 11.0) > 0:
						sliced_idx = 1
			# Glass Tube Jelly Bunnies (idx 2)
			var to_j: Vector3 = _exhibit_groups[2]["pos"] - cam_pos
			if _jelly_pit != null and to_j.length() < 11.5 and to_j.normalized().dot(mid_ray) > 0.55:
				if _jelly_pit.slice_by_screen_sweep(cam_pos, _slice_prev_ray, _slice_latest_ray, 11.0) > 0:
					sliced_idx = 2
			# Torsion Towel (idx 5)
			var to_t: Vector3 = _exhibit_groups[5]["pos"] - cam_pos
			if _towel != null and to_t.length() < 11.5 and to_t.normalized().dot(mid_ray) > 0.55:
				if _towel.slice_by_screen_sweep(cam_pos, _slice_prev_ray, _slice_latest_ray, 11.0) > 0:
					sliced_idx = 5
			if sliced_idx >= 0:
				_rumble(0.42, 0.18, 0.07)
			_slice_prev_ray = _slice_latest_ray

	# 2. Smart stepping:
	#    - On Web/Mobile (single-threaded WASM): warm up all 7 exhibits for 12 ticks so background bays
	#      rest in natural poses, then step ONLY the active/grabbed/sliced exhibit at full 60 Hz!
	#    - On Desktop: active, grabbed, sliced, or in-view bays run at 60 Hz; behind-camera bays idle at 15 Hz.
	var frame_ms := 0.0
	for g in _exhibit_groups:
		var idx: int = g["idx"]
		var bay_pos: Vector3 = g["pos"]
		var to_bay := bay_pos - cam_pos
		var d := to_bay.length()
		var in_view := (d < 9.0 and to_bay.normalized().dot(cam_fwd) > 0.30)
		var is_active := (idx == _active_station and not _fp_mode)
		var nodes_arr: Array = g["nodes"]
		var has_grab := false
		if _grabbed_node != null:
			for n in nodes_arr:
				if n == _grabbed_node:
					has_grab = true
					break
		var should_step := false
		if _is_web:
			should_step = (_sim_tick <= 12) or is_active or (_fp_mode and in_view) or has_grab or (idx == sliced_idx)
		else:
			var run_full: bool = is_active or in_view or has_grab or (idx == sliced_idx)
			should_step = run_full or ((_sim_tick + idx) % 4 == 0)
		if should_step:
			for n in g["nodes"]:
				if n != null:
					n.step_simulation(delta)
					frame_ms += n.get_last_step_ms()
	_active_frame_sim_ms = lerp(_active_frame_sim_ms, frame_ms, 0.25) if _active_frame_sim_ms > 0.0 else frame_ms

func _step_gpu_benchmark() -> void:
	# 8 stages: Stations 0..6 + Stage 7 (actively slicing Banners while Tube Man is in view!)
	const WARMUP := 25
	const SAMPLES := 90
	var now_us := Time.get_ticks_usec()
	if _bench_frame == 0:
		_bench_ft_ms.clear()
		_bench_phys_ms.clear()
		if _bench_stage < 7:
			_focus_station(_bench_stage)
			_apply_camera_immediate()
			if _bench_stage == 3 and not _thermal_bar.heating:
				_toggle_forge_heat()
			elif _bench_stage == 4:
				_launch_saddle_ball()
		else:
			# Worst-case stress sightline: looking across Tube Man straight at Banners while razor-slicing!
			_focus_station(1)
			var x2 := Transform3D(Basis(Vector3.UP, _banner_bay_yaw), _exhibit_groups[1]["pos"])
			_goal_target = x2 * Vector3(-0.35, 1.38, 0.0)
			_goal_yaw = _banner_bay_yaw + 0.12
			_goal_pitch = 0.14
			_goal_dist = 6.2
			_apply_camera_immediate()
			_restore_banners()
		_bench_prev_us = now_us
		_bench_frame = 1
		return

	# Simulate active mouse slicing sweeps during Stage 7
	if _bench_stage == 7 and _bench_frame >= WARMUP:
		var t := float(_bench_frame - WARMUP) / float(SAMPLES)
		var vp_sz := get_viewport().get_visible_rect().size
		var p_a := Vector2(vp_sz.x * (0.30 + 0.40 * fmod(t * 3.0, 1.0)), vp_sz.y * (0.32 + 0.36 * t))
		var p_b := p_a + Vector2(36.0, 12.0)
		if not _slicing:
			_slicing = true
			_slice_prev_ray = camera.project_ray_normal(p_a)
		_perform_slice_step(camera.project_ray_normal(p_b), p_a, p_b)

	var dt_ms := float(now_us - _bench_prev_us) / 1000.0
	_bench_prev_us = now_us
	if _bench_frame > WARMUP:
		_bench_ft_ms.append(dt_ms)
		_bench_phys_ms.append(_active_frame_sim_ms)
	_bench_frame += 1

	if _bench_frame > WARMUP + SAMPLES:
		_slicing = false
		_slice_pending = false
		_bench_ft_ms.sort()
		_bench_phys_ms.sort()
		var n := _bench_ft_ms.size()
		var med_ft: float = _bench_ft_ms[n / 2]
		var p95_ft: float = _bench_ft_ms[int(n * 0.95)]
		var med_ph: float = _bench_phys_ms[n / 2]
		var sum_ft := 0.0
		for v in _bench_ft_ms: sum_ft += v
		var avg_fps := 1000.0 / maxf(sum_ft / float(n), 0.001)
		var label: String = str(_stations[_bench_stage]["name"]) if _bench_stage < 7 else "08 Active Banner Slice + TubeMan"
		print("BENCH_ROW|%s|%.1f|%.2f|%.2f|%.2f" % [label, avg_fps, med_ft, p95_ft, med_ph])
		_bench_stage += 1
		_bench_frame = 0
		if _bench_stage >= 8:
			print("BENCH_DONE")
			get_tree().quit(0)

func _step_screenshot_capture() -> void:
	_capture_frame += 1
	if _capture_frame == 50:
		get_viewport().get_texture().get_image().save_png(_capture_dir.path_join("shot_01_rotunda_clean_ui.png"))
		_focus_station(2) # 03 Glass Tube Jelly Bunnies
		_apply_camera_immediate()
	elif _capture_frame == 95:
		get_viewport().get_texture().get_image().save_png(_capture_dir.path_join("shot_03_glass_bunnies.png"))
		# Smoothly grab the top purple bunny & squeeze it halfway down the long slender glass tube!
		var b_node := _jelly_pit
		var p_top := b_node.get_vertex_world_position(b_node.get_num_vertices() - 25)
		var cam_p := camera.global_position
		var idx := b_node.grab_nearest_vertex(cam_p, (p_top - cam_p).normalized(), 0.75)
		if idx >= 0:
			_grabbed_node = b_node
			b_node.update_grab_target(b_node.to_global(Vector3(-0.60, 0.84, 0.0)))
	elif _capture_frame > 95 and _capture_frame < 175 and _grabbed_node == _jelly_pit:
		var t := float(_capture_frame - 95) / 80.0
		var gx := lerpf(-0.60, 0.45, t)
		_jelly_pit.update_grab_target(_jelly_pit.to_global(Vector3(gx, 0.84, 0.0)))
	elif _capture_frame == 175:
		get_viewport().get_texture().get_image().save_png(_capture_dir.path_join("shot_03_glass_bunnies_squeeze.png"))
		_end_left_action()
		get_tree().quit(0)

func _unhandled_input(event: InputEvent) -> void:
	# --- Mobile Multi-Touch (1-finger grab/slice/orbit + 2-finger pinch-zoom & orbit) ---
	if event is InputEventScreenTouch:
		var st := event as InputEventScreenTouch
		_enable_touch_ui()
		if st.pressed:
			_touches[st.index] = st.position
			if _touches.size() == 1:
				_touch_orbiting = false
				if _touch_slice_mode:
					# Check plinth buttons first even in slice mode so buttons always stay tappable!
					var b_idx := _find_hovered_plinth_btn(st.position, 0.24)
					if b_idx >= 0:
						_plinth_buttons[b_idx]["press_anim"] = 1.0
						_plinth_buttons[b_idx]["action"].call()
					else:
						_begin_right_action(st.position)
				else:
					var hit := _try_begin_left_action(st.position, 0.24, 0.44)
					if not hit:
						_touch_orbiting = true
			elif _touches.size() == 2:
				# 2nd finger landed -> smoothly switch to 2-finger pinch-to-zoom & orbit!
				_end_left_action()
				_slicing = false
				_slice_pending = false
				_touch_orbiting = false
				var pts := _touches.values()
				_touch_prev_pinch_dist = maxf(pts[0].distance_to(pts[1]), 1.0)
				_touch_prev_mid = (pts[0] + pts[1]) * 0.5
		else:
			_touches.erase(st.index)
			if _touches.is_empty():
				_end_left_action()
				_slicing = false
				_slice_pending = false
				_touch_orbiting = false
		return

	if event is InputEventScreenDrag:
		var sd := event as InputEventScreenDrag
		_enable_touch_ui()
		_touches[sd.index] = sd.position
		if _touches.size() >= 2:
			var pts := _touches.values()
			var cur_dist := maxf(pts[0].distance_to(pts[1]), 1.0)
			var cur_mid: Vector2 = (pts[0] + pts[1]) * 0.5
			if _touch_prev_pinch_dist > 1.0:
				var ratio := _touch_prev_pinch_dist / cur_dist
				_goal_dist = clampf(_goal_dist * ratio, 1.8, 10.0)
			var dmid := cur_mid - _touch_prev_mid
			_goal_yaw -= dmid.x * 0.0055
			_goal_pitch = clamp(_goal_pitch + dmid.y * 0.0048, 0.04, 1.18)
			_touch_prev_pinch_dist = cur_dist
			_touch_prev_mid = cur_mid
		elif _touches.size() == 1:
			if _grabbed_node != null:
				var ro := camera.project_ray_origin(sd.position)
				var rd := camera.project_ray_normal(sd.position)
				var target := ro + rd * _grab_plane_dist
				target.y = max(target.y, 0.16)
				_grabbed_node.update_grab_target(target)
				_grab_marker.global_position = target
			elif _slicing:
				_perform_slice_step(camera.project_ray_normal(sd.position), _slice_prev_screen, sd.position)
				_slice_prev_screen = sd.position
			elif _touch_orbiting:
				_goal_yaw -= sd.relative.x * 0.0068
				_goal_pitch = clamp(_goal_pitch + sd.relative.y * 0.0058, 0.04, 1.18)
		return

	# Ignore Godot's emulated mouse-from-touch events so touch never double-fires!
	if (event is InputEventMouseButton or event is InputEventMouseMotion) and (Time.get_ticks_msec() - _last_touch_ms < 600):
		return

	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if not _fp_mode:
			if mb.button_index == MOUSE_BUTTON_WHEEL_UP: _goal_dist = clamp(_goal_dist - 0.38, 1.8, 10.0)
			elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN: _goal_dist = clamp(_goal_dist + 0.38, 1.8, 10.0)
			elif mb.button_index == MOUSE_BUTTON_MIDDLE: _orbiting = mb.pressed

		if mb.button_index == MOUSE_BUTTON_LEFT:
			if mb.pressed: _try_begin_left_action(_active_pointer_pos(mb.position))
			else: _end_left_action()
		elif mb.button_index == MOUSE_BUTTON_RIGHT:
			if mb.pressed: _begin_right_action(_active_pointer_pos(mb.position))
			else:
				_slicing = false
				_slice_pending = false

	elif event is InputEventMouseMotion:
		var mm := event as InputEventMouseMotion
		if _gamepad_mode and mm.relative.length_squared() > 9.0:
			_gamepad_mode = false
			if _crosshair != null and not _fp_mode:
				_crosshair.visible = false
		if _fp_mode:
			_fp_yaw -= mm.relative.x * 0.0028
			_fp_pitch = clamp(_fp_pitch - mm.relative.y * 0.0026, -1.15, 1.15)
			_update_fp_camera_transform()
			if _slicing:
				var center := get_viewport().get_visible_rect().size * 0.5
				_perform_slice_step(camera.project_ray_normal(center), center - mm.relative * 0.8, center)
		else:
			if _orbiting:
				_goal_yaw -= mm.relative.x * 0.0065
				_goal_pitch = clamp(_goal_pitch + mm.relative.y * 0.0055, 0.04, 1.18)
			elif _grabbed_node != null:
				var ro := camera.project_ray_origin(mm.position)
				var rd := camera.project_ray_normal(mm.position)
				var target := ro + rd * _grab_plane_dist
				target.y = max(target.y, 0.16)
				_grabbed_node.update_grab_target(target)
				_grab_marker.global_position = target
			elif _slicing:
				_perform_slice_step(camera.project_ray_normal(mm.position), _slice_prev_screen, mm.position)
				_slice_prev_screen = mm.position

	elif event is InputEventJoypadButton:
		var jb := event as InputEventJoypadButton
		_activate_gamepad(jb.device)
		match jb.button_index:
			JOY_BUTTON_A:
				if jb.pressed: _try_begin_left_action(_active_pointer_pos(_gp_cursor))
				else: _end_left_action()
			JOY_BUTTON_X:
				if jb.pressed: _begin_right_action(_active_pointer_pos(_gp_cursor))
				else:
					_slicing = false
					_slice_pending = false
			JOY_BUTTON_Y:
				if jb.pressed:
					_trigger_active_space_action()
					_rumble(0.25, 0.10, 0.05)
			JOY_BUTTON_B:
				if jb.pressed:
					_reset_active_exhibit(false)
					_rumble(0.30, 0.12, 0.06)
			JOY_BUTTON_LEFT_SHOULDER, JOY_BUTTON_DPAD_LEFT:
				if jb.pressed: _focus_station((_active_station - 1 + _stations.size()) % _stations.size())
			JOY_BUTTON_RIGHT_SHOULDER, JOY_BUTTON_DPAD_RIGHT:
				if jb.pressed: _focus_station((_active_station + 1) % _stations.size())
			JOY_BUTTON_START, JOY_BUTTON_BACK:
				if jb.pressed: _toggle_fp_mode()
			JOY_BUTTON_LEFT_STICK:
				_gp_sprint = jb.pressed
			JOY_BUTTON_RIGHT_STICK:
				if jb.pressed:
					_heatmap_on = not _heatmap_on
					_show_contextual_prompt("Stiffness / Strain Heatmap: ON" if _heatmap_on else "Heatmap: OFF", 1.8)
		if _crosshair != null and _crosshair.visible:
			_crosshair.queue_redraw()

	elif event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_TAB:
				_toggle_fp_mode()
				get_viewport().set_input_as_handled()
			KEY_ESCAPE:
				if _fp_mode:
					_set_fp_mode(false)
					get_viewport().set_input_as_handled()
			KEY_SPACE:
				_trigger_active_space_action()
				get_viewport().set_input_as_handled()
			KEY_H:
				_heatmap_on = not _heatmap_on
				_show_contextual_prompt("Stiffness / Strain Heatmap: ON" if _heatmap_on else "Heatmap: OFF", 1.8)
			KEY_G:
				_toggle_field_peek()
			KEY_U:
				if _ui_root != null: _ui_root.visible = not _ui_root.visible
			KEY_R:
				_reset_active_exhibit(Input.is_key_pressed(KEY_SHIFT))
			KEY_1: _focus_station(0)
			KEY_2: _focus_station(1)
			KEY_3: _focus_station(2)
			KEY_4: _focus_station(3)
			KEY_5: _focus_station(4)
			KEY_6: _focus_station(5)
			KEY_7: _focus_station(6)
			KEY_BRACKETLEFT: _focus_station((_active_station - 1 + _stations.size()) % _stations.size())
			KEY_BRACKETRIGHT: _focus_station((_active_station + 1) % _stations.size())

func _try_begin_left_action(screen_pos: Vector2, btn_radius: float = 0.16, pick_radius: float = 0.34) -> bool:
	# 1. Check all diegetic plinth buttons first
	var b_idx := _find_hovered_plinth_btn(screen_pos, btn_radius)
	if b_idx >= 0:
		_plinth_buttons[b_idx]["press_anim"] = 1.0
		_plinth_buttons[b_idx]["action"].call()
		_rumble(0.30, 0.10, 0.05)
		return true

	# 2. Otherwise grab closest vertex across all 7 exhibits
	var ro := camera.project_ray_origin(screen_pos)
	var rd := camera.project_ray_normal(screen_pos)
	var candidates: Array[Node] = []
	if _tube_man: candidates.append(_tube_man)
	for b in _banners: candidates.append(b)
	if _jelly_pit: candidates.append(_jelly_pit)
	if _thermal_bar: candidates.append(_thermal_bar)
	if _saddle: candidates.append(_saddle)
	if _towel: candidates.append(_towel)
	if _silk: candidates.append(_silk)

	var best_node: Node = null
	var best_wp := Vector3.ZERO
	var best_dist := 1e9
	for node in candidates:
		var idx: int = node.grab_nearest_vertex(ro, rd, pick_radius)
		if idx >= 0:
			var wp: Vector3 = node.get_vertex_world_position(idx)
			var d := (wp - ro).length()
			if d < best_dist:
				if best_node != null: best_node.release_grab()
				best_dist = d
				best_node = node
				best_wp = wp
			else:
				node.release_grab()

	if best_node != null:
		_grabbed_node = best_node
		_grab_plane_dist = best_dist
		_grab_marker.global_position = best_wp
		_grab_marker.visible = true
		_prompt_timer = 0.0 # Immediately quiet down prompts once user interacts!
		_rumble(0.22, 0.08, 0.04)
		return true
	return false

func _end_left_action() -> void:
	if _grabbed_node != null:
		_grabbed_node.release_grab()
		_grabbed_node = null
	if _grab_marker != null: _grab_marker.visible = false

func _begin_right_action(screen_pos: Vector2) -> void:
	var ro := camera.project_ray_origin(screen_pos)
	var rd := camera.project_ray_normal(screen_pos)

	# 1. Tube Man air slap
	if _tube_man != null:
		var idx := _tube_man.grab_nearest_vertex(ro, rd, 0.45)
		if idx >= 0:
			var wp := _tube_man.get_vertex_world_position(idx)
			_tube_man.release_grab()
			if (wp - ro).length() < 8.5:
				_tube_man.apply_world_impulse(wp, rd * 7.5 + Vector3(0.0, 1.2, 0.0), 0.45)
				return

	# 2. Saddle Canopy aimed metallic sphere drop
	if _saddle != null:
		var idx := _saddle.grab_nearest_vertex(ro, rd, 0.48)
		if idx >= 0:
			var wp := _saddle.get_vertex_world_position(idx)
			_saddle.release_grab()
			if (wp - ro).length() < 9.0:
				_saddle.launch_ball(wp, true)
				return

	# 3. Razor Blade Slice sweep across Banners, Jelly Bunnies, and Torsion Towel!
	_slicing = true
	_slice_pending = false
	_slice_prev_ray = rd
	_slice_latest_ray = rd
	_slice_prev_screen = screen_pos

func _perform_slice_step(cur_ray: Vector3, scr_a: Vector2, scr_b: Vector2) -> void:
	# Queue ray for coalesced 1x-per-physics-tick execution; draw crisp blade trail immediately!
	_slice_latest_ray = cur_ray
	_slice_pending = true
	if scr_a.distance_to(scr_b) > 2.0:
		_slash_segments.append({"a": scr_a, "b": scr_b, "life": 0.24})
		_slash_canvas.queue_redraw()

func _collect_meshes(node: Node, out: Array[MeshInstance3D]) -> void:
	if node is MeshInstance3D:
		out.append(node)
	for child in node.get_children():
		_collect_meshes(child, out)

func _toggle_jelly_world() -> void:
	if not _jelly_world_on:
		_jelly_world_on = true
		_jelly_world_shock = 1.0
		_jelly_saved_mats.clear()
		_jelly_active_mats.clear()

		var jelly_shader := load("res://shaders/jelly_world.gdshader")
		var palette: Array[Color] = [
			Color(0.95, 0.20, 0.54), # Raspberry Jelly
			Color(0.16, 0.86, 0.44), # Lime Jelly
			Color(0.98, 0.56, 0.12), # Tangerine Jelly
			Color(0.20, 0.64, 0.98), # Blue Raspberry Jelly
			Color(0.68, 0.26, 0.96), # Grape Jelly
			Color(0.96, 0.82, 0.14), # Lemon Jelly
		]

		# Keep plinth button caps, grab marker, glass vessel, jelly bunnies, and plaque screens untouched
		var skip_nodes: Dictionary = {}
		if _grab_marker != null: skip_nodes[_grab_marker.get_instance_id()] = true
		if _jelly_pit != null: skip_nodes[_jelly_pit.get_instance_id()] = true
		for btn in _plinth_buttons:
			if btn["cap"] != null:
				skip_nodes[btn["cap"].get_instance_id()] = true

		var sim_ids: Dictionary = {}
		for node in [_tube_man, _thermal_bar, _saddle, _towel, _silk]:
			if node != null: sim_ids[node.get_instance_id()] = true
		for b in _banners:
			if b != null: sim_ids[b.get_instance_id()] = true

		var all_meshes: Array[MeshInstance3D] = []
		_collect_meshes(self, all_meshes)
		var idx := 0
		for mi in all_meshes:
			var iid := mi.get_instance_id()
			if skip_nodes.has(iid):
				continue
			if mi.name == "GlassTwinSphereVessel":
				continue
			# Preserve SubViewport museum plaque faces so telemetry remains legible
			if mi.material_override is StandardMaterial3D:
				var sm := mi.material_override as StandardMaterial3D
				if sm.albedo_texture != null:
					continue
			_jelly_saved_mats[mi] = mi.material_override
			var jm := ShaderMaterial.new()
			jm.shader = jelly_shader
			var col := palette[idx % palette.size()]
			jm.set_shader_parameter("jelly_color", col)
			var no_wobble := sim_ids.has(iid) or mi.name == "GalleryFloor"
			jm.set_shader_parameter("wobble_amp", 0.0 if no_wobble else 0.028)
			jm.set_shader_parameter("wobble_shock", 1.0)
			jm.set_shader_parameter("phase_offset", float(idx) * 0.73)
			mi.material_override = jm
			_jelly_active_mats.append(jm)
			idx += 1

		# Soften and bounce live physics exhibits into jelly mode
		_jelly_saved_heating = _thermal_bar.heating if _thermal_bar != null else false
		_jelly_saved_breeze = _breeze_enabled
		_jelly_saved_pressure = _tube_man.pressure_scale if _tube_man != null else 1.0

		if _thermal_bar != null:
			_thermal_bar.heating = true
		if _jelly_pit != null:
			_jelly_pit.pop_bunnies(6.5)
		if _saddle != null:
			_saddle.launch_ball(Vector3(0.0, 2.2, 0.0), false)
		if _tube_man != null:
			_tube_man.pressure_scale = 0.78
			_tube_man.apply_world_impulse(_tube_man.to_global(Vector3(0.0, 1.35, 0.0)), Vector3(2.8, 2.2, 1.4), 0.75)
		_breeze_enabled = true
		_apply_banner_wind()

		if _jelly_egg_mat != null:
			_jelly_egg_mat.albedo_color = Color(0.18, 0.94, 0.48)
			_jelly_egg_mat.emission = Color(0.18, 0.94, 0.48)
			_jelly_egg_mat.emission_energy_multiplier = 1.4

		_show_contextual_prompt("JELLY MODE ACTIVATED! Everything is jelly! Press again to restore.", 4.0)
	else:
		_jelly_world_on = false
		_jelly_world_shock = 0.0
		for mi in _jelly_saved_mats.keys():
			if is_instance_valid(mi):
				mi.material_override = _jelly_saved_mats[mi]
		_jelly_saved_mats.clear()
		_jelly_active_mats.clear()

		if _thermal_bar != null:
			_thermal_bar.heating = _jelly_saved_heating
			if not _jelly_saved_heating:
				_thermal_bar.reset_bar()
		if _tube_man != null:
			_tube_man.pressure_scale = _jelly_saved_pressure
		_breeze_enabled = _jelly_saved_breeze
		_apply_banner_wind()

		if _jelly_egg_mat != null:
			_jelly_egg_mat.albedo_color = Color(0.96, 0.22, 0.66)
			_jelly_egg_mat.emission = Color(0.96, 0.22, 0.66)
			_jelly_egg_mat.emission_energy_multiplier = 0.75

		_show_contextual_prompt("Jelly Mode off · Gallery restored to normal", 2.5)

func _run_headless_self_test() -> void:
	# 1. Core LimbaOptimizer API check (edges, tets, memory_m=8, set_pinned)
	var opt := LimbaOptimizer.new()
	opt.memory_m = 8
	assert(opt.memory_m == 8, "memory_m=8 failed")
	opt.max_step = 0.5
	var edges := PackedInt32Array()
	for i in range(9): edges.append(i); edges.append(i + 1)
	assert(opt.setup_from_edges(10, edges, PackedInt32Array([0])), "setup_from_edges failed")
	var tet_opt := LimbaOptimizer.new()
	assert(tet_opt.setup_from_tets(4, PackedInt32Array([0, 1, 2, 3]), PackedInt32Array([0])), "setup_from_tets failed")

	# 2. Step all 7 exhibits simultaneously for 35 frames and collect real CPU medians!
	var t_tm: Array[float] = []
	var t_bn: Array[float] = []
	var t_jp: Array[float] = []
	var t_tf: Array[float] = []
	var t_sc: Array[float] = []
	var t_tw: Array[float] = []
	var t_sr: Array[float] = []

	_thermal_bar.heating = true
	for s in range(35):
		_tube_man.step_simulation(1.0 / 60.0); t_tm.append(_tube_man.get_last_step_ms())
		var bms := 0.0
		for b in _banners: b.step_simulation(1.0 / 60.0); bms += b.get_last_step_ms()
		t_bn.append(bms)
		_jelly_pit.step_simulation(1.0 / 60.0); t_jp.append(_jelly_pit.get_last_step_ms())
		_thermal_bar.step_simulation(1.0 / 60.0); t_tf.append(_thermal_bar.get_last_step_ms())
		_saddle.step_simulation(1.0 / 60.0); t_sc.append(_saddle.get_last_step_ms())
		_towel.step_simulation(1.0 / 60.0); t_tw.append(_towel.get_last_step_ms())
		_silk.step_simulation(1.0 / 60.0); t_sr.append(_silk.get_last_step_ms())

	# 3. Exercise every interactive mechanic across all 7 bays
	# Banners: gentle grab = 0 cuts, timed slice + restore
	assert(_banners[0].get_cut_count() == 0, "Banner self-tore")
	var bc := _banners[0].to_global(Vector3(0.0, 1.4, 3.0))
	var ts0 := Time.get_ticks_usec()
	var bcuts := _banners[0].slice_by_screen_sweep(bc, (_banners[0].to_global(Vector3(-0.9, 1.4, 0.0)) - bc).normalized(), (_banners[0].to_global(Vector3(0.9, 1.4, 0.0)) - bc).normalized(), 10.0)
	var slice_ms := float(Time.get_ticks_usec() - ts0) / 1000.0
	assert(bcuts > 10, "Banner slice failed")
	# Also time a miss sweep (mouse drag over empty air / non-hit banner)
	var tm0 := Time.get_ticks_usec()
	_banners[1].slice_by_screen_sweep(bc, (_banners[0].to_global(Vector3(-0.9, 1.4, 0.0)) - bc).normalized(), (_banners[0].to_global(Vector3(0.9, 1.4, 0.0)) - bc).normalized(), 10.0)
	var miss_ms := float(Time.get_ticks_usec() - tm0) / 1000.0
	print("  [Slice Profile] Banner hit (%d cuts): %.2f ms | Banner miss: %.2f ms" % [bcuts, slice_ms, miss_ms])
	_banners[0].reset_banner()

	# Jelly Glass Vessel: 3D volumetric slice inside left sphere + pop + restore
	var jc := _jelly_pit.to_global(Vector3(-1.06, 0.60, 3.0))
	var jcuts := _jelly_pit.slice_by_screen_sweep(jc, (_jelly_pit.to_global(Vector3(-1.6, 0.60, 0.0)) - jc).normalized(), (_jelly_pit.to_global(Vector3(-0.4, 0.60, 0.0)) - jc).normalized(), 10.0)
	assert(jcuts > 0 and _jelly_pit.get_num_pieces() > 5, "Jelly 3D slice failed")
	_jelly_pit.pop_bunnies(5.5)
	for s in range(10): _jelly_pit.step_simulation(1.0 / 60.0)
	_jelly_pit.reset_pit()

	# Thermal Forge: heat sag -> quench lock -> verify stays finite
	_thermal_bar.trigger_quench()
	for s in range(10): _thermal_bar.step_simulation(1.0 / 60.0)
	assert(_thermal_bar.get_vertex_world_position(120).is_finite(), "Thermal bar non-finite")

	# Torsion Towel: slice under twist -> snap-back -> restore
	var tc := _towel.to_global(Vector3(0.0, 1.42, 3.0))
	var tcuts := _towel.slice_by_screen_sweep(tc, (_towel.to_global(Vector3(0.0, 0.8, 0.0)) - tc).normalized(), (_towel.to_global(Vector3(0.0, 2.0, 0.0)) - tc).normalized(), 10.0)
	assert(tcuts > 5, "Torsion towel slice failed")
	for s in range(10): _towel.step_simulation(1.0 / 60.0)
	_towel.reset_towel()

	# Verify Tube Man cannot be dragged into the plinth or blower pedestal
	var tm_ro := _tube_man.to_global(Vector3(0.0, 1.2, 3.0))
	var tm_rd := (_tube_man.to_global(Vector3(0.0, 1.2, 0.0)) - tm_ro).normalized()
	var tm_grab := _tube_man.grab_nearest_vertex(tm_ro, tm_rd, 0.6)
	assert(tm_grab >= 0, "Tube man grab failed")
	_tube_man.update_grab_target(_tube_man.to_global(Vector3(0.0, -0.5, 0.0)))
	for s in range(25):
		_tube_man.step_simulation(1.0 / 60.0)
	for vi in range(_tube_man.get_num_vertices()):
		var lp: Vector3 = _tube_man.to_local(_tube_man.get_vertex_world_position(vi))
		var r_xz := sqrt(lp.x * lp.x + lp.z * lp.z)
		if r_xz < 1.18:
			assert(lp.y >= 0.014, "Tube man vertex penetrated plinth: y=%f r=%f" % [lp.y, r_xz])
	_tube_man.release_grab()
	_tube_man.reset_tube_man()

	# Verify secret Jelly Mode easter egg toggles cleanly ON and back OFF
	var orig_tm_mat := _tube_man.material_override
	_toggle_jelly_world()
	assert(_jelly_world_on and _jelly_active_mats.size() > 20, "Jelly Mode did not transform gallery")
	for s in range(5):
		_tube_man.step_simulation(1.0 / 60.0)
		_thermal_bar.step_simulation(1.0 / 60.0)
	_toggle_jelly_world()
	assert(not _jelly_world_on and _tube_man.material_override == orig_tm_mat, "Jelly Mode did not restore materials")

	# Verify all 7 exhibits finite
	for node in [_tube_man, _banners[0], _banners[1], _jelly_pit, _thermal_bar, _saddle, _towel, _silk]:
		for vi in range(node.get_num_vertices()):
			var wp: Vector3 = node.get_vertex_world_position(vi)
			assert(wp.is_finite() and wp.length() < 30.0, "Non-finite vertex in %s" % node.name)

	for arr in [t_tm, t_bn, t_jp, t_tf, t_sc, t_tw, t_sr]: arr.sort()
	var m := func(a: Array[float]) -> float: return a[a.size() / 2]
	var total: float = float(m.call(t_tm)) + float(m.call(t_bn)) + float(m.call(t_jp)) + float(m.call(t_tf)) + float(m.call(t_sc)) + float(m.call(t_tw)) + float(m.call(t_sr))
	var tot_v := _tube_man.get_num_vertices() + _banners[0].get_num_vertices() * 2 + _jelly_pit.get_num_vertices() + _thermal_bar.get_num_vertices() + _saddle.get_num_vertices() + _towel.get_num_vertices() + _silk.get_num_vertices()
	print("[7-EXHIBIT SHOWROOM SMOKE] %d total verts | Total CPU: %.2f ms/frame" % [tot_v, total])
	print("  01 TubeMan: %.2f ms | 02 Banners: %.2f ms | 03 JellyPit: %.2f ms | 04 ThermalForge: %.2f ms" % [m.call(t_tm), m.call(t_bn), m.call(t_jp), m.call(t_tf)])
	print("  05 SaddleCanopy: %.2f ms | 06 TorsionTowel: %.2f ms | 07 SilkRing: %.2f ms | ALL PASSED!" % [m.call(t_sc), m.call(t_tw), m.call(t_sr)])
	get_tree().quit(0)
