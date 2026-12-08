extends Node3D

@onready var camera: Camera3D = $Camera3D
@onready var sphere_node: MeshInstance3D = $CollisionSphere
@onready var stats_label: Label = $HUD/Panel/StatsLabel

@onready var cloths: Array[LimbaClothMesh] = [
	$ArmoredBanner,
	$CanopyBottom,
	$CanopyTop,
	$FramedSail,
]

# Orbit camera state
var _yaw: float = 0.0
var _pitch: float = 0.36
var _dist: float = 5.9
var _target: Vector3 = Vector3(0.0, 1.15, 0.0)
var _orbiting: bool = false

# Playpen interaction state
var _grabbed_cloth: LimbaClothMesh = null
var _grab_plane_dist: float = 0.0
var _dragging_sphere: bool = false
var _sphere_plane_dist: float = 0.0
var _sphere_default_pos: Vector3 = Vector3(0.0, 0.68, 0.0)
var _wind_enabled: bool = true
var _use_limba: bool = true
var _high_contrast: bool = true
var _time: float = 0.0

var _grab_marker: MeshInstance3D = null

func _ready() -> void:
	_create_grab_marker()
	_update_camera()
	_apply_wind()
	if DisplayServer.get_name() == "headless":
		_run_headless_self_test()

func _create_grab_marker() -> void:
	_grab_marker = MeshInstance3D.new()
	var sm := SphereMesh.new()
	sm.radius = 0.06
	sm.height = 0.12
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.28, 0.92, 0.56)
	mat.emission_enabled = true
	mat.emission = Color(0.22, 0.85, 0.50)
	mat.emission_energy_multiplier = 1.4
	_grab_marker.mesh = sm
	_grab_marker.material_override = mat
	_grab_marker.visible = false
	add_child(_grab_marker)

func _update_camera() -> void:
	var dir := Vector3(
		sin(_yaw) * cos(_pitch),
		sin(_pitch),
		cos(_yaw) * cos(_pitch)
	)
	camera.position = _target + dir * _dist
	camera.look_at(_target, Vector3.UP)

func _apply_wind() -> void:
	var w := Vector3(0.6 * cos(_time * 1.1), 0.0, 3.2 + 2.2 * sin(_time * 1.8)) if _wind_enabled else Vector3.ZERO
	for c in cloths:
		# Apply breeze primarily to the hanging banner & sail (subtle breeze on draped canopies)
		c.wind_force = w if c.layout_mode != 0 else w * 0.18

func _process(delta: float) -> void:
	_time += delta
	_apply_wind()

	# Smooth keyboard orbit controls
	var rot_speed := 1.4 * delta
	if Input.is_key_pressed(KEY_A) or Input.is_key_pressed(KEY_LEFT):
		_yaw -= rot_speed
		_update_camera()
	if Input.is_key_pressed(KEY_D) or Input.is_key_pressed(KEY_RIGHT):
		_yaw += rot_speed
		_update_camera()
	if Input.is_key_pressed(KEY_Q):
		_pitch = clamp(_pitch + rot_speed * 0.7, 0.08, 1.35)
		_update_camera()
	if Input.is_key_pressed(KEY_E):
		_pitch = clamp(_pitch - rot_speed * 0.7, 0.08, 1.35)
		_update_camera()

	var total_verts := 0
	var total_ms := 0.0
	var avg_stretch := 0.0
	for c in cloths:
		total_verts += c.get_num_vertices()
		total_ms += c.get_last_step_ms()
		avg_stretch += c.get_last_stretch_pct()
	avg_stretch /= max(float(cloths.size()), 1.0)

	var solver_str := "Limba (Compact L-BFGS + Whitened Neumann)" if _use_limba else "Vanilla Gradient Descent"
	var wind_str := "ON" if _wind_enabled else "OFF"
	var contrast_str := "500:1 Mixed" if _high_contrast else "1:1 Uniform"

	stats_label.text = (
		"Limba Multi-Material Physics Playpen  |  Solver: %s\n" % [solver_str]
		+ "4 Live Cloths (%d verts)  |  Physics: %.2f ms/frame  |  Stretch: %.2f%%  |  FPS: %d\n" % [
			total_verts, total_ms, avg_stretch, Engine.get_frames_per_second()
		]
		+ "Materials: %s  |  Wind: %s\n" % [contrast_str, wind_str]
		+ "Mouse: [Left-Drag] Grab Cloth or Metallic Sphere   [Right-Click] Force Blast   [Mid-Drag/Scroll] Orbit/Zoom\n"
		+ "Keys:  [Space] Toggle Limba / GD   [W] Toggle Wind   [H] 500:1 vs 1:1 Stiffness   [R] Reset"
	)

func _ray_sphere_hit(ro: Vector3, rd: Vector3, center: Vector3, radius: float) -> float:
	var oc := ro - center
	var b := oc.dot(rd)
	var c := oc.dot(oc) - radius * radius
	var disc := b * b - c
	if disc < 0.0:
		return -1.0
	var t := -b - sqrt(disc)
	return t if t > 0.0 else -1.0

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_WHEEL_UP:
			_dist = clamp(_dist - 0.45, 2.2, 11.5)
			_update_camera()
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			_dist = clamp(_dist + 0.45, 2.2, 11.5)
			_update_camera()
		elif mb.button_index == MOUSE_BUTTON_MIDDLE:
			_orbiting = mb.pressed
		elif mb.button_index == MOUSE_BUTTON_LEFT:
			if mb.pressed:
				_try_begin_left_drag(mb.position)
			else:
				_end_left_drag()
		elif mb.button_index == MOUSE_BUTTON_RIGHT and mb.pressed:
			_fire_force_blast(mb.position)

	elif event is InputEventMouseMotion:
		var mm := event as InputEventMouseMotion
		if _orbiting:
			_yaw -= mm.relative.x * 0.006
			_pitch = clamp(_pitch + mm.relative.y * 0.005, 0.08, 1.35)
			_update_camera()
		elif _grabbed_cloth != null:
			var ro := camera.project_ray_origin(mm.position)
			var rd := camera.project_ray_normal(mm.position)
			var target := ro + rd * _grab_plane_dist
			target.y = max(target.y, 0.08)
			_grabbed_cloth.update_grab_target(target)
			_grab_marker.global_position = target
		elif _dragging_sphere:
			var ro := camera.project_ray_origin(mm.position)
			var rd := camera.project_ray_normal(mm.position)
			var pos := ro + rd * _sphere_plane_dist
			pos.x = clamp(pos.x, -3.2, 3.2)
			pos.y = clamp(pos.y, 0.52, 2.3)
			pos.z = clamp(pos.z, -2.0, 2.0)
			sphere_node.global_position = pos
			for c in cloths:
				c.sphere_center = pos

	elif event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_SPACE:
				_use_limba = not _use_limba
				for c in cloths:
					c.use_limba = _use_limba
			KEY_W:
				_wind_enabled = not _wind_enabled
				_apply_wind()
			KEY_H:
				_high_contrast = not _high_contrast
				for c in cloths:
					c.stiffness_contrast = (300.0 if c == $CanopyBottom else 500.0) if _high_contrast else 1.0
					c.reset_cloth()
			KEY_R:
				sphere_node.global_position = _sphere_default_pos
				for c in cloths:
					c.sphere_center = _sphere_default_pos
					c.reset_cloth()

func _try_begin_left_drag(mouse_pos: Vector2) -> void:
	var ro := camera.project_ray_origin(mouse_pos)
	var rd := camera.project_ray_normal(mouse_pos)

	# 1. Check closest cloth vertex first
	var best_cloth: LimbaClothMesh = null
	var best_vtx: int = -1
	var best_cam_dist: float = 1e9
	for c in cloths:
		var idx := c.grab_nearest_vertex(ro, rd, 0.28)
		if idx >= 0:
			var wp := c.get_vertex_world_position(idx)
			var d := (wp - ro).length()
			if d < best_cam_dist:
				if best_cloth != null:
					best_cloth.release_grab()
				best_cam_dist = d
				best_cloth = c
				best_vtx = idx
			else:
				c.release_grab()

	# 2. Compare with metallic sphere collider hit
	var t_sph := _ray_sphere_hit(ro, rd, sphere_node.global_position, 0.52)
	if t_sph > 0.0 and (best_cloth == null or t_sph < best_cam_dist):
		if best_cloth != null:
			best_cloth.release_grab()
		_dragging_sphere = true
		_sphere_plane_dist = (sphere_node.global_position - ro).length()
		return

	if best_cloth != null and best_vtx >= 0:
		_grabbed_cloth = best_cloth
		var wp := best_cloth.get_vertex_world_position(best_vtx)
		_grab_plane_dist = (wp - ro).length()
		_grab_marker.global_position = wp
		_grab_marker.visible = true

func _end_left_drag() -> void:
	if _grabbed_cloth != null:
		_grabbed_cloth.release_grab()
		_grabbed_cloth = null
	_dragging_sphere = false
	_grab_marker.visible = false

func _fire_force_blast(mouse_pos: Vector2) -> void:
	var ro := camera.project_ray_origin(mouse_pos)
	var rd := camera.project_ray_normal(mouse_pos)
	var impulse := rd * 6.5 + Vector3(0.0, 1.5, 0.0)
	for c in cloths:
		var idx := c.grab_nearest_vertex(ro, rd, 0.55)
		if idx >= 0:
			var wp := c.get_vertex_world_position(idx)
			c.release_grab()
			c.apply_world_impulse(wp, impulse, 0.55)

func _run_headless_self_test() -> void:
	# 1. Verify solver-agnostic LimbaOptimizer API on a 10-vertex 100:1 chain
	var opt := LimbaOptimizer.new()
	opt.max_step = 0.5
	var n := 10
	var edges := PackedInt32Array()
	for i in range(n - 1):
		edges.append(i)
		edges.append(i + 1)
	assert(opt.setup_from_edges(n, edges, PackedInt32Array([0])), "LimbaOptimizer setup failed")

	var x := PackedVector3Array()
	x.resize(n)
	for i in range(n):
		x[i] = Vector3(float(i), 0.0, 0.0)
	opt.begin_step()
	var prev_u := PackedVector3Array()
	var g0 := 0.0
	var gf := 0.0
	for it in range(35):
		var grad := PackedVector3Array()
		grad.resize(n)
		for i in range(n):
			grad[i] = Vector3(0.0, 1.0, 0.0) if i > 0 else Vector3.ZERO
		for i in range(n - 1):
			var k := 1000.0 if i < 5 else 10.0
			var d := x[i + 1] - x[i] - Vector3(1.0, 0.0, 0.0)
			grad[i] -= k * d
			grad[i + 1] += k * d
		grad[0] = Vector3.ZERO
		var gn := 0.0
		for v in grad:
			gn += v.length_squared()
		gn = sqrt(gn)
		if it == 0:
			g0 = gn
		gf = gn
		var u := opt.iterate(grad, prev_u)
		for i in range(n):
			x[i] += u[i]
		prev_u = u
	assert(gf < 0.01 * g0, "LimbaOptimizer did not converge")

	# 2. Step all 4 playpen cloths + test mouse impulse & grab APIs
	$ArmoredBanner.apply_world_impulse(Vector3(-2.25, 1.5, 0.0), Vector3(0.0, 1.0, 5.0), 0.5)
	for s in range(25):
		for c in cloths:
			c.step_simulation(1.0 / 60.0)

	var total_v := 0
	var total_ms := 0.0
	for c in cloths:
		total_v += c.get_num_vertices()
		total_ms += c.get_last_step_ms()
		assert(is_finite(c.get_last_grad_norm()), "Non-finite gradient in playpen cloth")
		print("[PLAYPEN SMOKE] %-14s (%d verts) | step=%.2f ms | stretch=%.2f%%" % [
			c.name, c.get_num_vertices(), c.get_last_step_ms(), c.get_last_stretch_pct()
		])
	print("[PLAYPEN SMOKE] ALL 4 CLOTHS (%d verts total, %.2f ms/frame) PASSED!" % [total_v, total_ms])
	get_tree().quit(0)
