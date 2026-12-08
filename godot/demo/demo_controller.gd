extends Node3D

@onready var cloth: LimbaClothMesh = $Cloth
@onready var stats_label: Label = $HUD/StatsLabel
@onready var camera: Camera3D = $Camera3D

var _orbit_angle: float = 0.0

func _ready() -> void:
	if DisplayServer.get_name() == "headless":
		_run_headless_self_test()

func _process(delta: float) -> void:
	_orbit_angle += delta * 0.25
	var r := 3.8
	camera.position = Vector3(sin(_orbit_angle) * r, 2.35, cos(_orbit_angle) * r)
	camera.look_at(Vector3(0.0, 0.9, 0.0), Vector3.UP)

	var solver_name := "Limba (Compact L-BFGS + Whitened Neumann)" if cloth.use_limba else "Vanilla Gradient Descent"
	stats_label.text = (
		"Limba Deformable Physics — Godot 4 GDExtension\n"
		+ "Solver: %s  |  Verts: %d  |  Stiffness Contrast: %.0f:1\n" % [solver_name, cloth.get_num_vertices(), cloth.stiffness_contrast]
		+ "Step: %.2f ms  |  ||g||: %s  |  FPS: %d\n" % [cloth.get_last_step_ms(), String.num_scientific(cloth.get_last_grad_norm()), Engine.get_frames_per_second()]
		+ "Keys: [R] Reset  [Space] Toggle Limba/GD  [1/2/3] Pin Mode  [H] Toggle 1:1 / 100:1 Stiffness"
	)

func _unhandled_input(event: InputEvent) -> void:
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_R:
			cloth.reset_cloth()
		KEY_SPACE:
			cloth.use_limba = not cloth.use_limba
		KEY_1:
			cloth.pin_mode = 0
			cloth.reset_cloth()
		KEY_2:
			cloth.pin_mode = 1
			cloth.reset_cloth()
		KEY_3:
			cloth.pin_mode = 2
			cloth.reset_cloth()
		KEY_H:
			cloth.stiffness_contrast = 1.0 if cloth.stiffness_contrast > 10.0 else 100.0
			cloth.reset_cloth()

func _run_headless_self_test() -> void:
	# 1. Verify solver-agnostic LimbaOptimizer API on a 10-vertex heterogeneous chain
	var opt := LimbaOptimizer.new()
	opt.max_step = 0.5
	var n := 10
	var edges := PackedInt32Array()
	for i in range(n - 1):
		edges.append(i)
		edges.append(i + 1)
	var pinned := PackedInt32Array([0])
	assert(opt.setup_from_edges(n, edges, pinned), "LimbaOptimizer setup_from_edges failed")

	var x := PackedVector3Array()
	x.resize(n)
	for i in range(n):
		x[i] = Vector3(float(i), 0.0, 0.0)

	opt.begin_step()
	var prev_u := PackedVector3Array()
	var g0_norm := 0.0
	var g_final_norm := 0.0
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
			g0_norm = gn
		g_final_norm = gn

		var u := opt.iterate(grad, prev_u)
		for i in range(n):
			x[i] += u[i]
		prev_u = u

	print("[GODOT SMOKE] LimbaOptimizer 100:1 chain: ||g0||=%.4f -> ||g35||=%s" % [g0_norm, String.num_scientific(g_final_norm)])
	assert(g_final_norm < 0.01 * g0_norm, "LimbaOptimizer did not converge on 100:1 chain")

	# 2. Step LimbaClothMesh for 20 physics frames and confirm stability & performance
	for s in range(20):
		cloth.step_simulation(1.0 / 60.0)
	print("[GODOT SMOKE] LimbaClothMesh (%d verts, 100:1 contrast): 20 steps OK | last_step=%.2f ms | ||g||=%s" % [
		cloth.get_num_vertices(), cloth.get_last_step_ms(), String.num_scientific(cloth.get_last_grad_norm())
	])
	assert(is_finite(cloth.get_last_grad_norm()), "LimbaClothMesh produced non-finite gradient")
	print("[GODOT SMOKE] ALL GODOT GDEXTENSION TESTS PASSED!")
	get_tree().quit(0)
