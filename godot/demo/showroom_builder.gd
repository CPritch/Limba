extends RefCounted

# Builds the warm sunlit modern minimal gallery architecture, central plinth,
# studio blower pedestal (with animated fan + physical power switch), and
# museum-style angled 3D plaques.

static func make_mat(color: Color, roughness: float = 0.55, metallic: float = 0.0) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = color
	m.roughness = roughness
	m.metallic = metallic
	return m

static func build_gallery_architecture(parent: Node3D) -> Node3D:
	var arch := Node3D.new()
	arch.name = "GalleryArchitecture"
	parent.add_child(arch)

	# 1. Sunlit honed terrazzo floor with inlaid radial brass spokes
	var floor_mi := MeshInstance3D.new()
	floor_mi.name = "GalleryFloor"
	var floor_mesh := CylinderMesh.new()
	floor_mesh.top_radius = 12.2
	floor_mesh.bottom_radius = 12.2
	floor_mesh.height = 0.08
	floor_mesh.radial_segments = 64
	floor_mi.mesh = floor_mesh
	floor_mi.position = Vector3(0.0, -0.04, 0.0)
	var floor_mat := ShaderMaterial.new()
	floor_mat.shader = load("res://shaders/gallery_floor.gdshader")
	floor_mi.material_override = floor_mat
	arch.add_child(floor_mi)

	# 2. Warm sunlit plaster rotunda wall (12-sided minimal gallery drum)
	var wall_mat := make_mat(Color(0.68, 0.65, 0.60), 0.82, 0.0)
	var pilaster_mat := make_mat(Color(0.58, 0.55, 0.50), 0.76, 0.0)
	var trim_mat := make_mat(Color(0.68, 0.55, 0.35), 0.32, 0.72)
	var ceiling_mat := make_mat(Color(0.74, 0.71, 0.66), 0.86, 0.0)

	var sides := 12
	var wall_r := 11.4
	var wall_h := 5.6
	var seg_w := 2.0 * wall_r * tan(PI / float(sides)) + 0.08

	for i in range(sides):
		var ang := (2.0 * PI * float(i)) / float(sides)
		var wall := MeshInstance3D.new()
		var bm := BoxMesh.new()
		bm.size = Vector3(seg_w, wall_h, 0.32)
		wall.mesh = bm
		wall.material_override = wall_mat
		wall.position = Vector3(sin(ang) * wall_r, wall_h * 0.5, cos(ang) * wall_r)
		wall.rotation.y = ang
		wall.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		arch.add_child(wall)

		# Recessed gallery wall pilasters marking radial exhibit bays
		var p_ang := ang + PI / float(sides)
		var pil := MeshInstance3D.new()
		var pm := BoxMesh.new()
		pm.size = Vector3(0.46, wall_h, 0.52)
		pil.mesh = pm
		pil.material_override = pilaster_mat
		pil.position = Vector3(sin(p_ang) * (wall_r - 0.16), wall_h * 0.5, cos(p_ang) * (wall_r - 0.16))
		pil.rotation.y = p_ang
		pil.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		arch.add_child(pil)

	# Subtle warm bronze baseboard ring along perimeter
	var base_ring := MeshInstance3D.new()
	var br_m := TorusMesh.new()
	br_m.inner_radius = wall_r - 0.32
	br_m.outer_radius = wall_r - 0.22
	br_m.rings = 48
	br_m.ring_segments = 8
	base_ring.mesh = br_m
	base_ring.material_override = trim_mat
	base_ring.position = Vector3(0.0, 0.04, 0.0)
	arch.add_child(base_ring)

	# 3. Overhead architectural oculus skylight ring (lets real warm daylight flood center plinth)
	var soffit_r := 5.2
	for i in range(sides):
		var ang := (2.0 * PI * float(i)) / float(sides)
		var beam := MeshInstance3D.new()
		var bm := BoxMesh.new()
		bm.size = Vector3(3.4, 0.42, 6.4)
		beam.mesh = bm
		beam.material_override = ceiling_mat
		var mid_r := (wall_r + soffit_r) * 0.5
		beam.position = Vector3(sin(ang) * mid_r, wall_h + 0.12, cos(ang) * mid_r)
		beam.rotation.y = ang
		beam.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		arch.add_child(beam)

	var oculus_trim := MeshInstance3D.new()
	var ot_m := TorusMesh.new()
	ot_m.inner_radius = soffit_r - 0.18
	ot_m.outer_radius = soffit_r + 0.08
	ot_m.rings = 48
	ot_m.ring_segments = 12
	oculus_trim.mesh = ot_m
	oculus_trim.material_override = trim_mat
	oculus_trim.position = Vector3(0.0, wall_h - 0.08, 0.0)
	arch.add_child(oculus_trim)

	return arch

static func build_tube_man_station(parent: Node3D) -> Dictionary:
	# Central circular architectural plinth + studio blower pedestal + spinning fan + clickable power switch
	var station := Node3D.new()
	station.name = "Station_01_TubeMan"
	parent.add_child(station)

	var plinth_h := 0.14
	var stone_mat := make_mat(Color(0.66, 0.63, 0.58), 0.52, 0.0)
	var bronze_mat := make_mat(Color(0.68, 0.55, 0.35), 0.28, 0.74)
	var graphite_mat := make_mat(Color(0.09, 0.095, 0.11), 0.36, 0.18)
	var aluminum_mat := make_mat(Color(0.78, 0.80, 0.82), 0.24, 0.92)
	var fan_mat := make_mat(Color(0.24, 0.26, 0.30), 0.32, 0.75)

	# 1. Central circular gallery plinth
	var plinth := MeshInstance3D.new()
	plinth.name = "CentralPlinth"
	var pm := CylinderMesh.new()
	pm.top_radius = 1.12
	pm.bottom_radius = 1.18
	pm.height = plinth_h
	pm.radial_segments = 64
	plinth.mesh = pm
	plinth.material_override = stone_mat
	plinth.position = Vector3(0.0, plinth_h * 0.5, 0.0)
	station.add_child(plinth)

	var plinth_bevel := MeshInstance3D.new()
	var pb := TorusMesh.new()
	pb.inner_radius = 1.105
	pb.outer_radius = 1.132
	pb.rings = 64
	pb.ring_segments = 16
	plinth_bevel.mesh = pb
	plinth_bevel.material_override = bronze_mat
	plinth_bevel.position = Vector3(0.0, plinth_h - 0.006, 0.0)
	station.add_child(plinth_bevel)

	# 2. Studio Blower Pedestal sitting directly atop the plinth (y = plinth_h .. plinth_h + 0.22)
	var blower_root := Node3D.new()
	blower_root.name = "BlowerPedestal"
	blower_root.position = Vector3(0.0, plinth_h, 0.0)
	station.add_child(blower_root)

	var base_plate := MeshInstance3D.new()
	var bp_m := CylinderMesh.new()
	bp_m.top_radius = 0.228
	bp_m.bottom_radius = 0.236
	bp_m.height = 0.028
	bp_m.radial_segments = 48
	base_plate.mesh = bp_m
	base_plate.material_override = aluminum_mat
	base_plate.position = Vector3(0.0, 0.014, 0.0)
	blower_root.add_child(base_plate)

	var housing := MeshInstance3D.new()
	var h_m := CylinderMesh.new()
	h_m.top_radius = 0.190
	h_m.bottom_radius = 0.192
	h_m.height = 0.185
	h_m.radial_segments = 48
	housing.mesh = h_m
	housing.material_override = graphite_mat
	housing.position = Vector3(0.0, 0.115, 0.0)
	blower_root.add_child(housing)

	var clamp_collar := MeshInstance3D.new()
	var cc_m := TorusMesh.new()
	cc_m.inner_radius = 0.166
	cc_m.outer_radius = 0.198
	cc_m.rings = 48
	cc_m.ring_segments = 18
	clamp_collar.mesh = cc_m
	clamp_collar.material_override = aluminum_mat
	clamp_collar.position = Vector3(0.0, 0.214, 0.0)
	blower_root.add_child(clamp_collar)

	var trim_ring := MeshInstance3D.new()
	var tr_m := TorusMesh.new()
	tr_m.inner_radius = 0.187
	tr_m.outer_radius = 0.197
	tr_m.rings = 48
	tr_m.ring_segments = 12
	trim_ring.mesh = tr_m
	trim_ring.material_override = aluminum_mat
	trim_ring.position = Vector3(0.0, 0.068, 0.0)
	blower_root.add_child(trim_ring)

	# Internal recessed dark throat + spinning fan rotor visible when peering into blower or during collapse
	var fan_rotor := Node3D.new()
	fan_rotor.name = "FanRotor"
	fan_rotor.position = Vector3(0.0, 0.198, 0.0)
	blower_root.add_child(fan_rotor)

	var hub := MeshInstance3D.new()
	var hub_m := CylinderMesh.new()
	hub_m.top_radius = 0.042
	hub_m.bottom_radius = 0.046
	hub_m.height = 0.024
	hub.mesh = hub_m
	hub.material_override = aluminum_mat
	fan_rotor.add_child(hub)

	for b in range(6):
		var blade := MeshInstance3D.new()
		var bl_m := BoxMesh.new()
		bl_m.size = Vector3(0.145, 0.006, 0.044)
		blade.mesh = bl_m
		blade.material_override = fan_mat
		var a := float(b) * (2.0 * PI / 6.0)
		blade.position = Vector3(cos(a) * 0.088, 0.0, sin(a) * 0.088)
		blade.rotation = Vector3(0.32, -a, 0.0)
		fan_rotor.add_child(blade)

	# 3. Physical Clickable Blower Power Switch on front-right rim of the plinth
	var switch_root := Node3D.new()
	switch_root.name = "BlowerSwitch"
	switch_root.position = Vector3(0.62, plinth_h, 0.62)
	switch_root.rotation.y = 0.42
	station.add_child(switch_root)

	var sw_box := MeshInstance3D.new()
	var swb_m := BoxMesh.new()
	swb_m.size = Vector3(0.24, 0.065, 0.20)
	sw_box.mesh = swb_m
	sw_box.material_override = graphite_mat
	sw_box.position = Vector3(0.0, 0.0325, 0.0)
	switch_root.add_child(sw_box)

	var sw_bezel := MeshInstance3D.new()
	var swbz_m := CylinderMesh.new()
	swbz_m.top_radius = 0.068
	swbz_m.bottom_radius = 0.074
	swbz_m.height = 0.022
	swbz_m.radial_segments = 32
	sw_bezel.mesh = swbz_m
	sw_bezel.material_override = aluminum_mat
	sw_bezel.position = Vector3(0.0, 0.072, -0.015)
	switch_root.add_child(sw_bezel)

	var sw_cap := MeshInstance3D.new()
	sw_cap.name = "SwitchCap"
	var swc_m := CylinderMesh.new()
	swc_m.top_radius = 0.056
	swc_m.bottom_radius = 0.058
	swc_m.height = 0.032
	swc_m.radial_segments = 32
	sw_cap.mesh = swc_m
	var sw_cap_mat := StandardMaterial3D.new()
	sw_cap_mat.albedo_color = Color(0.14, 0.78, 0.42)
	sw_cap_mat.emission_enabled = true
	sw_cap_mat.emission = Color(0.12, 0.74, 0.38)
	sw_cap_mat.emission_energy_multiplier = 0.85
	sw_cap_mat.roughness = 0.25
	sw_cap.material_override = sw_cap_mat
	sw_cap.position = Vector3(0.0, 0.088, -0.015)
	switch_root.add_child(sw_cap)

	var sw_label := Label3D.new()
	sw_label.text = "BLOWER"
	sw_label.font_size = 24
	sw_label.pixel_size = 0.0012
	sw_label.modulate = Color(0.88, 0.86, 0.82)
	sw_label.position = Vector3(0.0, 0.068, 0.068)
	sw_label.rotation.x = -PI * 0.5
	switch_root.add_child(sw_label)

	# 4. The Hero Inflatable Tube Man (LimbaTubeManMesh) mounted on the plinth
	var tube_man := LimbaTubeManMesh.new()
	tube_man.name = "InflatableTubeMan"
	tube_man.position = Vector3(0.0, plinth_h, 0.0)
	var nylon_mat := ShaderMaterial.new()
	nylon_mat.shader = load("res://shaders/ripstop_nylon.gdshader")
	tube_man.material_override = nylon_mat
	station.add_child(tube_man)

	# 5. Museum-Style Angled 3D Plaque Stand beside the plinth
	var plaque := build_exhibit_plaque(
		station,
		Vector3(-1.08, 0.0, 0.96),
		0.36,
		"01  INFLATABLE TUBE MAN",
		"135× Live Stiffness Wave · Zero Re-Factorization",
		"Single 1,568-vertex ripstop nylon shell driven by a traveling collapse and re-pressurization wave.\n\nFlexural stiffness swings 135× on the torso and 75× on the arms every substep — with live radial pressure, blower lift, and normal air drag (0% global damping)."
	)

	return {
		"station": station,
		"tube_man": tube_man,
		"nylon_mat": nylon_mat,
		"fan_rotor": fan_rotor,
		"switch_world_pos": Vector3(0.62, plinth_h + 0.07, 0.62),
		"switch_cap": sw_cap,
		"switch_mat": sw_cap_mat,
		"plaque_telemetry": plaque["telemetry_label"],
		"plaque_viewport": plaque["viewport"],
	}

static func build_exhibit_plaque(
	parent: Node3D,
	pos: Vector3,
	yaw: float,
	title: String,
	subtitle: String,
	body_text: String
) -> Dictionary:
	var stand := Node3D.new()
	stand.name = "MuseumPlaque"
	stand.position = pos
	stand.rotation.y = yaw
	parent.add_child(stand)

	var post_mat := make_mat(Color(0.14, 0.15, 0.17), 0.34, 0.72)
	var bronze_mat := make_mat(Color(0.74, 0.63, 0.45), 0.28, 0.75)

	# Weighted architectural base foot
	var foot := MeshInstance3D.new()
	var fm := CylinderMesh.new()
	fm.top_radius = 0.16
	fm.bottom_radius = 0.175
	fm.height = 0.022
	fm.radial_segments = 32
	foot.mesh = fm
	foot.material_override = post_mat
	foot.position = Vector3(0.0, 0.011, 0.0)
	stand.add_child(foot)

	# Slim vertical stand post
	var post := MeshInstance3D.new()
	var p_m := CylinderMesh.new()
	p_m.top_radius = 0.018
	p_m.bottom_radius = 0.022
	p_m.height = 0.88
	p_m.radial_segments = 24
	post.mesh = p_m
	post.material_override = post_mat
	post.position = Vector3(0.0, 0.45, 0.0)
	stand.add_child(post)

	# Angled plaque lectern head
	var head := Node3D.new()
	head.position = Vector3(0.0, 0.90, 0.02)
	head.rotation.x = -0.58  # Comfortable 33-degree reading tilt
	stand.add_child(head)

	var pw := 0.62
	var ph := 0.44

	var backing := MeshInstance3D.new()
	var bk_m := BoxMesh.new()
	bk_m.size = Vector3(pw + 0.024, ph + 0.024, 0.022)
	backing.mesh = bk_m
	backing.material_override = bronze_mat
	backing.position = Vector3(0.0, 0.0, -0.013)
	head.add_child(backing)

	# SubViewport rendering crisp museum typography onto the plaque surface
	var vp := SubViewport.new()
	vp.size = Vector2i(840, 600)
	vp.render_target_update_mode = SubViewport.UPDATE_ONCE
	vp.transparent_bg = false
	stand.add_child(vp)

	var bg := ColorRect.new()
	bg.color = Color(0.11, 0.115, 0.13, 1.0)
	bg.set_anchors_preset(Control.PRESET_FULL_RECT)
	vp.add_child(bg)

	var accent := ColorRect.new()
	accent.color = Color(0.88, 0.22, 0.10, 1.0)
	accent.position = Vector2(36, 36)
	accent.size = Vector2(768, 7)
	vp.add_child(accent)

	var vbox := VBoxContainer.new()
	vbox.position = Vector2(40, 60)
	vbox.size = Vector2(760, 505)
	vbox.add_theme_constant_override("separation", 14)
	vp.add_child(vbox)

	var lbl_title := Label.new()
	lbl_title.text = title
	lbl_title.add_theme_font_size_override("font_size", 42)
	lbl_title.add_theme_color_override("font_color", Color(0.96, 0.94, 0.90))
	vbox.add_child(lbl_title)

	var lbl_sub := Label.new()
	lbl_sub.text = subtitle
	lbl_sub.add_theme_font_size_override("font_size", 26)
	lbl_sub.add_theme_color_override("font_color", Color(0.98, 0.48, 0.34))
	vbox.add_child(lbl_sub)

	var sep := ColorRect.new()
	sep.color = Color(0.30, 0.30, 0.32)
	sep.custom_minimum_size = Vector2(0, 3)
	vbox.add_child(sep)

	var lbl_body := Label.new()
	lbl_body.text = body_text
	lbl_body.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	lbl_body.add_theme_font_size_override("font_size", 27)
	lbl_body.add_theme_color_override("font_color", Color(0.88, 0.86, 0.82))
	lbl_body.size_flags_vertical = Control.SIZE_EXPAND_FILL
	vbox.add_child(lbl_body)

	var sep2 := ColorRect.new()
	sep2.color = Color(0.30, 0.30, 0.32)
	sep2.custom_minimum_size = Vector2(0, 3)
	vbox.add_child(sep2)

	var lbl_tel := Label.new()
	lbl_tel.text = "LIVE  ·  1,568 verts  ·  4×6 substeps  ·  CPU: -- ms/frame"
	lbl_tel.add_theme_font_size_override("font_size", 24)
	lbl_tel.add_theme_color_override("font_color", Color(0.42, 0.90, 0.68))
	vbox.add_child(lbl_tel)

	# Quad displaying the SubViewport plaque texture
	var face := MeshInstance3D.new()
	var qm := QuadMesh.new()
	qm.size = Vector2(pw, ph)
	face.mesh = qm
	var face_mat := StandardMaterial3D.new()
	face_mat.albedo_texture = vp.get_texture()
	face_mat.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	face_mat.roughness = 0.68
	face_mat.metallic = 0.0
	face.material_override = face_mat
	face.position = Vector3(0.0, 0.0, 0.001)
	head.add_child(face)

	return {
		"stand": stand,
		"viewport": vp,
		"telemetry_label": lbl_tel,
	}

static func _make_plinth_button(
	parent: Node3D,
	local_pos: Vector3,
	label_text: String,
	cap_color: Color
) -> Dictionary:
	var graphite_mat := make_mat(Color(0.09, 0.095, 0.11), 0.36, 0.18)
	var aluminum_mat := make_mat(Color(0.78, 0.80, 0.82), 0.24, 0.92)

	var root := Node3D.new()
	root.position = local_pos
	parent.add_child(root)

	var sw_box := MeshInstance3D.new()
	var swb_m := BoxMesh.new()
	swb_m.size = Vector3(0.24, 0.065, 0.24)
	sw_box.mesh = swb_m
	sw_box.material_override = graphite_mat
	sw_box.position = Vector3(0.0, 0.0325, 0.01)
	root.add_child(sw_box)

	var sw_bezel := MeshInstance3D.new()
	var swbz_m := CylinderMesh.new()
	swbz_m.top_radius = 0.064
	swbz_m.bottom_radius = 0.070
	swbz_m.height = 0.020
	swbz_m.radial_segments = 28
	sw_bezel.mesh = swbz_m
	sw_bezel.material_override = aluminum_mat
	sw_bezel.position = Vector3(0.0, 0.072, -0.028)
	root.add_child(sw_bezel)

	var sw_cap := MeshInstance3D.new()
	var swc_m := CylinderMesh.new()
	swc_m.top_radius = 0.052
	swc_m.bottom_radius = 0.054
	swc_m.height = 0.028
	swc_m.radial_segments = 28
	sw_cap.mesh = swc_m
	var sw_mat := StandardMaterial3D.new()
	sw_mat.albedo_color = cap_color
	sw_mat.emission_enabled = true
	sw_mat.emission = cap_color
	sw_mat.emission_energy_multiplier = 0.75
	sw_mat.roughness = 0.25
	sw_cap.material_override = sw_mat
	sw_cap.position = Vector3(0.0, 0.086, -0.028)
	root.add_child(sw_cap)

	var sw_lbl := Label3D.new()
	sw_lbl.text = label_text
	sw_lbl.font_size = 24
	sw_lbl.pixel_size = 0.0012
	sw_lbl.modulate = Color(0.94, 0.92, 0.88)
	sw_lbl.position = Vector3(0.0, 0.068, 0.088)
	sw_lbl.rotation.x = -PI * 0.5
	root.add_child(sw_lbl)

	return {
		"root": root,
		"cap": sw_cap,
		"mat": sw_mat,
	}

static func build_banner_station(parent: Node3D) -> Dictionary:
	# Placed along the first brass radial spoke (-60 deg -> x=+2.80, z=-4.85) facing inward toward center plinth
	var bay_pos := Vector3(2.85, 0.0, -4.94)
	var bay_yaw := -PI / 6.0  # Local +Z points back toward center (0, 0, 0)

	var station := Node3D.new()
	station.name = "Station_02_WovenBanners"
	station.position = bay_pos
	station.rotation.y = bay_yaw
	parent.add_child(station)

	var stone_mat := make_mat(Color(0.66, 0.63, 0.58), 0.52, 0.0)
	var bronze_mat := make_mat(Color(0.68, 0.55, 0.35), 0.28, 0.76)
	var steel_mat := make_mat(Color(0.16, 0.17, 0.19), 0.36, 0.72)

	# 1. Architectural travertine floor curb & sleek bronze suspension gantry
	var plinth_h := 0.10
	var curb := MeshInstance3D.new()
	var cm := BoxMesh.new()
	cm.size = Vector3(3.95, plinth_h, 1.35)
	curb.mesh = cm
	curb.material_override = stone_mat
	curb.position = Vector3(0.0, plinth_h * 0.5, 0.0)
	station.add_child(curb)

	# Vertical gantry posts
	for sx in [-1.85, 1.85]:
		var post := MeshInstance3D.new()
		var pm := CylinderMesh.new()
		pm.top_radius = 0.042
		pm.bottom_radius = 0.048
		pm.height = 2.95
		pm.radial_segments = 24
		post.mesh = pm
		post.material_override = steel_mat
		post.position = Vector3(sx, plinth_h + 1.475, 0.0)
		station.add_child(post)

		var collar := MeshInstance3D.new()
		var clm := CylinderMesh.new()
		clm.top_radius = 0.072
		clm.bottom_radius = 0.078
		clm.height = 0.06
		clm.radial_segments = 24
		collar.mesh = clm
		collar.material_override = bronze_mat
		collar.position = Vector3(sx, plinth_h + 0.03, 0.0)
		station.add_child(collar)

	# Overhead horizontal bronze suspension rail at y = plinth_h + 2.74
	var rail_y := plinth_h + 2.74
	var rail := MeshInstance3D.new()
	var rm := CylinderMesh.new()
	rm.top_radius = 0.034
	rm.bottom_radius = 0.034
	rm.height = 4.05
	rm.radial_segments = 24
	rail.mesh = rm
	rail.material_override = bronze_mat
	rail.position = Vector3(0.0, rail_y, 0.0)
	rail.rotation.z = PI * 0.5
	station.add_child(rail)

	# Decorative end caps on the overhead rail
	for sx in [-2.04, 2.04]:
		var cap := MeshInstance3D.new()
		var sm := SphereMesh.new()
		sm.radius = 0.050
		sm.height = 0.100
		cap.mesh = sm
		cap.material_override = bronze_mat
		cap.position = Vector3(sx, rail_y, 0.0)
		station.add_child(cap)

	# 2. Two Grand Sliceable Multi-Material Woven Banners side-by-side
	var banners: Array[LimbaTearBannerMesh] = []
	var banner_mats: Array[ShaderMaterial] = []
	var specs := [
		{"name": "CrimsonGoldBanner", "x": -0.84, "style": 0},
		{"name": "IndigoSilverBanner", "x": 0.84, "style": 1},
	]
	var banner_shader := load("res://shaders/woven_banner.gdshader")
	for spec in specs:
		var b := LimbaTearBannerMesh.new()
		b.name = spec["name"]
		b.position = Vector3(spec["x"], plinth_h, 0.0)
		b.grid_x = 22
		b.grid_z = 32
		b.banner_width = 1.44
		b.banner_height = 2.34
		b.top_y = 2.70
		b.banner_style = spec["style"]
		b.stiffness_contrast = 25.0

		var mat := ShaderMaterial.new()
		mat.shader = banner_shader
		mat.set_shader_parameter("banner_style", spec["style"])
		mat.set_shader_parameter("heatmap_mix", 0.0)
		b.material_override = mat
		station.add_child(b)
		banners.append(b)
		banner_mats.append(mat)

		# Subtle bronze suspension rings along top hem
		for rx in [-0.66, -0.33, 0.0, 0.33, 0.66]:
			var ring := MeshInstance3D.new()
			var rtm := TorusMesh.new()
			rtm.inner_radius = 0.036
			rtm.outer_radius = 0.048
			rtm.rings = 16
			rtm.ring_segments = 10
			ring.mesh = rtm
			ring.material_override = bronze_mat
			ring.position = Vector3(spec["x"] + rx, rail_y - 0.01, 0.0)
			ring.rotation.y = PI * 0.5
			station.add_child(ring)

	# 3. Two Tactile Physical Plinth Buttons: RESTORE and BREEZE
	var btn_restore := _make_plinth_button(station, Vector3(0.42, plinth_h, 0.46), "RESTORE", Color(0.92, 0.62, 0.14))
	var btn_breeze := _make_plinth_button(station, Vector3(0.76, plinth_h, 0.46), "BREEZE", Color(0.18, 0.66, 0.90))

	# 4. Museum-Style Angled 3D Plaque beside the Banner Bay
	var plaque := build_exhibit_plaque(
		station,
		Vector3(-2.35, 0.0, 0.72),
		0.32,
		"02  SLICEABLE WOVEN BANNERS",
		"25:1 Woven Sigil Toughness · Live Seam Splitting",
		"Right-drag to razor-slice banners into ribbons or carve out the heavy brocade sigil.\n\nLeft-drag to billow smoothly, or yank hard to rip — tears route around the 25:1 stiffer, 2.4× tougher embroidered crest unless you pull hard enough to rip right through it."
	)

	var xform := Transform3D(Basis(Vector3.UP, bay_yaw), bay_pos)
	return {
		"station": station,
		"bay_pos": bay_pos,
		"bay_yaw": bay_yaw,
		"banners": banners,
		"banner_mats": banner_mats,
		"restore_world_pos": xform * Vector3(0.42, plinth_h + 0.07, 0.46),
		"restore_cap": btn_restore["cap"],
		"breeze_world_pos": xform * Vector3(0.76, plinth_h + 0.07, 0.46),
		"breeze_cap": btn_breeze["cap"],
		"breeze_mat": btn_breeze["mat"],
		"plaque_telemetry": plaque["telemetry_label"],
		"plaque_viewport": plaque["viewport"],
	}

static func build_jelly_pit_station(parent: Node3D) -> Dictionary:
	# Placed symmetrically on the second brass spoke (-120 deg -> x=-2.85, z=-4.94) facing inward toward center plinth
	var bay_pos := Vector3(-2.85, 0.0, -4.94)
	var bay_yaw := PI / 6.0  # Local +Z points back toward center (0, 0, 0)

	var station := Node3D.new()
	station.name = "Station_03_JellyBunnyPit"
	station.position = bay_pos
	station.rotation.y = bay_yaw
	parent.add_child(station)

	var stone_mat := make_mat(Color(0.66, 0.63, 0.58), 0.50, 0.0)
	var pit_bed_mat := make_mat(Color(0.24, 0.25, 0.27), 0.58, 0.08)
	var bronze_mat := make_mat(Color(0.68, 0.55, 0.35), 0.28, 0.76)

	# 1. Architectural stone plinth + twin brushed-bronze cradle pedestals supporting both glass spheres
	var plinth_h := 0.12
	var base_pad := MeshInstance3D.new()
	var bpm := BoxMesh.new()
	bpm.size = Vector3(3.64, plinth_h, 1.66)
	base_pad.mesh = bpm
	base_pad.material_override = stone_mat
	base_pad.position = Vector3(0.0, plinth_h * 0.5, 0.0)
	station.add_child(base_pad)

	# Left bronze cradle under the medium glass sphere (-1.06, y_c=0.84, R=0.62 -> bottom at y=0.22)
	var left_foot := MeshInstance3D.new()
	var lfm := CylinderMesh.new()
	lfm.top_radius = 0.33
	lfm.bottom_radius = 0.39
	lfm.height = 0.22
	lfm.radial_segments = 48
	left_foot.mesh = lfm
	left_foot.material_override = pit_bed_mat
	left_foot.position = Vector3(-1.06, plinth_h + 0.11, 0.0)
	station.add_child(left_foot)

	var left_ring := MeshInstance3D.new()
	var lrm := TorusMesh.new()
	lrm.inner_radius = 0.31
	lrm.outer_radius = 0.37
	lrm.rings = 48
	lrm.ring_segments = 16
	left_ring.mesh = lrm
	left_ring.material_override = bronze_mat
	left_ring.position = Vector3(-1.06, plinth_h + 0.225, 0.0)
	station.add_child(left_ring)

	# Right elevated bronze cradle under the smaller glass sphere (+1.14, y_c=0.84, R=0.40 -> bottom at y=0.44)
	var right_foot := MeshInstance3D.new()
	var rfm := CylinderMesh.new()
	rfm.top_radius = 0.22
	rfm.bottom_radius = 0.29
	rfm.height = 0.44
	rfm.radial_segments = 48
	right_foot.mesh = rfm
	right_foot.material_override = pit_bed_mat
	right_foot.position = Vector3(1.14, plinth_h + 0.22, 0.0)
	station.add_child(right_foot)

	var right_ring := MeshInstance3D.new()
	var rrm := TorusMesh.new()
	rrm.inner_radius = 0.20
	rrm.outer_radius = 0.26
	rrm.rings = 48
	rrm.ring_segments = 16
	right_ring.mesh = rrm
	right_ring.material_override = bronze_mat
	right_ring.position = Vector3(1.14, plinth_h + 0.445, 0.0)
	station.add_child(right_ring)

	# 2. Volumetric SNH Jelly Bunnies (5 jewel-toned gummy bunnies in Limba tet FEM)
	var jelly_pit := LimbaJellyPitMesh.new()
	jelly_pit.name = "JellyBunnyPit"
	jelly_pit.position = Vector3(0.0, plinth_h, 0.0)
	jelly_pit.num_bunnies = 5
	var jelly_mat := ShaderMaterial.new()
	jelly_mat.shader = load("res://shaders/jelly_bunny.gdshader")
	jelly_mat.set_shader_parameter("heatmap_mix", 0.0)
	jelly_pit.material_override = jelly_mat
	station.add_child(jelly_pit)

	# 3. Crystal-Clear Blown-Glass Twin-Sphere + Connecting Tube Enclosure
	var field_mi := MeshInstance3D.new()
	field_mi.name = "GlassTwinSphereVessel"
	field_mi.position = Vector3(0.0, plinth_h, 0.0)
	field_mi.mesh = jelly_pit.build_forcefield_mesh()
	field_mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var field_mat := ShaderMaterial.new()
	field_mat.shader = load("res://shaders/bunny_forcefield.gdshader")
	field_mi.material_override = field_mat
	station.add_child(field_mi)

	# 4. Two Tactile Physical Plinth Buttons along the front apron: POP, RESTORE
	var btn_pop := _make_plinth_button(station, Vector3(-0.20, plinth_h, 0.66), "POP", Color(0.92, 0.28, 0.16))
	var btn_restore := _make_plinth_button(station, Vector3(0.20, plinth_h, 0.66), "RESTORE", Color(0.92, 0.62, 0.14))

	# 5. Museum-Style Angled 3D Plaque beside the Glass Vessel
	var plaque := build_exhibit_plaque(
		station,
		Vector3(-2.18, 0.0, 0.96),
		0.38,
		"03  GLASS TUBE JELLY BUNNIES",
		"3D Stable Neo-Hookean Tet FEM · Squeeze & Slice",
		"Five volumetric tetrahedral gummy bunnies housed inside a clear glass twin-sphere vessel joined by a narrow glass tube.\n\nLeft-drag any bunny to squeeze it through the glass neck into the small sphere, right-drag to slice solid jelly, or hit POP."
	)

	var xform := Transform3D(Basis(Vector3.UP, bay_yaw), bay_pos)
	return {
		"station": station,
		"bay_pos": bay_pos,
		"bay_yaw": bay_yaw,
		"jelly_pit": jelly_pit,
		"jelly_mat": jelly_mat,
		"field_mat": field_mat,
		"pop_world_pos": xform * Vector3(-0.20, plinth_h + 0.07, 0.66),
		"pop_cap": btn_pop["cap"],
		"restore_world_pos": xform * Vector3(0.20, plinth_h + 0.07, 0.66),
		"restore_cap": btn_restore["cap"],
		"plaque_telemetry": plaque["telemetry_label"],
		"plaque_viewport": plaque["viewport"],
	}

static func build_thermal_forge_station(parent: Node3D) -> Dictionary:
	# Spoke 0 deg (East): faces inward toward center plinth (-X)
	var bay_pos := Vector3(5.75, 0.0, 0.0)
	var bay_yaw := -PI * 0.5

	var station := Node3D.new()
	station.name = "Station_04_ThermalForge"
	station.position = bay_pos
	station.rotation.y = bay_yaw
	parent.add_child(station)

	var stone_mat := make_mat(Color(0.64, 0.61, 0.56), 0.52, 0.0)
	var iron_mat := make_mat(Color(0.14, 0.145, 0.16), 0.42, 0.78)
	var copper_mat := make_mat(Color(0.76, 0.42, 0.22), 0.26, 0.88)
	var hearth_mat := make_mat(Color(0.18, 0.17, 0.16), 0.78, 0.12)

	# 1. Architectural forge table plinth + induction hearth bed
	var plinth_h := 0.12
	var base := MeshInstance3D.new()
	var bm := BoxMesh.new()
	bm.size = Vector3(2.40, plinth_h, 1.38)
	base.mesh = bm
	base.material_override = stone_mat
	base.position = Vector3(0.0, plinth_h * 0.5, 0.0)
	station.add_child(base)

	var hearth := MeshInstance3D.new()
	var hm := BoxMesh.new()
	hm.size = Vector3(1.86, 0.16, 0.72)
	hearth.mesh = hm
	hearth.material_override = hearth_mat
	hearth.position = Vector3(0.0, plinth_h + 0.08, 0.0)
	station.add_child(hearth)

	# Copper induction heating coils flanking the hearth center (glow softly when heating!)
	var coil_mat := StandardMaterial3D.new()
	coil_mat.albedo_color = Color(0.80, 0.44, 0.22)
	coil_mat.metallic = 0.88
	coil_mat.roughness = 0.24
	coil_mat.emission_enabled = true
	coil_mat.emission = Color(1.0, 0.34, 0.04)
	coil_mat.emission_energy_multiplier = 0.0

	# Rear induction busbar spine & ceramic standoff mounts so coils are physically supported
	var busbar := MeshInstance3D.new()
	var bbm := BoxMesh.new()
	bbm.size = Vector3(0.92, 0.08, 0.07)
	busbar.mesh = bbm
	busbar.material_override = iron_mat
	busbar.position = Vector3(0.0, plinth_h + 0.75, -0.25)
	station.add_child(busbar)

	for bx in [-0.36, 0.36]:
		var bpost := MeshInstance3D.new()
		var bpm := BoxMesh.new()
		bpm.size = Vector3(0.07, 0.62, 0.07)
		bpost.mesh = bpm
		bpost.material_override = iron_mat
		bpost.position = Vector3(bx, plinth_h + 0.44, -0.25)
		station.add_child(bpost)

	for cx in [-0.30, 0.0, 0.30]:
		var coil := MeshInstance3D.new()
		var cm := TorusMesh.new()
		cm.inner_radius = 0.16
		cm.outer_radius = 0.195
		cm.rings = 32
		cm.ring_segments = 14
		coil.mesh = cm
		coil.material_override = coil_mat
		coil.position = Vector3(cx, plinth_h + 0.75, 0.0)
		coil.rotation.z = PI * 0.5
		station.add_child(coil)

		var lug := MeshInstance3D.new()
		var lm := BoxMesh.new()
		lm.size = Vector3(0.04, 0.05, 0.09)
		lug.mesh = lm
		lug.material_override = copper_mat
		lug.position = Vector3(cx, plinth_h + 0.75, -0.205)
		station.add_child(lug)

	# Twin forged-iron vise pillars clamping the ends of the bar
	for sx in [-0.78, 0.78]:
		var anvil := MeshInstance3D.new()
		var am := BoxMesh.new()
		am.size = Vector3(0.18, 0.78, 0.32)
		anvil.mesh = am
		anvil.material_override = iron_mat
		anvil.position = Vector3(sx, plinth_h + 0.39, 0.0)
		station.add_child(anvil)

		var jaw := MeshInstance3D.new()
		var jm := BoxMesh.new()
		jm.size = Vector3(0.14, 0.22, 0.26)
		jaw.mesh = jm
		jaw.material_override = copper_mat
		jaw.position = Vector3(sx, plinth_h + 0.75, 0.0)
		station.add_child(jaw)

	# 2. Volumetric Thermal Phase-Change Steel Bar
	var bar := LimbaThermalBarMesh.new()
	bar.name = "ThermalSteelBar"
	bar.position = Vector3(0.0, plinth_h, 0.0)
	var bar_mat := ShaderMaterial.new()
	bar_mat.shader = load("res://shaders/thermal_metal.gdshader")
	bar_mat.set_shader_parameter("heatmap_mix", 0.0)
	bar.material_override = bar_mat
	station.add_child(bar)

	# 3. Three Tactile Physical Plinth Buttons: HEAT, QUENCH, RESTORE
	var btn_heat := _make_plinth_button(station, Vector3(-0.34, plinth_h, 0.50), "HEAT", Color(0.96, 0.34, 0.08))
	var btn_quench := _make_plinth_button(station, Vector3(0.00, plinth_h, 0.50), "QUENCH", Color(0.18, 0.66, 0.92))
	var btn_restore := _make_plinth_button(station, Vector3(0.34, plinth_h, 0.50), "RESTORE", Color(0.90, 0.64, 0.16))

	# 4. Museum Plaque
	var plaque := build_exhibit_plaque(
		station,
		Vector3(-1.55, 0.0, 0.78),
		0.36,
		"04  THERMAL PHASE-CHANGE FORGE",
		"394× Live SNH Modulus Swing · Sculpt & Quench-Lock",
		"Press HEAT to melt the forged steel ingot 394× softer in place with zero matrix rebuilds.\n\nLeft-drag to bend or twist the glowing molten bar, then hit QUENCH to flash-cool and lock your sculpted shape solid."
	)

	var xform := Transform3D(Basis(Vector3.UP, bay_yaw), bay_pos)
	return {
		"station": station,
		"bay_pos": bay_pos,
		"bay_yaw": bay_yaw,
		"bar": bar,
		"bar_mat": bar_mat,
		"coil_mat": coil_mat,
		"heat_world_pos": xform * Vector3(-0.34, plinth_h + 0.07, 0.50),
		"heat_cap": btn_heat["cap"],
		"heat_mat": btn_heat["mat"],
		"quench_world_pos": xform * Vector3(0.00, plinth_h + 0.07, 0.50),
		"quench_cap": btn_quench["cap"],
		"restore_world_pos": xform * Vector3(0.34, plinth_h + 0.07, 0.50),
		"restore_cap": btn_restore["cap"],
		"plaque_telemetry": plaque["telemetry_label"],
		"plaque_viewport": plaque["viewport"],
	}

static func build_saddle_canopy_station(parent: Node3D) -> Dictionary:
	# Spoke 180 deg (West): faces inward toward center plinth (+X)
	var bay_pos := Vector3(-5.75, 0.0, 0.0)
	var bay_yaw := PI * 0.5

	var station := Node3D.new()
	station.name = "Station_05_SaddleCanopy"
	station.position = bay_pos
	station.rotation.y = bay_yaw
	parent.add_child(station)

	var stone_mat := make_mat(Color(0.66, 0.63, 0.58), 0.50, 0.0)
	var bronze_mat := make_mat(Color(0.68, 0.55, 0.35), 0.26, 0.78)
	var steel_mat := make_mat(Color(0.16, 0.17, 0.19), 0.34, 0.75)

	# 1. Circular architectural plaza pad + 4 alternating high/low masts
	var plinth_h := 0.10
	var pad := MeshInstance3D.new()
	var pm := CylinderMesh.new()
	pm.top_radius = 1.62
	pm.bottom_radius = 1.70
	pm.height = plinth_h
	pm.radial_segments = 64
	pad.mesh = pm
	pad.material_override = stone_mat
	pad.position = Vector3(0.0, plinth_h * 0.5, 0.0)
	station.add_child(pad)

	var rim := MeshInstance3D.new()
	var rm := TorusMesh.new()
	rm.inner_radius = 1.56
	rm.outer_radius = 1.63
	rm.rings = 64
	rm.ring_segments = 14
	rim.mesh = rm
	rim.material_override = bronze_mat
	rim.position = Vector3(0.0, plinth_h + 0.025, 0.0)
	station.add_child(rim)

	# 4 corner masts matching LimbaSaddleCanopyMesh corners (+-1.19, y_high=2.04, y_low=0.92)
	var corners := [
		Vector3(-1.19, 2.04, -1.19),
		Vector3( 1.19, 2.04,  1.19),
		Vector3( 1.19, 0.92, -1.19),
		Vector3(-1.19, 0.92,  1.19),
	]
	for c in corners:
		var mast := MeshInstance3D.new()
		var mm := CylinderMesh.new()
		mm.top_radius = 0.028
		mm.bottom_radius = 0.036
		mm.height = c.y + 0.12
		mm.radial_segments = 20
		mast.mesh = mm
		mast.material_override = steel_mat
		mast.position = Vector3(c.x, plinth_h + (c.y + 0.12) * 0.5, c.z)
		station.add_child(mast)

		var cap := MeshInstance3D.new()
		var sm := SphereMesh.new()
		sm.radius = 0.048
		sm.height = 0.096
		cap.mesh = sm
		cap.material_override = bronze_mat
		cap.position = Vector3(c.x, plinth_h + c.y + 0.02, c.z)
		station.add_child(cap)

	# 2. Prestressed Saddle Canopy Mesh
	var canopy := LimbaSaddleCanopyMesh.new()
	canopy.name = "PrestressedSaddleCanopy"
	canopy.position = Vector3(0.0, plinth_h, 0.0)
	var canopy_mat := ShaderMaterial.new()
	canopy_mat.shader = load("res://shaders/saddle_membrane.gdshader")
	canopy_mat.set_shader_parameter("heatmap_mix", 0.0)
	canopy.material_override = canopy_mat
	station.add_child(canopy)

	# 3. 6 Gleaming Metallic Ball Visuals synced directly to canopy simulation
	var ball_nodes: Array[MeshInstance3D] = []
	var chrome_mat := make_mat(Color(0.84, 0.86, 0.89), 0.12, 0.96)
	var brass_mat := make_mat(Color(0.88, 0.68, 0.28), 0.16, 0.94)
	for bi in range(6):
		var bm_mi := MeshInstance3D.new()
		var bsm := SphereMesh.new()
		bsm.radius = canopy.get_ball_radius()
		bsm.height = canopy.get_ball_radius() * 2.0
		bsm.radial_segments = 32
		bsm.rings = 16
		bm_mi.mesh = bsm
		bm_mi.material_override = chrome_mat if (bi % 2 == 0) else brass_mat
		bm_mi.visible = false
		canopy.add_child(bm_mi)
		ball_nodes.append(bm_mi)

	# 4. Physical Plinth Buttons: LAUNCH, CLEAR
	var btn_launch := _make_plinth_button(station, Vector3(0.42, plinth_h, 1.38), "LAUNCH", Color(0.18, 0.78, 0.44))
	var btn_clear := _make_plinth_button(station, Vector3(0.76, plinth_h, 1.24), "CLEAR", Color(0.90, 0.62, 0.16))

	# 5. Museum Plaque
	var plaque := build_exhibit_plaque(
		station,
		Vector3(-1.82, 0.0, 1.22),
		0.40,
		"05  PRESTRESSED SADDLE CANOPY",
		"Two-Way Rigid Impact · Anticlastic Membrane Waves",
		"A 4-mast pre-tensioned hyperbolic paraboloid membrane with 6× stiffer edge cables and 0% global damping.\n\nClick LAUNCH or right-click the canopy to drop metallic spheres, or left-drag to pluck it like a drum."
	)

	var xform := Transform3D(Basis(Vector3.UP, bay_yaw), bay_pos)
	return {
		"station": station,
		"bay_pos": bay_pos,
		"bay_yaw": bay_yaw,
		"canopy": canopy,
		"canopy_mat": canopy_mat,
		"ball_nodes": ball_nodes,
		"launch_world_pos": xform * Vector3(0.42, plinth_h + 0.07, 1.38),
		"launch_cap": btn_launch["cap"],
		"clear_world_pos": xform * Vector3(0.76, plinth_h + 0.07, 1.24),
		"clear_cap": btn_clear["cap"],
		"plaque_telemetry": plaque["telemetry_label"],
		"plaque_viewport": plaque["viewport"],
	}

static func build_torsion_towel_station(parent: Node3D) -> Dictionary:
	# Spoke +60 deg (Front-Right): faces inward toward center plinth
	var bay_pos := Vector3(2.85, 0.0, 4.94)
	var bay_yaw := -5.0 * PI / 6.0

	var station := Node3D.new()
	station.name = "Station_06_TorsionTowel"
	station.position = bay_pos
	station.rotation.y = bay_yaw
	parent.add_child(station)

	var stone_mat := make_mat(Color(0.66, 0.63, 0.58), 0.50, 0.0)
	var bronze_mat := make_mat(Color(0.68, 0.55, 0.35), 0.26, 0.78)
	var steel_mat := make_mat(Color(0.16, 0.17, 0.19), 0.36, 0.74)

	var plinth_h := 0.10
	var curb := MeshInstance3D.new()
	var cm := BoxMesh.new()
	cm.size = Vector3(2.68, plinth_h, 1.26)
	curb.mesh = cm
	curb.material_override = stone_mat
	curb.position = Vector3(0.0, plinth_h * 0.5, 0.0)
	station.add_child(curb)

	# Overhead slide rail + twin motorized sliding bronze rotary clamps
	for sx in [-1.18, 1.18]:
		var leg := MeshInstance3D.new()
		var lm := CylinderMesh.new()
		lm.top_radius = 0.036
		lm.bottom_radius = 0.042
		lm.height = 1.98
		lm.radial_segments = 20
		leg.mesh = lm
		leg.material_override = steel_mat
		leg.position = Vector3(sx, plinth_h + 0.99, 0.0)
		station.add_child(leg)

	var guide_bar := MeshInstance3D.new()
	var gm := CylinderMesh.new()
	gm.top_radius = 0.024
	gm.bottom_radius = 0.024
	gm.height = 2.46
	guide_bar.mesh = gm
	guide_bar.material_override = bronze_mat
	guide_bar.position = Vector3(0.0, plinth_h + 1.96, 0.0)
	guide_bar.rotation.z = PI * 0.5
	station.add_child(guide_bar)

	# Horizontal drive-shaft guide rail connecting both motorized clamp hubs to the frame legs
	var drive_rail := MeshInstance3D.new()
	var drm := CylinderMesh.new()
	drm.top_radius = 0.016
	drm.bottom_radius = 0.016
	drm.height = 2.36
	drive_rail.mesh = drm
	drive_rail.material_override = steel_mat
	drive_rail.position = Vector3(0.0, plinth_h + 1.42, -0.235)
	drive_rail.rotation.z = PI * 0.5
	station.add_child(drive_rail)

	for sx in [-1.18, 1.18]:
		var bracket := MeshInstance3D.new()
		var bkm := BoxMesh.new()
		bkm.size = Vector3(0.06, 0.08, 0.28)
		bracket.mesh = bkm
		bracket.material_override = steel_mat
		bracket.position = Vector3(sx, plinth_h + 1.42, -0.12)
		station.add_child(bracket)

	var clamp_left := Node3D.new()
	clamp_left.position = Vector3(-0.92, plinth_h + 1.42, 0.0)
	station.add_child(clamp_left)
	var clamp_right := Node3D.new()
	clamp_right.position = Vector3(0.92, plinth_h + 1.42, 0.0)
	station.add_child(clamp_right)

	for cl in [clamp_left, clamp_right]:
		var ring := MeshInstance3D.new()
		var rtm := TorusMesh.new()
		rtm.inner_radius = 0.185
		rtm.outer_radius = 0.222
		rtm.rings = 36
		rtm.ring_segments = 14
		ring.mesh = rtm
		ring.material_override = bronze_mat
		ring.rotation.z = PI * 0.5
		cl.add_child(ring)
		# Spoke bar so user visibly sees the motorized clamp turning!
		var spoke := MeshInstance3D.new()
		var spm := BoxMesh.new()
		spm.size = Vector3(0.028, 0.39, 0.028)
		spoke.mesh = spm
		spoke.material_override = steel_mat
		cl.add_child(spoke)
		# Hub arm connecting ring back to the overhead rail
		var hub := MeshInstance3D.new()
		var hbm := BoxMesh.new()
		hbm.size = Vector3(0.07, 0.07, 0.07)
		hub.mesh = hbm
		hub.material_override = bronze_mat
		hub.position = Vector3(0.0, 0.0, 0.0)
		cl.add_child(hub)

	# Sliceable Torsion-Buckling Towel
	var towel := LimbaTorsionTowelMesh.new()
	towel.name = "TorsionTowel"
	towel.position = Vector3(0.0, plinth_h, 0.0)
	var towel_mat := ShaderMaterial.new()
	towel_mat.shader = load("res://shaders/terry_towel.gdshader")
	towel_mat.set_shader_parameter("heatmap_mix", 0.0)
	towel.material_override = towel_mat
	station.add_child(towel)

	var btn_twist := _make_plinth_button(station, Vector3(-0.34, plinth_h, 0.44), "TWIST", Color(0.18, 0.78, 0.44))
	var btn_unwind := _make_plinth_button(station, Vector3(0.00, plinth_h, 0.44), "UNWIND", Color(0.22, 0.64, 0.90))
	var btn_restore := _make_plinth_button(station, Vector3(0.34, plinth_h, 0.44), "RESTORE", Color(0.90, 0.62, 0.16))

	var plaque := build_exhibit_plaque(
		station,
		Vector3(-1.68, 0.0, 0.72),
		0.36,
		"06  SLICEABLE TORSION TOWEL",
		"Yoshimura Buckling · Supercoiling · Snap-Back Slice",
		"Motorized bronze rings twist a hollow woven linen sleeve past bifurcation into tight self-contacting supercoils.\n\nRight-drag to slice straight through the wrung towel under peak torsion and watch the halves whip back!"
	)

	var xform := Transform3D(Basis(Vector3.UP, bay_yaw), bay_pos)
	return {
		"station": station,
		"bay_pos": bay_pos,
		"bay_yaw": bay_yaw,
		"towel": towel,
		"towel_mat": towel_mat,
		"clamp_left": clamp_left,
		"clamp_right": clamp_right,
		"plinth_h": plinth_h,
		"twist_world_pos": xform * Vector3(-0.34, plinth_h + 0.07, 0.44),
		"twist_cap": btn_twist["cap"],
		"twist_mat": btn_twist["mat"],
		"unwind_world_pos": xform * Vector3(0.00, plinth_h + 0.07, 0.44),
		"unwind_cap": btn_unwind["cap"],
		"restore_world_pos": xform * Vector3(0.34, plinth_h + 0.07, 0.44),
		"restore_cap": btn_restore["cap"],
		"plaque_telemetry": plaque["telemetry_label"],
		"plaque_viewport": plaque["viewport"],
	}

static func build_silk_ring_station(parent: Node3D) -> Dictionary:
	# Spoke +120 deg (Front-Left): faces inward toward center plinth
	var bay_pos := Vector3(-2.85, 0.0, 4.94)
	var bay_yaw := 5.0 * PI / 6.0

	var station := Node3D.new()
	station.name = "Station_07_SilkRing"
	station.position = bay_pos
	station.rotation.y = bay_yaw
	parent.add_child(station)

	var stone_mat := make_mat(Color(0.66, 0.63, 0.58), 0.50, 0.0)
	var gold_mat := make_mat(Color(0.95, 0.76, 0.24), 0.14, 0.98)
	var steel_mat := make_mat(Color(0.16, 0.17, 0.19), 0.36, 0.74)

	var plinth_h := 0.10
	var pad := MeshInstance3D.new()
	var pm := BoxMesh.new()
	pm.size = Vector3(2.80, plinth_h, 1.38)
	pad.mesh = pm
	pad.material_override = stone_mat
	pad.position = Vector3(0.0, plinth_h * 0.5, 0.0)
	station.add_child(pad)

	# Sleek minimalist pedestal stem + bronze collar holding the gleaming 24k Gold Ring at y = plinth_h + 1.38
	var collar := MeshInstance3D.new()
	var clm := CylinderMesh.new()
	clm.top_radius = 0.065
	clm.bottom_radius = 0.095
	clm.height = 0.045
	clm.radial_segments = 28
	collar.mesh = clm
	collar.material_override = gold_mat
	collar.position = Vector3(0.0, plinth_h + 0.0225, 0.0)
	station.add_child(collar)

	var stem := MeshInstance3D.new()
	var stm := CylinderMesh.new()
	stm.top_radius = 0.020
	stm.bottom_radius = 0.026
	stm.height = 1.13
	stm.radial_segments = 20
	stem.mesh = stm
	stem.material_override = steel_mat
	stem.position = Vector3(0.0, plinth_h + 0.565, 0.0)
	station.add_child(stem)

	var gold_ring := MeshInstance3D.new()
	var grm := TorusMesh.new()
	grm.inner_radius = 0.193
	grm.outer_radius = 0.257
	grm.rings = 64
	grm.ring_segments = 24
	gold_ring.mesh = grm
	gold_ring.material_override = gold_mat
	gold_ring.position = Vector3(0.0, plinth_h + 1.38, 0.0)
	gold_ring.rotation.z = PI * 0.5 # Axis along X -> ring lies cleanly in YZ plane!
	station.add_child(gold_ring)

	# Iridescent Emerald Charmeuse Silk
	var silk := LimbaSilkRingMesh.new()
	silk.name = "EmeraldSilk"
	silk.position = Vector3(0.0, plinth_h, 0.0)
	var silk_mat := ShaderMaterial.new()
	silk_mat.shader = load("res://shaders/emerald_silk.gdshader")
	silk_mat.set_shader_parameter("heatmap_mix", 0.0)
	silk.material_override = silk_mat
	station.add_child(silk)

	var btn_pull := _make_plinth_button(station, Vector3(-0.20, plinth_h, 0.50), "PULL", Color(0.10, 0.74, 0.48))
	var btn_restore := _make_plinth_button(station, Vector3(0.20, plinth_h, 0.50), "RESTORE", Color(0.90, 0.62, 0.16))

	# Hidden easter-egg button tucked behind Exhibit 07's plinth (facing outer gallery wall)
	var btn_jelly_egg := _make_plinth_button(station, Vector3(0.0, plinth_h, -0.56), "JELLY?", Color(0.96, 0.22, 0.66))
	btn_jelly_egg["root"].rotation.y = PI

	var plaque := build_exhibit_plaque(
		station,
		Vector3(-1.72, 0.0, 0.78),
		0.36,
		"07  SILK THROUGH 24K GOLD RING",
		"Exact Torus Contact · Cinch & Exit Bloom",
		"Iridescent emerald charmeuse silk gliding through a tight 24k gold ring with zero clipping and 0% global damping.\n\nLeft-drag any corner through the ring yourself, or tap PULL to watch it cinch and bloom onto the plinth."
	)

	var xform := Transform3D(Basis(Vector3.UP, bay_yaw), bay_pos)
	return {
		"station": station,
		"bay_pos": bay_pos,
		"bay_yaw": bay_yaw,
		"silk": silk,
		"silk_mat": silk_mat,
		"pull_world_pos": xform * Vector3(-0.20, plinth_h + 0.07, 0.50),
		"pull_cap": btn_pull["cap"],
		"restore_world_pos": xform * Vector3(0.20, plinth_h + 0.07, 0.50),
		"restore_cap": btn_restore["cap"],
		"jelly_egg_world_pos": xform * Vector3(0.0, plinth_h + 0.07, -0.56),
		"jelly_egg_cap": btn_jelly_egg["cap"],
		"jelly_egg_mat": btn_jelly_egg["mat"],
		"plaque_telemetry": plaque["telemetry_label"],
		"plaque_viewport": plaque["viewport"],
	}
