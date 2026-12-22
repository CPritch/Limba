shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;

uniform vec3 base_color : source_color = vec3(0.84, 0.085, 0.035);
uniform float heatmap_mix : hint_range(0.0, 1.0) = 0.0;
uniform float weave_scale = 210.0;

varying vec3 v_rest_pos;
varying vec2 v_face_uv;
varying float v_stiff;
varying float v_front_z;

void vertex() {
	// UV = (rest_x, rest_z), COLOR.b = rest_y / 2.6 -> seamless 3D rest coordinates
	v_rest_pos = vec3(UV.x, COLOR.b * 2.6, UV.y);
	v_face_uv = UV2;
	v_stiff = COLOR.r;
	v_front_z = COLOR.g;
}

vec3 stiffness_ramp(float t) {
	// Saturated perceptual ramp: deep indigo (collapsed 0.25 N/m) -> teal -> vivid gold -> warm amber-orange (pressurized 34 N/m)
	vec3 c0 = vec3(0.05, 0.09, 0.38);
	vec3 c1 = vec3(0.02, 0.52, 0.68);
	vec3 c2 = vec3(0.88, 0.56, 0.06);
	vec3 c3 = vec3(0.84, 0.20, 0.04);
	if (t < 0.33) {
		return mix(c0, c1, t / 0.33);
	} else if (t < 0.68) {
		return mix(c1, c2, (t - 0.33) / 0.35);
	} else {
		return mix(c2, c3, (t - 0.68) / 0.32);
	}
}

float sd_ellipse(vec2 p, vec2 c, vec2 r) {
	vec2 q = (p - c) / r;
	return (length(q) - 1.0) * min(r.x, r.y);
}

void fragment() {
	// Seamless 3D ripstop nylon cross-weave micro-pattern in rest space
	float w_h = sin(v_rest_pos.y * weave_scale);
	float w_v = sin((v_rest_pos.x + v_rest_pos.z) * weave_scale * 0.75) *
	            cos((v_rest_pos.x - v_rest_pos.z) * weave_scale * 0.75);
	float weave = 0.5 + 0.5 * (0.55 * w_h + 0.45 * w_v);
	float grid_rib = smoothstep(0.84, 0.98, abs(w_h)) + smoothstep(0.86, 0.99, abs(w_v));
	grid_rib = clamp(grid_rib, 0.0, 1.0);

	// Slight sheen and ripstop micro-contrast on coral-vermilion nylon
	vec3 nylon_col = base_color * (0.94 + 0.10 * weave) + vec3(0.035, 0.010, 0.004) * grid_rib;
	float rough = 0.29 - 0.05 * grid_rib;
	float spec = 0.56;

	// Analytical anti-aliased sky-dancer face decal on front upper torso (+Z)
	vec4 face = vec4(0.0);
	float eye_gloss = 0.0;
	if (v_front_z > 0.32 && v_face_uv.x > -0.05 && v_face_uv.x < 1.05 && v_face_uv.y > -0.05 && v_face_uv.y < 1.05) {
		vec2 uv = v_face_uv;
		float aa = max(length(fwidth(uv)) * 1.1, 0.0045);

		// Helper macro-style blending for crisp layered vector strokes
		// 1. Left & Right cartoon eyes (sclera + pupil + specular catchlight)
		for (int e = 0; e < 2; e++) {
			float cx = (e == 0) ? 0.365 : 0.635;
			float cy = 0.66;

			float d_white = sd_ellipse(uv, vec2(cx, cy), vec2(0.072, 0.095));
			float a_w = smoothstep(aa, -aa, d_white);
			face.rgb = mix(face.rgb, vec3(0.95, 0.95, 0.93), a_w);
			face.a = max(face.a, a_w);

			float d_pupil = sd_ellipse(uv, vec2(cx, cy + 0.008), vec2(0.044, 0.060));
			float a_p = smoothstep(aa, -aa, d_pupil);
			face.rgb = mix(face.rgb, vec3(0.018, 0.020, 0.026), a_p);
			face.a = max(face.a, a_p);
			eye_gloss = max(eye_gloss, a_p);

			float d_hi = sd_ellipse(uv, vec2(cx - 0.014, cy + 0.032), vec2(0.015, 0.019));
			float a_h = smoothstep(aa * 0.85, -aa * 0.85, d_hi);
			face.rgb = mix(face.rgb, vec3(1.0), a_h);
			face.a = max(face.a, a_h);

			// Joyful arched eyebrows
			float tilt = (e == 0) ? 0.18 : -0.18;
			float du = uv.x - cx;
			float dv = (uv.y - 0.815) - tilt * du + 1.4 * du * du;
			float d_brow = max(abs(dv) - 0.015, abs(du) - 0.070);
			float a_b = smoothstep(aa, -aa, d_brow);
			face.rgb = mix(face.rgb, vec3(0.022, 0.022, 0.028), a_b);
			face.a = max(face.a, a_b);
		}

		// 2. Big cheerful open-mouth U-smile + rose tongue arc
		float du_m = (uv.x - 0.50) / 0.195;
		float dv_m = (uv.y - 0.435) / 0.145;
		float ell = (length(vec2(du_m, dv_m)) - 1.0) * 0.16;
		float top_lip = uv.y - (0.455 - 0.025 * du_m * du_m);
		float d_mouth = max(ell, top_lip);
		float a_m = smoothstep(aa, -aa, d_mouth - 0.012);
		face.rgb = mix(face.rgb, vec3(0.018, 0.018, 0.024), a_m);
		face.a = max(face.a, a_m);

		float d_tongue = max(sd_ellipse(uv, vec2(0.50, 0.305), vec2(0.115, 0.068)), d_mouth + 0.005);
		float a_t = smoothstep(aa, -aa, d_tongue);
		face.rgb = mix(face.rgb, vec3(0.58, 0.075, 0.12), a_t);
		face.a = max(face.a, a_t);

		// Soft edge fade near azimuth boundary
		face.a *= smoothstep(0.32, 0.45, v_front_z);
	}

	vec3 lit_nylon = mix(nylon_col, face.rgb, face.a);
	vec3 heat_col = stiffness_ramp(clamp(v_stiff, 0.0, 1.0));
	// Keep subtle face readability even when stiffness heatmap is active
	vec3 heat_with_face = mix(heat_col, mix(heat_col, face.rgb, 0.40), face.a);

	vec3 final_albedo = mix(lit_nylon, heat_with_face, heatmap_mix);
	if (!FRONT_FACING) {
		final_albedo *= 0.68;
	}

	ALBEDO = final_albedo;
	ROUGHNESS = mix(mix(rough, 0.14, eye_gloss * (1.0 - heatmap_mix)), 0.36, heatmap_mix);
	SPECULAR = spec;
	CLEARCOAT = mix(0.22, 0.08, heatmap_mix);
	CLEARCOAT_ROUGHNESS = 0.22;
	// Lightweight backlit ripstop translucency (no heavy SSS pass, runs fast everywhere)
	BACKLIGHT = mix(vec3(0.42, 0.07, 0.025) * (1.0 - 0.85 * face.a), heat_col * 0.12, heatmap_mix);
	EMISSION = heat_col * (0.04 * heatmap_mix);
}
