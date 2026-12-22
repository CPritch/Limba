shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;

uniform float heatmap_mix : hint_range(0.0, 1.0) = 0.0;

varying vec3 v_jelly_col;
varying float v_strain;

vec3 strain_ramp(float t) {
	vec3 c0 = vec3(0.06, 0.10, 0.40);
	vec3 c1 = vec3(0.03, 0.56, 0.72);
	vec3 c2 = vec3(0.92, 0.58, 0.06);
	vec3 c3 = vec3(0.88, 0.16, 0.04);
	if (t < 0.33) {
		return mix(c0, c1, t / 0.33);
	} else if (t < 0.68) {
		return mix(c1, c2, (t - 0.33) / 0.35);
	} else {
		return mix(c2, c3, (t - 0.68) / 0.32);
	}
}

void vertex() {
	v_jelly_col = COLOR.rgb;
	v_strain = COLOR.a;
}

void fragment() {
	float ndotv = clamp(abs(dot(normalize(NORMAL), normalize(VIEW))), 0.0, 1.0);
	float fresnel = pow(1.0 - ndotv, 2.2);

	// Rich deep translucent gummy jelly: saturated jewel core + bright sunlit Fresnel edge
	vec3 core_col = v_jelly_col * 0.68;
	vec3 rim_col = min(v_jelly_col * 1.45 + vec3(0.10, 0.09, 0.08), vec3(1.0));
	vec3 gummy_col = mix(core_col, rim_col, fresnel * 0.65);

	vec3 heat_col = strain_ramp(clamp(v_strain, 0.0, 1.0));
	vec3 final_col = mix(gummy_col, heat_col, heatmap_mix);

	ALBEDO = final_col;
	ROUGHNESS = mix(0.07, 0.32, heatmap_mix);
	METALLIC = 0.0;
	SPECULAR = 0.78;
	CLEARCOAT = mix(1.0, 0.18, heatmap_mix);
	CLEARCOAT_ROUGHNESS = 0.05;
	BACKLIGHT = mix(v_jelly_col * 0.38, heat_col * 0.14, heatmap_mix);
	EMISSION = heat_col * (0.04 * heatmap_mix);
}
