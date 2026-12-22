shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;

uniform float heatmap_mix : hint_range(0.0, 1.0) = 0.0;

varying vec2 v_uv;
varying float v_strain;
varying vec2 v_sc;

vec3 strain_ramp(float t) {
	vec3 c0 = vec3(0.06, 0.10, 0.40);
	vec3 c1 = vec3(0.03, 0.56, 0.72);
	vec3 c2 = vec3(0.92, 0.58, 0.06);
	vec3 c3 = vec3(0.88, 0.16, 0.04);
	if (t < 0.33) return mix(c0, c1, t / 0.33);
	if (t < 0.68) return mix(c1, c2, (t - 0.33) / 0.35);
	return mix(c2, c3, (t - 0.68) / 0.32);
}

void vertex() {
	v_uv = UV;
	v_strain = COLOR.r;
	v_sc = COLOR.gb * 2.0 - 1.0; // Seamless (sin(th0), cos(th0))
}

void fragment() {
	// Thick woven oatmeal-linen terry towel with helical-tracking stripes so twist & Yoshimura buckles pop!
	float th = atan(v_sc.x, v_sc.y);
	float rib_x = sin(v_uv.x * 220.0) * 0.5 + 0.5;
	float rib_t = sin(th * 42.0) * 0.5 + 0.5;
	float terry = 0.5 * rib_x + 0.5 * rib_t;

	// Crisp terracotta & slate axial/circumferential bands make twisting & supercoiling unmistakably legible
	float stripe_c = smoothstep(0.65, 0.78, abs(cos(th * 2.0)));
	float band_ends = smoothstep(0.06, 0.08, abs(v_uv.x - 0.14)) * smoothstep(0.06, 0.08, abs(v_uv.x - 0.86));

	vec3 linen = vec3(0.80, 0.75, 0.66) * (0.90 + 0.16 * terry);
	vec3 terracotta = vec3(0.64, 0.24, 0.15) * (0.90 + 0.16 * terry);
	vec3 slate = vec3(0.18, 0.24, 0.32) * (0.90 + 0.16 * terry);

	vec3 col = mix(linen, slate, (1.0 - band_ends) * 0.85);
	col = mix(col, terracotta, stripe_c * 0.55 * band_ends);
	if (!FRONT_FACING) col *= 0.74;

	vec3 heat_col = strain_ramp(clamp(v_strain, 0.0, 1.0));
	ALBEDO = mix(col, heat_col, heatmap_mix);
	ROUGHNESS = mix(0.82 - 0.08 * terry, 0.38, heatmap_mix);
	BACKLIGHT = mix(vec3(0.16, 0.14, 0.11), heat_col * 0.10, heatmap_mix);
	EMISSION = heat_col * (0.04 * heatmap_mix);
}
