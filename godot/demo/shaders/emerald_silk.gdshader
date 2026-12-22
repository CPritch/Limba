shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;

uniform float heatmap_mix : hint_range(0.0, 1.0) = 0.0;

varying vec2 v_uv;
varying float v_strain;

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
}

void fragment() {
	float ndotv = clamp(abs(dot(normalize(NORMAL), normalize(VIEW))), 0.0, 1.0);
	float fresnel = pow(1.0 - ndotv, 2.2);

	// Fine iridescent emerald charmeuse silk weave + subtle antique-gold stitched hem border
	float sheen_w = sin(v_uv.x * 360.0) * sin(v_uv.y * 360.0) * 0.5 + 0.5;
	float edge = 1.0 - smoothstep(0.014, 0.028, min(min(v_uv.x, 1.0 - v_uv.x), min(v_uv.y, 1.0 - v_uv.y)));

	vec3 deep_emerald = vec3(0.015, 0.28, 0.19);
	vec3 bright_teal = vec3(0.08, 0.66, 0.44);
	vec3 gold_sheen = vec3(0.76, 0.62, 0.24);

	vec3 silk = mix(deep_emerald, bright_teal, fresnel * 0.85) * (0.94 + 0.10 * sheen_w);
	silk = mix(silk, gold_sheen, edge * 0.88);
	if (!FRONT_FACING) silk *= 0.78;

	vec3 heat_col = strain_ramp(clamp(v_strain, 0.0, 1.0));
	ALBEDO = mix(silk, heat_col, heatmap_mix);
	METALLIC = mix(mix(0.18 + 0.25 * fresnel, 0.72, edge), 0.06, heatmap_mix);
	ROUGHNESS = mix(0.22 - 0.06 * fresnel, 0.36, heatmap_mix);
	SPECULAR = 0.78;
	CLEARCOAT = mix(0.45, 0.08, heatmap_mix);
	CLEARCOAT_ROUGHNESS = 0.18;
	BACKLIGHT = mix(vec3(0.04, 0.38, 0.24) * (1.0 - 0.7 * edge), heat_col * 0.10, heatmap_mix);
	EMISSION = heat_col * (0.04 * heatmap_mix);
}
