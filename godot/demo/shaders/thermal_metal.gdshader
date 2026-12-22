shader_type spatial;
render_mode diffuse_burley, specular_schlick_ggx;

uniform float heatmap_mix : hint_range(0.0, 1.0) = 0.0;

varying float v_stiff;
varying float v_temp;
varying vec2 v_uv;

vec3 stiffness_ramp(float t) {
	vec3 c0 = vec3(0.05, 0.09, 0.38);
	vec3 c1 = vec3(0.02, 0.52, 0.68);
	vec3 c2 = vec3(0.88, 0.56, 0.06);
	vec3 c3 = vec3(0.84, 0.20, 0.04);
	if (t < 0.33) return mix(c0, c1, t / 0.33);
	if (t < 0.68) return mix(c1, c2, (t - 0.33) / 0.35);
	return mix(c2, c3, (t - 0.68) / 0.32);
}

vec3 blackbody_glow(float t) {
	// Physically inspired forge steel blackbody: dark charcoal -> cherry red -> molten orange -> white-yellow
	vec3 c0 = vec3(0.0);
	vec3 c1 = vec3(0.55, 0.03, 0.005);
	vec3 c2 = vec3(1.00, 0.26, 0.02);
	vec3 c3 = vec3(1.00, 0.62, 0.16);
	if (t < 0.30) return mix(c0, c1, smoothstep(0.06, 0.30, t));
	if (t < 0.70) return mix(c1, c2, (t - 0.30) / 0.40);
	return mix(c2, c3, (t - 0.70) / 0.30);
}

void vertex() {
	v_stiff = COLOR.r;
	v_temp = COLOR.g;
	v_uv = UV;
}

void fragment() {
	float grain = 0.5 + 0.5 * sin(v_uv.x * 52.0) * cos(v_uv.y * 44.0);
	vec3 cold_steel = vec3(0.20, 0.21, 0.23) * (0.90 + 0.16 * grain);
	vec3 glow = blackbody_glow(clamp(v_temp, 0.0, 1.0));

	vec3 heat_col = stiffness_ramp(clamp(v_stiff, 0.0, 1.0));
	ALBEDO = mix(mix(cold_steel, vec3(0.32, 0.12, 0.06), v_temp * 0.65), heat_col, heatmap_mix);
	METALLIC = mix(0.88 * (1.0 - 0.55 * v_temp), 0.10, heatmap_mix);
	ROUGHNESS = mix(0.34 + 0.12 * grain - 0.10 * v_temp, 0.36, heatmap_mix);
	EMISSION = mix(glow * (1.20 * v_temp), heat_col * 0.06, heatmap_mix);
}
