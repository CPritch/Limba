shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;

uniform float heatmap_mix : hint_range(0.0, 1.0) = 0.0;

varying vec2 v_uv;
varying float v_wave;

vec3 wave_ramp(float t) {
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
	v_wave = COLOR.r;
}

void fragment() {
	// Architectural PTFE tension membrane with subtle radial seam panels & bronze edge cable trim
	vec2 g = abs(fract(v_uv * 8.0 + 0.5) - 0.5);
	float seam = 1.0 - smoothstep(0.008, 0.022, min(g.x, g.y));
	float edge = 1.0 - smoothstep(0.015, 0.035, min(min(v_uv.x, 1.0 - v_uv.x), min(v_uv.y, 1.0 - v_uv.y)));

	vec3 canvas = vec3(0.86, 0.84, 0.79);
	vec3 col = mix(canvas, vec3(0.70, 0.67, 0.62), seam * 0.38);
	col = mix(col, vec3(0.68, 0.55, 0.35), edge * 0.85);
	if (!FRONT_FACING) col *= 0.86;

	vec3 heat_col = wave_ramp(clamp(v_wave, 0.0, 1.0));
	ALBEDO = mix(col, heat_col, heatmap_mix);
	METALLIC = mix(edge * 0.60, 0.05, heatmap_mix);
	ROUGHNESS = mix(0.42, 0.35, heatmap_mix);
	BACKLIGHT = mix(vec3(0.32, 0.30, 0.25), heat_col * 0.12, heatmap_mix);
	EMISSION = heat_col * (0.04 * heatmap_mix);
}
