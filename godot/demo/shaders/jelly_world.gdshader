shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;

uniform vec3 jelly_color : source_color = vec3(0.95, 0.22, 0.56);
uniform float wobble_amp : hint_range(0.0, 0.2) = 0.028;
uniform float wobble_shock : hint_range(0.0, 1.0) = 0.0;
uniform float phase_offset = 0.0;

void vertex() {
	if (wobble_amp > 0.0001) {
		vec3 wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
		float h_scale = clamp(wp.y * 0.45, 0.0, 1.4);
		float amp = wobble_amp * (1.0 + 2.6 * wobble_shock) * h_scale;
		float t = TIME * 6.2 + phase_offset;
		float sx = sin(t + wp.y * 3.1 + wp.z * 1.4) * amp;
		float sz = cos(t * 0.92 + wp.y * 2.8 + wp.x * 1.4) * amp;
		float sy = sin(t * 1.35 + wp.x * 1.8 - wp.z * 1.8) * (amp * 0.35);
		VERTEX += vec3(sx, sy, sz);
	}
}

void fragment() {
	float ndotv = clamp(abs(dot(normalize(NORMAL), normalize(VIEW))), 0.0, 1.0);
	float fresnel = pow(1.0 - ndotv, 2.2);

	vec3 core_col = jelly_color * 0.70;
	vec3 rim_col = min(jelly_color * 1.50 + vec3(0.12, 0.11, 0.10), vec3(1.0));
	ALBEDO = mix(core_col, rim_col, fresnel * 0.68);
	ROUGHNESS = 0.06;
	METALLIC = 0.0;
	SPECULAR = 0.82;
	CLEARCOAT = 1.0;
	CLEARCOAT_ROUGHNESS = 0.04;
	BACKLIGHT = jelly_color * 0.44;
	EMISSION = jelly_color * (0.06 + 0.14 * wobble_shock);
}
