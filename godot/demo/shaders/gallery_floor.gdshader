shader_type spatial;
render_mode diffuse_burley, specular_schlick_ggx;

uniform vec3 stone_color : source_color = vec3(0.56, 0.53, 0.48);
uniform vec3 inlay_color : source_color = vec3(0.42, 0.39, 0.35);
uniform vec3 brass_color : source_color = vec3(0.68, 0.54, 0.32);

varying vec3 v_world_pos;

float hash21(vec2 p) {
	p = fract(p * vec2(123.34, 456.21));
	p += dot(p, p + 45.32);
	return fract(p.x * p.y);
}

void vertex() {
	v_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	vec2 xz = v_world_pos.xz;
	float r = length(xz);
	float ang = atan(xz.y, xz.x);

	// Fine architectural honed terrazzo / limestone grain
	vec2 cell = floor(xz * 26.0);
	float speck = hash21(cell);
	float speck2 = hash21(floor(xz * 58.0));
	float grain = (speck - 0.5) * 0.032 + (speck2 - 0.5) * 0.018;

	// Large subtle gallery stone slab joints
	vec2 slab = abs(fract(xz * 0.5 + 0.5) - 0.5);
	float joint = 1.0 - smoothstep(0.0025, 0.0065, min(slab.x, slab.y));

	// Concentric museum rotunda rings around central Tube Man plinth
	float ring1 = 1.0 - smoothstep(0.008, 0.020, abs(r - 1.55));
	float ring2 = 1.0 - smoothstep(0.010, 0.026, abs(r - 4.80));
	float ring3 = 1.0 - smoothstep(0.012, 0.030, abs(r - 9.20));

	// 6 radial spokes starring off from the central plinth toward future exhibit bays
	float sector = abs(fract((ang / (2.0 * PI)) * 6.0 + 0.5) - 0.5) * (2.0 * PI / 6.0) * r;
	float spoke_mask = smoothstep(1.52, 1.65, r) * (1.0 - smoothstep(9.10, 9.25, r));
	float spoke = (1.0 - smoothstep(0.008, 0.022, sector)) * spoke_mask;

	// Soft subtle radial warmth right under the central skylight
	float center_warmth = exp(-r * r * 0.025) * 0.04;

	vec3 col = stone_color + vec3(grain) + vec3(center_warmth, center_warmth * 0.9, center_warmth * 0.7);
	col = mix(col, inlay_color, joint * 0.28);

	float brass_line = clamp(max(max(ring1, ring2), max(ring3, spoke * 0.78)), 0.0, 1.0);
	col = mix(col, brass_color, brass_line * 0.85);

	ALBEDO = col;
	METALLIC = brass_line * 0.65;
	ROUGHNESS = mix(0.52 + grain * 1.4, 0.28, brass_line);
	SPECULAR = 0.42;
}
