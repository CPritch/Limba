shader_type spatial;
render_mode blend_mix, depth_draw_never, cull_back, diffuse_burley, specular_schlick_ggx;

uniform float peek_mix : hint_range(0.0, 1.0) = 0.0;
uniform vec4 ripple_0 = vec4(0.0);
uniform vec4 ripple_1 = vec4(0.0);
uniform vec4 ripple_2 = vec4(0.0);
uniform vec4 ripple_3 = vec4(0.0);
uniform vec4 ripple_4 = vec4(0.0);
uniform vec4 ripple_5 = vec4(0.0);
uniform vec4 ripple_6 = vec4(0.0);
uniform vec4 ripple_7 = vec4(0.0);

varying vec3 v_local_pos;

float eval_contact(vec3 p, vec4 r) {
	if (r.w <= 0.005) return 0.0;
	float d = length(p - r.xyz);
	return exp(-d * d * 24.0) * r.w;
}

void vertex() {
	v_local_pos = VERTEX;
}

void fragment() {
	vec3 N = normalize(NORMAL);
	vec3 V = normalize(VIEW);
	float ndotv = clamp(abs(dot(N, V)), 0.0, 1.0);
	float fresnel = pow(1.0 - ndotv, 3.0);
	float rim_sharp = pow(1.0 - ndotv, 5.5);

	float contact = 0.0;
	contact += eval_contact(v_local_pos, ripple_0);
	contact += eval_contact(v_local_pos, ripple_1);
	contact += eval_contact(v_local_pos, ripple_2);
	contact += eval_contact(v_local_pos, ripple_3);
	contact += eval_contact(v_local_pos, ripple_4);
	contact += eval_contact(v_local_pos, ripple_5);
	contact += eval_contact(v_local_pos, ripple_6);
	contact += eval_contact(v_local_pos, ripple_7);
	contact = clamp(contact, 0.0, 1.0);

	// Clean crystal-clear borosilicate architectural glass:
	// ultra-transparent face-on so colorful jelly bunnies pop inside, crisp cool-tinted borosilicate rim!
	vec3 glass_tint = mix(vec3(0.86, 0.93, 0.97), vec3(0.42, 0.60, 0.70), fresnel);
	ALBEDO = glass_tint;
	METALLIC = 0.08;
	ROUGHNESS = mix(0.05, 0.14, contact * 0.6);
	SPECULAR = 0.95;
	EMISSION = vec3(0.75, 0.88, 0.95) * (rim_sharp * 0.18 + contact * 0.10);

	float base_alpha = 0.055 + 0.46 * fresnel + 0.16 * rim_sharp + 0.08 * contact;
	ALPHA = clamp(base_alpha, 0.0, 0.66);
}
