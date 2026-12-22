shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;

uniform int banner_style = 0; // 0 = Venetian Crimson + Gold Limba Sigil, 1 = Midnight Indigo + Silver Crest
uniform float heatmap_mix : hint_range(0.0, 1.0) = 0.0;

varying vec2 v_uv;
varying float v_stiff_phys;

vec3 stiffness_ramp(float t) {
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

// Crisp analytical signed distance for the raised thick woven sigil & border trim
float sigil_sdf(vec2 uv, int style) {
	float u = uv.x;
	float w = uv.y;

	// Outer brocade frame border
	float d_border = min(min(u - 0.082, 0.918 - u), min(w - 0.052, 0.948 - w));
	// Thin inner pinstripe stitch inside border
	float d_pin = abs(min(min(u - 0.112, 0.888 - u), min(w - 0.074, 0.926 - w))) - 0.0055;
	float d = min(d_border, d_pin);

	if (style == 0) {
		// Venetian Crimson + Antique Gold Limba Diamond Shield & Geometric L-Monogram
		vec2 p = vec2((u - 0.50) / 0.275, (w - 0.44) / 0.195);
		float diam = abs(p.x) + abs(p.y);
		float d_ring = (abs(diam - 0.92) - 0.125) * 0.20;
		float d_inner_trim = (abs(diam - 0.72) - 0.026) * 0.20;

		// Geometric L-monogram inside shield
		float d_stem = max(abs(u - 0.445) - 0.036, max(0.345 - w, w - 0.520));
		float d_foot = max(abs(w - 0.502) - 0.024, max(0.409 - u, u - 0.592));
		float d_accent = length(vec2((u - 0.555) / 0.032, (w - 0.382) / 0.022)) * 0.025 - 0.025;

		// Lower decorative woven bar
		float d_hem = max(abs(w - 0.862) - 0.019, max(0.11 - u, u - 0.89));

		d = min(d, min(d_ring, d_inner_trim));
		d = min(d, min(min(d_stem, d_foot), min(d_accent, d_hem)));
	} else {
		// Midnight Indigo + Warm Silver Sunburst Medallion & Architectural Bands
		vec2 p = vec2((u - 0.50) / 0.245, (w - 0.44) / 0.172);
		float r = length(p);
		float d_ring = (abs(r - 0.90) - 0.12) * 0.18;
		float d_inner = (abs(r - 0.68) - 0.025) * 0.18;

		// 4-point compass star + center boss
		float d_sv = max(abs(p.x) - 0.13 * (1.0 - 0.55 * abs(p.y)), abs(p.y) - 0.78) * 0.18;
		float d_sh = max(abs(p.y) - 0.13 * (1.0 - 0.55 * abs(p.x)), abs(p.x) - 0.78) * 0.18;
		float d_boss = (r - 0.24) * 0.18;

		// Upper & lower woven architectural bands
		float d_b1 = max(abs(w - 0.142) - 0.016, max(0.11 - u, u - 0.89));
		float d_b2 = max(abs(w - 0.860) - 0.018, max(0.11 - u, u - 0.89));

		d = min(d, min(d_ring, d_inner));
		d = min(d, min(min(d_sv, d_sh), min(d_boss, min(d_b1, d_b2))));
	}
	return d;
}

void vertex() {
	v_uv = UV;
	v_stiff_phys = COLOR.r;
}

void fragment() {
	vec2 uv = v_uv;
	float d = sigil_sdf(uv, banner_style);
	float aa = max(length(fwidth(uv)) * 1.15, 0.0022);
	float sigil_mask = smoothstep(aa, -aa, d);

	// Subtle embossed edge ridge where thick woven brocade meets soft silk
	float stitch_bevel = exp(-abs(d) / max(aa * 2.4, 0.005));

	// Fine woven raw silk texture on field vs heavier diagonal brocade twill on sigil
	float silk_warp = sin(uv.x * 260.0) * 0.5 + 0.5;
	float silk_weft = sin(uv.y * 410.0) * 0.5 + 0.5;
	float silk_weave = 0.5 * silk_warp + 0.5 * silk_weft;

	float twill_diag = sin((uv.x * 165.0 + uv.y * 260.0)) * 0.5 + 0.5;
	float twill_cross = sin((uv.x * 165.0 - uv.y * 260.0)) * 0.5 + 0.5;
	float brocade_weave = 0.65 * twill_diag + 0.35 * twill_cross;

	vec3 field_col;
	vec3 sigil_col;
	vec3 back_tint;
	if (banner_style == 0) {
		// Deep Venetian crimson silk + rich antique gold woven brocade
		field_col = vec3(0.46, 0.055, 0.075) * (0.90 + 0.18 * silk_weave);
		sigil_col = vec3(0.84, 0.65, 0.24) * (0.86 + 0.26 * brocade_weave);
		back_tint = vec3(0.32, 0.05, 0.06);
	} else {
		// Deep midnight indigo linen + warm brushed silver-champagne woven brocade
		field_col = vec3(0.08, 0.14, 0.30) * (0.90 + 0.18 * silk_weave);
		sigil_col = vec3(0.76, 0.78, 0.80) * (0.86 + 0.24 * brocade_weave);
		back_tint = vec3(0.06, 0.11, 0.24);
	}

	// Subtle darkening along recessed stitched seam border for embossed thickness cue
	vec3 woven_col = mix(field_col, sigil_col, sigil_mask);
	woven_col *= (1.0 - 0.16 * stitch_bevel * (1.0 - sigil_mask));
	woven_col += sigil_col * (0.09 * stitch_bevel * sigil_mask);

	// Slight contrast for reverse side of the fabric
	if (!FRONT_FACING) {
		woven_col *= 0.80;
	}

	// Live stiffness heatmap blend ([H] toggles across entire showroom)
	float stiff_vis = mix(v_stiff_phys, mix(0.12, 0.96, sigil_mask), 0.55);
	vec3 heat_col = stiffness_ramp(clamp(stiff_vis, 0.0, 1.0));
	vec3 final_albedo = mix(woven_col, heat_col, heatmap_mix);

	ALBEDO = final_albedo;
	METALLIC = mix(mix(0.02, 0.62, sigil_mask), 0.08, heatmap_mix);
	ROUGHNESS = mix(mix(0.68 - 0.06 * silk_weave, 0.30 + 0.08 * brocade_weave, sigil_mask), 0.38, heatmap_mix);
	SPECULAR = mix(0.42, 0.65, sigil_mask);
	BACKLIGHT = mix(back_tint * (1.0 - 0.85 * sigil_mask), heat_col * 0.10, heatmap_mix);
	EMISSION = heat_col * (0.04 * heatmap_mix);
}
