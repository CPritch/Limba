/*
 * Limba — WebGPU Compute Shaders (WGSL)
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 *
 * Single bind-group (8 bindings: 1 uniform + 7 storage) compatible with WebGPU
 * minimum spec limits. Zero host-device synchronization and zero atomics
 * (bit-deterministic parallel workgroup reductions).
 *
 * Buffer sizes:
 *   st_mem  : 128 + 79 * N floats (header 128 floats + 79 floats/vertex; init st_mem[3]=1/(1+w), h=1.0)
 *   red_buf : 48 + 48 * ceil(N / 128) floats (zero-filled at init)
 *
 * Entry points:
 *   limba_begin_step          dispatch (1, 1, 1)
 *   limba_k1_prep_curv_reduce dispatch (ceil(N / 128), 1, 1)
 *   limba_k2_scalar_loop1     dispatch (1, 1, 1)
 *   limba_k3_curv_whiten      dispatch (ceil(N / 128), 1, 1)
 *   limba_k4_neumann_reduce   dispatch (ceil(N / 128), 1, 1)
 *   limba_k5_scalar_loop2     dispatch (1, 1, 1)
 *   limba_k6_finish           dispatch (ceil(N / 128), 1, 1)
 */

struct LimbaParams {
    num_vertices  : u32,
    memory_m      : u32,
    neumann_w     : f32,
    c_strain      : f32,
    eta_up        : f32,
    eta_down      : f32,
    spike_snap    : f32,
    lm_damp       : f32,
    cos_min       : f32,
    kink_thresh   : f32,
    max_step      : f32,
    initial_scale : f32,
};

@group(0) @binding(0) var<uniform>             params        : LimbaParams;
@group(0) @binding(1) var<storage, read>       grad_in       : array<f32>;
@group(0) @binding(2) var<storage, read>       prev_delta_in : array<f32>;
@group(0) @binding(3) var<storage, read_write> delta_out     : array<f32>;
@group(0) @binding(4) var<storage, read>       topo_data     : array<u32>;
@group(0) @binding(5) var<storage, read>       vert_meta     : array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> st_mem        : array<f32>;
@group(0) @binding(7) var<storage, read_write> red_buf       : array<f32>;

const MAX_M    : u32 = 8u;
const RED_SIZE : u32 = 48u;
const ST_HDR   : u32 = 128u;

var<workgroup> s_red : array<f32, 128>;

fn wgReduceSum(tid: u32, v: f32) -> f32 {
    s_red[tid] = v;
    workgroupBarrier();
    var s: u32 = 64u;
    while (s > 0u) {
        if (tid < s) { s_red[tid] = s_red[tid] + s_red[tid + s]; }
        workgroupBarrier();
        s = s >> 1u;
    }
    let res = s_red[0];
    workgroupBarrier();
    return res;
}

fn wgReduceMax(tid: u32, v: f32) -> f32 {
    s_red[tid] = v;
    workgroupBarrier();
    var s: u32 = 64u;
    while (s > 0u) {
        if (tid < s) { s_red[tid] = max(s_red[tid], s_red[tid + s]); }
        workgroupBarrier();
        s = s >> 1u;
    }
    let res = s_red[0];
    workgroupBarrier();
    return res;
}

fn ctaReduceSum(tid: u32, slot: u32, num_groups: u32, is_active: bool) -> f32 {
    var sum: f32 = 0.0;
    var comp: f32 = 0.0;
    let row_base = RED_SIZE + slot * num_groups;
    var b_base: u32 = 0u;
    while (b_base < num_groups) {
        let idx = b_base + tid;
        if (is_active && idx < num_groups) {
            let v = red_buf[row_base + idx] - comp;
            let t = sum + v;
            comp = (t - sum) - v;
            sum = t;
        }
        b_base = b_base + 128u;
    }
    return wgReduceSum(tid, sum);
}

fn ctaReduceMax(tid: u32, slot: u32, num_groups: u32, is_active: bool) -> f32 {
    var mx: f32 = 0.0;
    let row_base = RED_SIZE + slot * num_groups;
    var b_base: u32 = 0u;
    while (b_base < num_groups) {
        let idx = b_base + tid;
        if (is_active && idx < num_groups) {
            mx = max(mx, red_buf[row_base + idx]);
        }
        b_base = b_base + 128u;
    }
    return wgReduceMax(tid, mx);
}

@compute @workgroup_size(64, 1, 1)
fn limba_begin_step(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    if (tid == 0u) {
        st_mem[0] = 0.0;
        st_mem[2] = 0.0;
        st_mem[4] = 0.0;
    }
    if (tid < RED_SIZE) {
        red_buf[tid] = 0.0;
    }
}

@compute @workgroup_size(128, 1, 1)
fn limba_k1_prep_curv_reduce(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id)  lid: vec3<u32>,
    @builtin(workgroup_id)         wgid: vec3<u32>,
) {
    let i = gid.x;
    let tid = lid.x;
    let wg = wgid.x;
    let n = params.num_vertices;
    let num_groups = (n + 127u) / 128u;
    let valid = (i < n);
    let vmeta = select(vec4<f32>(0.0), vert_meta[min(i, n - 1u)], valid);
    let free_v = valid && (vmeta.z > 0.5);

    let off_den2  = ST_HDR + 2u * n;
    let off_y2    = ST_HDR + 3u * n;
    let off_gmask = ST_HDR + 4u * n;
    let off_umask = ST_HDR + 7u * n;
    let off_ycur  = ST_HDR + 10u * n;
    let off_lastg = ST_HDR + 13u * n;
    let off_sbuf  = ST_HDR + 31u * n;
    let off_ybuf  = ST_HDR + 55u * n;

    var g = vec3<f32>(0.0);
    if (free_v) {
        g = vec3<f32>(grad_in[3u * i], grad_in[3u * i + 1u], grad_in[3u * i + 2u]);
    }
    if (valid) {
        st_mem[off_gmask + 3u * i]      = g.x;
        st_mem[off_gmask + 3u * i + 1u] = g.y;
        st_mem[off_gmask + 3u * i + 2u] = g.z;
    }

    let gn2 = dot(g, g);
    let b_gn2  = wgReduceSum(tid, gn2);
    let b_gmax = wgReduceMax(tid, gn2);
    if (tid == 0u) {
        red_buf[RED_SIZE + 0u * num_groups + wg] = b_gn2;
        red_buf[RED_SIZE + 1u * num_groups + wg] = b_gmax;
    }

    let has_prev = (st_mem[0] > 0.5);
    var u = vec3<f32>(0.0);
    var y = vec3<f32>(0.0);
    var u2: f32 = 0.0;
    var y2: f32 = 0.0;
    var sy: f32 = 0.0;
    var ug: f32 = 0.0;
    var den2: f32 = 0.0;

    if (has_prev) {
        if (free_v) {
            u = vec3<f32>(prev_delta_in[3u * i], prev_delta_in[3u * i + 1u], prev_delta_in[3u * i + 2u]);
            let lg = vec3<f32>(st_mem[off_lastg + 3u * i], st_mem[off_lastg + 3u * i + 1u], st_mem[off_lastg + 3u * i + 2u]);
            y = g - lg;
        }
        if (valid) {
            st_mem[off_umask + 3u * i]      = u.x;
            st_mem[off_umask + 3u * i + 1u] = u.y;
            st_mem[off_umask + 3u * i + 2u] = u.z;
            st_mem[off_ycur  + 3u * i]      = y.x;
            st_mem[off_ycur  + 3u * i + 1u] = y.y;
            st_mem[off_ycur  + 3u * i + 2u] = y.z;
        }

        u2 = dot(u, u);
        y2 = dot(y, y);
        sy = dot(u, y);
        ug = dot(u, g);
        den2 = u2;

        if (free_v && params.c_strain > 0.0) {
            var s_sum = u;
            var su2 = u2;
            let beg = topo_data[i];
            let end = topo_data[i + 1u];
            let nb_base = n + 1u;
            for (var e: u32 = beg; e < end; e = e + 1u) {
                let j = topo_data[nb_base + e];
                if (vert_meta[j].z > 0.5) {
                    let nu = vec3<f32>(prev_delta_in[3u * j], prev_delta_in[3u * j + 1u], prev_delta_in[3u * j + 2u]);
                    s_sum = s_sum + nu;
                    su2 = su2 + dot(nu, nu);
                }
            }
            let id = vmeta.x;
            let strain2 = max(u2 - 2.0 * dot(u, s_sum) * id + su2 * id, 0.0);
            den2 = u2 + params.c_strain * strain2;
        }
        if (valid) {
            st_mem[off_den2 + i] = den2;
            st_mem[off_y2   + i] = y2;
        }
    }

    let r_u2   = wgReduceSum(tid, u2);
    let r_y2   = wgReduceSum(tid, y2);
    let r_sy   = wgReduceSum(tid, sy);
    let r_ug   = wgReduceSum(tid, ug);
    let r_den2 = wgReduceSum(tid, den2);
    if (tid == 0u && has_prev) {
        red_buf[RED_SIZE + 2u  * num_groups + wg] = r_u2;
        red_buf[RED_SIZE + 3u  * num_groups + wg] = r_y2;
        red_buf[RED_SIZE + 4u  * num_groups + wg] = r_sy;
        red_buf[RED_SIZE + 5u  * num_groups + wg] = r_den2;
        red_buf[RED_SIZE + 6u  * num_groups + wg] = r_y2;
        red_buf[RED_SIZE + 42u * num_groups + wg] = r_ug;
    }

    let hist_len = select(0u, u32(st_mem[2]), has_prev);
    let stride = 3u * n;
    for (var k: u32 = 0u; k < MAX_M; k = k + 1u) {
        let active_k = (k < hist_len);
        let sl = select(0u, u32(st_mem[16u + k]), active_k);
        var d_sg: f32 = 0.0;
        var d_sy: f32 = 0.0;
        var d_uy: f32 = 0.0;
        if (active_k && valid) {
            let so = off_sbuf + sl * stride + 3u * i;
            let yo = off_ybuf + sl * stride + 3u * i;
            let sk = vec3<f32>(st_mem[so], st_mem[so + 1u], st_mem[so + 2u]);
            let yk = vec3<f32>(st_mem[yo], st_mem[yo + 1u], st_mem[yo + 2u]);
            d_sg = dot(sk, g);
            d_sy = dot(sk, y);
            d_uy = dot(u, yk);
        }
        let b_sg = wgReduceSum(tid, d_sg);
        let b_sy = wgReduceSum(tid, d_sy);
        let b_uy = wgReduceSum(tid, d_uy);
        if (tid == 0u && active_k) {
            red_buf[RED_SIZE + (10u + sl) * num_groups + wg] = b_sg;
            red_buf[RED_SIZE + (18u + sl) * num_groups + wg] = b_sy;
            red_buf[RED_SIZE + (26u + sl) * num_groups + wg] = b_uy;
        }
    }
}

@compute @workgroup_size(128, 1, 1)
fn limba_k2_scalar_loop1(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let num_groups = (params.num_vertices + 127u) / 128u;
    let step_iter = st_mem[0];
    let has_prev = (step_iter > 0.5);
    let hist_len_u = select(0u, u32(st_mem[2]), has_prev);

    let r0 = ctaReduceSum(tid, 0u, num_groups, true);
    let r1 = ctaReduceMax(tid, 1u, num_groups, true);
    if (tid == 0u) {
        red_buf[0] = r0;
        red_buf[1] = r1;
    }

    let r2  = ctaReduceSum(tid, 2u,  num_groups, has_prev);
    let r3  = ctaReduceSum(tid, 3u,  num_groups, has_prev);
    let r4  = ctaReduceSum(tid, 4u,  num_groups, has_prev);
    let r5  = ctaReduceSum(tid, 5u,  num_groups, has_prev);
    let r6  = ctaReduceSum(tid, 6u,  num_groups, has_prev);
    let r42 = ctaReduceSum(tid, 42u, num_groups, has_prev);
    if (tid == 0u && has_prev) {
        red_buf[2]  = r2;
        red_buf[3]  = r3;
        red_buf[4]  = r4;
        red_buf[5]  = r5;
        red_buf[6]  = r6;
        red_buf[42] = r42;
    }

    for (var k: u32 = 0u; k < MAX_M; k = k + 1u) {
        let active_k = has_prev && (k < hist_len_u);
        let sl = select(0u, u32(st_mem[16u + k]), active_k);
        let rsg = ctaReduceSum(tid, 10u + sl, num_groups, active_k);
        let rsy = ctaReduceSum(tid, 18u + sl, num_groups, active_k);
        let ruy = ctaReduceSum(tid, 26u + sl, num_groups, active_k);
        if (tid == 0u && active_k) {
            red_buf[10u + sl] = rsg;
            red_buf[18u + sl] = rsy;
            red_buf[26u + sl] = ruy;
        }
    }

    if (tid != 0u) { return; }

    let has_h       = st_mem[1];
    var hist_len    = i32(st_mem[2]);
    let g_prev_norm = st_mem[4];
    let mem_m       = i32(clamp(params.memory_m, 1u, MAX_M));

    let g_norm = sqrt(max(red_buf[0], 0.0));
    let g_vmax = sqrt(max(red_buf[1], 0.0));
    st_mem[15] = g_norm;

    if (g_norm < 1e-20) {
        st_mem[8]  = 2.0;
        st_mem[5]  = -1.0;
        st_mem[13] = 0.0;
        st_mem[0]  = step_iter + 1.0;
        st_mem[4]  = 0.0;
        return;
    }

    if (step_iter < 0.5 && has_h < 0.5) {
        var sc = -params.initial_scale / (g_vmax + 1e-12);
        if (params.max_step > 0.0 && abs(sc) * g_vmax > params.max_step) {
            sc = -params.max_step / (g_vmax + 1e-12);
        }
        st_mem[8]  = 1.0;
        st_mem[9]  = sc;
        st_mem[5]  = -1.0;
        st_mem[13] = 0.0;
        st_mem[0]  = step_iter + 1.0;
        st_mem[4]  = g_norm;
        return;
    }

    st_mem[8] = 0.0;
    var write_slot: i32  = -1;
    var kink: f32        = 0.0;
    var update_curv: f32 = 0.0;
    for (var sl: u32 = 0u; sl < MAX_M; sl = sl + 1u) { st_mem[40u + sl] = 0.0; }

    if (has_prev) {
        let u_norm   = sqrt(max(red_buf[2], 0.0));
        let y_norm   = sqrt(max(red_buf[3], 0.0));
        let sy       = red_buf[4];
        let sum_den2 = red_buf[5];
        let sum_y2   = red_buf[6];

        if (u_norm > 1e-20) {
            update_curv = 1.0;
            let mean_den2 = sum_den2 / max(f32(params.num_vertices), 1.0);
            st_mem[6] = 1e-14 * max(mean_den2, 1e-22);
            st_mem[7] = clamp(sqrt(sum_y2 / max(sum_den2, 1e-30)), 1e-4, 1e10);
        }

        if (g_prev_norm > 0.0 && g_norm > params.kink_thresh * g_prev_norm) {
            kink = 1.0;
            hist_len = 0;
        } else {
            let un_yn = u_norm * y_norm;
            if (sy > params.cos_min * un_yn && un_yn > 1e-24 && mem_m > 0) {
                var new_slot: i32 = 0;
                if (hist_len < mem_m) {
                    new_slot = hist_len;
                    st_mem[u32(16 + hist_len)] = f32(new_slot);
                    hist_len = hist_len + 1;
                } else {
                    new_slot = i32(st_mem[16]);
                    for (var k: i32 = 0; k < mem_m - 1; k = k + 1) {
                        st_mem[u32(16 + k)] = st_mem[u32(16 + k + 1)];
                    }
                    st_mem[u32(16 + mem_m - 1)] = f32(new_slot);
                }
                write_slot = new_slot;
                let ns = u32(new_slot);
                st_mem[24u + ns] = 1.0 / (sy + params.lm_damp * un_yn + 1e-12);
                st_mem[32u + ns] = sy;
                red_buf[10u + ns] = red_buf[42];

                st_mem[64u + ns * MAX_M + ns] = sy;
                for (var k: i32 = 0; k < hist_len - 1; k = k + 1) {
                    let os = u32(st_mem[u32(16 + k)]);
                    st_mem[64u + os * MAX_M + ns] = red_buf[18u + os];
                    st_mem[64u + ns * MAX_M + os] = red_buf[26u + os];
                }
            } else {
                hist_len = 0;
            }
        }
    }

    st_mem[2]  = f32(hist_len);
    st_mem[5]  = f32(write_slot);
    st_mem[13] = update_curv;
    st_mem[14] = kink;
    st_mem[11] = select(-1.0, st_mem[u32(16 + hist_len - 1)], hist_len > 0);

    for (var i: i32 = hist_len - 1; i >= 0; i = i - 1) {
        let si = u32(st_mem[u32(16 + i)]);
        var sq = red_buf[10u + si];
        for (var j: i32 = i + 1; j < hist_len; j = j + 1) {
            let sj = u32(st_mem[u32(16 + j)]);
            sq = sq - st_mem[40u + sj] * st_mem[64u + si * MAX_M + sj];
        }
        st_mem[40u + si] = st_mem[24u + si] * sq;
    }

    red_buf[7] = 0.0;
    red_buf[8] = 0.0;
    red_buf[9] = 0.0;
    for (var sl: u32 = 0u; sl < MAX_M; sl = sl + 1u) { red_buf[34u + sl] = 0.0; }
}

@compute @workgroup_size(128, 1, 1)
fn limba_k3_curv_whiten(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (st_mem[8] > 0.5) { return; }
    let i = gid.x;
    let n = params.num_vertices;
    if (i >= n) { return; }

    let vmeta = vert_meta[i];
    let free_v = (vmeta.z > 0.5);

    let off_h      = ST_HDR;
    let off_ish    = ST_HDR + n;
    let off_den2   = ST_HDR + 2u * n;
    let off_y2     = ST_HDR + 3u * n;
    let off_gmask  = ST_HDR + 4u * n;
    let off_umask  = ST_HDR + 7u * n;
    let off_ycur   = ST_HDR + 10u * n;
    let off_wq     = ST_HDR + 16u * n;
    let off_qself  = ST_HDR + 19u * n;
    let off_wyl    = ST_HDR + 22u * n;
    let off_ylself = ST_HDR + 25u * n;
    let off_sbuf   = ST_HDR + 31u * n;
    let off_ybuf   = ST_HDR + 55u * n;

    var hi = st_mem[off_h + i];
    if (st_mem[13] > 0.5) {
        let d2  = st_mem[off_den2 + i];
        let yv2 = st_mem[off_y2   + i];
        let ok  = (d2 > st_mem[6]) && (yv2 > 1e-28);
        let h_obs = clamp(sqrt(yv2 / max(d2, 1e-30)), 1e-4, 1e10);
        if (st_mem[1] < 0.5) {
            hi = select(st_mem[7], h_obs, ok);
        } else if (ok) {
            let eta = select(params.eta_down, params.eta_up, h_obs > hi);
            var h_new = exp((1.0 - eta) * log(max(hi, 1e-10)) + eta * log(max(h_obs, 1e-10)));
            if (params.spike_snap > 0.0 && h_obs > params.spike_snap * h_new) { h_new = h_obs; }
            hi = h_new;
        }
        st_mem[off_h + i] = hi;
    }

    let ish = select(0.0, inverseSqrt(max(hi, 1e-8)), free_v);
    st_mem[off_ish + i] = ish;

    let stride = 3u * n;
    let write_slot = i32(st_mem[5]);
    if (write_slot >= 0) {
        let ws = u32(write_slot);
        let so = off_sbuf + ws * stride + 3u * i;
        let yo = off_ybuf + ws * stride + 3u * i;
        st_mem[so]      = st_mem[off_umask + 3u * i];
        st_mem[so + 1u] = st_mem[off_umask + 3u * i + 1u];
        st_mem[so + 2u] = st_mem[off_umask + 3u * i + 2u];
        st_mem[yo]      = st_mem[off_ycur  + 3u * i];
        st_mem[yo + 1u] = st_mem[off_ycur  + 3u * i + 1u];
        st_mem[yo + 2u] = st_mem[off_ycur  + 3u * i + 2u];
    }

    var q = vec3<f32>(st_mem[off_gmask + 3u * i], st_mem[off_gmask + 3u * i + 1u], st_mem[off_gmask + 3u * i + 2u]);
    let hist_len = i32(st_mem[2]);
    for (var k: i32 = 0; k < hist_len; k = k + 1) {
        let sl = u32(st_mem[u32(16 + k)]);
        let ak = st_mem[40u + sl];
        let yo = off_ybuf + sl * stride + 3u * i;
        q = q - ak * vec3<f32>(st_mem[yo], st_mem[yo + 1u], st_mem[yo + 2u]);
    }

    let isd = vmeta.y;
    let qs = q * ish;
    let wq = qs * isd;
    st_mem[off_qself + 3u * i]      = qs.x;
    st_mem[off_qself + 3u * i + 1u] = qs.y;
    st_mem[off_qself + 3u * i + 2u] = qs.z;
    st_mem[off_wq    + 3u * i]      = wq.x;
    st_mem[off_wq    + 3u * i + 1u] = wq.y;
    st_mem[off_wq    + 3u * i + 2u] = wq.z;

    let last_sl = i32(st_mem[11]);
    if (last_sl >= 0) {
        let yo = off_ybuf + u32(last_sl) * stride + 3u * i;
        let yl = vec3<f32>(st_mem[yo], st_mem[yo + 1u], st_mem[yo + 2u]);
        let yls = yl * ish;
        let wyl = yls * isd;
        st_mem[off_ylself + 3u * i]      = yls.x;
        st_mem[off_ylself + 3u * i + 1u] = yls.y;
        st_mem[off_ylself + 3u * i + 2u] = yls.z;
        st_mem[off_wyl    + 3u * i]      = wyl.x;
        st_mem[off_wyl    + 3u * i + 1u] = wyl.y;
        st_mem[off_wyl    + 3u * i + 2u] = wyl.z;
    }
}

@compute @workgroup_size(128, 1, 1)
fn limba_k4_neumann_reduce(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id)  lid: vec3<u32>,
    @builtin(workgroup_id)         wgid: vec3<u32>,
) {
    let active_step = (st_mem[8] <= 0.5);
    let i = gid.x;
    let tid = lid.x;
    let wg = wgid.x;
    let n = params.num_vertices;
    let num_groups = (n + 127u) / 128u;
    let valid = active_step && (i < n);

    let off_ish    = ST_HDR + n;
    let off_gmask  = ST_HDR + 4u * n;
    let off_wq     = ST_HDR + 16u * n;
    let off_qself  = ST_HDR + 19u * n;
    let off_wyl    = ST_HDR + 22u * n;
    let off_ylself = ST_HDR + 25u * n;
    let off_r0     = ST_HDR + 28u * n;
    let off_ybuf   = ST_HDR + 55u * n;

    let hist_len = select(0u, u32(st_mem[2]), active_step);
    let last_sl  = select(-1, i32(st_mem[11]), active_step);

    var r0 = vec3<f32>(0.0);
    var hy = vec3<f32>(0.0);

    if (valid) {
        var s0 = vec3<f32>(0.0);
        var sy = vec3<f32>(0.0);
        if (params.neumann_w > 0.0) {
            let beg = topo_data[i];
            let end = topo_data[i + 1u];
            let nb_base = n + 1u;
            for (var e: u32 = beg; e < end; e = e + 1u) {
                let j = topo_data[nb_base + e];
                s0 = s0 + vec3<f32>(st_mem[off_wq + 3u * j], st_mem[off_wq + 3u * j + 1u], st_mem[off_wq + 3u * j + 2u]);
                if (last_sl >= 0) {
                    sy = sy + vec3<f32>(st_mem[off_wyl + 3u * j], st_mem[off_wyl + 3u * j + 1u], st_mem[off_wyl + 3u * j + 2u]);
                }
            }
        }
        let ish   = st_mem[off_ish + i];
        let w_isd = params.neumann_w * vert_meta[i].y;
        let qs = vec3<f32>(st_mem[off_qself + 3u * i], st_mem[off_qself + 3u * i + 1u], st_mem[off_qself + 3u * i + 2u]);
        r0 = (qs + w_isd * s0) * ish;
        st_mem[off_r0 + 3u * i]      = r0.x;
        st_mem[off_r0 + 3u * i + 1u] = r0.y;
        st_mem[off_r0 + 3u * i + 2u] = r0.z;
        if (last_sl >= 0) {
            let yls = vec3<f32>(st_mem[off_ylself + 3u * i], st_mem[off_ylself + 3u * i + 1u], st_mem[off_ylself + 3u * i + 2u]);
            hy = (yls + w_isd * sy) * ish;
        }
    }

    var gr: f32 = 0.0;
    if (valid) {
        let g = vec3<f32>(st_mem[off_gmask + 3u * i], st_mem[off_gmask + 3u * i + 1u], st_mem[off_gmask + 3u * i + 2u]);
        gr = dot(g, r0);
    }
    let b_gr = wgReduceSum(tid, gr);
    if (tid == 0u && active_step) {
        red_buf[RED_SIZE + 7u * num_groups + wg] = b_gr;
    }

    let stride = 3u * n;
    var yhy: f32 = 0.0;
    if (valid && last_sl >= 0) {
        let yo = off_ybuf + u32(last_sl) * stride + 3u * i;
        let yl = vec3<f32>(st_mem[yo], st_mem[yo + 1u], st_mem[yo + 2u]);
        yhy = dot(yl, hy);
    }
    let b_yhy = wgReduceSum(tid, yhy);
    if (tid == 0u && active_step && last_sl >= 0) {
        red_buf[RED_SIZE + 8u * num_groups + wg] = b_yhy;
    }

    for (var k: u32 = 0u; k < MAX_M; k = k + 1u) {
        let active_k = (k < hist_len);
        let sl = select(0u, u32(st_mem[16u + k]), active_k);
        var yr: f32 = 0.0;
        if (active_k && valid) {
            let yo = off_ybuf + sl * stride + 3u * i;
            let yk = vec3<f32>(st_mem[yo], st_mem[yo + 1u], st_mem[yo + 2u]);
            yr = dot(yk, r0);
        }
        let b_yr = wgReduceSum(tid, yr);
        if (tid == 0u && active_k) {
            red_buf[RED_SIZE + (34u + sl) * num_groups + wg] = b_yr;
        }
    }
}

@compute @workgroup_size(128, 1, 1)
fn limba_k5_scalar_loop2(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let num_groups = (params.num_vertices + 127u) / 128u;
    let active_step = (st_mem[8] <= 0.5);
    let hist_len_u = select(0u, u32(st_mem[2]), active_step);
    let last_sl_r  = select(-1, i32(st_mem[11]), active_step);

    let r7 = ctaReduceSum(tid, 7u, num_groups, active_step);
    let r8 = ctaReduceSum(tid, 8u, num_groups, active_step && (last_sl_r >= 0));
    if (tid == 0u && active_step) {
        red_buf[7] = r7;
        if (last_sl_r >= 0) { red_buf[8] = r8; }
    }

    for (var k: u32 = 0u; k < MAX_M; k = k + 1u) {
        let active_k = active_step && (k < hist_len_u);
        let sl = select(0u, u32(st_mem[16u + k]), active_k);
        let ryr = ctaReduceSum(tid, 34u + sl, num_groups, active_k);
        if (tid == 0u && active_k) {
            red_buf[34u + sl] = ryr;
        }
    }

    if (tid != 0u) { return; }

    if (!active_step) {
        for (var i: u32 = 0u; i < RED_SIZE; i = i + 1u) { red_buf[i] = 0.0; }
        return;
    }
    if (st_mem[13] > 0.5) { st_mem[1] = 1.0; }

    let hist_len = i32(st_mem[2]);
    var gain     = st_mem[3];
    let def_g    = 1.0 / (1.0 + params.neumann_w);
    var gamma    = def_g;

    if (hist_len > 0) {
        let last_sl = u32(st_mem[11]);
        gamma = clamp(st_mem[32u + last_sl] / max(red_buf[8], 1e-20), 0.15, 2.5);
        gain  = 0.7 * gain + 0.3 * gamma;
        st_mem[3] = gain;
    } else {
        gamma = select(min(gain, 1.3 * def_g), 0.5 * def_g, st_mem[14] > 0.5);
    }
    st_mem[10] = gamma;

    for (var sl: u32 = 0u; sl < MAX_M; sl = sl + 1u) { st_mem[48u + sl] = 0.0; }
    for (var i: i32 = 0; i < hist_len; i = i + 1) {
        let si = u32(st_mem[u32(16 + i)]);
        var yr = gamma * red_buf[34u + si];
        for (var j: i32 = 0; j < i; j = j + 1) {
            let sj = u32(st_mem[u32(16 + j)]);
            yr = yr + st_mem[48u + sj] * st_mem[64u + sj * MAX_M + si];
        }
        st_mem[48u + si] = st_mem[40u + si] - st_mem[24u + si] * yr;
    }

    var g_dot_r = gamma * red_buf[7];
    for (var k: i32 = 0; k < hist_len; k = k + 1) {
        let sk = u32(st_mem[u32(16 + k)]);
        g_dot_r = g_dot_r + st_mem[48u + sk] * red_buf[10u + sk];
    }
    if (g_dot_r <= 0.0) {
        st_mem[12] = 1.0;
        st_mem[2]  = 0.0;
    } else {
        st_mem[12] = 0.0;
    }

    st_mem[0] = st_mem[0] + 1.0;
    st_mem[4] = st_mem[15];
    for (var i: u32 = 0u; i < RED_SIZE; i = i + 1u) { red_buf[i] = 0.0; }
}

@compute @workgroup_size(128, 1, 1)
fn limba_k6_finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = params.num_vertices;
    if (i >= n) { return; }

    let free_v = (vert_meta[i].z > 0.5);
    let off_ish   = ST_HDR + n;
    let off_gmask = ST_HDR + 4u * n;
    let off_lastg = ST_HDR + 13u * n;
    let off_r0    = ST_HDR + 28u * n;
    let off_sbuf  = ST_HDR + 31u * n;

    let g = vec3<f32>(st_mem[off_gmask + 3u * i], st_mem[off_gmask + 3u * i + 1u], st_mem[off_gmask + 3u * i + 2u]);
    var u = vec3<f32>(0.0);

    if (st_mem[8] > 1.5) {
        u = vec3<f32>(0.0);
    } else if (st_mem[8] > 0.5) {
        u = st_mem[9] * g;
    } else if (st_mem[12] > 0.5) {
        let ish = st_mem[off_ish + i];
        u = ((-0.7 / (1.0 + params.neumann_w)) * ish * ish) * g;
    } else {
        let ng = -st_mem[10];
        u = ng * vec3<f32>(st_mem[off_r0 + 3u * i], st_mem[off_r0 + 3u * i + 1u], st_mem[off_r0 + 3u * i + 2u]);
        let hist_len = i32(st_mem[2]);
        let stride = 3u * n;
        for (var k: i32 = 0; k < hist_len; k = k + 1) {
            let sl = u32(st_mem[u32(16 + k)]);
            let nc = -st_mem[48u + sl];
            let so = off_sbuf + sl * stride + 3u * i;
            u = u + nc * vec3<f32>(st_mem[so], st_mem[so + 1u], st_mem[so + 2u]);
        }
    }

    if (params.max_step > 0.0) {
        let un = length(u);
        if (un > params.max_step) {
            u = u * (params.max_step / un);
        }
    }
    if (!free_v) { u = vec3<f32>(0.0); }

    delta_out[3u * i]               = u.x;
    delta_out[3u * i + 1u]          = u.y;
    delta_out[3u * i + 2u]          = u.z;
    st_mem[off_lastg + 3u * i]      = g.x;
    st_mem[off_lastg + 3u * i + 1u] = g.y;
    st_mem[off_lastg + 3u * i + 2u] = g.z;
}
