/*
 * Tier 1 Standalone C++ Benchmark (Zero External Dependencies)
 *
 * Reproducibly benchmarks Limba's C99/C++17 CPU SIMD/OpenMP backend against:
 *   - Vanilla Gradient Descent (GD, tuned stable step size)
 *   - Standard Unpreconditioned L-BFGS (m = 6, Barzilai-Borwein H0)
 *
 * Tasks:
 *   1. 2D 100:1 Stiffness-Jump PDE Quadratic (kappa ~ 35,325)
 *   2. 3D 100:1 Heterogeneous Nonlinear Cantilever Beam (15 iters/frame, 60 frames)
 *   3. Multi-Scale CPU Throughput Scaling (1,024 / 5,184 / 13,225 vertices)
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 */

#include "limba/limba.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <random>
#include <vector>

namespace {

struct Edge {
    int32_t u;
    int32_t v;
    float   k;
    float   L0;
};

struct StandardLBFGS {
    int32_t n;
    int32_t m;
    float   max_step;
    std::vector<uint8_t> pin;
    std::vector<float> last_g, last_p;
    std::deque<std::vector<float>> S, Y;
    std::deque<float> RHO;
    int iter = 0;

    StandardLBFGS(int32_t n_, const std::vector<uint8_t>& pin_, int32_t m_ = 6, float max_step_ = 0.05f)
        : n(n_), m(m_), max_step(max_step_), pin(pin_), last_g(3 * n_, 0.0f), last_p(3 * n_, 0.0f) {}

    void begin_step() {
        S.clear(); Y.clear(); RHO.clear();
        iter = 0;
    }

    void iterate(const std::vector<float>& g_in, std::vector<float>& out) {
        const size_t n3 = static_cast<size_t>(3 * n);
        std::vector<float> g(n3, 0.0f);
        double gn2 = 0.0, gmax2 = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            if (!pin[static_cast<size_t>(i)]) {
                for (int c = 0; c < 3; ++c) g[3 * i + c] = g_in[3 * i + c];
                const double v2 = g[3 * i] * g[3 * i] + g[3 * i + 1] * g[3 * i + 1] + g[3 * i + 2] * g[3 * i + 2];
                gn2 += v2;
                if (v2 > gmax2) gmax2 = v2;
            }
        }
        if (gn2 < 1e-36) {
            std::fill(out.begin(), out.end(), 0.0f);
            ++iter;
            return;
        }
        if (iter == 0) {
            const float sc = -1e-3f / (std::sqrt(static_cast<float>(gmax2)) + 1e-12f);
            for (size_t k = 0; k < n3; ++k) out[k] = sc * g[k];
            last_g = g; last_p = out; ++iter;
            return;
        }
        std::vector<float> y(n3);
        double sy = 0.0, yy = 0.0, ss = 0.0;
        for (size_t k = 0; k < n3; ++k) {
            y[k] = g[k] - last_g[k];
            sy += static_cast<double>(last_p[k]) * y[k];
            yy += static_cast<double>(y[k]) * y[k];
            ss += static_cast<double>(last_p[k]) * last_p[k];
        }
        if (sy > 1e-12 * std::sqrt(ss * yy + 1e-30)) {
            if (static_cast<int32_t>(S.size()) == m) { S.pop_front(); Y.pop_front(); RHO.pop_front(); }
            S.push_back(last_p); Y.push_back(y); RHO.push_back(static_cast<float>(1.0 / sy));
        } else {
            S.clear(); Y.clear(); RHO.clear();
        }

        std::vector<float> q = g;
        const size_t hl = S.size();
        std::vector<float> alpha(hl, 0.0f);
        for (int k = static_cast<int>(hl) - 1; k >= 0; --k) {
            double sq = 0.0;
            for (size_t j = 0; j < n3; ++j) sq += static_cast<double>(S[k][j]) * q[j];
            alpha[k] = RHO[k] * static_cast<float>(sq);
            for (size_t j = 0; j < n3; ++j) q[j] -= alpha[k] * Y[k][j];
        }
        float gamma = (hl > 0 && yy > 1e-30) ? static_cast<float>(sy / yy) : 1e-3f;
        std::vector<float> r(n3);
        for (size_t j = 0; j < n3; ++j) r[j] = gamma * q[j];
        for (size_t k = 0; k < hl; ++k) {
            double yr = 0.0;
            for (size_t j = 0; j < n3; ++j) yr += static_cast<double>(Y[k][j]) * r[j];
            const float c = alpha[k] - RHO[k] * static_cast<float>(yr);
            for (size_t j = 0; j < n3; ++j) r[j] += c * S[k][j];
        }
        for (size_t j = 0; j < n3; ++j) out[j] = -r[j];
        for (int32_t i = 0; i < n; ++i) {
            const float un = std::sqrt(out[3 * i] * out[3 * i] + out[3 * i + 1] * out[3 * i + 1] + out[3 * i + 2] * out[3 * i + 2]);
            if (max_step > 0.0f && un > max_step) {
                const float sc = max_step / un;
                for (int c = 0; c < 3; ++c) out[3 * i + c] *= sc;
            }
        }
        last_g = g; last_p = out; ++iter;
    }
};

void bench_heterogeneous_quadratic() {
    std::printf("\n[1] 2D 100:1 Stiffness-Jump PDE Quadratic (16x16 = 256 verts, kappa ~ 35,325)\n");
    const int nx = 16, ny = 16, n = nx * ny;
    std::vector<Edge> edges;
    std::vector<int32_t> edge_pairs;
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            const int u = i * ny + j;
            const float k = (i < nx / 2) ? 1000.0f : 10.0f;
            if (i + 1 < nx) {
                const int v = (i + 1) * ny + j;
                edges.push_back({u, v, k, 0.0f});
                edge_pairs.push_back(u); edge_pairs.push_back(v);
            }
            if (j + 1 < ny) {
                const int v = i * ny + (j + 1);
                edges.push_back({u, v, k, 0.0f});
                edge_pairs.push_back(u); edge_pairs.push_back(v);
            }
        }
    }
    std::vector<uint8_t> pin(static_cast<size_t>(n), 0);
    for (int j = 0; j < ny; ++j) pin[static_cast<size_t>(j)] = 1;

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x0(3 * n, 0.0f);
    for (int i = 0; i < n; ++i) {
        if (!pin[static_cast<size_t>(i)]) {
            for (int c = 0; c < 3; ++c) x0[3 * i + c] = nd(rng);
        }
    }

    auto eval_E_g = [&](const std::vector<float>& x, std::vector<float>& g) -> double {
        std::fill(g.begin(), g.end(), 0.0f);
        double E = 0.0;
        for (const auto& e : edges) {
            for (int c = 0; c < 3; ++c) {
                const float d = x[3 * e.u + c] - x[3 * e.v + c];
                E += 0.5 * static_cast<double>(e.k) * d * d;
                g[3 * e.u + c] += e.k * d;
                g[3 * e.v + c] -= e.k * d;
            }
        }
        for (int i = 0; i < n; ++i) {
            if (pin[static_cast<size_t>(i)]) {
                for (int c = 0; c < 3; ++c) g[3 * i + c] = 0.0f;
            }
        }
        return E;
    };

    std::vector<float> g(3 * n), d(3 * n);
    const double E0 = eval_E_g(x0, g);

    // A: Gradient Descent (safe optimal step 1 / L_max, L_max ~ 8000)
    {
        std::vector<float> x = x0;
        double e15 = 0.0, e60 = 0.0;
        const float lr = 1.0f / 8000.0f;
        for (int it = 0; it < 60; ++it) {
            eval_E_g(x, g);
            for (size_t k = 0; k < x.size(); ++k) x[k] -= lr * g[k];
            const double E = eval_E_g(x, g);
            if (it == 14) e15 = E;
            if (it == 59) e60 = E;
        }
        std::printf("  %-24s | E15/E0 = %.3e | E60/E0 = %.3e\n", "Gradient Descent (1/L)", e15 / E0, e60 / E0);
    }

    // B: Standard L-BFGS (m=6)
    {
        std::vector<float> x = x0;
        StandardLBFGS lbfgs(n, pin, 6, 0.5f);
        lbfgs.begin_step();
        double e15 = 0.0, e60 = 0.0;
        for (int it = 0; it < 60; ++it) {
            eval_E_g(x, g);
            lbfgs.iterate(g, d);
            for (size_t k = 0; k < x.size(); ++k) x[k] += d[k];
            const double E = eval_E_g(x, g);
            if (it == 14) e15 = E;
            if (it == 59) e60 = E;
        }
        std::printf("  %-24s | E15/E0 = %.3e | E60/E0 = %.3e\n", "Standard L-BFGS (m=6)", e15 / E0, e60 / E0);
    }

    // C: Limba (m=6, Whitened Neumann)
    {
        std::vector<float> x = x0;
        LimbaConfig cfg = limba_default_config();
        cfg.max_step = 0.5f;
        auto opt = limba::Optimizer::from_edges(n, edge_pairs.data(), static_cast<int32_t>(edge_pairs.size() / 2), pin.data(), &cfg);
        opt.begin_step();
        double e15 = 0.0, e60 = 0.0;
        for (int it = 0; it < 60; ++it) {
            eval_E_g(x, g);
            opt.iterate(g.data(), nullptr, d.data());
            for (size_t k = 0; k < x.size(); ++k) x[k] += d[k];
            const double E = eval_E_g(x, g);
            if (it == 14) e15 = E;
            if (it == 59) e60 = E;
        }
        std::printf("  %-24s | E15/E0 = %.3e | E60/E0 = %.3e\n", "Limba (CPU C++17)", e15 / E0, e60 / E0);
    }
}

void bench_cantilever_beam() {
    std::printf("\n[2] 3D 100:1 Heterogeneous Nonlinear Cantilever Beam (60 frames x 15 iters/frame)\n");
    const int nx = 16, ny = 3, nz = 3;
    const int n = nx * ny * nz;
    const float h = 0.1f;
    std::vector<float> x_rest(3 * n);
    std::vector<uint8_t> pin(static_cast<size_t>(n), 0);
    auto vid = [&](int ix, int iy, int iz) { return (ix * ny + iy) * nz + iz; };
    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int iz = 0; iz < nz; ++iz) {
                const int v = vid(ix, iy, iz);
                x_rest[3 * v + 0] = ix * h;
                x_rest[3 * v + 1] = iy * h;
                x_rest[3 * v + 2] = iz * h;
                if (ix == 0) pin[static_cast<size_t>(v)] = 1;
            }
        }
    }

    std::vector<Edge> springs;
    std::vector<int32_t> edge_pairs;
    auto add_s = [&](int u, int v, float k) {
        const float dx = x_rest[3 * u] - x_rest[3 * v];
        const float dy = x_rest[3 * u + 1] - x_rest[3 * v + 1];
        const float dz = x_rest[3 * u + 2] - x_rest[3 * v + 2];
        springs.push_back({u, v, k, std::sqrt(dx * dx + dy * dy + dz * dz)});
        edge_pairs.push_back(u); edge_pairs.push_back(v);
    };
    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int iz = 0; iz < nz; ++iz) {
                const int u = vid(ix, iy, iz);
                // 100:1 stiffness contrast between root half (1e5) and tip half (1e3)
                const float k = (ix < nx / 2) ? 100000.0f : 1000.0f;
                if (ix + 1 < nx) add_s(u, vid(ix + 1, iy, iz), k);
                if (iy + 1 < ny) add_s(u, vid(ix, iy + 1, iz), k);
                if (iz + 1 < nz) add_s(u, vid(ix, iy, iz + 1), k);
                if (ix + 1 < nx && iy + 1 < ny) {
                    add_s(u, vid(ix + 1, iy + 1, iz), 0.5f * k);
                    add_s(vid(ix + 1, iy, iz), vid(ix, iy + 1, iz), 0.5f * k);
                }
                if (ix + 1 < nx && iz + 1 < nz) {
                    add_s(u, vid(ix + 1, iy, iz + 1), 0.5f * k);
                    add_s(vid(ix + 1, iy, iz), vid(ix, iy, iz + 1), 0.5f * k);
                }
            }
        }
    }

    const float dt = 1.0f / 60.0f;
    const float mass = 0.05f;
    const float m_inv_h2 = mass / (dt * dt);

    auto run_solver = [&](const char* name, int mode, int num_iters, const std::vector<float>* x_ref_final, double tip_y_ref) -> std::vector<float> {
        std::vector<float> x = x_rest, x_prev = x_rest, x_tilde = x_rest;
        std::vector<float> g(3 * n), d(3 * n);
        LimbaConfig cfg = limba_default_config();
        auto limba_opt = limba::Optimizer::from_edges(n, edge_pairs.data(), static_cast<int32_t>(edge_pairs.size() / 2), pin.data(), &cfg);
        StandardLBFGS lbfgs(n, pin, 6, 0.05f);

        std::vector<double> frame_gn;
        auto t0 = std::chrono::steady_clock::now();
        for (int frame = 0; frame < 60; ++frame) {
            for (int i = 0; i < n; ++i) {
                if (pin[static_cast<size_t>(i)]) continue;
                for (int c = 0; c < 3; ++c) {
                    const float v = (x[3 * i + c] - x_prev[3 * i + c]) * 0.99f;
                    x_prev[3 * i + c] = x[3 * i + c];
                    x_tilde[3 * i + c] = x[3 * i + c] + v + (c == 1 ? -9.81f * dt * dt : 0.0f);
                    x[3 * i + c] = x_tilde[3 * i + c];
                }
            }
            if (mode == 2) limba_opt.begin_step();
            if (mode == 1) lbfgs.begin_step();

            auto eval_g = [&]() {
                for (int i = 0; i < n; ++i) {
                    for (int c = 0; c < 3; ++c) g[3 * i + c] = m_inv_h2 * (x[3 * i + c] - x_tilde[3 * i + c]);
                }
                for (const auto& s : springs) {
                    const float dx = x[3 * s.u] - x[3 * s.v];
                    const float dy = x[3 * s.u + 1] - x[3 * s.v + 1];
                    const float dz = x[3 * s.u + 2] - x[3 * s.v + 2];
                    const float dist = std::sqrt(dx * dx + dy * dy + dz * dz) + 1e-8f;
                    const float coef = s.k * (dist - s.L0) / dist;
                    g[3 * s.u] += coef * dx; g[3 * s.u + 1] += coef * dy; g[3 * s.u + 2] += coef * dz;
                    g[3 * s.v] -= coef * dx; g[3 * s.v + 1] -= coef * dy; g[3 * s.v + 2] -= coef * dz;
                }
                for (int i = 0; i < n; ++i) {
                    if (pin[static_cast<size_t>(i)]) g[3 * i] = g[3 * i + 1] = g[3 * i + 2] = 0.0f;
                }
            };

            for (int it = 0; it < num_iters; ++it) {
                eval_g();
                if (mode == 0) {
                    const float lr = 1.0f / 800000.0f;
                    for (size_t k = 0; k < g.size(); ++k) d[k] = -lr * g[k];
                } else if (mode == 1) {
                    lbfgs.iterate(g, d);
                } else {
                    limba_opt.iterate(g.data(), nullptr, d.data());
                }
                for (size_t k = 0; k < x.size(); ++k) x[k] += d[k];
            }
            eval_g();
            double gn2 = 0.0;
            for (float v : g) gn2 += static_cast<double>(v) * v;
            frame_gn.push_back(std::sqrt(gn2));
        }
        auto t1 = std::chrono::steady_clock::now();
        const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::sort(frame_gn.begin(), frame_gn.end());
        double mean_gn = 0.0;
        for (double v : frame_gn) mean_gn += v;
        mean_gn /= static_cast<double>(frame_gn.size());

        // Compute physical tip sag (average Y displacement of tip face ix == nx - 1)
        double tip_y = 0.0;
        int tip_cnt = 0;
        for (int iy = 0; iy < ny; ++iy) {
            for (int iz = 0; iz < nz; ++iz) {
                const int v = vid(nx - 1, iy, iz);
                tip_y += static_cast<double>(x[3 * v + 1] - x_rest[3 * v + 1]);
                ++tip_cnt;
            }
        }
        tip_y /= static_cast<double>(tip_cnt);

        if (x_ref_final != nullptr) {
            double se = 0.0;
            int free_cnt = 0;
            for (int i = 0; i < n; ++i) {
                if (pin[static_cast<size_t>(i)]) continue;
                for (int c = 0; c < 3; ++c) {
                    const double df = static_cast<double>(x[3 * i + c] - (*x_ref_final)[3 * i + c]);
                    se += df * df;
                }
                ++free_cnt;
            }
            const double rmse_mm = std::sqrt(se / static_cast<double>(free_cnt)) * 1000.0;
            const double tip_err_mm = std::fabs(tip_y - tip_y_ref) * 1000.0;
            std::printf(
                "  %-24s | med ||g|| = %.2e | pos RMSE = %6.2f mm | tip sag = %+6.1f mm (err %5.2f mm) | %5.2f ms\n",
                name, frame_gn[frame_gn.size() / 2], rmse_mm, tip_y * 1000.0, tip_err_mm, total_ms
            );
        } else {
            std::printf(
                "  %-24s | med ||g|| = %.2e | tip sag = %+6.1f mm (200-iter converged reference)\n",
                name, frame_gn[frame_gn.size() / 2], tip_y * 1000.0
            );
        }
        return x;
    };

    const std::vector<float> x_ref = run_solver("Reference (200 it/f)", 2, 200, nullptr, 0.0);
    double tip_y_ref = 0.0;
    for (int iy = 0; iy < ny; ++iy) {
        for (int iz = 0; iz < nz; ++iz) {
            const int v = vid(nx - 1, iy, iz);
            tip_y_ref += static_cast<double>(x_ref[3 * v + 1] - x_rest[3 * v + 1]);
        }
    }
    tip_y_ref /= static_cast<double>(ny * nz);

    run_solver("Gradient Descent (1/L)", 0, 15, &x_ref, tip_y_ref);
    run_solver("Standard L-BFGS (m=6)", 1, 15, &x_ref, tip_y_ref);
    run_solver("Limba (CPU C++17)", 2, 15, &x_ref, tip_y_ref);
}

void bench_throughput(int nx, int ny, int iters) {
    const int n = nx * ny;
    std::vector<int32_t> edges;
    edges.reserve(static_cast<size_t>(4 * n));
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            int u = i * ny + j;
            if (i + 1 < nx) { edges.push_back(u); edges.push_back((i + 1) * ny + j); }
            if (j + 1 < ny) { edges.push_back(u); edges.push_back(i * ny + (j + 1)); }
            if (i + 1 < nx && j + 1 < ny) { edges.push_back(u); edges.push_back((i + 1) * ny + (j + 1)); }
        }
    }
    std::vector<uint8_t> pinned(static_cast<size_t>(n), 0);
    for (int j = 0; j < ny; ++j) pinned[static_cast<size_t>(j)] = 1;

    LimbaConfig cfg = limba_default_config();
    cfg.max_step = 1.0f;
    auto opt = limba::Optimizer::from_edges(n, edges.data(), static_cast<int32_t>(edges.size() / 2), pinned.data(), &cfg);

    // Evaluate a real 100:1 stiffness-jump SPD grid quadratic to record a genuine 15-iter (G, U) trajectory
    // so L-BFGS curvature pairs are accepted and full memory_m=6 history is active during timing.
    auto eval_grid_quad = [&](const std::vector<float>& x, std::vector<float>& g) {
        std::fill(g.begin(), g.end(), 0.0f);
        for (int i = 0; i < n; ++i) {
            if (pinned[static_cast<size_t>(i)]) continue;
            g[3 * i + 0] = 1e-2f * x[3 * i + 0];
            g[3 * i + 1] = 1e-2f * x[3 * i + 1];
            g[3 * i + 2] = 1e-2f * x[3 * i + 2];
        }
        const int num_e = static_cast<int>(edges.size() / 2);
        for (int e = 0; e < num_e; ++e) {
            const int u = edges[2 * e], v = edges[2 * e + 1];
            const float k = ((u / ny) >= nx / 2) ? 100.0f : 1.0f;
            for (int c = 0; c < 3; ++c) {
                const float df = k * (x[3 * u + c] - x[3 * v + c]);
                if (!pinned[static_cast<size_t>(u)]) g[3 * u + c] += df;
                if (!pinned[static_cast<size_t>(v)]) g[3 * v + c] -= df;
            }
        }
    };

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.01f);
    std::vector<float> x(3 * n, 0.0f), d(3 * n, 0.0f);
    for (int i = 0; i < nx; ++i) {
        const float gx = static_cast<float>(i) / static_cast<float>(nx - 1);
        for (int j = 0; j < ny; ++j) {
            const float gy = static_cast<float>(j) / static_cast<float>(ny - 1);
            const int u = i * ny + j;
            if (!pinned[static_cast<size_t>(u)]) {
                x[3 * u + 0] = 0.1f * gx * gx + nd(rng);
                x[3 * u + 1] = 0.1f * std::sin(3.14159265f * gy) * gx + nd(rng);
                x[3 * u + 2] = 0.05f * gx + nd(rng);
            }
        }
    }

    // Record warm 15-iteration trajectory (G_seq[it], U_seq[it]) and verify active curvature acceptance
    std::vector<std::vector<float>> g_seq(static_cast<size_t>(iters), std::vector<float>(3 * n));
    std::vector<std::vector<float>> u_seq(static_cast<size_t>(iters), std::vector<float>(3 * n));
    opt.begin_step();
    int accepted_pairs = 0;
    double prev_gn = 0.0;
    for (int it = 0; it < iters; ++it) {
        eval_grid_quad(x, g_seq[static_cast<size_t>(it)]);
        if (it > 0) {
            double sy = 0.0, u2 = 0.0, y2 = 0.0, g2 = 0.0;
            for (int k = 0; k < 3 * n; ++k) {
                const double uk = u_seq[static_cast<size_t>(it)][k];
                const double gk = g_seq[static_cast<size_t>(it)][k];
                const double yk = gk - g_seq[static_cast<size_t>(it - 1)][k];
                sy += uk * yk; u2 += uk * uk; y2 += yk * yk; g2 += gk * gk;
            }
            const double gn = std::sqrt(g2);
            if (gn <= cfg.kink_thresh * prev_gn && sy > cfg.cos_min * std::sqrt(u2 * y2)) {
                ++accepted_pairs;
            }
            prev_gn = gn;
        } else {
            double g2 = 0.0;
            for (float v : g_seq[0]) g2 += static_cast<double>(v) * v;
            prev_gn = std::sqrt(g2);
        }
        opt.iterate(g_seq[static_cast<size_t>(it)].data(),
                    it == 0 ? nullptr : u_seq[static_cast<size_t>(it)].data(),
                    d.data());
        for (int k = 0; k < 3 * n; ++k) x[k] += d[k];
        if (it + 1 < iters) u_seq[static_cast<size_t>(it + 1)] = d;
    }
    if (accepted_pairs < cfg.memory_m) {
        std::fprintf(stderr, "ERROR: Throughput benchmark only accepted %d/%d L-BFGS pairs!\n", accepted_pairs, cfg.memory_m);
        std::exit(1);
    }

    const int steps_per_trial = (n >= 50000) ? 5 : 20;
    std::vector<double> us_samples;
    for (int trial = 0; trial < 5; ++trial) {
        auto t0 = std::chrono::steady_clock::now();
        for (int step = 0; step < steps_per_trial; ++step) {
            opt.begin_step();
            for (int it = 0; it < iters; ++it) {
                opt.iterate(g_seq[static_cast<size_t>(it)].data(),
                            it == 0 ? nullptr : u_seq[static_cast<size_t>(it)].data(),
                            d.data());
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        const double ms_total = std::chrono::duration<double, std::milli>(t1 - t0).count();
        us_samples.push_back((ms_total * 1000.0) / (static_cast<double>(steps_per_trial) * iters));
    }
    std::sort(us_samples.begin(), us_samples.end());
    const double us_per_iter = us_samples[us_samples.size() / 2];
    const double ms_per_frame = (us_per_iter * iters) / 1000.0;
    std::printf(
        "  CPU SIMD/OpenMP (%6d verts, %2d iters, active m=%d): %6.1f us/iter | %5.2f ms/frame (median of 5)\n",
        n, iters, cfg.memory_m, us_per_iter, ms_per_frame
    );
}

} // namespace

int main() {
    std::printf("======================================================================\n");
    std::printf(" Limba Tier-1 Standalone C++ Benchmark (Zero External Dependencies)\n");
    std::printf("======================================================================\n");
    bench_heterogeneous_quadratic();
    bench_cantilever_beam();
    std::printf("\n[3] CPU SIMD/OpenMP Optimizer Throughput Scaling (Active m=6 History)\n");
    bench_throughput(32, 32, 15);    // 1,024 verts
    bench_throughput(72, 72, 15);    // 5,184 verts
    bench_throughput(115, 115, 15);  // 13,225 verts
    bench_throughput(224, 224, 15);  // 50,176 verts
    bench_throughput(317, 317, 15);  // 100,489 verts
    return 0;
}
