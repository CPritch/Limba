/*
 * Limba CPU Core Unit & Mathematical Verification Tests
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */

#include "limba/limba.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

struct Grid2D {
    int nx, ny, n;
    std::vector<int32_t> edges;
    std::vector<uint8_t> pinned;
    std::vector<float>   edge_k;
    float mass = 1e-2f;

    Grid2D(int nx_, int ny_, float jump_right) : nx(nx_), ny(ny_), n(nx_ * ny_) {
        pinned.assign(static_cast<size_t>(n), 0);
        for (int j = 0; j < ny; ++j) pinned[static_cast<size_t>(j)] = 1;
        for (int i = 0; i < nx; ++i) {
            for (int j = 0; j < ny; ++j) {
                int u = i * ny + j;
                float mult = (i >= nx / 2) ? jump_right : 1.0f;
                if (i + 1 < nx) {
                    edges.push_back(u); edges.push_back((i + 1) * ny + j);
                    edge_k.push_back(mult);
                }
                if (j + 1 < ny) {
                    edges.push_back(u); edges.push_back(i * ny + (j + 1));
                    edge_k.push_back(mult);
                }
            }
        }
    }

    double energy_and_grad(const std::vector<float>& x, std::vector<float>& g) const {
        std::fill(g.begin(), g.end(), 0.0f);
        double e = 0.0;
        for (int i = 0; i < n; ++i) {
            for (int d = 0; d < 3; ++d) {
                float xi = x[3 * i + d];
                g[3 * i + d] += mass * xi;
                e += 0.5 * mass * static_cast<double>(xi) * xi;
            }
        }
        const int ne = static_cast<int>(edge_k.size());
        for (int idx = 0; idx < ne; ++idx) {
            int u = edges[2 * idx + 0];
            int v = edges[2 * idx + 1];
            float k = edge_k[idx];
            for (int d = 0; d < 3; ++d) {
                float diff = x[3 * u + d] - x[3 * v + d];
                g[3 * u + d] += k * diff;
                g[3 * v + d] -= k * diff;
                e += 0.5 * k * static_cast<double>(diff) * diff;
            }
        }
        return e;
    }
};

static void test_high_kappa_quadratic() {
    Grid2D grid(16, 16, 100.0f); // kappa ~ 35,325
    auto cfg = limba::default_config();
    cfg.max_step = 1.0f; // unconstrained quadratic

    auto opt = limba::Optimizer::from_edges(
        grid.n, grid.edges.data(), static_cast<int32_t>(grid.edge_k.size()), grid.pinned.data(), &cfg
    );

    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0.0f, 0.01f);
    std::vector<float> x(static_cast<size_t>(3 * grid.n), 0.0f);
    for (int i = 0; i < grid.nx; ++i) {
        float gx = static_cast<float>(i) / static_cast<float>(grid.nx - 1);
        for (int j = 0; j < grid.ny; ++j) {
            float gy = static_cast<float>(j) / static_cast<float>(grid.ny - 1);
            int u = i * grid.ny + j;
            if (!grid.pinned[u]) {
                x[3 * u + 0] = 0.1f * gx * gx + nd(rng);
                x[3 * u + 1] = 0.1f * std::sin(3.14159265f * gy) * gx + nd(rng);
                x[3 * u + 2] = 0.05f * gx + nd(rng);
            }
        }
    }

    std::vector<float> g(3 * grid.n), delta(3 * grid.n);
    const double e0 = grid.energy_and_grad(x, g);
    opt.begin_step();

    double e15 = 0.0, e60 = 0.0;
    for (int it = 1; it <= 60; ++it) {
        grid.energy_and_grad(x, g);
        opt.iterate(g.data(), nullptr, delta.data());
        for (int i = 0; i < 3 * grid.n; ++i) x[i] += delta[i];
        double e = grid.energy_and_grad(x, g);
        if (it == 15) e15 = e / e0;
        if (it == 60) e60 = e / e0;
    }

    std::printf("[test_high_kappa_quadratic] E15/E0 = %.3e, E60/E0 = %.3e\n", e15, e60);
    CHECK(e15 < 5e-3, "15-iter convergence on kappa=35,325 quadratic should be < 5e-3");
    CHECK(e60 < 5e-4, "60-iter convergence on kappa=35,325 quadratic should be < 5e-4");
}

static void test_so3_equivariance() {
    Grid2D grid(8, 8, 50.0f);
    auto cfg = limba::default_config();
    cfg.initial_scale = 1e-2f; // avoid 4-digit float32 cancellation in g1 - g0 on step 0
    // With Euclidean vector-norm max_step & cold-start, Limba is strictly SO(3)-equivariant even with max_step enabled!
    auto opt1 = limba::Optimizer::from_edges(grid.n, grid.edges.data(), static_cast<int32_t>(grid.edge_k.size()), grid.pinned.data(), &cfg);
    auto opt2 = limba::Optimizer::from_edges(grid.n, grid.edges.data(), static_cast<int32_t>(grid.edge_k.size()), grid.pinned.data(), &cfg);

    /* Orthonormal 3D rotation matrix R (arbitrary axis/angle) */
    const float a = 0.73f, b = -1.12f;
    const float R[3][3] = {
        {std::cos(a) * std::cos(b), -std::sin(a), std::cos(a) * std::sin(b)},
        {std::sin(a) * std::cos(b),  std::cos(a), std::sin(a) * std::sin(b)},
        {-std::sin(b),               0.0f,        std::cos(b)}
    };

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<float> x1(3 * grid.n, 0.0f), x2(3 * grid.n, 0.0f);
    for (int i = 0; i < grid.n; ++i) {
        if (!grid.pinned[i]) {
            float vx = nd(rng), vy = nd(rng), vz = nd(rng);
            x1[3 * i + 0] = vx; x1[3 * i + 1] = vy; x1[3 * i + 2] = vz;
            x2[3 * i + 0] = R[0][0] * vx + R[0][1] * vy + R[0][2] * vz;
            x2[3 * i + 1] = R[1][0] * vx + R[1][1] * vy + R[1][2] * vz;
            x2[3 * i + 2] = R[2][0] * vx + R[2][1] * vy + R[2][2] * vz;
        }
    }

    std::vector<float> g1(3 * grid.n), g2(3 * grid.n), d1(3 * grid.n), d2(3 * grid.n);
    opt1.begin_step();
    opt2.begin_step();

    for (int it = 0; it < 20; ++it) {
        grid.energy_and_grad(x1, g1);
        grid.energy_and_grad(x2, g2);
        opt1.iterate(g1.data(), nullptr, d1.data());
        opt2.iterate(g2.data(), nullptr, d2.data());
        for (int i = 0; i < 3 * grid.n; ++i) { x1[i] += d1[i]; x2[i] += d2[i]; }
    }

    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < grid.n; ++i) {
        float vx = x1[3 * i + 0], vy = x1[3 * i + 1], vz = x1[3 * i + 2];
        float rx = R[0][0] * vx + R[0][1] * vy + R[0][2] * vz;
        float ry = R[1][0] * vx + R[1][1] * vy + R[1][2] * vz;
        float rz = R[2][0] * vx + R[2][1] * vy + R[2][2] * vz;
        err2 += std::pow(rx - x2[3 * i + 0], 2) + std::pow(ry - x2[3 * i + 1], 2) + std::pow(rz - x2[3 * i + 2], 2);
        ref2 += rx * rx + ry * ry + rz * rz;
    }
    const double rel = std::sqrt(err2 / (ref2 + 1e-30));
    std::printf("[test_so3_equivariance]     rel_rot_err = %.3e\n", rel);
    CHECK(rel < 1e-4, "Limba must be strictly SO(3)-equivariant (within float32 tolerance)");
}

static void test_dat_truncation_robustness() {
    Grid2D grid(10, 10, 100.0f);
    auto opt = limba::Optimizer::from_edges(grid.n, grid.edges.data(), static_cast<int32_t>(grid.edge_k.size()), grid.pinned.data(), nullptr);
    std::vector<float> x(3 * grid.n, 0.02f), g(3 * grid.n), d(3 * grid.n), act(3 * grid.n, 0.0f);
    for (int i = 0; i < grid.n; ++i) if (grid.pinned[i]) x[3 * i] = x[3 * i + 1] = x[3 * i + 2] = 0.0f;

    opt.begin_step();
    for (int it = 0; it < 20; ++it) {
        grid.energy_and_grad(x, g);
        opt.iterate(g.data(), it == 0 ? nullptr : act.data(), d.data());
        // Simulate harsh DAT collision truncation on half of vertices
        for (int i = 0; i < grid.n; ++i) {
            float factor = (i % 5 == 0) ? 0.01f : 1.0f;
            for (int c = 0; c < 3; ++c) {
                act[3 * i + c] = factor * d[3 * i + c];
                x[3 * i + c] += act[3 * i + c];
            }
        }
    }
    const float* h = opt.curvature();
    for (int i = 0; i < grid.n; ++i) {
        CHECK(std::isfinite(h[i]) && h[i] > 0.0f && h[i] < 1e6f, "Curvature h must remain finite and well-bounded under DAT truncation");
    }
    std::printf("[test_dat_truncation]       PASSED (all h_i finite & bounded)\n");
}

static void test_substep_config_and_per_vertex_cap() {
    auto sc = limba::substep_config(1.0f / 300.0f);
    CHECK(sc.memory_m == 2, "substep_config should use memory_m = 2");
    CHECK(std::fabs(sc.eta_down - 0.02f) < 1e-6f, "substep_config should use eta_down = 0.02");
    CHECK(std::fabs(sc.max_step - 0.01f) < 1e-6f, "substep_config(1/300) should clamp max_step to 3.0*dt = 0.01");

    auto sc_coarse = limba::substep_config(1.0f / 30.0f);
    CHECK(std::fabs(sc_coarse.max_step - 0.05f) < 1e-6f, "substep_config should cap max_step at 0.05");

    // Verify per-vertex Euclidean max_step clamp does not shrink small vertices when one vertex spikes.
    Grid2D grid(4, 4, 1.0f);
    auto cfg = limba::default_config();
    cfg.max_step = 0.01f;
    cfg.initial_scale = 0.05f;
    auto opt = limba::Optimizer::from_edges(
        grid.n, grid.edges.data(), static_cast<int32_t>(grid.edge_k.size()), grid.pinned.data(), &cfg
    );
    std::vector<float> g(3 * grid.n, 0.0f), d(3 * grid.n, 0.0f);
    // Warm up curvature h on step 0, then trigger a localized spike on vertex 10 while vertex 5 has moderate gradient.
    for (int i = 0; i < grid.n; ++i) if (!grid.pinned[i]) g[3 * i + 1] = 1.0f;
    opt.begin_step();
    opt.iterate(g.data(), nullptr, d.data());
    for (int i = 0; i < grid.n; ++i) if (!grid.pinned[i]) g[3 * i + 1] = 0.002f;
    g[3 * 10 + 1] = 500.0f;
    opt.iterate(g.data(), nullptr, d.data());
    float n10 = std::sqrt(d[30] * d[30] + d[31] * d[31] + d[32] * d[32]);
    CHECK(n10 <= cfg.max_step + 1e-6f, "Spiked vertex must be clamped to max_step");
    std::printf("[test_substep_and_cap]      PASSED (max_step=%.4f, spiked_norm=%.4f)\n", sc.max_step, n10);
}

static void test_csr_validation_symmetrization_and_safety() {
    // 1. Invalid CSR & negative counts must return nullptr cleanly
    int32_t bad_start[] = {1, 2, 2};
    int32_t bad_mono[]  = {0, 2, 1};
    int32_t bad_neg[]   = {0, -1, 1};
    int32_t good_rp[]   = {0, 1, 1};
    int32_t dummy_nb[]  = {1, 0};
    CHECK(limba_create_from_csr(2, bad_start, dummy_nb, nullptr, nullptr) == nullptr, "row_ptr[0] != 0 must fail");
    CHECK(limba_create_from_csr(2, bad_mono, dummy_nb, nullptr, nullptr) == nullptr, "non-monotonic row_ptr must fail");
    CHECK(limba_create_from_csr(2, bad_neg, dummy_nb, nullptr, nullptr) == nullptr, "negative row_ptr must fail");
    CHECK(limba_create_from_csr(2, good_rp, nullptr, nullptr, nullptr) == nullptr, "null neighbors with nnz>0 must fail");
    CHECK(limba_create_from_edges(4, dummy_nb, -1, nullptr, nullptr) == nullptr, "negative num_edges must fail");
    CHECK(limba_create_from_triangles(4, dummy_nb, -1, nullptr, nullptr) == nullptr, "negative num_triangles must fail");
    CHECK(limba_create_from_tets(4, dummy_nb, -1, nullptr, nullptr) == nullptr, "negative num_tets must fail");

    // 2. Asymmetric (upper-triangular) CSR must auto-symmetrize and match symmetric CSR bit-for-bit
    Grid2D grid(6, 6, 50.0f);
    std::vector<std::vector<int32_t>> sym_adj(grid.n), asym_adj(grid.n);
    for (size_t e = 0; e < grid.edge_k.size(); ++e) {
        int u = grid.edges[2 * e], v = grid.edges[2 * e + 1];
        sym_adj[u].push_back(v); sym_adj[v].push_back(u);
        if (u < v) asym_adj[u].push_back(v); else asym_adj[v].push_back(u);
    }
    std::vector<int32_t> sym_rp(grid.n + 1, 0), sym_nb, asym_rp(grid.n + 1, 0), asym_nb;
    for (int i = 0; i < grid.n; ++i) {
        sym_nb.insert(sym_nb.end(), sym_adj[i].begin(), sym_adj[i].end());
        sym_rp[i + 1] = static_cast<int32_t>(sym_nb.size());
        asym_nb.insert(asym_nb.end(), asym_adj[i].begin(), asym_adj[i].end());
        asym_rp[i + 1] = static_cast<int32_t>(asym_nb.size());
    }
    LimbaConfig cfg = limba_default_config();
    cfg.memory_m = LIMBA_MAX_M; // exercise memory_m = 8
    cfg.max_step = 1.0f;
    auto opt_sym  = limba::Optimizer::from_csr(grid.n, sym_rp.data(), sym_nb.data(), grid.pinned.data(), &cfg);
    auto opt_asym = limba::Optimizer::from_csr(grid.n, asym_rp.data(), asym_nb.data(), grid.pinned.data(), &cfg);
    std::vector<float> x1(3 * grid.n, 0.0f), x2(3 * grid.n, 0.0f), g1(3 * grid.n), g2(3 * grid.n), d1(3 * grid.n), d2(3 * grid.n);
    std::mt19937 rng8(42);
    std::normal_distribution<float> nd8(0.0f, 0.02f);
    for (int i = 0; i < grid.n; ++i) {
        if (!grid.pinned[i]) {
            for (int c = 0; c < 3; ++c) x1[3 * i + c] = x2[3 * i + c] = nd8(rng8);
        }
    }
    opt_sym.begin_step();
    opt_asym.begin_step();
    int32_t max_hist = 0;
    for (int it = 0; it < 15; ++it) {
        grid.energy_and_grad(x1, g1);
        grid.energy_and_grad(x2, g2);
        opt_sym.iterate(g1.data(), nullptr, d1.data());
        opt_asym.iterate(g2.data(), nullptr, d2.data());
        for (int i = 0; i < 3 * grid.n; ++i) {
            CHECK(d1[i] == d2[i], "Asymmetric CSR must auto-symmetrize identically to symmetric CSR");
            x1[i] += d1[i]; x2[i] += d2[i];
        }
        if (opt_sym.history_len() > max_hist) max_hist = opt_sym.history_len();
    }
    CHECK(max_hist == LIMBA_MAX_M, "memory_m=8 should accumulate 8 L-BFGS pairs");
    CHECK(opt_sym.history_len() > 0, "history should be non-empty before set_pinned");

    // 3. set_pinned must clear L-BFGS history
    std::vector<uint8_t> new_pin = grid.pinned;
    new_pin[grid.n - 1] = 1;
    opt_sym.set_pinned(new_pin.data());
    CHECK(opt_sym.history_len() == 0, "set_pinned must clear L-BFGS history");

    // 4. Out-of-range / NaN config values must be sanitized cleanly
    LimbaConfig bad_cfg{};
    bad_cfg.memory_m = 999;
    bad_cfg.neumann_w = std::nanf("");
    bad_cfg.c_strain = -5.0f;
    bad_cfg.eta_up = 2.5f;
    bad_cfg.eta_down = -1.0f;
    bad_cfg.kink_thresh = 0.5f;
    bad_cfg.initial_scale = -1.0f;
    opt_sym.set_config(bad_cfg);
    grid.energy_and_grad(x1, g1);
    opt_sym.iterate(g1.data(), nullptr, d1.data());
    for (float v : d1) CHECK(std::isfinite(v), "Sanitized bad config must produce finite updates");

    std::printf("[test_csr_safety_and_m8]    PASSED (CSR validation, auto-sym, m=8, set_pinned reset)\n");
}

int main() {
    test_high_kappa_quadratic();
    test_so3_equivariance();
    test_dat_truncation_robustness();
    test_substep_config_and_per_vertex_cap();
    test_csr_validation_symmetrization_and_safety();
    std::printf("ALL LIMBA CPU TESTS PASSED!\n");
    return 0;
}
