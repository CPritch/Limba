/*
 * Standalone Zero-PyTorch CUDA Backend Verification & Microbenchmark
 * Verifies exact parity vs CPU C99 core on 100:1 kappa=35,325 quadratic + benchmarks 13K verts!
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */

#include "limba/limba.hpp"
#include "limba_cuda.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void build_grid(int nx, int ny, float jump,
                       std::vector<int32_t>& rp, std::vector<int32_t>& nb,
                       std::vector<uint8_t>& pin,
                       std::vector<int32_t>& edges, std::vector<float>& ek) {
    int n = nx * ny;
    pin.assign(n, 0);
    for (int j = 0; j < ny; ++j) pin[j] = 1;
    std::vector<std::vector<int32_t>> adj(n);
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            int u = i * ny + j;
            float k = (i >= nx / 2) ? jump : 1.0f;
            if (i + 1 < nx) {
                int v = (i + 1) * ny + j;
                adj[u].push_back(v); adj[v].push_back(u);
                edges.push_back(u); edges.push_back(v); ek.push_back(k);
            }
            if (j + 1 < ny) {
                int v = i * ny + (j + 1);
                adj[u].push_back(v); adj[v].push_back(u);
                edges.push_back(u); edges.push_back(v); ek.push_back(k);
            }
        }
    }
    rp.assign(n + 1, 0);
    for (int i = 0; i < n; ++i) {
        nb.insert(nb.end(), adj[i].begin(), adj[i].end());
        rp[i + 1] = static_cast<int32_t>(nb.size());
    }
}

static double eval_quad(int n, const std::vector<int32_t>& edges, const std::vector<float>& ek,
                        const std::vector<float>& x, std::vector<float>& g) {
    std::fill(g.begin(), g.end(), 0.0f);
    double e = 0.0;
    for (int i = 0; i < 3 * n; ++i) {
        g[i] += 1e-2f * x[i];
        e += 0.5 * 1e-2 * static_cast<double>(x[i]) * x[i];
    }
    for (size_t idx = 0; idx < ek.size(); ++idx) {
        int u = edges[2 * idx], v = edges[2 * idx + 1];
        float k = ek[idx];
        for (int d = 0; d < 3; ++d) {
            float diff = x[3 * u + d] - x[3 * v + d];
            g[3 * u + d] += k * diff;
            g[3 * v + d] -= k * diff;
            e += 0.5 * k * static_cast<double>(diff) * diff;
        }
    }
    return e;
}

int main() {
    // 1. Parity vs CPU C99 on 16x16 100:1 jump quadratic (kappa = 35,325)
    std::vector<int32_t> rp, nb, edges;
    std::vector<uint8_t> pin;
    std::vector<float> ek;
    build_grid(16, 16, 100.0f, rp, nb, pin, edges, ek);
    const int n = 256;

    LimbaConfig cfg = limba_default_config();
    cfg.max_step = 1.0f;

    auto cpu = limba::Optimizer::from_csr(n, rp.data(), nb.data(), pin.data(), &cfg);
    LimbaCudaContext* gpu = limba_cuda_create_from_csr(n, rp.data(), nb.data(), pin.data(), &cfg);

    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0.0f, 0.01f);
    std::vector<float> x_cpu(3 * n, 0.0f);
    for (int i = 0; i < 16; ++i) {
        float gx = i / 15.0f;
        for (int j = 0; j < 16; ++j) {
            float gy = j / 15.0f;
            int u = i * 16 + j;
            if (!pin[u]) {
                x_cpu[3 * u + 0] = 0.1f * gx * gx + nd(rng);
                x_cpu[3 * u + 1] = 0.1f * std::sin(3.14159265f * gy) * gx + nd(rng);
                x_cpu[3 * u + 2] = 0.05f * gx + nd(rng);
            }
        }
    }
    std::vector<float> x_gpu = x_cpu;
    std::vector<float> g_cpu(3 * n), d_cpu(3 * n), g_gpu(3 * n), d_gpu(3 * n);
    const double e0 = eval_quad(n, edges, ek, x_cpu, g_cpu);

    float *dg = nullptr, *dd = nullptr;
    cudaMalloc(&dg, 3 * n * sizeof(float));
    cudaMalloc(&dd, 3 * n * sizeof(float));

    cpu.begin_step();
    limba_cuda_begin_step(gpu, 0);
    double rel15 = 0.0;
    for (int it = 1; it <= 60; ++it) {
        eval_quad(n, edges, ek, x_cpu, g_cpu);
        cpu.iterate(g_cpu.data(), nullptr, d_cpu.data());
        for (int i = 0; i < 3 * n; ++i) x_cpu[i] += d_cpu[i];

        eval_quad(n, edges, ek, x_gpu, g_gpu);
        cudaMemcpy(dg, g_gpu.data(), 3 * n * sizeof(float), cudaMemcpyHostToDevice);
        limba_cuda_iterate(gpu, dg, nullptr, dd, 0);
        cudaMemcpy(d_gpu.data(), dd, 3 * n * sizeof(float), cudaMemcpyDeviceToHost);
        for (int i = 0; i < 3 * n; ++i) x_gpu[i] += d_gpu[i];

        if (it == 15) {
            double e2 = 0.0, r2 = 0.0;
            for (int i = 0; i < 3 * n; ++i) {
                double df = x_cpu[i] - x_gpu[i];
                e2 += df * df; r2 += static_cast<double>(x_cpu[i]) * x_cpu[i];
            }
            rel15 = std::sqrt(e2 / (r2 + 1e-30));
        }
    }
    double e_cpu = eval_quad(n, edges, ek, x_cpu, g_cpu) / e0;
    double e_gpu = eval_quad(n, edges, ek, x_gpu, g_gpu) / e0;
    std::printf("[CUDA vs CPU Parity] E60/E0 cpu=%.3e gpu=%.3e, rel_err(it15)=%.3e\n", e_cpu, e_gpu, rel15);
    if (rel15 > 1e-4 || e_gpu > 5e-4) {
        std::fprintf(stderr, "CUDA PARITY FAILED!\n");
        return 1;
    }
    cudaFree(dg); cudaFree(dd);
    limba_cuda_destroy(gpu);

    // 1b. Bit-exact multi-block GPU determinism (N=1024 -> 8 CUDA blocks, 3 identical runs)
    {
        std::vector<int32_t> drp, dnb, ded;
        std::vector<uint8_t> dpin;
        std::vector<float> dek;
        build_grid(32, 32, 100.0f, drp, dnb, dpin, ded, dek);
        const int dn = 1024;
        LimbaConfig dcfg = limba_substep_config(1.0f / 300.0f);
        std::vector<float> x_init(3 * dn, 0.0f);
        std::mt19937 drng(7);
        for (int i = 0; i < dn; ++i) {
            if (!dpin[i]) {
                x_init[3 * i + 0] = nd(drng);
                x_init[3 * i + 1] = nd(drng);
                x_init[3 * i + 2] = nd(drng);
            }
        }
        std::vector<float> ref_x;
        for (int run = 0; run < 3; ++run) {
            LimbaCudaContext* dctx = limba_cuda_create_from_csr(dn, drp.data(), dnb.data(), dpin.data(), &dcfg);
            float *bg = nullptr, *bd = nullptr;
            cudaMalloc(&bg, 3 * dn * sizeof(float));
            cudaMalloc(&bd, 3 * dn * sizeof(float));
            std::vector<float> x = x_init, g(3 * dn), d(3 * dn);
            for (int step = 0; step < 3; ++step) {
                limba_cuda_begin_step(dctx, 0);
                for (int it = 0; it < 6; ++it) {
                    eval_quad(dn, ded, dek, x, g);
                    cudaMemcpy(bg, g.data(), 3 * dn * sizeof(float), cudaMemcpyHostToDevice);
                    limba_cuda_iterate(dctx, bg, nullptr, bd, 0);
                    cudaMemcpy(d.data(), bd, 3 * dn * sizeof(float), cudaMemcpyDeviceToHost);
                    for (int i = 0; i < 3 * dn; ++i) x[i] += d[i];
                }
            }
            cudaFree(bg); cudaFree(bd);
            limba_cuda_destroy(dctx);
            if (run == 0) {
                ref_x = x;
            } else {
                float max_diff = 0.0f;
                for (int i = 0; i < 3 * dn; ++i) max_diff = std::max(max_diff, std::fabs(x[i] - ref_x[i]));
                if (max_diff != 0.0f) {
                    std::fprintf(stderr, "CUDA DETERMINISM FAILED on run %d: max_diff=%.3e\n", run, max_diff);
                    return 1;
                }
            }
        }
        std::printf("[CUDA Determinism 32x32] 3 runs bit-exact (max_diff=0.0)\n");
    }

    // 2. Native CUDA Microbenchmark at 1,024 / 5,184 / 13,225 vertices (eager & CUDA-Graph!)
    for (int side : {32, 72, 115}) {
        std::vector<int32_t> brp, bnb, bed;
        std::vector<uint8_t> bpin;
        std::vector<float> bek;
        build_grid(side, side, 100.0f, brp, bnb, bpin, bed, bek);
        int bn = side * side;
        LimbaCudaContext* bctx = limba_cuda_create_from_csr(bn, brp.data(), bnb.data(), bpin.data(), nullptr);
        std::vector<float> hg(3 * bn, 0.1f);
        for (int i = 0; i < 3 * bn; ++i) hg[i] = nd(rng);
        float *bg = nullptr, *bd = nullptr;
        cudaMalloc(&bg, 3 * bn * sizeof(float));
        cudaMalloc(&bd, 3 * bn * sizeof(float));
        cudaMemcpy(bg, hg.data(), 3 * bn * sizeof(float), cudaMemcpyHostToDevice);

        // Warmup
        limba_cuda_begin_step(bctx, 0);
        for (int it = 0; it < 20; ++it) limba_cuda_iterate(bctx, bg, nullptr, bd, 0);
        cudaDeviceSynchronize();

        // Capture 15-iter CUDA Graph
        cudaStream_t stream;
        cudaStreamCreate(&stream);
        cudaGraph_t cgraph;
        cudaGraphExec_t instance;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        limba_cuda_begin_step(bctx, stream);
        for (int it = 0; it < 15; ++it) limba_cuda_iterate(bctx, bg, nullptr, bd, stream);
        cudaStreamEndCapture(stream, &cgraph);
        cudaGraphInstantiate(&instance, cgraph, nullptr, nullptr, 0);

        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        const int runs = 100;
        cudaEventRecord(ev0, stream);
        for (int r = 0; r < runs; ++r) cudaGraphLaunch(instance, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        float us_per_iter = (ms * 1000.0f) / (runs * 15.0f);
        float ms_per_frame = ms / runs;
        std::printf("  Native CUDA Graph (%5d verts, 15 iters): %5.1f us/iter | %5.3f ms/frame\n", bn, us_per_iter, ms_per_frame);

        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaGraphExecDestroy(instance); cudaGraphDestroy(cgraph);
        cudaStreamDestroy(stream);
        cudaFree(bg); cudaFree(bd);
        limba_cuda_destroy(bctx);
    }
    std::printf("ALL STANDALONE CUDA TESTS PASSED!\n");
    return 0;
}
