/*
 * Strict C99 header compilation and C-ABI linkage test for include/limba/limba.h
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */

#include "limba/limba.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int check_cond(int cond, const char* msg, int line) {
    if (!cond) {
        fprintf(stderr, "C99 FAIL [line %d]: %s\n", line, msg);
        return 1;
    }
    return 0;
}

int main(void) {
    LimbaConfig cfg = limba_default_config();
    LimbaConfig sub = limba_substep_config(1.0f / 300.0f);
    const int32_t edges[8] = {0, 1, 1, 2, 2, 3, 3, 0};
    const uint8_t pinned[4] = {1, 0, 0, 0};
    float x[12] = {
        0.0f, 0.0f, 0.0f,
        0.1f, 0.0f, 0.0f,
        0.1f, 0.1f, 0.0f,
        0.0f, 0.1f, 0.0f
    };
    float g[12];
    float d[12];
    LimbaContext* ctx = NULL;
    int it = 0;

    if (check_cond(cfg.memory_m >= 1 && cfg.memory_m <= LIMBA_MAX_M, "default memory_m bounds", __LINE__)) return 1;
    if (check_cond(sub.memory_m == 2 && fabsf(sub.eta_down - 0.02f) < 1e-6f, "substep_config values", __LINE__)) return 1;

    ctx = limba_create_from_edges(4, edges, 4, pinned, &cfg);
    if (check_cond(ctx != NULL, "limba_create_from_edges", __LINE__)) return 1;
    if (check_cond(limba_num_vertices(ctx) == 4, "limba_num_vertices", __LINE__)) return 1;

    limba_begin_step(ctx);
    for (it = 0; it < 5; ++it) {
        int i = 0;
        for (i = 0; i < 12; ++i) {
            g[i] = x[i];
        }
        limba_iterate(ctx, g, NULL, d);
        for (i = 0; i < 12; ++i) {
            x[i] += d[i];
        }
    }

    if (check_cond(d[0] == 0.0f && d[1] == 0.0f && d[2] == 0.0f, "pinned vertex delta == 0", __LINE__)) return 1;
    if (check_cond(limba_curvature_ptr(ctx) != NULL, "limba_curvature_ptr", __LINE__)) return 1;
    if (check_cond(limba_current_gain(ctx) > 0.0f, "limba_current_gain", __LINE__)) return 1;

    limba_set_pinned(ctx, NULL);
    if (check_cond(limba_history_len(ctx) == 0, "limba_set_pinned clears history", __LINE__)) return 1;

    limba_set_config(ctx, &sub);
    limba_reset_all(ctx);
    limba_destroy(ctx);

    printf("[test_c99_header] PASSED (strict C99 compile & C-ABI link)\n");
    return 0;
}
