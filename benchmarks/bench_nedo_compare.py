"""Tier-2 Optional Benchmark Harness: Fused Triton Limba vs. NeDO Fused FP16 Triton
inside zhojyu/nedo's real Warp physics scenes (warm wall-clock time + accuracy!).

Requires an external clone of https://github.com/zhojyu/nedo (default: ../nedo).
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import argparse
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("WARP_CACHE_PATH", str(Path(__file__).resolve().parents[2] / ".warp_cache"))
os.environ.setdefault("TRITON_CACHE_DIR", str(Path(__file__).resolve().parents[2] / ".triton_cache"))

import numpy as np
import torch

LIMBA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIMBA_ROOT))
from backends.triton import LimbaConfig, LimbaTriton


class LimbaNeDOAdapter(torch.nn.Module):
    """Drop-in adapter running LimbaTriton inside NeDO's Solver (zero host syncs!)."""
    width = -1
    depth = -1
    initial_scale = 1e-4

    def __init__(self, num_vertices, graph, pinned, config: LimbaConfig | None = None):
        super().__init__()
        self.opt = LimbaTriton(num_vertices, graph.row_ptr, graph.neighbors, pinned, config)
        self._out_3d = torch.zeros((1, num_vertices, 3), dtype=torch.float32, device=graph.row_ptr.device)
        self._step_it = 0

    def initial_history(self, positions):
        from nedo.state import History
        self.opt.reset_all()
        return History.zeros(positions, self.initial_scale)

    def on_new_step(self):
        self.opt.begin_step()
        self._step_it = 0

    @torch.no_grad()
    def forward(self, *, gradient, history, pinned, graph):
        from nedo.state import History
        prev_u = None if self._step_it == 0 else history.last_update[0]
        self._step_it += 1
        out_flat = self.opt.iterate(gradient[0], prev_u, out=self._out_3d[0])
        return self._out_3d, History(gradient, self._out_3d, history.log_scale)


@torch.no_grad()
def bench_scene(nedo_root: Path, cfg_rel: str, title: str, *, override_scene=None, nsteps=240, warmup_steps=5):
    from infer import load_plan_and_scene, with_scene_constraints
    from nedo.config import TetMaterial, inference_weights, load_checkpoint, resolve_device
    from nedo.model import ModelBuilder, TetModelBuilder
    from nedo.nn.network import LearnedOptimizer
    from nedo.solver.solver import Solver
    from nedo.state import Control, State

    device = resolve_device()
    ckpt = inference_weights(load_checkpoint(nedo_root / "checkpoints/2026-12-05.pt"))
    base_net = LearnedOptimizer(**ckpt["config"]["network"]).to(device).eval()
    base_net.load_state_dict(ckpt["network"])

    print(f"\n==================== {title} ({nsteps} steps) ====================")

    def make_solver(kind: str, iters_override=None):
        cfg_path = nedo_root / cfg_rel
        plan, config, scene = load_plan_and_scene(cfg_path, device)
        if override_scene:
            plan = dict(plan)
            plan["scene"] = dict(plan["scene"], **override_scene)
            from examples.scenes import generated_scene
            scene = generated_scene(plan, cfg_path.parent, config.physics.dt, device)
        s_cfg = replace(config.solver, cuda_graph=False)
        if iters_override is not None:
            s_cfg = replace(s_cfg, iterations=iters_override)
        config = replace(config, solver=s_cfg)
        if scene.tets is not None:
            tet_material = TetMaterial(**(plan.get("material") or {}))
            model = TetModelBuilder(
                scene.rest, scene.tets, pinned=scene.pin_mask,
                tet_density=scene.tet_density, tet_stiffness_scale=scene.tet_stiffness_scale,
            ).build(tet_material, config.physics, filter_rings=config.solver.filter_rings)
        else:
            model = ModelBuilder(
                scene.rest, scene.faces, pinned=scene.pin_mask,
                stitches=(scene.stitch_indices, scene.stitch_ratios),
            ).build(config.material, config.physics, filter_rings=config.solver.filter_rings)

        solver = Solver(model, base_net, scene.body_faces, config=config.solver, prescribe_pins=scene.prescribe_before_step)
        if kind == "limba_triton":
            adapter = LimbaNeDOAdapter(len(model.rest), solver.graph, model.pinned, LimbaConfig())
            solver.network = adapter
            solver._fused_cache = None
        solver.energy = with_scene_constraints(solver.energy, scene, plan)
        return config, scene, model, solver

    for label, kind, iters_ov in [
        ("NeDO (113K, Fused FP16 Triton)", "nedo", None),
        ("Limba C6 (Fused Triton, 15 it)", "limba_triton", None),
        ("Limba C6 (Fused Triton, 20 it)", "limba_triton", 20),
    ]:
        config, scene, model, solver = make_solver(kind, iters_ov)
        state = State(scene.positions.clone(), scene.velocity.clone())
        dt = config.physics.dt
        prev_body = scene.body_at(0)

        # Warmup JIT outside timing
        for step in range(1, warmup_steps + 1):
            body = scene.body_at(step * dt)
            pins = scene.pins_at(step * dt).to(device) if solver.has_pins else None
            ctrl = Control(prev_body, body, pins, None)
            prev_body = body
            solver.prepare(state, ctrl)
            if hasattr(solver.network, "on_new_step"):
                solver.network.on_new_step()
            for _ in range(config.solver.iterations):
                res = solver.iterate(state, ctrl, compute_energy=False)
                solver.accept(state, res)
            solver.finish(state)

        # Fresh timed rollout (warm JIT!)
        state = State(scene.positions.clone(), scene.velocity.clone())
        if hasattr(solver.network, "opt"):
            solver.network.opt.reset_all()
        prev_body = scene.body_at(0)
        final_gs, emaxes, depths = [], [], []
        opt_ms = 0.0

        torch.cuda.synchronize()
        t_start = time.perf_counter()
        for step in range(1, nsteps + 1):
            t = step * dt
            body = scene.body_at(t)
            pins = scene.pins_at(t).to(device) if solver.has_pins else None
            ctrl = Control(prev_body, body, pins, None)
            prev_body = body

            solver.prepare(state, ctrl)
            if hasattr(solver.network, "on_new_step"):
                solver.network.on_new_step()
            for _ in range(config.solver.iterations):
                res = solver.iterate(state, ctrl, compute_energy=False)
                solver.accept(state, res)

            gf = solver.energy.gradient(
                state.candidate, state.inertial, state.positions, state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
            )
            final_gs.append(gf[~model.pinned].norm().item())
            solver.finish(state)
            emaxes.append(model.edge_ratios(state.positions).max().item())
            if solver.body_query is not None:
                c = solver.body_query.query(state.positions, body)
                gap = ((state.positions[:, None] - c.collision_points) * c.collision_normals).sum(-1)
                depths.append(float((-gap).clamp_min(0).max() * 1000))

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t_start

        # Pure optimizer microbenchmark (200 warm iterations, both eager and CUDA-graphed!)
        dummy_g = torch.randn((1, len(model.rest), 3), dtype=torch.float32, device=device)
        net_fn = solver.inference_network()
        if hasattr(solver.network, "on_new_step"):
            solver.network.on_new_step()
        inputs = {"gradient": dummy_g, "history": state.history, "pinned": model.pinned, "graph": solver.graph}
        # Warmup
        for _ in range(10):
            net_fn(**inputs)
        torch.cuda.synchronize()
        to0 = time.perf_counter()
        for _ in range(200):
            net_fn(**inputs)
        torch.cuda.synchronize()
        opt_us = (time.perf_counter() - to0) * 1e6 / 200.0

        fps = nsteps / elapsed
        d_str = f"pen={max(depths):.2f}mm" if depths else f"min_y={state.positions[:,1].min().item():+.4f}"
        print(
            f"  {label:32s}: med(|g|)={np.median(final_gs):.2e}  mean(|g|)={np.mean(final_gs):.2e}  "
            f"edge={max(emaxes):.3f}  {d_str} | {elapsed:.2f}s ({fps:5.1f} step/s, opt={opt_us:5.1f} us/it)"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nedo-dir", type=Path, default=LIMBA_ROOT.parent / "nedo")
    args = parser.parse_args()
    sys.path.insert(0, str(args.nedo_dir.resolve()))

    bench_scene(args.nedo_dir, "examples/configs/beam-stiffness-ratio.yaml", "1. Beam 100:1 Stiffness", nsteps=240)
    bench_scene(args.nedo_dir, "examples/configs/beam-mass-ratio.yaml", "2. Beam 100:1 Mass", nsteps=240)
    bench_scene(args.nedo_dir, "examples/configs/sphere.yaml", "3. Full 5-Layer Cloth (13,005 verts + DAT)", nsteps=150)


if __name__ == "__main__":
    main()
