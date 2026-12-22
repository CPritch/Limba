"""Tier-2 Optional Benchmark Harness: Fused Triton Limba vs. NeDO Fused FP16 Triton
inside zhojyu/nedo's real Warp physics scenes (fair CUDA-Graph wall time, active-m=6
optimizer microbenchmark, and full-rollout accuracy).

Requires an external clone of https://github.com/zhojyu/nedo (default: ../nedo).
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import argparse
import os
import statistics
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
    """Drop-in CUDA-Graph-safe adapter running LimbaTriton inside NeDO's Solver (zero host syncs)."""
    width = -1
    depth = -1
    initial_scale = 1e-4

    def __init__(self, num_vertices, graph, pinned, config: LimbaConfig | None = None):
        super().__init__()
        self.opt = LimbaTriton(num_vertices, graph.row_ptr, graph.neighbors, pinned, config)
        self._out_3d = torch.zeros((1, num_vertices, 3), dtype=torch.float32, device=graph.row_ptr.device)

    def initial_history(self, positions):
        from nedo.state import History
        self.opt.reset_all()
        return History.zeros(positions, self.initial_scale)

    def on_new_step(self):
        self.opt.begin_step()

    @torch.no_grad()
    def forward(self, *, gradient, history, pinned, graph):
        from nedo.state import History
        # On step_iter == 0, LimbaTriton's k1 ignores prev_delta on GPU, so passing
        # history.last_update[0] unconditionally is branch-free and CUDA-Graph-safe.
        self.opt.iterate(gradient[0], history.last_update[0], out=self._out_3d[0])
        return self._out_3d, History(gradient, self._out_3d, history.log_scale)


@torch.no_grad()
def bench_scene(
    nedo_root: Path,
    cfg_rel: str,
    title: str,
    *,
    override_scene=None,
    nsteps: int = 240,
    warmup_steps: int = 5,
    phase_split: int | None = None,
):
    from infer import load_plan_and_scene, with_scene_constraints
    from nedo.config import TetMaterial, inference_weights, load_checkpoint, resolve_device
    from nedo.model import ModelBuilder, TetModelBuilder
    from nedo.nn.network import LearnedOptimizer
    from nedo.solver.solver import Solver
    from nedo.state import Control, History, State

    device = resolve_device()
    ckpt = inference_weights(load_checkpoint(nedo_root / "checkpoints/2026-12-08.pt"))
    base_net = LearnedOptimizer(**ckpt["config"]["network"]).to(device).eval()
    base_net.load_state_dict(ckpt["network"])

    print(f"\n==================== {title} ({nsteps} steps) ====================")

    def make_solver(kind: str, *, cuda_graph: bool, iters_override=None):
        cfg_path = nedo_root / cfg_rel
        plan, config, scene = load_plan_and_scene(cfg_path, device)
        if override_scene:
            plan = dict(plan)
            plan["scene"] = dict(plan["scene"], **override_scene)
            from examples.scenes import generated_scene
            scene = generated_scene(plan, cfg_path.parent, config.physics.dt, device)
        s_cfg = replace(config.solver, cuda_graph=cuda_graph)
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
            adapter = LimbaNeDOAdapter(len(model.rest), solver.graph, model.pinned, LimbaConfig()).eval()
            solver.network = adapter
            solver._fused_cache = None
        solver.energy = with_scene_constraints(solver.energy, scene, plan)
        return config, scene, model, solver

    def build_controls(scene, solver, dt: float, total_steps: int) -> list:
        controls = []
        prev_body = scene.body_at(0)
        for step in range(1, total_steps + 1):
            body = scene.body_at(step * dt)
            pins = scene.pins_at(step * dt).to(device) if solver.has_pins else None
            controls.append(Control(prev_body, body, pins, None))
            prev_body = body
        return controls

    for label, kind, iters_ov in [
        ("NeDO (113K, Fused FP16 Triton)", "nedo", None),
        ("Limba C6 (Fused Triton, 15 it)", "limba_triton", None),
        ("Limba C6 (Fused Triton, 20 it)", "limba_triton", 20),
    ]:
        # --- Pass 1: Accuracy rollout + capture a genuine warm 15-iter (grad, history) sequence ---
        config_acc, scene, model, solver_acc = make_solver(kind, cuda_graph=False, iters_override=iters_ov)
        dt = config_acc.physics.dt
        n_iters = config_acc.solver.iterations
        controls = build_controls(scene, solver_acc, dt, nsteps)

        state = State(scene.positions.clone(), scene.velocity.clone())
        if hasattr(solver_acc.network, "opt"):
            solver_acc.network.opt.reset_all()

        final_gs: list[float] = []
        emaxes: list[float] = []
        best_hist = -1
        target_hist = solver_acc.network.opt.cfg.memory_m if hasattr(solver_acc.network, "opt") else 0
        captured_inputs: list[tuple[torch.Tensor, History]] = []

        for step_idx, ctrl in enumerate(controls, 1):
            solver_acc.prepare(state, ctrl)
            if hasattr(solver_acc.network, "on_new_step"):
                solver_acc.network.on_new_step()
            want_capture = (step_idx >= warmup_steps + 2) and (best_hist < target_hist or not captured_inputs)
            step_inputs: list[tuple[torch.Tensor, History]] = []
            for _ in range(n_iters):
                if want_capture:
                    inp = solver_acc.network_inputs(state, state.candidate.detach())
                    step_inputs.append((inp["gradient"].clone(), inp["history"].clone()))
                res = solver_acc.iterate(state, ctrl, compute_energy=False)
                solver_acc.accept(state, res)

            if want_capture:
                cur_hist = int(solver_acc.network.opt.st[2].item()) if hasattr(solver_acc.network, "opt") else 0
                if cur_hist > best_hist or not captured_inputs:
                    best_hist = cur_hist
                    captured_inputs = step_inputs

            gf = solver_acc.energy.gradient(
                state.candidate, state.inertial, state.positions, state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
            )
            final_gs.append(gf[~model.pinned].norm().item())
            solver_acc.finish(state)
            emaxes.append(model.edge_ratios(state.positions).max().item())

        # --- Pass 2: Fair CUDA-Graph Optimizer-Only Microbenchmark (active m=6 history!) ---
        net_fn = solver_acc.inference_network()
        if hasattr(solver_acc.network, "opt"):
            solver_acc.network.opt.begin_step()
            for g_c, h_c in captured_inputs:
                net_fn(gradient=g_c, history=h_c, pinned=model.pinned, graph=solver_acc.graph)
            torch.cuda.synchronize()
            warm_hist = int(solver_acc.network.opt.st[2].item())
        else:
            for g_c, h_c in captured_inputs:
                net_fn(gradient=g_c, history=h_c, pinned=model.pinned, graph=solver_acc.graph)
            torch.cuda.synchronize()
            warm_hist = -1

        opt_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(opt_graph):
            if hasattr(solver_acc.network, "on_new_step"):
                solver_acc.network.on_new_step()
            for g_c, h_c in captured_inputs:
                net_fn(gradient=g_c, history=h_c, pinned=model.pinned, graph=solver_acc.graph)

        for _ in range(10):
            opt_graph.replay()
        torch.cuda.synchronize()

        opt_runs = 100
        opt_samples = []
        for _ in range(5):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(opt_runs):
                opt_graph.replay()
            ev1.record()
            torch.cuda.synchronize()
            opt_samples.append((ev0.elapsed_time(ev1) * 1000.0) / (opt_runs * len(captured_inputs)))
        opt_us = statistics.median(opt_samples)
        if hasattr(solver_acc.network, "opt"):
            hist_after = int(solver_acc.network.opt.st[2].item())
            hist_tag = f"hist={hist_after}/{solver_acc.network.opt.cfg.memory_m}"
        else:
            hist_tag = "graph"

        # --- Pass 3: Fair End-to-End Wall-Clock Rollout (BOTH solvers with native cuda_graph=True) ---
        config_cg, scene_cg, _model_cg, solver_cg = make_solver(kind, cuda_graph=True, iters_override=iters_ov)
        controls_cg = build_controls(scene_cg, solver_cg, config_cg.physics.dt, nsteps)

        # Warmup JIT + CUDA Graph capture outside timing
        state_w = State(scene_cg.positions.clone(), scene_cg.velocity.clone())
        for ctrl in controls_cg[:warmup_steps]:
            if hasattr(solver_cg.network, "on_new_step"):
                solver_cg.network.on_new_step()
            solver_cg.step(state_w, ctrl, compute_energy=False)
        torch.cuda.synchronize()

        # Fresh timed full-rollout reusing the warmed-up CUDA Graph (avoids re-capture warmup kick)
        state_t = State(scene_cg.positions.clone(), scene_cg.velocity.clone())
        if hasattr(solver_cg.network, "opt"):
            solver_cg.network.opt.reset_all()
        if hasattr(solver_cg.network, "on_new_step"):
            solver_cg.network.on_new_step()
        solver_cg.step(state_t, controls_cg[0], compute_energy=False)
        torch.cuda.synchronize()

        t_start = time.perf_counter()
        if kind == "nedo":
            solver_cg.step_many(state_t, controls_cg[1:], compute_last_energy=False)
        else:
            for ctrl in controls_cg[1:]:
                solver_cg.network.on_new_step()
                solver_cg.step(state_t, ctrl, compute_energy=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t_start
        timed_steps = max(len(controls_cg) - 1, 1)
        fps = timed_steps / elapsed

        phase_str = ""
        if phase_split is not None and len(final_gs) > phase_split:
            p1 = np.median(final_gs[:phase_split])
            p2 = np.median(final_gs[phase_split:])
            phase_str = f" [1..{phase_split}={p1:.2e}, {phase_split+1}..{nsteps}={p2:.2e}]"

        print(
            f"  {label:32s}: med(|g|)={np.median(final_gs):.2e}  mean(|g|)={np.mean(final_gs):.2e}{phase_str}  "
            f"edge={max(emaxes):.3f} | CG {fps:6.1f} step/s ({elapsed:.2f}s) | opt={opt_us:5.1f} us/it ({hist_tag})"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nedo-dir", type=Path, default=LIMBA_ROOT.parent / "nedo")
    parser.add_argument("--sphere-steps", type=int, default=1800, help="Steps for sphere.yaml (default: 1800 = full 6.0 s)")
    args = parser.parse_args()
    sys.path.insert(0, str(args.nedo_dir.resolve()))

    bench_scene(args.nedo_dir, "examples/configs/beam-stiffness-ratio.yaml", "1. Beam 100:1 Stiffness", nsteps=240)
    bench_scene(args.nedo_dir, "examples/configs/beam-mass-ratio.yaml", "2. Beam 100:1 Mass", nsteps=240)
    bench_scene(
        args.nedo_dir,
        "examples/configs/sphere.yaml",
        "3. Full 5-Layer Cloth (13,005 verts + DAT)",
        nsteps=args.sphere_steps,
        phase_split=600,
    )


if __name__ == "__main__":
    main()
