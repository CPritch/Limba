"""Tier-2 Optional Benchmark: Volumetric Beam Stiffness-Ratio Sweep (100:1, 300:1, 1000:1).

Compares NeDO (15 & 30 iters) vs. Limba (15 & 30 iters) on NeDO's 400 mm layered
beam (153 vertices, 240 steps) against both 200-iter/step converged references
(Limba-200 and NeDO-200).

Requires an external clone of https://github.com/zhojyu/nedo at commit 7fdfb8c (default: ../nedo).
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("WARP_CACHE_PATH", str(Path(__file__).resolve().parents[2] / ".warp_cache"))
os.environ.setdefault("TRITON_CACHE_DIR", str(Path(__file__).resolve().parents[2] / ".triton_cache"))

import torch

LIMBA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIMBA_ROOT))
from backends.triton import LimbaConfig
from benchmarks.bench_nedo_compare import LimbaNeDOAdapter


@torch.no_grad()
def run_sweep(nedo_root: Path, checkpoint: str, ratios: list[float], nsteps: int) -> None:
    from examples.scenes import generated_scene
    from infer import load_plan_and_scene, with_scene_constraints
    from nedo.config import TetMaterial, inference_weights, load_checkpoint, resolve_device
    from nedo.model import TetModelBuilder
    from nedo.nn.network import LearnedOptimizer
    from nedo.solver.solver import Solver
    from nedo.state import Control, State

    device = resolve_device()
    ckpt = inference_weights(load_checkpoint(nedo_root / checkpoint))
    base_net = LearnedOptimizer(**ckpt["config"]["network"]).to(device).eval()
    base_net.load_state_dict(ckpt["network"])

    cfg_path = nedo_root / "examples/configs/beam-stiffness-ratio.yaml"

    def rollout(ratio: float, kind: str, iters: int) -> tuple[torch.Tensor, float]:
        plan, config, _ = load_plan_and_scene(cfg_path, device)
        plan = dict(plan)
        plan["scene"] = dict(plan["scene"], band_young=[10000.0, 10000.0 * ratio])
        scene = generated_scene(plan, cfg_path.parent, config.physics.dt, device)
        s_cfg = replace(config.solver, cuda_graph=False, iterations=iters)
        config = replace(config, solver=s_cfg)

        tet_material = TetMaterial(**(plan.get("material") or {}))
        model = TetModelBuilder(
            scene.rest, scene.tets, pinned=scene.pin_mask,
            tet_density=scene.tet_density, tet_stiffness_scale=scene.tet_stiffness_scale,
        ).build(tet_material, config.physics, filter_rings=config.solver.filter_rings)

        solver = Solver(model, base_net, scene.body_faces, config=config.solver, prescribe_pins=scene.prescribe_before_step)
        if kind == "limba":
            solver.network = LimbaNeDOAdapter(len(model.rest), solver.graph, model.pinned, LimbaConfig()).eval()
            solver._fused_cache = None
            solver.network.opt.reset_all()
        solver.energy = with_scene_constraints(solver.energy, scene, plan)

        state = State(scene.positions.clone(), scene.velocity.clone())
        dt = config.physics.dt
        prev_body = scene.body_at(0)
        traj, grads = [], []
        for step in range(1, nsteps + 1):
            body = scene.body_at(step * dt)
            pins = scene.pins_at(step * dt).to(device) if solver.has_pins else None
            ctrl = Control(prev_body, body, pins, None)
            prev_body = body

            solver.prepare(state, ctrl)
            if kind == "limba":
                solver.network.on_new_step()
            for _ in range(iters):
                res = solver.iterate(state, ctrl, compute_energy=False)
                solver.accept(state, res)

            gf = solver.energy.gradient(
                state.candidate, state.inertial, state.positions, state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
            )
            grads.append(gf[~model.pinned].norm().item())
            solver.finish(state)
            traj.append(state.positions.clone())
        return torch.stack(traj), statistics.median(grads)

    def pos_err_mm(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
        d = (a - b).norm(dim=-1) * 1000.0
        return d.mean().item(), d.amax(dim=1).mean().item()

    print(f"=== Volumetric Beam Stiffness-Ratio Sweep ({checkpoint}, {nsteps} steps) ===")
    for ratio in ratios:
        ref_l, gl = rollout(ratio, "limba", 200)
        ref_n, gn = rollout(ratio, "nedo", 200)
        ref_mean, ref_tip = pos_err_mm(ref_l, ref_n)
        print(
            f"\n[{ratio:6.0f}:1] refs: Limba-200 med|g|={gl:.2e}, NeDO-200 med|g|={gn:.2e} | "
            f"ref-vs-ref mean={ref_mean:.2f} mm (tip={ref_tip:.2f} mm)"
        )
        for kind, iters in (("nedo", 15), ("nedo", 30), ("limba", 15), ("limba", 30)):
            traj, med_g = rollout(ratio, kind, iters)
            ml, tl = pos_err_mm(traj, ref_l)
            mn, tn = pos_err_mm(traj, ref_n)
            print(
                f"  {kind.upper():5s} {iters:2d} it | vs Limba-200: {ml:5.1f} mm ({tl:5.1f} mm tip) | "
                f"vs NeDO-200: {mn:5.1f} mm ({tn:5.1f} mm tip) | med|g|={med_g:.2e}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Limba vs. NeDO volumetric beam stiffness-ratio sweep")
    parser.add_argument("--nedo-dir", type=Path, default=LIMBA_ROOT.parent / "nedo")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/2026-12-08.pt")
    parser.add_argument("--ratios", type=float, nargs="+", default=[100.0, 300.0, 1000.0])
    parser.add_argument("--steps", type=int, default=240)
    args = parser.parse_args()
    sys.path.insert(0, str(args.nedo_dir.resolve()))
    run_sweep(args.nedo_dir, args.checkpoint, args.ratios, args.steps)


if __name__ == "__main__":
    main()
