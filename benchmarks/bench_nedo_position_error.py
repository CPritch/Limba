"""Tier-2 Position-Error & Garment Benchmark: Limba vs. NeDO against 100-iter converged references.

Evaluates full rollouts on NeDO's beam, five-layer cloth, and garment scenes
(e.g. beam-stiffness-ratio, beam-mass-ratio, sphere, two-layers, rumba, ballet, jump),
reporting median frame-wise RMS vertex position error (mm) against a 100-iteration
converged reference, worst garment slip (cm), and steps with >3x edge stretch.

Requires an external clone of https://github.com/zhojyu/nedo at commit 7fdfb8c
(default: ../nedo) and NeDO's example scene assets for garment configs.
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import json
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


class LimbaPositionAdapter(torch.nn.Module):
    """Drop-in LimbaTriton adapter compatible with NeDO's Solver (eval mode, zero host syncs)."""

    width = -1
    depth = -1
    initial_scale = 1e-4

    def __init__(self, num_vertices: int, graph, pinned: torch.Tensor, config: LimbaConfig):
        super().__init__()
        self.opt = LimbaTriton(num_vertices, graph.row_ptr, graph.neighbors, pinned, config)
        self.register_buffer("_out_3d", torch.zeros((1, num_vertices, 3), dtype=torch.float32, device=graph.row_ptr.device))

    def initial_history(self, positions: torch.Tensor):
        from nedo.state import History
        self.opt.reset_all()
        return History.zeros(positions, self.initial_scale)

    def on_new_step(self) -> None:
        self.opt.begin_step()

    @torch.no_grad()
    def forward(self, *, gradient, history, pinned, graph):
        from nedo.state import History
        self.opt.iterate(gradient[0], history.last_update[0], out=self._out_3d[0])
        return self._out_3d, History(gradient, self._out_3d, history.log_scale)


@torch.no_grad()
def run_rollout(
    nedo_root: Path,
    checkpoint: str,
    scene_name: str,
    solver_name: str,
    iters: int,
    steps_override: int,
    device_str: str,
) -> dict:
    import warp as wp
    from infer import load_plan_and_scene, reorder_scene, with_scene_constraints
    from nedo.config import TetMaterial, inference_weights, load_checkpoint
    from nedo.model import ModelBuilder, TetModelBuilder
    from nedo.nn.network import LearnedOptimizer
    from nedo.solver.solver import Solver
    from nedo.state import Control, State

    wp.config.quiet = True
    dev = torch.device(device_str)
    cfg_path = nedo_root / f"examples/configs/{scene_name}.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"NeDO scene config not found: {cfg_path}")

    plan, config, scene = load_plan_and_scene(cfg_path, dev)
    reorder_scene(scene)

    k_iters = iters if iters > 0 else config.solver.iterations
    config = replace(config, solver=replace(config.solver, cuda_graph=False, iterations=k_iters))

    if scene.tets is not None:
        model = TetModelBuilder(
            scene.rest, scene.tets, pinned=scene.pin_mask,
            tet_density=scene.tet_density, tet_stiffness_scale=scene.tet_stiffness_scale,
        ).build(TetMaterial(**(plan.get("material") or {})), config.physics, filter_rings=config.solver.filter_rings)
    else:
        model = ModelBuilder(
            scene.rest, scene.faces, pinned=scene.pin_mask,
            stitches=(scene.stitch_indices, scene.stitch_ratios),
        ).build(config.material, config.physics, filter_rings=config.solver.filter_rings)

    ck = inference_weights(load_checkpoint(nedo_root / checkpoint))
    net = LearnedOptimizer(**ck["config"]["network"]).to(dev).eval()
    net.load_state_dict(ck["network"])
    if dev.type == "cpu":
        net.width = -1

    body_faces = scene.body_faces_without_hands if plan.get("exclude_hand_contact") else scene.body_faces
    solver = Solver(model, net, body_faces, config=config.solver, prescribe_pins=scene.prescribe_before_step)

    if solver_name == "limba":
        solver.network = LimbaPositionAdapter(len(model.rest), solver.graph, model.pinned, LimbaConfig()).eval()
        solver._fused_cache = None
    elif solver_name == "limba-substep":
        cfg = LimbaConfig.for_substep(model.config.dt)
        solver.network = LimbaPositionAdapter(len(model.rest), solver.graph, model.pinned, cfg).eval()
        solver._fused_cache = None
    elif solver_name != "nedo":
        raise ValueError(f"Unknown solver: {solver_name}")

    solver.energy = with_scene_constraints(solver.energy, scene, plan)

    dt = config.physics.dt
    total_steps = steps_override if steps_override > 0 else int(np.floor(float(scene.times[-1] - scene.times[0]) / dt + 1e-7))
    stride = max(1, math.ceil(total_steps * len(model.rest) / 6e6))
    free = ~model.pinned

    state = State(scene.positions.clone(), scene.velocity.clone())
    end_res = np.full(total_steps, np.nan, dtype=np.float64)
    edge_max = np.full(total_steps, np.nan, dtype=np.float64)
    saved_pos: list[np.ndarray] = []

    has_attach = getattr(solver.energy, "attachment_ids", torch.empty(0)).numel() > 0
    prev_body = scene.body_at(0)
    t0 = time.perf_counter()
    failed_at: int | None = None

    for step in range(total_steps):
        t = (step + 1) * dt
        body = scene.body_at(t)
        att = scene.targets(body) if has_attach else None
        pins = scene.pins_at(t).to(dev) if solver.has_pins else None
        ctrl = Control(prev_body, body, pins, att)
        prev_body = body

        solver.prepare(state, ctrl)
        if hasattr(solver.network, "on_new_step"):
            solver.network.on_new_step()
        for _ in range(k_iters):
            res = solver.iterate(state, ctrl, compute_energy=False)
            solver.accept(state, res)

        gf = solver.network_inputs(state, state.candidate)["gradient"][0][free]
        end_res[step] = gf.double().norm().item()
        solver.finish(state)
        edge_max[step] = model.edge_ratios(state.positions).max().item()

        if step % stride == stride - 1 or step == total_steps - 1:
            saved_pos.append(state.positions.float().cpu().numpy().copy())
        if not math.isfinite(end_res[step]):
            failed_at = step
            break

    return {
        "scene": scene_name,
        "solver": solver_name,
        "iters": k_iters,
        "steps": total_steps,
        "verts": len(model.rest),
        "pos": np.stack(saved_pos),
        "res": end_res,
        "edge": edge_max,
        "failed_at": failed_at,
        "seconds": round(time.perf_counter() - t0, 2),
    }


def rms_error_mm(pos: np.ndarray, ref_pos: np.ndarray) -> np.ndarray:
    """Per-frame RMS vertex Euclidean distance in millimetres."""
    return np.sqrt(((pos - ref_pos) ** 2).sum(axis=-1).mean(axis=-1)) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Limba vs. NeDO position-error benchmark against 100-iter converged references"
    )
    parser.add_argument("--nedo-dir", type=Path, default=LIMBA_ROOT.parent / "nedo")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/2026-12-08.pt")
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=["beam-stiffness-ratio", "beam-mass-ratio", "sphere"],
        help="NeDO config names under examples/configs/ (e.g. beam-stiffness-ratio, sphere, two-layers, rumba, ballet, jump)",
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        default=["nedo:0", "limba:0"],
        help="Solver specs as solver:iters where iters=0 uses the scene default (e.g. nedo:0 limba:12 limba:15 limba:19 limba-substep:5)",
    )
    parser.add_argument("--ref-iters", type=int, default=100, help="Converged reference iteration count (default: 100)")
    parser.add_argument("--both-refs", action="store_true", help="Also run a Limba reference at --ref-iters to measure chaotic spread")
    parser.add_argument("--repeats", type=int, default=1, help="Number of repeats per solver spec (min-max range shown when >1)")
    parser.add_argument("--steps", type=int, default=0, help="Override step count (0 = full scene duration)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save-json", type=Path, default=None, help="Optional JSON summary output path")
    args = parser.parse_args()

    sys.path.insert(0, str(args.nedo_dir.resolve()))
    summary = []

    for scene_name in args.scenes:
        print(f"\n==================== {scene_name} (ref={args.ref_iters} it) ====================")
        ref_nedo = run_rollout(args.nedo_dir, args.checkpoint, scene_name, "nedo", args.ref_iters, args.steps, args.device)
        ref_pos = ref_nedo["pos"]
        spread_mm = None
        if args.both_refs:
            ref_limba = run_rollout(args.nedo_dir, args.checkpoint, scene_name, "limba", args.ref_iters, args.steps, args.device)
            spread_mm = float(np.median(rms_error_mm(ref_limba["pos"], ref_pos)))
            print(f"  Reference spread (Limba-{args.ref_iters} vs NeDO-{args.ref_iters}): median RMS = {spread_mm:.2f} mm")

        for spec in args.runs:
            solver_name, it_str = spec.split(":")
            req_iters = int(it_str)
            med_errs, mean_errs, p95_errs, slip_mins, stretch_pcts = [], [], [], [], []
            used_iters = req_iters
            for _ in range(args.repeats):
                out = run_rollout(args.nedo_dir, args.checkpoint, scene_name, solver_name, req_iters, args.steps, args.device)
                used_iters = out["iters"]
                if out["failed_at"] is not None or out["pos"].shape != ref_pos.shape:
                    med_errs.append(float("inf"))
                    continue
                err = rms_error_mm(out["pos"], ref_pos)
                med_errs.append(float(np.median(err)))
                mean_errs.append(float(np.mean(err)))
                p95_errs.append(float(np.quantile(err, 0.95)))
                slip_cm = (out["pos"][..., 1] - ref_pos[..., 1]).mean(axis=-1) * 100.0
                slip_mins.append(float(slip_cm.min()))
                stretch_pcts.append(float((out["edge"] > 3.0).mean() * 100.0))

            lo, hi = min(med_errs), max(med_errs)
            rng_s = f"{lo:6.2f} mm" if args.repeats == 1 else f"{lo:6.2f}-{hi:6.2f} mm"
            p95_s = f"{np.median(p95_errs):6.1f} mm" if p95_errs else "   inf"
            slip_s = f"{min(slip_mins):+6.1f} cm" if slip_mins else "   N/A"
            st_s = f"{max(stretch_pcts):5.1f}%" if stretch_pcts else "  N/A"
            print(
                f"  {solver_name:14s} {used_iters:2d} it | median RMS = {rng_s:>16s} | "
                f"p95 = {p95_s} | min height delta = {slip_s} | >3x edge = {st_s}"
            )
            summary.append({
                "scene": scene_name,
                "solver": solver_name,
                "iters": used_iters,
                "ref_iters": args.ref_iters,
                "ref_spread_mm": spread_mm,
                "median_rms_mm": med_errs,
                "mean_rms_mm": mean_errs,
                "p95_rms_mm": p95_errs,
            })

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nSaved JSON summary to {args.save_json}")


if __name__ == "__main__":
    main()
