"""Reference PyTorch implementation of Limba (matches C99 CPU core & Fused Triton exactly).
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from dataclasses import dataclass
import math
import torch


@dataclass
class LimbaConfig:
    memory_m: int = 6
    neumann_w: float = 0.75
    c_strain: float = 1.0
    lm_damp: float = 0.12
    eta_up: float = 0.55
    eta_down: float = 0.35
    spike_snap: float = 4.0
    cos_min: float = 0.02
    kink_thresh: float = 2.0
    max_step: float = 0.05
    initial_scale: float = 1e-4

    @classmethod
    def for_substep(cls, dt_sub: float) -> "LimbaConfig":
        """Substep-stabilized v1.1 preset (prevents stale-curvature decay blowups across substeps)."""
        max_s = min(0.05, 3.0 * float(dt_sub)) if dt_sub > 0.0 else 0.05
        return cls(memory_m=2, eta_down=0.02, max_step=max_s)


def build_off_diag_csr(num_vertices: int, row_ptr: torch.Tensor, neighbors: torch.Tensor):
    """Strip self-loops and duplicates from CSR adjacency on CPU/GPU."""
    rp = row_ptr.detach().cpu().tolist()
    nb = neighbors.detach().cpu().tolist()
    out_rp = [0]
    out_nb = []
    for i in range(num_vertices):
        row = sorted(set(j for j in nb[rp[i]:rp[i + 1]] if 0 <= j < num_vertices and j != i))
        out_nb.extend(row)
        out_rp.append(len(out_nb))
    device = row_ptr.device
    return (
        torch.tensor(out_rp, dtype=torch.int64, device=device),
        torch.tensor(out_nb, dtype=torch.int64, device=device),
    )


class LimbaTorch:
    """Clean, solver-agnostic PyTorch reference implementation of Limba."""

    def __init__(
        self,
        num_vertices: int,
        row_ptr: torch.Tensor,
        neighbors: torch.Tensor,
        pinned: torch.Tensor | None = None,
        config: LimbaConfig | None = None,
    ):
        self.n = int(num_vertices)
        self.cfg = config or LimbaConfig()
        self.device = row_ptr.device
        self.row_ptr, self.neighbors = build_off_diag_csr(self.n, row_ptr, neighbors)
        off_deg = (self.row_ptr[1:] - self.row_ptr[:-1]).float()
        self.inv_deg_self = (1.0 / (off_deg + 1.0))[:, None]
        self.inv_sqrt_off_deg = torch.where(off_deg > 0, off_deg.clamp_min(1.0).rsqrt(), torch.zeros_like(off_deg))[:, None]
        self.pinned = torch.zeros(self.n, dtype=torch.bool, device=self.device) if pinned is None else pinned.bool().to(self.device)

        self.h = torch.ones((self.n, 1), dtype=torch.float32, device=self.device)
        self.has_h = False
        self.gain = 1.0 / (1.0 + self.cfg.neumann_w)
        self.last_grad = torch.zeros((self.n, 3), dtype=torch.float32, device=self.device)
        self.last_prop = torch.zeros((self.n, 3), dtype=torch.float32, device=self.device)
        self.begin_step()

    def reset_all(self):
        self.h.fill_(1.0)
        self.has_h = False
        self.gain = 1.0 / (1.0 + self.cfg.neumann_w)
        self.last_grad.zero_()
        self.last_prop.zero_()
        self.begin_step()

    def begin_step(self):
        self.step_iter = 0
        self.s_hist: list[torch.Tensor] = []
        self.y_hist: list[torch.Tensor] = []
        self.g_prev_norm = 0.0

    def _off_diag_sum(self, x: torch.Tensor) -> torch.Tensor:
        if self.neighbors.numel() == 0:
            return torch.zeros_like(x)
        return torch.nn.functional.embedding_bag(
            self.neighbors, x.float(), self.row_ptr, mode="sum", include_last_offset=True
        ).reshape_as(x)

    def _apply_H0(self, v: torch.Tensor) -> torch.Tensor:
        pin = self.pinned[:, None]
        ish = self.h.clamp_min(1e-8).rsqrt()
        x = (v * ish).masked_fill(pin, 0.0)
        if self.cfg.neumann_w > 0.0:
            wt = x * self.inv_sqrt_off_deg
            s_off = self._off_diag_sum(wt) * self.inv_sqrt_off_deg
            x = (x + self.cfg.neumann_w * s_off).masked_fill(pin, 0.0)
        return (x * ish).masked_fill(pin, 0.0)

    @torch.no_grad()
    def iterate(self, grad: torch.Tensor, actual_prev_delta: torch.Tensor | None = None) -> torch.Tensor:
        pin = self.pinned[:, None]
        g = grad.detach().float().masked_fill(pin, 0.0)
        it = self.step_iter
        self.step_iter += 1
        g_norm = g.norm().item()
        if g_norm < 1e-20:
            out = torch.zeros_like(g)
            self.last_grad.copy_(g)
            self.last_prop.zero_()
            self.g_prev_norm = 0.0
            return out

        if it == 0 and not self.has_h:
            g_vmax = g.norm(dim=-1).max().item()
            scale = -self.cfg.initial_scale / (g_vmax + 1e-12)
            if self.cfg.max_step > 0.0 and abs(scale) * g_vmax > self.cfg.max_step:
                scale = -self.cfg.max_step / (g_vmax + 1e-12)
            out = (scale * g).masked_fill(pin, 0.0)
            self.last_grad.copy_(g)
            self.last_prop.copy_(out)
            self.g_prev_norm = g_norm
            return out

        kink = False
        if it > 0:
            u = (self.last_prop if actual_prev_delta is None else actual_prev_delta.detach().float()).masked_fill(pin, 0.0)
            y = (g - self.last_grad).masked_fill(pin, 0.0)
            u_norm = u.norm().item()
            y_norm = y.norm().item()
            if u_norm > 1e-20:
                u2 = (u * u).sum(dim=-1, keepdim=True)
                y2 = (y * y).sum(dim=-1, keepdim=True)
                if self.cfg.c_strain > 0.0:
                    u_bar = (u + self._off_diag_sum(u)) * self.inv_deg_self
                    u2_bar = (u2 + self._off_diag_sum(u2)) * self.inv_deg_self
                    strain2 = (u2 - 2.0 * (u * u_bar).sum(dim=-1, keepdim=True) + u2_bar).clamp_min(0.0)
                    den2 = u2 + self.cfg.c_strain * strain2
                else:
                    den2 = u2
                u_floor = 1e-14 * max(den2.mean().item(), 1e-22)
                valid = (den2 > u_floor) & (y2 > 1e-28)
                h_obs = (y2 / den2.clamp_min(1e-30)).sqrt().clamp(1e-4, 1e10)
                if not self.has_h:
                    h_glob = math.sqrt(y2.sum().item() / max(den2.sum().item(), 1e-30))
                    h_glob = min(max(h_glob, 1e-4), 1e10)
                    self.h = torch.where(valid, h_obs, torch.full_like(h_obs, h_glob))
                    self.has_h = True
                else:
                    eta = torch.where(h_obs > self.h, self.cfg.eta_up, self.cfg.eta_down)
                    h_new = ((1.0 - eta) * self.h.clamp_min(1e-10).log() + eta * h_obs.clamp_min(1e-10).log()).exp()
                    if self.cfg.spike_snap > 0.0:
                        h_new = torch.where(h_obs > self.cfg.spike_snap * h_new, h_obs, h_new)
                    self.h = torch.where(valid, h_new, self.h)

            if self.g_prev_norm > 0.0 and g_norm > self.cfg.kink_thresh * self.g_prev_norm:
                kink = True
                self.s_hist.clear(); self.y_hist.clear()
            else:
                sy = (u * y).sum().item()
                un_yn = u_norm * y_norm
                if sy > self.cfg.cos_min * un_yn and un_yn > 1e-24:
                    self.s_hist.append(u.clone())
                    self.y_hist.append(y.clone())
                    if len(self.s_hist) > self.cfg.memory_m:
                        self.s_hist.pop(0); self.y_hist.pop(0)
                else:
                    self.s_hist.clear(); self.y_hist.clear()

        q = g.clone()
        alphas, rhos = [], []
        for sk, yk in zip(reversed(self.s_hist), reversed(self.y_hist)):
            sy = (sk * yk).sum().item()
            rho = 1.0 / (sy + self.cfg.lm_damp * sk.norm().item() * yk.norm().item() + 1e-12)
            a = rho * (sk * q).sum().item()
            q = q - a * yk
            alphas.append(a); rhos.append(rho)

        r = self._apply_H0(q)
        if len(self.s_hist) > 0:
            sk, yk = self.s_hist[-1], self.y_hist[-1]
            Hy = self._apply_H0(yk)
            denom = max((yk * Hy).sum().item(), 1e-20)
            gamma = min(max((sk * yk).sum().item() / denom, 0.15), 2.5)
            self.gain = 0.7 * self.gain + 0.3 * gamma
        else:
            def_g = 1.0 / (1.0 + self.cfg.neumann_w)
            gamma = 0.5 * def_g if kink else min(self.gain, 1.3 * def_g)
        r = gamma * r

        for sk, yk, a, rho in zip(self.s_hist, self.y_hist, reversed(alphas), reversed(rhos)):
            b = rho * (yk * r).sum().item()
            r = r + (a - b) * sk

        out = -r
        if (out * g).sum().item() >= 0.0:
            def_g = 0.7 / (1.0 + self.cfg.neumann_w)
            out = -def_g * self._apply_H0(g)
            self.s_hist.clear(); self.y_hist.clear()

        if self.cfg.max_step > 0.0:
            un = out.norm(dim=-1, keepdim=True)
            out = torch.where(un > self.cfg.max_step, out * (self.cfg.max_step / un.clamp_min(1e-12)), out)

        out = out.masked_fill(pin, 0.0)
        self.last_grad.copy_(g)
        self.last_prop.copy_(out)
        self.g_prev_norm = g_norm
        return out
