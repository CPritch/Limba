"""CPU verification test for the pip-installable `limba` Python package.
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import math
import torch

from limba import LIMBA_MAX_M, LimbaConfig, LimbaTorch


def build_grid_cpu(nx=12, ny=12):
    n = nx * ny
    adj = [set() for _ in range(n)]
    H = torch.zeros((n, n), dtype=torch.float32)
    for i in range(nx):
        for j in range(ny):
            u = i * ny + j
            H[u, u] += 1e-2
            mult = 100.0 if i >= nx // 2 else 1.0
            if i + 1 < nx:
                v = (i + 1) * ny + j
                adj[u].add(v)
                adj[v].add(u)
                H[u, u] += mult
                H[v, v] += mult
                H[u, v] -= mult
                H[v, u] -= mult
            if j + 1 < ny:
                v = i * ny + (j + 1)
                adj[u].add(v)
                adj[v].add(u)
                H[u, u] += mult
                H[v, v] += mult
                H[u, v] -= mult
                H[v, u] -= mult

    rp = [0]
    nb = []
    for i in range(n):
        row = sorted(adj[i])
        nb.extend(row)
        rp.append(len(nb))

    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[:ny] = True

    torch.manual_seed(0)
    gx = torch.linspace(0, 1, nx)[:, None].expand(nx, ny).reshape(-1)
    gy = torch.linspace(0, 1, ny)[None, :].expand(nx, ny).reshape(-1)
    x0 = torch.stack([0.1 * gx**2, 0.1 * torch.sin(math.pi * gy) * gx, 0.05 * gx], dim=-1) + 0.01 * torch.randn(n, 3)
    x0[pinned] = 0.0
    return n, torch.tensor(rp, dtype=torch.int64), torch.tensor(nb, dtype=torch.int64), pinned, H, x0


def test_package_cpu():
    assert LIMBA_MAX_M == 8
    n, rp, nb, pinned, H, x0 = build_grid_cpu(12, 12)

    # Config sanitization
    san = LimbaConfig(memory_m=99, neumann_w=2.0).sanitized()
    assert san.memory_m == 8 and san.neumann_w == 0.99

    # Invalid CSR rejected
    for bad_rp, bad_nb in [
        (torch.tensor([1, 2, 2]), torch.tensor([1, 0])),
        (torch.tensor([0, 2, 1]), torch.tensor([1, 0])),
    ]:
        raised = False
        try:
            LimbaTorch(2, bad_rp, bad_nb)
        except ValueError:
            raised = True
        assert raised

    # Asymmetric CSR auto-symmetrizes & converges on 100:1 jump quadratic
    rp_list, nb_list = rp.tolist(), nb.tolist()
    arp, anb = [0], []
    for i in range(n):
        for j in nb_list[rp_list[i]:rp_list[i + 1]]:
            if j > i:
                anb.append(j)
        arp.append(len(anb))

    cfg = LimbaConfig(memory_m=8, max_step=1.0)
    opt_sym = LimbaTorch(n, rp, nb, pinned, cfg)
    opt_asym = LimbaTorch(n, torch.tensor(arp), torch.tensor(anb), pinned, cfg)

    e0 = 0.5 * (x0 * (H @ x0)).sum().item()
    x1, x2 = x0.clone(), x0.clone()
    opt_sym.begin_step()
    opt_asym.begin_step()
    for _ in range(30):
        x1 = x1 + opt_sym.iterate(H @ x1)
        x2 = x2 + opt_asym.iterate(H @ x2)

    assert torch.equal(x1, x2), "Asymmetric CSR must auto-symmetrize bit-identically"
    e_rel = 0.5 * (x1 * (H @ x1)).sum().item() / e0
    assert e_rel < 5e-3, f"CPU convergence failed: E30/E0={e_rel:.3e}"

    # set_pinned clears history
    opt_sym.set_pinned(None)
    assert len(opt_sym.s_hist) == 0
    print(f"[test_python_cpu] PASSED (E30/E0={e_rel:.3e}, asym CSR, m=8, set_pinned reset)")


if __name__ == "__main__":
    test_package_cpu()
