from typing import Tuple

import torch
from omegaconf import DictConfig
from torch import nn
import mlflow

from project.networks.physics import initial_u, pde_residual


def loss_fn(
    model: nn.Module,
    interior: torch.Tensor,
    boundary: torch.Tensor,
    initial: torch.Tensor,
    steady: bool,
    a_ic: float,
    amplitude: float,
    sigma: float,
    k_base: float,
    k_amp: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Loss components:
    # l_pde: mean squared residual over interior (physics constraint).
    # l_bnd: Dirichlet boundary (u=0) penalty.
    # l_init: initial condition penalty (transient only).
    res_int = pde_residual(model, interior, steady, amplitude, sigma, k_base, k_amp)
    l_pde = torch.mean(res_int**2)
    u_b = model(boundary)
    l_bnd = torch.mean(u_b**2)
    if steady:
        l_init = torch.tensor(0.0, device=interior.device)
    else:
        xy0 = initial[:, 1:3]
        u0_true = initial_u(xy0, a_ic=a_ic)
        u0_pred = model(initial)
        l_init = torch.mean((u0_pred - u0_true) ** 2)
    return l_pde + l_bnd + l_init, l_pde, l_bnd, l_init


def execute_training_loops(
    cfg: DictConfig,
    device: torch.device,
    model: nn.Module,
    interior: torch.Tensor,
    boundary: torch.Tensor,
    initial: torch.Tensor,
) -> Tuple[dict, dict]:
    """Executes Adam and optional LBFGS optimization loops."""
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    # History containers
    adam_hist = {"total": [], "pde": [], "bnd": [], "init": []}
    lbfgs_hist = {"total": [], "pde": [], "bnd": [], "init": []}

    # Adam Loop
    print(f"Starting Adam optimization for {cfg.iters} iterations...")
    for it in range(1, cfg.iters + 1):
        opt.zero_grad()
        total, l_pde, l_bnd, l_init = loss_fn(
            model, interior, boundary, initial, cfg.steady, cfg.a_ic, cfg.amp, cfg.sigma,
            cfg.k_base, cfg.k_amp
        )
        total.backward()
        opt.step()

        adam_hist["total"].append(total.item())
        adam_hist["pde"].append(l_pde.item())
        adam_hist["bnd"].append(l_bnd.item())
        adam_hist["init"].append(l_init.item())

        if it % cfg.log_every == 0:
            # Log to MLFlow
            mlflow.log_metrics({
                "loss": total.item(),
                "pde_loss": l_pde.item(),
                "bnd_loss": l_bnd.item(),
                "init_loss": l_init.item()
            }, step=it)
            print(
                f"iter={it} total={total.item():.3e} pde={l_pde.item():.3e} "
                f"bnd={l_bnd.item():.3e} init={l_init.item():.3e}"
            )

    # LBFGS Loop
    if cfg.lbfgs:
        print("Switching to LBFGS refinement...")
        lbfgs = torch.optim.LBFGS(
            model.parameters(), max_iter=cfg.lbfgs_max, line_search_fn="strong_wolfe"
        )

        def closure():
            lbfgs.zero_grad()
            total, l_pde, l_bnd, l_init = loss_fn(
                model, interior, boundary, initial, cfg.steady, cfg.a_ic, cfg.amp, cfg.sigma,
                cfg.k_base, cfg.k_amp
            )
            total.backward()

            step = len(adam_hist["total"]) + len(lbfgs_hist["total"]) + 1
            lbfgs_hist["total"].append(total.item())
            lbfgs_hist["pde"].append(l_pde.item())
            lbfgs_hist["bnd"].append(l_bnd.item())
            lbfgs_hist["init"].append(l_init.item())

            # Log to MLFlow (LBFGS steps)
            mlflow.log_metrics({
                "loss": total.item(),
                "pde_loss": l_pde.item(),
                "bnd_loss": l_bnd.item(),
                "init_loss": l_init.item()
            }, step=step)

            if cfg.lbfgs_log_every > 0 and (len(lbfgs_hist["total"]) % cfg.lbfgs_log_every == 0):
                print(
                    f"LBFGS closure #{len(lbfgs_hist['total'])} loss={total.item():.3e} "
                    f"pde={l_pde.item():.3e} bnd={l_bnd.item():.3e} init={l_init.item():.3e}"
                )
            return total

        lbfgs.step(closure)
        print(
            f"LBFGS finished: calls={len(lbfgs_hist['total'])} final_loss={lbfgs_hist['total'][-1]:.3e}"
        )

    return adam_hist, lbfgs_hist
