import math
from typing import Tuple

import torch


def k_and_grads(xy: torch.Tensor, base: float = 1.0, amp: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Variable diffusion coefficient k(x,y) and analytic partials.
    k = base + amp * sin(pi x) sin(pi y)
    """
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    k = base + amp * torch.sin(math.pi * x) * torch.sin(math.pi * y)
    k_x = amp * math.pi * torch.cos(math.pi * x) * torch.sin(math.pi * y)  # ∂k/∂x
    k_y = amp * math.pi * torch.sin(math.pi * x) * torch.cos(math.pi * y)  # ∂k/∂y
    return k, k_x, k_y


def f_source(xy: torch.Tensor, amplitude: float = 1.0, sigma: float = 0.4) -> torch.Tensor:
    """
    Composite static source: two Gaussian bumps + sinusoidal background.
    """
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    r1 = (x + 0.7) ** 2 + (y + 0.7) ** 2
    r2 = (x - 0.9) ** 2 + (y - 0.4) ** 2
    f = amplitude * (
        torch.exp(-r1 / (2 * sigma**2)) + 0.8 * torch.exp(-r2 / (2 * (1.5 * sigma) ** 2))
    ) + 0.2 * torch.sin(math.pi * x) * torch.sin(math.pi * y)
    return f


def initial_u(xy: torch.Tensor, a_ic: float = 5.0) -> torch.Tensor:
    """
    Initial condition u(0,x,y) = exp(-a_ic (x^2 + y^2)).
    """
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return torch.exp(-a_ic * (x**2 + y**2))


def pde_residual(
    model: torch.nn.Module,
    pts: torch.Tensor,
    steady: bool,
    amplitude: float,
    sigma: float,
    k_base: float,
    k_amp: float,
) -> torch.Tensor:
    """
    Compute physics residual:
    Transient: u_t - div(k grad u) - f = 0
    Steady:    -div(k grad u) - f = 0
    """
    pts.requires_grad_(True)

    if steady:
        # pts: (N,2) -> (x,y)
        xy = pts[:, 0:2]
        k, k_x, k_y = k_and_grads(xy, base=k_base, amp=k_amp)
        u = model(pts)
        grads = torch.autograd.grad(u, pts, torch.ones_like(u), create_graph=True)[0]
        u_x = grads[:, 0:1]
        u_y = grads[:, 1:2]
        u_xx = torch.autograd.grad(u_x, pts, torch.ones_like(u_x), create_graph=True)[0][:, 0:1]
        u_yy = torch.autograd.grad(u_y, pts, torch.ones_like(u_y), create_graph=True)[0][:, 1:2]
        f = f_source(xy, amplitude, sigma)
        div_k_grad_u = k_x * u_x + k * u_xx + k_y * u_y + k * u_yy
        return -(div_k_grad_u) - f
    else:
        # pts: (N,3) -> (t,x,y)
        t = pts[:, 0:1]
        xy = pts[:, 1:3]
        k, k_x, k_y = k_and_grads(xy, base=k_base, amp=k_amp)
        u = model(pts)
        grads = torch.autograd.grad(u, pts, torch.ones_like(u), create_graph=True)[0]
        u_t = grads[:, 0:1]
        u_x = grads[:, 1:2]
        u_y = grads[:, 2:3]
        u_xx = torch.autograd.grad(u_x, pts, torch.ones_like(u_x), create_graph=True)[0][:, 1:2]
        u_yy = torch.autograd.grad(u_y, pts, torch.ones_like(u_y), create_graph=True)[0][:, 2:3]
        f = f_source(xy, amplitude, sigma)
        div_k_grad_u = k_x * u_x + k * u_xx + k_y * u_y + k * u_yy
        return u_t - div_k_grad_u - f
