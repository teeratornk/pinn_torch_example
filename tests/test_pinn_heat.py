"""
Unit tests for the Physics-Informed Neural Network (PINN) heat equation solver.

This module tests:
- Model architecture and output shapes.
- Physics components (diffusion coefficient, source term, initial conditions).
- Domain sampling logic for both steady and transient cases.
- PDE residual calculations.
- Loss function composition and integrity.
"""

import pytest
import torch

from project.networks.models import PINN
from project.networks.physics import f_source, initial_u, k_and_grads, pde_residual
from project.scripts.pinn_heat import sample_domain
from project.scripts.training import loss_fn


@pytest.fixture
def device():
    return torch.device("cpu")


def test_pinn_model_shapes(device):
    """Test PINN model output shapes for steady and transient configurations."""
    # Transient case (in_dim=3: t, x, y) - expects 3 inputs, returns 1 output (u)
    model_transient = PINN(in_dim=3, width=10, depth=3).to(device)
    x_t = torch.randn(5, 3).to(device)
    y_t = model_transient(x_t)
    assert y_t.shape == (5, 1)

    # Steady case (in_dim=2: x, y) - expects 2 inputs, returns 1 output (u)
    model_steady = PINN(in_dim=2, width=10, depth=3).to(device)
    x_s = torch.randn(5, 2).to(device)
    y_s = model_steady(x_s)
    assert y_s.shape == (5, 1)


def test_k_and_grads(device):
    """Test diffusion coefficient and gradient calculations."""
    # Test at (0.5, 0.5)
    # Calculation: k = 1 + 0.5 * sin(pi*0.5) * sin(pi*0.5) = 1 + 0.5 * 1 * 1 = 1.5
    xy = torch.tensor([[0.5, 0.5]], device=device)
    k, k_x, k_y = k_and_grads(xy)

    # Verify shapes and specific value correctness
    assert k.shape == (1, 1)
    assert k_x.shape == (1, 1)
    assert k_y.shape == (1, 1)
    assert torch.isclose(k, torch.tensor([[1.5]], device=device))


def test_f_source(device):
    """Test source term shape."""
    xy = torch.randn(10, 2).to(device)
    f = f_source(xy, amplitude=1.0, sigma=0.4)
    assert f.shape == (10, 1)


def test_initial_u(device):
    """Test initial condition function."""
    xy = torch.randn(10, 2).to(device)
    u0 = initial_u(xy, a_ic=5.0)
    assert u0.shape == (10, 1)

    # Check value at origin: exp(0) = 1
    xy_zero = torch.zeros(1, 2).to(device)
    assert torch.isclose(initial_u(xy_zero), torch.tensor([[1.0]], device=device))


def test_sample_domain_transient(device):
    """Test domain sampling for transient case."""
    n_int, n_bnd, n_init = 100, 40, 20
    T = 1.0
    steady = False

    # Generate sample points
    interior, boundary, initial = sample_domain(n_int, n_bnd, n_init, T, steady, device)

    # Interior: (t, x, y)
    assert interior.shape == (n_int, 3)
    # Boundary: (t, x, y)
    assert boundary.shape == (n_bnd, 3)
    # Initial: (t, x, y)
    assert initial.shape == (n_init, 3)

    # Check time range for interior points
    assert interior[:, 0].min() >= 0
    assert interior[:, 0].max() <= T

    # Check initial time is exactly 0 for initial condition points
    assert torch.allclose(initial[:, 0], torch.zeros_like(initial[:, 0]))


def test_sample_domain_steady(device):
    """Test domain sampling for steady case."""
    n_int, n_bnd, n_init = 100, 40, 20
    T = 1.0
    steady = True

    # Generate sample points
    interior, boundary, initial = sample_domain(n_int, n_bnd, n_init, T, steady, device)

    # Interior: (x, y) - no time dimension
    assert interior.shape == (n_int, 2)
    # Boundary: (x, y)
    assert boundary.shape == (n_bnd, 2)
    # Initial: empty for steady state problems
    assert initial.shape == (0, 2)


def test_pde_residual_transient(device):
    """Test PDE residual calculation (transient)."""
    model = PINN(in_dim=3, width=16, depth=3).to(device)
    pts = torch.randn(10, 3).to(device)  # t, x, y
    steady = False
    amp, sigma = 1.0, 0.4

    # Residual calculation requires gradients
    res = pde_residual(model, pts, steady, amp, sigma)
    assert res.shape == (10, 1)


def test_pde_residual_steady(device):
    """Test PDE residual calculation (steady)."""
    model = PINN(in_dim=2, width=16, depth=3).to(device)
    pts = torch.randn(10, 2).to(device)  # x, y
    steady = True
    amp, sigma = 1.0, 0.4

    res = pde_residual(model, pts, steady, amp, sigma)
    assert res.shape == (10, 1)


def test_loss_fn(device):
    """Test loss function components and aggregation."""
    # Setup transient case parameters
    steady = False
    model = PINN(in_dim=3, width=16, depth=3).to(device)
    n_int, n_bnd, n_init = 10, 8, 5

    # Create dummy data
    interior = torch.randn(n_int, 3).to(device)
    boundary = torch.randn(n_bnd, 3).to(device)
    initial = torch.randn(n_init, 3).to(device)

    # Calculate loss components
    total_loss, l_pde, l_bnd, l_init = loss_fn(
        model, interior, boundary, initial, steady, a_ic=5.0, amplitude=1.0, sigma=0.4
    )

    # Verify outputs are scalar tensors
    assert isinstance(total_loss, torch.Tensor)
    assert total_loss.ndim == 0  # scalar
    assert l_pde.ndim == 0
    assert l_bnd.ndim == 0
    assert l_init.ndim == 0

    # Check that total loss is the sum of individual components
    assert torch.isclose(total_loss, l_pde + l_bnd + l_init)
