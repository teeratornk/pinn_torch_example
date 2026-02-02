"""Physics-Informed Neural Network (PINN) for variable-coefficient 2D heat / diffusion equation.
Transient: u_t - div(k grad u) = f(x,y) with u(0,x,y)=exp(-a_ic(x^2+y^2)), u|∂Ω=0
Steady:    -div(k grad u) = f(x,y) with u|∂Ω=0
Matches forms used in heat_eq.py (same k(x,y) and f(x,y)). Supports Azure Blob upload."""

import os
from typing import Optional, Tuple

import hydra
import mlflow
import torch
from omegaconf import DictConfig, OmegaConf

from project.networks.models import PINN
from project.scripts.data_loader import _load_env_file, get_blob_service_client
from project.scripts.training import execute_training_loops
from project.utils.artifacts import save_artifacts


def sample_domain(
    n_int: int, n_bnd: int, n_init: int, T: float, steady: bool, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Random sampling:
    # Interior points: uniform in space, uniform in time (transient) or t=0 (steady placeholder).
    # Boundary points: stratified across four sides; transient gets random time stamps.
    # Initial points: only used in transient; sampled at t=0.
    if steady:
        # Steady: only (x,y) needed (drop time dimension to match in_dim=2)
        xy_int = -2 + 4 * torch.rand(n_int, 2)
    else:
        t_int = torch.rand(n_int, 1) * T
        xy_int = -2 + 4 * torch.rand(n_int, 2)
    # Boundary sampling per side
    n_side = n_bnd // 4
    s = torch.rand(n_side, 1)
    top = torch.cat([-2 + 4 * s, torch.full_like(s, 2.0)], dim=1)
    bottom = torch.cat([-2 + 4 * s, torch.full_like(s, -2.0)], dim=1)
    left = torch.cat([torch.full_like(s, -2.0), -2 + 4 * s], dim=1)
    right = torch.cat([torch.full_like(s, 2.0), -2 + 4 * s], dim=1)
    xy_bnd = torch.vstack([top, bottom, left, right])
    if steady:
        # Steady boundary: (x,y) only
        t_bnd = None  # not used
    else:
        # Transient boundary: time included
        t_bnd = torch.rand(xy_bnd.shape[0], 1) * T
    # Initial points
    if steady:
        xy_init = torch.zeros(0, 2)
        # return tensors with shapes matching model input (2 features)
        return (xy_int.to(device), xy_bnd.to(device), xy_init.to(device))
    else:
        xy_init = -2 + 4 * torch.rand(n_init, 2)
        t_init = torch.zeros(n_init, 1)
        return (
            torch.cat([t_int, xy_int], dim=1).to(device),
            torch.cat([t_bnd, xy_bnd], dim=1).to(device),
            torch.cat([t_init, xy_init], dim=1).to(device),
        )


def train(
    cfg: DictConfig,
) -> Tuple[
    str,
    Optional[str],
    Optional[str],
    Optional[str],
    Optional[str],
    Optional[str],
    Optional[str],
    Optional[str],
    Optional[str],
]:
    # Training procedure: Adam optimization + optional LBFGS refinement.
    if cfg.device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available. Using CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(cfg.device)

    in_dim = 2 if cfg.steady else 3
    model = PINN(in_dim=in_dim, width=cfg.width, depth=cfg.depth).to(device)
    print(f"Using device: {device}")

    # Sample Domain
    interior, boundary, initial = sample_domain(
        cfg.n_int, cfg.n_bnd, cfg.n_init, cfg.T, cfg.steady, device
    )

    # Execute Training
    adam_hist, lbfgs_hist = execute_training_loops(cfg, device, model, interior, boundary, initial)

    # Save Artifacts & Visualize
    return save_artifacts(cfg, device, model, adam_hist, lbfgs_hist, in_dim)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    print("Configuration")
    print("-" * 80)
    print(OmegaConf.to_yaml(cfg))

    if cfg.env_file:
        _load_env_file(cfg.env_file)
    else:
        # Check script directory first
        default_env = os.path.join(os.path.dirname(__file__), ".env")
        if os.path.exists(default_env):
            _load_env_file(default_env)
            print(f"Loaded default env file: {default_env}")
        else:
            # Check project root (two levels up)
            root_env = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.env"))
            if os.path.exists(root_env):
                _load_env_file(root_env)
                print(f"Loaded root env file: {root_env}")

    # Diagnostic: check for common typo in MI_CLIENT_ID
    if "MI_CLENT_ID" in os.environ:
        print("Warning: Found MI_CLENT_ID (typo) in environment. Did you mean MI_CLIENT_ID?")

    # Initialize MLFlow
    mlflow.set_tracking_uri(cfg.mlflow_uri)
    mlflow.set_experiment(cfg.project_name)
    
    with mlflow.start_run(run_name=f"pinn_kbase{cfg.k_base}_kamp{cfg.k_amp}"):
        mlflow.log_params(OmegaConf.to_container(cfg, resolve=True))

        # Blob client initialization (rank-agnostic; single-process script)
        blob_client = None
        upload_container = None

    if cfg.upload:
        # Resolve storage config with env var fallbacks
        account_name = cfg.account_name or os.getenv("AZURE_STORAGE_ACCOUNT_NAME")
        upload_container = cfg.container or os.getenv("AZURE_STORAGE_CONTAINER_NAME")

        if not all([account_name, upload_container]):
            print(
                "Upload requested but missing storage config. Set via:\n"
                "  - Config: account_name=<name> container=<name>\n"
                "  - Env vars: AZURE_STORAGE_ACCOUNT_NAME, AZURE_STORAGE_CONTAINER_NAME"
            )
        elif get_blob_service_client is None:
            print("data_loader.get_blob_service_client unavailable.")
        else:
            # Resolve MI client ID with clear precedence: config > env var
            mi_client_id = cfg.mi_client_id or (os.getenv("MI_CLIENT_ID") if cfg.use_mi else None)

            try:
                blob_client = get_blob_service_client(
                    account_name=account_name,
                    account_url=cfg.account_url,
                    use_managed_identity=cfg.use_mi,
                    mi_client_id=mi_client_id,
                )
                auth_mode = "Managed Identity" if cfg.use_mi else "DefaultAzureCredential"
                print(f"Blob client initialized (auth: {auth_mode})")
                if cfg.use_mi and mi_client_id:
                    print(f"  Using user-assigned MI: {mi_client_id}")
                elif cfg.use_mi:
                    print("  Using system-assigned MI")
            except Exception as e:
                print(f"Blob client init failed: {e}")

    (
        model_path,
        grid_path,
        fig_path,
        series_path,
        gif_path,
        loss_csv_path,
        loss_fig_path,
        full_model_path,
        time_fig_dir,
    ) = train(cfg)

    # Log local artifacts to MLFlow
    if fig_path and os.path.exists(fig_path): mlflow.log_artifact(fig_path)
    if loss_fig_path and os.path.exists(loss_fig_path): mlflow.log_artifact(loss_fig_path)
    if gif_path and os.path.exists(gif_path): mlflow.log_artifact(gif_path)

    # Upload artifacts (model + optional grid/fig/series/gif) if enabled
    if cfg.upload and blob_client is not None:
        # Each artifact path is checked for existence; only existing files are uploaded.
        def _upload(path: str):
            if not path or not os.path.exists(path):
                return
            blob_name = "/".join(
                [p for p in [cfg.prefix.rstrip("/"), cfg.case_name, os.path.basename(path)] if p]
            )
            try:
                bc = blob_client.get_blob_client(container=upload_container, blob=blob_name)
                with open(path, "rb") as f:
                    bc.upload_blob(f, overwrite=True)
                print(f"Uploaded blob: {blob_name}")
            except Exception as e:
                print(f"Upload failed for {path}: {e}")

        _upload(model_path)
        _upload(grid_path)
        _upload(fig_path)
        _upload(series_path)
        _upload(gif_path)
        _upload(loss_csv_path)
        _upload(loss_fig_path)
        _upload(full_model_path)
        # Upload time snapshots (added)
        if time_fig_dir and os.path.isdir(time_fig_dir):
            subdir = os.path.basename(time_fig_dir.rstrip("/"))
            # Upload PNGs preserving subdirectory
            for fn in sorted(os.listdir(time_fig_dir)):
                if fn.endswith(".png"):
                    p = os.path.join(time_fig_dir, fn)
                    blob_name = "/".join(
                        [q for q in [cfg.prefix.rstrip("/"), cfg.case_name, subdir, fn] if q]
                    )
                    try:
                        bc = blob_client.get_blob_client(container=upload_container, blob=blob_name)
                        with open(p, "rb") as f:
                            bc.upload_blob(f, overwrite=True)
                        print(f"Uploaded blob: {blob_name}")
                    except Exception as e:
                        print(f"Upload failed for {p}: {e}")
            # Upload index CSV if present
            idx_csv = os.path.join(time_fig_dir, "time_snapshots_index.csv")
            if os.path.exists(idx_csv):
                blob_name = "/".join(
                    [
                        q
                        for q in [
                            cfg.prefix.rstrip("/"),
                            cfg.case_name,
                            subdir,
                            os.path.basename(idx_csv),
                        ]
                        if q
                    ]
                )
                try:
                    bc = blob_client.get_blob_client(container=upload_container, blob=blob_name)
                    with open(idx_csv, "rb") as f:
                        bc.upload_blob(f, overwrite=True)
                    print(f"Uploaded blob: {blob_name}")
                except Exception as e:
                    print(f"Upload failed for {idx_csv}: {e}")
            print(f"Uploaded time snapshot PNGs (with folder) from {time_fig_dir}")
        uploaded = [
            p
            for p in [
                model_path,
                grid_path,
                fig_path,
                series_path,
                gif_path,
                loss_csv_path,
                loss_fig_path,
                full_model_path,
            ]
            if p and os.path.exists(p)
        ]
        # Note: time snapshot PNGs listed separately
        if uploaded:
            print("Upload summary: " + ", ".join(os.path.basename(p) for p in uploaded))
        else:
            print("No artifacts were uploaded (none existed).")


if __name__ == "__main__":
    main()
