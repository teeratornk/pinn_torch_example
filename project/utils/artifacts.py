import os
from typing import Optional, Tuple

import imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import DictConfig
from torch import nn


def save_artifacts(
    cfg: DictConfig,
    device: torch.device,
    model: nn.Module,
    adam_hist: dict,
    lbfgs_hist: dict,
    in_dim: int,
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
    """Generates and saves all model artifacts, plots, and logs."""

    # Initialize return paths
    out_model = cfg.out_model
    out_grid = None
    out_fig = None
    out_series = None
    out_gif = None
    out_loss_csv = None
    out_loss_fig = None
    out_full_model = None
    out_time_figs = None

    # 1. Save Model State Dict
    torch.save(model.state_dict(), out_model)
    print(f"Saved model to {out_model}")

    # 2. Save Full Model (Optional)
    if cfg.save_full_model:
        out_full_model = cfg.out_model_full
        torch.save(
            {
                "in_dim": in_dim,
                "width": cfg.width,
                "depth": cfg.depth,
                "state_dict": model.state_dict(),
            },
            out_full_model,
        )
        print(f"Saved full model artifact to {out_full_model}")

    # 3. Grid / Figure / Series / GIF
    if cfg.save_grid or cfg.save_fig or (not cfg.steady and cfg.time_samples > 1):
        # Prepare grid points
        nx, ny = cfg.grid_n, cfg.grid_n
        xs = np.linspace(-2, 2, nx)
        ys = np.linspace(-2, 2, ny)
        xv, yv = np.meshgrid(xs, ys, indexing="ij")
        xy = np.stack([xv.ravel(), yv.ravel()], axis=1)

        # Helper for prediction
        def predict_at_t(t_val):
            if cfg.steady:
                pts_np = xy
            else:
                tcol = torch.full((nx * ny, 1), t_val, dtype=torch.float32)
                pts_np = np.hstack([tcol.numpy(), xy])
            pts = torch.from_numpy(pts_np).float().to(device)
            with torch.no_grad():
                return model(pts).cpu().numpy().reshape(nx, ny)

        # Steady or Final Time Snapshot
        u_pred = predict_at_t(cfg.T if not cfg.steady else 0.0)

        if cfg.save_grid:
            out_grid = cfg.out_grid
            np.savez(out_grid, x=xs, y=ys, u=u_pred)
            print(f"Saved grid predictions to {out_grid}")

        if cfg.save_fig:
            out_fig = cfg.out_fig
            plt.figure(figsize=(6, 5))
            cf = plt.contourf(xs, ys, u_pred.T, levels=40, cmap="viridis")
            plt.colorbar(cf, label="u")
            plt.xlabel("x")
            plt.ylabel("y")
            title = "Steady solution" if cfg.steady else f"u(t={cfg.T:g})"
            plt.title(title)
            plt.tight_layout()
            plt.savefig(out_fig, dpi=150)
            plt.close()
            print(f"Saved figure to {out_fig}")

        # Transient Time Series & GIF
        if (not cfg.steady) and cfg.time_samples > 1:
            times = np.linspace(0.0, cfg.T, cfg.time_samples, dtype=np.float32)
            u_series = np.stack([predict_at_t(t) for t in times], axis=0)

            out_series = cfg.out_grid_series
            np.savez(out_series, times=times, x=xs, y=ys, u=u_series)
            print(f"Saved time series grid to {out_series}")

            # Time Snapshots
            if cfg.save_time_figs:
                out_time_figs = cfg.time_fig_dir
                os.makedirs(out_time_figs, exist_ok=True)
                vmax, vmin = u_series.max(), u_series.min()
                for i, tt in enumerate(times):
                    fig, ax = plt.subplots(figsize=(5, 4))
                    ax.contourf(
                        xs, ys, u_series[i].T, levels=40, cmap="viridis", vmin=vmin, vmax=vmax
                    )
                    ax.set_title(f"u(t={tt:.3f})")
                    fig.tight_layout()
                    fig.savefig(os.path.join(out_time_figs, f"time_{i:04d}_t{tt:.3f}.png"), dpi=120)
                    plt.close(fig)
                print(f"Saved time snapshots to {out_time_figs}")

            # GIF
            if cfg.save_gif:
                out_gif = cfg.out_gif
                frames = []
                vmax, vmin = u_series.max(), u_series.min()

                def _fig_to_rgb(fig):
                    fig.canvas.draw()
                    w, h = fig.canvas.get_width_height()
                    argb = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
                    argb = argb.reshape(h, w, 4)
                    return argb[:, :, 1:4].copy()

                for i, tt in enumerate(times):
                    fig, ax = plt.subplots(figsize=(5, 4))
                    ax.contourf(
                        xs, ys, u_series[i].T, levels=40, cmap="viridis", vmin=vmin, vmax=vmax
                    )
                    ax.set_title(f"u(t={tt:.3f})")
                    fig.tight_layout()
                    frames.append(_fig_to_rgb(fig))
                    plt.close(fig)

                imageio.mimsave(out_gif, frames, fps=cfg.gif_fps)
                print(f"Saved GIF animation to {out_gif}")

    # 4. Loss History
    if cfg.save_loss_history and (adam_hist["total"] or lbfgs_hist["total"]):
        out_loss_csv = cfg.out_loss_csv
        with open(out_loss_csv, "w") as f:
            f.write("phase,index,global_step,loss,pde_loss,bnd_loss,init_loss\n")

            # Adam
            for i, (L, Lp, Lb, Li) in enumerate(
                zip(
                    adam_hist["total"],
                    adam_hist["pde"],
                    adam_hist["bnd"],
                    adam_hist["init"],
                ),
                1,
            ):
                f.write(f"adam,{i},{i},{L},{Lp},{Lb},{Li}\n")

            # LBFGS
            offset = len(adam_hist["total"])
            for j, (L, Lp, Lb, Li) in enumerate(
                zip(
                    lbfgs_hist["total"],
                    lbfgs_hist["pde"],
                    lbfgs_hist["bnd"],
                    lbfgs_hist["init"],
                ),
                1,
            ):
                f.write(f"lbfgs,{j},{offset+j},{L},{Lp},{Lb},{Li}\n")
        print(f"Saved loss history to {out_loss_csv}")

        if cfg.save_loss_fig:
            out_loss_fig = cfg.out_loss_fig
            plt.figure(figsize=(7, 5))
            if adam_hist["total"]:
                plt.plot(
                    np.arange(1, len(adam_hist["total"]) + 1),
                    adam_hist["total"],
                    label="Adam",
                    color="tab:blue",
                )
            if lbfgs_hist["total"]:
                start = len(adam_hist["total"]) + 1
                end = start + len(lbfgs_hist["total"])
                plt.plot(
                    np.arange(start, end),
                    lbfgs_hist["total"],
                    label="LBFGS",
                    color="tab:orange",
                )
            plt.yscale("log")
            plt.legend()
            plt.title("Loss History")
            plt.tight_layout()
            plt.savefig(out_loss_fig, dpi=150)
            plt.close()
            print(f"Saved loss figure to {out_loss_fig}")

    return (
        out_model,
        out_grid,
        out_fig,
        out_series,
        out_gif,
        out_loss_csv,
        out_loss_fig,
        out_full_model,
        out_time_figs,
    )
