# PINN Heat Equation Example

A Physics-Informed Neural Network (PINN) implementation for solving the 2D variable-coefficient heat equation. This project demonstrates how to integrate PyTorch PINNs with Azure Blob Storage for artifact management.

## Key Features

- **Physics-Informed**: Solves transient and steady-state heat equations without labeled data.
- **Azure Integration**: Uploads models, plots, and animations to Azure Blob Storage.
- **Visualization**: Generates heatmaps and GIF animations of the diffusion process.
- **Managed Identity**: Supports secure authentication for Azure resources.

## Layout

```
pinn_example/
├── pyproject.toml          # Project metadata and dependencies
├── .env.template           # Environment variables template
├── azure_job.yaml.template # Azure ML job configuration template
├── project/
│   ├── conf/
│   │   └── config.yaml     # Hydra configuration (training params)
│   ├── networks/
│   │   ├── models.py       # PINN neural network architecture
│   │   └── physics.py      # Physics equations and residuals
│   ├── scripts/
│   │   ├── pinn_heat.py    # Main entry point (CLI)
│   │   ├── training.py     # Training loop and loss functions
│   │   ├── data_loader.py  # Azure Blob Storage utility
│   │   └── submit_azure.py # Azure ML job submission
│   └── utils/
│       └── artifacts.py    # Model saving, plots, and GIF generation
└── tests/                  # Unit tests
```

## Quick Start

```bash
# Create virtual environment
uv venv

# Install dependencies
uv sync --all-extras

# Copy templates and configure
cp .env.template .env
cp azure_job.yaml.template azure_job.yaml
# Edit .env and azure_job.yaml with your Azure settings

# Run PINN training (Transient)
# Note: Uses Hydra syntax (key=value)
uv run python -m project.scripts.pinn_heat T=1.0 save_gif=true upload=true

# Run PINN training (Steady State)
uv run python -m project.scripts.pinn_heat steady=true save_fig=true

# Run Physics Parameter Sweep (Experimental Determination of K)
uv run python -m project.scripts.pinn_heat -m k_amp=0.2,0.5,0.8 k_base=1.0,2.0

# View Experiment Results
uv run mlflow ui
```

## Usage

### Training

The `pinn_heat.py` script handles training and visualization using [Hydra](https://hydra.cc/) for configuration.

```bash
uv run python -m project.scripts.pinn_heat [overrides]
```

Common overrides:
- `steady=true`: Solve steady-state equation.
- `upload=true`: Upload results to Azure Blob Storage.
- mlflow_uri=<uri>: Set MLFlow tracking URI (default: file:./mlruns).
- `save_gif=true`: Create an animation of the heat diffusion.
- `account_name=<name>`: Azure Storage account name.
- `container=<name>`: Azure Storage container name.

### Physics Discovery (Parameter Sweeping)

You can experimentally determine the diffusion coefficient $k(x,y) = k_{base} + k_{amp} \sin(\pi x) \sin(\pi y)$ by sweeping parameters using Hydra's multirun (`-m`) flag:

```bash
uv run python -m project.scripts.pinn_heat -m k_base=1.0,1.5,2.0 k_amp=0.5,1.0
```

### Data Loader

The `data_loader.py` script provides CLI access to Azure Blob Storage.

```bash
# List containers
uv run python -m project.scripts.data_loader list-containers --account-name <name>

# List blobs in a container
uv run python -m project.scripts.data_loader list-blobs --account-name <name> --container <container>

# Upload a file
uv run python -m project.scripts.data_loader upload --account-name <name> --container <container> --local-path ./model.pt
```

### Submitting Jobs to Azure ML

```bash
# Submit using the config file (recommended)
uv run python -m project.scripts.submit_azure --config azure_job.yaml

# Override compute target or pass training arguments
uv run python -m project.scripts.submit_azure --config azure_job.yaml --compute gpu-cluster --args "iters=1000 lr=1e-4"
```

## Environment Variables

Configure these in your `.env` file (see `.env.template`):

| Variable | Required | Description |
|----------|----------|-------------|
| `AZURE_SUBSCRIPTION_ID` | Yes | Azure subscription ID |
| `AZURE_RESOURCE_GROUP` | Yes | Azure resource group name |
| `AZURE_WORKSPACE_NAME` | Yes | Azure ML workspace name |
| `MI_CLIENT_ID` | No | User-assigned Managed Identity client ID (leave empty for system-assigned) |
| `AZURE_STORAGE_ACCOUNT_NAME` | No | Storage account for blob uploads |
| `AZURE_STORAGE_CONTAINER_NAME` | No | Container for blob uploads |

## Azure ML Setup

Before submitting jobs to Azure ML:

1. **Create/verify compute target** exists in your workspace:
   - Go to Azure ML Studio → Compute → Compute clusters
   - Update `compute` in `azure_job.yaml` with your cluster name

2. **Create/verify environment** exists:
   - Go to Azure ML Studio → Environments
   - Update `environment.name` in `azure_job.yaml`
   - Or use a curated environment like `AzureML-pytorch-2.0-ubuntu20.04-py38-cuda11.7-gpu`

3. **Configure authentication**:
   - For local development: Run `az login`
   - For Azure ML jobs: Managed Identity is used automatically

## Testing

Run all tests:

```bash
uv run python -m pytest tests/
```

Run specific tests:

```bash
uv run python -m pytest tests/test_pinn_heat.py
```

## Linting and Formatting

Format code with Black:

```bash
uv run black .
```

Lint code with Ruff:

```bash
uv run ruff check .
```

Type check with Mypy:

```bash
uv run mypy .
```

---

This project is designed as a minimal, self-contained template for PINN development with Azure integration.
