#!/usr/bin/env python3
"""Submit training jobs to Azure Machine Learning.

This script provides a simple interface to submit training jobs to Azure ML.
It can use either environment variables or a YAML configuration file.

Usage:
    # Using environment variables (set in .env or exported)
    python -m project.scripts.submit_azure

    # Using a YAML config file
    python -m project.scripts.submit_azure --config azure_job.yaml

    # Override specific settings
    python -m project.scripts.submit_azure --compute gpu-cluster --experiment my-experiment

Requirements:
    # 1. Create virtual environment
    uv venv

    # 2. Install dependencies (including optional 'azure' extras)
    uv sync --all-extras

    # 3. Run script (uv run automatically uses the environment)
    uv run python -m project.scripts.submit_azure
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv

# Load .env file from project root
load_dotenv(Path(__file__).parent.parent.parent / ".env")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_yaml_config(config_path: str) -> dict:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing the configuration.
    """
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_config_value(yaml_config: Optional[dict], key: str, env_var: str, default: str = "") -> str:
    """Get configuration value from YAML config, environment variable, or default.

    Priority: YAML config > Environment variable > Default

    Args:
        yaml_config: Optional YAML configuration dictionary.
        key: Key to look up in YAML config (supports nested keys with dots).
        env_var: Environment variable name.
        default: Default value if not found.

    Returns:
        Configuration value.
    """
    # Try YAML config first
    if yaml_config:
        value = yaml_config
        for k in key.split("."):
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                value = None
                break
        if value is not None:
            return str(value)

    # Fall back to environment variable
    env_value = os.environ.get(env_var)
    if env_value:
        return env_value

    return default


def submit_job(
    config_path: Optional[str] = None,
    compute_override: Optional[str] = None,
    experiment_override: Optional[str] = None,
    training_args: Optional[str] = None,
) -> str:
    """Submit a training job to Azure ML.

    Args:
        config_path: Optional path to YAML configuration file.
        compute_override: Override compute target.
        experiment_override: Override experiment name.
        training_args: Additional arguments to pass to the training script.

    Returns:
        The job URL in Azure ML Studio.

    Raises:
        ImportError: If Azure ML SDK is not installed.
        ValueError: If required configuration is missing.
    """
    try:
        from azure.ai.ml import Input, MLClient, command
        from azure.ai.ml.entities import BuildContext, Environment
        from azure.identity import DefaultAzureCredential
    except ImportError as e:
        logger.error("Azure ML SDK not installed. Install with: uv sync --all-extras")
        raise ImportError("Azure ML SDK not installed. Install with: uv sync --all-extras") from e

    # Load YAML config if provided
    yaml_config = None
    if config_path:
        logger.info(f"Loading configuration from: {config_path}")
        yaml_config = load_yaml_config(config_path)

    # Get configuration values
    subscription_id = get_config_value(
        yaml_config, "azure.subscription_id", "AZURE_SUBSCRIPTION_ID"
    )
    resource_group = get_config_value(yaml_config, "azure.resource_group", "AZURE_RESOURCE_GROUP")
    workspace_name = get_config_value(yaml_config, "azure.workspace_name", "AZURE_WORKSPACE_NAME")
    experiment_name = experiment_override or get_config_value(
        yaml_config, "job.experiment_name", "AZUREML_EXPERIMENT_NAME", "default-experiment"
    )
    compute_target = compute_override or get_config_value(
        yaml_config, "job.compute", "AZUREML_COMPUTE_TARGET"
    )

    # Validate required fields
    missing_fields = []
    if not subscription_id:
        missing_fields.append("AZURE_SUBSCRIPTION_ID")
    if not resource_group:
        missing_fields.append("AZURE_RESOURCE_GROUP")
    if not workspace_name:
        missing_fields.append("AZURE_WORKSPACE_NAME")
    if not compute_target:
        missing_fields.append("AZUREML_COMPUTE_TARGET")

    if missing_fields:
        raise ValueError(
            f"Missing required configuration: {', '.join(missing_fields)}. "
            "Set them in .env, environment variables, or the YAML config file."
        )

    logger.info("Connecting to Azure ML workspace...")
    logger.info(f"  Subscription: {subscription_id}")
    logger.info(f"  Resource Group: {resource_group}")
    logger.info(f"  Workspace: {workspace_name}")

    # Create ML client
    credential = DefaultAzureCredential()
    ml_client = MLClient(
        credential=credential,
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace_name,
    )

    # Get job configuration from YAML or defaults
    job_config = yaml_config.get("job", {}) if yaml_config else {}

    # Build the training command
    base_command = job_config.get("command", "python -m project.scripts.train")
    if training_args:
        base_command = f"{base_command} {training_args}"

    # Environment configuration
    env_config = job_config.get("environment", {})
    environment = env_config.get("name", "AzureML-pytorch-2.0-ubuntu20.04-py38-cuda11.7-gpu")

    # Collect environment variables to pass to the job
    env_vars = {}
    env_var_names = [
        "MI_CLIENT_ID",
        "AZURE_STORAGE_ACCOUNT_NAME",
        "AZURE_STORAGE_CONTAINER_NAME",
        "USE_KEYVAULT",
        "AZURE_KEYVAULT_URL",
    ]
    for var_name in env_var_names:
        value = os.environ.get(var_name)
        if value:
            env_vars[var_name] = value
            logger.info(f"Passing env var to job: {var_name}")

    # Create the command job
    job = command(
        code=job_config.get("code", "."),
        command=base_command,
        environment=environment,
        compute=compute_target,
        experiment_name=experiment_name,
        display_name=job_config.get("display_name", "training-job"),
        description=job_config.get("description", "Training job submitted via submit_azure.py"),
        environment_variables=env_vars if env_vars else None,
    )

    # Submit the job
    logger.info(f"Submitting job to compute target: {compute_target}")
    logger.info(f"Command: {base_command}")

    returned_job = ml_client.jobs.create_or_update(job)

    logger.info("Job submitted successfully!")
    logger.info(f"Job name: {returned_job.name}")
    logger.info(f"Job status: {returned_job.status}")
    logger.info(f"Studio URL: {returned_job.studio_url}")

    return returned_job.studio_url


def main():
    """Main entry point for Azure ML job submission."""
    parser = argparse.ArgumentParser(
        description="Submit training jobs to Azure Machine Learning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Submit using environment variables
    python -m project.scripts.submit_azure

    # Submit using a YAML config file
    python -m project.scripts.submit_azure --config azure_job.yaml

    # Override compute target
    python -m project.scripts.submit_azure --compute gpu-cluster-v100

    # Pass additional training arguments
    python -m project.scripts.submit_azure --args "++trainer.epochs=100 ++model.hidden_dim=512"
        """,
    )
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        help="Path to YAML configuration file (see azure_job.yaml)",
    )
    parser.add_argument(
        "--compute",
        type=str,
        help="Override compute target name",
    )
    parser.add_argument(
        "--experiment",
        "-e",
        type=str,
        help="Override experiment name",
    )
    parser.add_argument(
        "--args",
        "-a",
        type=str,
        help="Additional arguments to pass to the training script",
    )

    args = parser.parse_args()

    try:
        job_url = submit_job(
            config_path=args.config,
            compute_override=args.compute,
            experiment_override=args.experiment,
            training_args=args.args,
        )
        print(f"\nJob URL: {job_url}")
        return 0
    except Exception as e:
        logger.error(f"Failed to submit job: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
