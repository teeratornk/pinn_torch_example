#!/usr/bin/env python3 data_loader.py
"""
data_loader.py — Simple CLI utilities for Azure Blob Storage

Supports multiple authentication methods (priority order):
1) Connection string via env AZURE_STORAGE_CONNECTION_STRING
2) SAS token via env AZURE_STORAGE_SAS or --sas-token
3) DefaultAzureCredential (best for Azure ML managed identity, Azure CLI login, VS Code signin)

Typical usage:
# List containers (uses DefaultAzureCredential if no conn string / SAS provided)
python data_loader.py --account-name aa4rgstorage list-containers

# List blobs in a container with a prefix
python data_loader.py --account-name aa4rgstorage list-blobs --container data --prefix raw/

# Upload a file
python data_loader.py --account-name aa4rgstorage upload --container data --file ./local.csv --blob-name raw/local.csv

# Download a blob
python data_loader.py --account-name aa4rgstorage download --container data --blob-name raw/local.csv --out ./downloaded.csv

Notes for Azure ML (managed identity):
- Assign the compute's managed identity or the workspace identity at the storage account scope with the role
    "Storage Blob Data Contributor" (or Reader for read-only).
- In AML jobs/compute, DefaultAzureCredential will automatically pick the managed identity—no code changes needed.

Managed identity examples:
System-assigned managed identity (e.g. Azure VM / Azure ML compute):
python data_loader.py --account-name aa4rgstorage --use-mi list-containers

User-assigned managed identity (pass CLIENT ID, not Principal/Object ID):
python data_loader.py --account-name aa4rgstorage --use-mi --mi-client-id xxxx list-blobs --container lpt

Role assignment (must be at storage account scope for data-plane access):
az role assignment create --role "Storage Blob Data Reader" --scope /subscriptions/<sub>/resourceGroups/<rg>/providers/Microsoft.Storage/storageAccounts/aa4rgstorage --assignee <principalId_or_clientId>

For write access use:
az role assignment create --role "Storage Blob Data Contributor" --scope /subscriptions/<sub>/resourceGroups/<rg>/providers/Microsoft.Storage/storageAccounts/aa4rgstorage --assignee <principalId_or_clientId>

Use --mi-client-id with the CLIENT ID (GUID labeled Client ID in portal). Principal ID can be used for role assignment but NOT for the --mi-client-id flag.

From portal screenshot:
Container name (breadcrumb): lpt
Virtual directory prefixes inside lpt: UQ-simulation, processed, simulation

Examples:
python data_loader.py --account-name <acct> list-blobs --container lpt
python data_loader.py --account-name <acct> list-blobs --container lpt --prefix UQ-simulation/
python data_loader.py --account-name <acct> list-blobs --container lpt --prefix processed/
python data_loader.py --account-name <acct> list-blobs --container lpt --prefix simulation/

(Include trailing slash to scope to that virtual directory.)

Adds:
--save-json on list-blobs to persist listing under ./outputs/<config>/<timestamp>.json
--json-dir to change base directory (default: outputs)
--config-name to override folder name (default: container or container__prefix)

Env fallback for user-assigned managed identity:
Add to .env (same directory as this script):
MI_CLIENT_ID=xxxx

Then run (no --mi-client-id flag needed):
python data_loader.py --account-name aa4rgstorage --use-mi list-blobs --container lpt
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime
from typing import Optional

try:
    from azure.identity import DefaultAzureCredential, ManagedIdentityCredential
    from azure.storage.blob import (
        BlobClient,
        BlobServiceClient,
        ContainerClient,
    )
except ImportError:
    print(
        "Missing required packages. Please install with:pip install azure-identity azure-storage-blob",
        file=sys.stderr,
    )
    raise


def get_blob_service_client(
    account_name: Optional[str] = None,
    account_url: Optional[str] = None,
    sas_token: Optional[str] = None,
    use_managed_identity: bool = False,
    mi_client_id: Optional[str] = None,
) -> BlobServiceClient:
    """Create a BlobServiceClient using one of three auth paths (or explicit MI).

    Added:
    - use_managed_identity: force ManagedIdentityCredential (bypasses DefaultAzureCredential chain)
    - mi_client_id: user-assigned managed identity client ID (optional)
    """
    # 1) Connection string
    conn_str = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
    if conn_str:
        bsc = BlobServiceClient.from_connection_string(conn_str)
        setattr(bsc, "_auth_mode", "connection_string")
        return bsc

    # Build account_url if not provided
    if not account_url:
        if not account_name:
            raise ValueError(
                "Provide --account-name or --account-url, or set AZURE_STORAGE_CONNECTION_STRING."
            )
        account_url = f"https://{account_name}.blob.core.windows.net"

    # 2) SAS token
    if not sas_token:
        sas_token = os.getenv("AZURE_STORAGE_SAS")
    if sas_token:
        # Ensure token begins with '?'
        sas = sas_token if sas_token.startswith("?") else f"?{sas_token}"
        bsc = BlobServiceClient(account_url=account_url + sas)
        setattr(bsc, "_auth_mode", "sas_token")
        return bsc

    # Managed Identity explicit path (before DefaultAzureCredential)
    if use_managed_identity:
        credential = (
            ManagedIdentityCredential(client_id=mi_client_id)
            if mi_client_id
            else ManagedIdentityCredential()
        )
        bsc = BlobServiceClient(account_url=account_url, credential=credential)
        setattr(bsc, "_auth_mode", "managed_identity")
        setattr(
            bsc, "_mi_client_id", mi_client_id or os.getenv("AZURE_CLIENT_ID") or "system-assigned"
        )
        return bsc

    # 3) DefaultAzureCredential (works with AML Managed Identity, Azure CLI, VS Code, etc.)
    credential = DefaultAzureCredential(exclude_interactive_browser_credential=False)
    bsc = BlobServiceClient(account_url=account_url, credential=credential)
    setattr(bsc, "_auth_mode", "default_azure_credential")
    setattr(bsc, "_credential_type", credential.__class__.__name__)
    return bsc


def cmd_list_containers(bsc: BlobServiceClient, args: argparse.Namespace) -> None:
    print("Containers:")
    for c in bsc.list_containers(name_starts_with=args.prefix):
        print(f"- {c['name']}")


def cmd_create_container(bsc: BlobServiceClient, args: argparse.Namespace) -> None:
    cc: ContainerClient = bsc.get_container_client(args.container)
    cc.create_container()
    print(f"Created container: {args.container}")


def cmd_delete_container(bsc: BlobServiceClient, args: argparse.Namespace) -> None:
    cc: ContainerClient = bsc.get_container_client(args.container)
    cc.delete_container()
    print(f"Deleted container: {args.container}")


def _sanitize_name(name: str) -> str:
    """Sanitize a string for filesystem folder usage."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)[:100]


def cmd_list_blobs(bsc: BlobServiceClient, args: argparse.Namespace) -> None:
    cc: ContainerClient = bsc.get_container_client(args.container)
    print(f"Blobs in '{args.container}' (prefix='{args.prefix or ''}'):")
    blobs_meta = []  # added
    for blob in cc.list_blobs(name_starts_with=args.prefix):
        size = getattr(blob, "size", None)
        print(f"- {blob.name}\t{size if size is not None else 'n/a'}")
        blobs_meta.append(
            {
                "name": blob.name,
                "size": size,
                "last_modified": (
                    getattr(blob, "last_modified", None).isoformat()
                    if getattr(blob, "last_modified", None)
                    else None
                ),
                "etag": getattr(blob, "etag", None),
                "content_type": (
                    getattr(blob, "content_settings", None).content_type
                    if getattr(blob, "content_settings", None)
                    else None
                ),
            }
        )
    # JSON save block
    if getattr(args, "save_json", False):
        # derive config folder
        if args.config_name:
            cfg = args.config_name
        else:
            if args.prefix:
                p = args.prefix.rstrip("/").replace("/", "__")
                cfg = f"{args.container}__{p}"
            else:
                cfg = args.container
        cfg = _sanitize_name(cfg)
        base_dir = args.json_dir or "outputs"
        out_dir = os.path.join(base_dir, cfg)
        os.makedirs(out_dir, exist_ok=True)
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(out_dir, f"{ts}.json")
        payload = {
            "container": args.container,
            "prefix": args.prefix,
            "count": len(blobs_meta),
            "generated_utc": datetime.utcnow().isoformat() + "Z",
            "blobs": blobs_meta,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved JSON: {out_path}")


def cmd_upload(bsc: BlobServiceClient, args: argparse.Namespace) -> None:
    blob_name = args.blob_name or os.path.basename(args.file)
    bc: BlobClient = bsc.get_blob_client(container=args.container, blob=blob_name)
    with open(args.file, "rb") as f:
        bc.upload_blob(f, overwrite=args.overwrite)
    print(f"Uploaded {args.file} -> {args.container}/{blob_name} (overwrite={args.overwrite})")


def cmd_download(bsc: BlobServiceClient, args: argparse.Namespace) -> None:
    bc: BlobClient = bsc.get_blob_client(container=args.container, blob=args.blob_name)
    stream = bc.download_blob()
    out_path = args.out or os.path.basename(args.blob_name)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(stream.readall())
    print(f"Downloaded {args.container}/{args.blob_name} -> {out_path}")


def cmd_delete_blob(bsc: BlobServiceClient, args: argparse.Namespace) -> None:
    bc: BlobClient = bsc.get_blob_client(container=args.container, blob=args.blob_name)
    bc.delete_blob()
    print(f"Deleted blob {args.container}/{args.blob_name}")


def _load_env_file(path: str = ".env") -> None:
    """Load simple KEY=VALUE lines from a .env file without overriding existing env vars."""
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k and k not in os.environ:
                    os.environ[k] = v


def _print_auth_diagnostics(bsc: BlobServiceClient, args: argparse.Namespace) -> None:
    print("Auth diagnostics:")
    print(f"  auth_mode: {getattr(bsc, '_auth_mode', 'unknown')}")
    if getattr(bsc, "_auth_mode", "") == "default_azure_credential":
        print(f"  credential_type: {getattr(bsc, '_credential_type', 'n/a')}")
        print(f"  AZURE_CLIENT_ID: {os.getenv('AZURE_CLIENT_ID') or 'unset'}")
        print(f"  Using Azure CLI login: {'AZURE_CLIENT_ID' not in os.environ}")
    if getattr(bsc, "_auth_mode", "") == "managed_identity":
        print(f"  managed_identity_client_id: {getattr(bsc, '_mi_client_id', 'unknown')}")
        print(f"  MI_CLIENT_ID env: {os.getenv('MI_CLIENT_ID') or 'unset'}")
        print("  Note: Using explicit ManagedIdentityCredential (no Azure CLI / VS Code fallback).")
    print(f"  account_url: {bsc.url}")
    print(f"  conn_str_present: {bool(os.getenv('AZURE_STORAGE_CONNECTION_STRING'))}")
    print(f"  sas_env_present: {bool(os.getenv('AZURE_STORAGE_SAS'))}")
    if getattr(bsc, "_auth_mode", "") == "default_azure_credential":
        print(
            "  Ensure your signed-in principal has 'Storage Blob Data Reader' or 'Storage Blob Data Contributor' role on the storage account scope."
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Azure Blob Storage helper CLI")
    p.add_argument("--account-name", help="Storage account name (e.g., aa4rgstorage)")
    p.add_argument(
        "--account-url", help="Full account URL (e.g., https://<name>.blob.core.windows.net)"
    )
    p.add_argument("--sas-token", help="SAS token (optional; can also use env AZURE_STORAGE_SAS)")
    p.add_argument("--verbose", action="store_true", help="Verbose output")
    p.add_argument(
        "--diagnose-auth", action="store_true", help="Print auth diagnostics before running command"
    )
    p.add_argument(
        "--use-mi",
        action="store_true",
        help="Force ManagedIdentityCredential instead of DefaultAzureCredential",
    )
    p.add_argument(
        "--mi-client-id", help="User-assigned managed identity client ID (requires --use-mi)"
    )

    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("list-containers", help="List containers")
    sp.add_argument("--prefix", default=None, help="Filter by name prefix")
    sp.set_defaults(func=cmd_list_containers)

    sp = sub.add_parser("create-container", help="Create a container")
    sp.add_argument("--container", required=True, help="Container name")
    sp.set_defaults(func=cmd_create_container)

    sp = sub.add_parser("delete-container", help="Delete a container")
    sp.add_argument("--container", required=True, help="Container name")
    sp.set_defaults(func=cmd_delete_container)

    sp = sub.add_parser("list-blobs", help="List blobs in a container")
    sp.add_argument("--container", required=True, help="Container name")
    sp.add_argument("--prefix", default=None, help="Filter by blob name prefix")
    sp.add_argument(
        "--save-json",
        action="store_true",
        help="Save listing to JSON under outputs/<config>/<timestamp>.json",
    )
    sp.add_argument(
        "--json-dir", default="outputs", help="Base directory for JSON outputs (default: outputs)"
    )
    sp.add_argument("--config-name", help="Override folder name under json-dir")
    sp.set_defaults(func=cmd_list_blobs)

    sp = sub.add_parser("upload", help="Upload a local file to a blob")
    sp.add_argument("--container", required=True, help="Container name")
    sp.add_argument("--file", required=True, help="Path to local file")
    sp.add_argument("--blob-name", help="Destination blob name (default: basename of --file)")
    sp.add_argument("--overwrite", action="store_true", help="Overwrite if blob exists")
    sp.set_defaults(func=cmd_upload)

    sp = sub.add_parser("download", help="Download a blob to a local file")
    sp.add_argument("--container", required=True, help="Container name")
    sp.add_argument("--blob-name", required=True, help="Blob name to download")
    sp.add_argument("--out", help="Local output path (default: basename of blob)")
    sp.set_defaults(func=cmd_download)

    sp = sub.add_parser("delete-blob", help="Delete a blob")
    sp.add_argument("--container", required=True, help="Container name")
    sp.add_argument("--blob-name", required=True, help="Blob name to delete")
    sp.set_defaults(func=cmd_delete_blob)

    return p


def main(argv=None):
    parser = build_parser()

    # Load .env before resolving MI client id
    _load_env_file(os.path.join(os.path.dirname(__file__), ".env"))
    args = parser.parse_args(argv)

    # Resolve managed identity client id fallback
    resolved_mi_client_id = args.mi_client_id
    if args.use_mi and not resolved_mi_client_id:
        resolved_mi_client_id = os.getenv("MI_CLIENT_ID") or None
    try:
        bsc = get_blob_service_client(
            account_name=args.account_name,
            account_url=args.account_url,
            sas_token=args.sas_token,
            use_managed_identity=getattr(args, "use_mi", False),
            mi_client_id=resolved_mi_client_id,
        )
    except Exception as e:
        print(f"Auth/Client init error: {e}", file=sys.stderr)
        sys.exit(2)

    if args.diagnose_auth:
        _print_auth_diagnostics(bsc, args)

    try:
        args.func(bsc, args)
    except Exception as e:
        msg = str(e)
        print(f"Command failed: {msg}", file=sys.stderr)
        # Extra guidance for common permission issue.
        if "AuthorizationPermissionMismatch" in msg or "AuthenticationFailed" in msg:
            print(
                "Hint: Your AAD principal lacks required data-plane role. Assign 'Storage Blob Data Reader' (read) or 'Storage Blob Data Contributor' (read/write) at the storage account (or container) scope.",
                file=sys.stderr,
            )
            print(
                "For RBAC: az role assignment create --role 'Storage Blob Data Reader' --scope /subscriptions/<sub>/resourceGroups/<rg>/providers/Microsoft.Storage/storageAccounts/aa4rgstorage --assignee <principalId or clientId>",
                file=sys.stderr,
            )
            if getattr(bsc, "_auth_mode", "") == "managed_identity":
                print(
                    f"Managed identity client id in use: {getattr(bsc, '_mi_client_id', 'unknown')}",
                    file=sys.stderr,
                )
                print(
                    "Ensure this managed identity has the required Storage Blob Data role on the storage account.",
                    file=sys.stderr,
                )
            elif getattr(bsc, "_auth_mode", "") == "default_azure_credential":
                print(
                    "You are using DefaultAzureCredential via Azure CLI login; ensure the signed-in user/service principal has the role.",
                    file=sys.stderr,
                )
        if args.verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
