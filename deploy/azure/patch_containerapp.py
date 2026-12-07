"""DCLab on Azure, section 9: add what `az containerapp create` cannot set by flags to an app's YAML.

It only edits a local file. It never calls Azure. The guide runs it between `az containerapp show -o yaml` and
`az containerapp update --yaml` (deploy/azure/README.md, step 9.4):

    python3 deploy/azure/patch_containerapp.py app.yaml --role app    --storage workspace
    python3 deploy/azure/patch_containerapp.py worker.yaml --role worker --storage workspace

What it adds to the first container:
- the Azure Files share mounted at /workspace (DCLAB_AGENT_HOME), readable and writable by the image's user
  (uid 10001), so the app and the worker see the same workspace folder;
- for the app: a liveness probe on /healthz and a readiness probe on /readyz, port 8765;
- for the worker: its command (the migration, then the job worker) and no probes (it serves no HTTP).
  `az containerapp create --args -c ...` cannot pass it: the CLI reads "-c" as one of its own options.

It removes the read-only fields `az containerapp show` returns (id, status, outputs) that `update --yaml` refuses,
and it keeps the secrets as names only (`show` never returns their values, and `update` keeps the stored ones).
"""

from __future__ import annotations

import argparse
import sys

import yaml

PORT = 8765
WORKER_COMMAND = ["sh", "-c", "python -m dclab_rnd.storage upgrade && exec python -m dclab_rnd.worker"]
UID = 10001
MOUNT = "/workspace"
VOLUME = "workspace"
READ_ONLY_TOP = ("id", "systemData", "type")
READ_ONLY_PROPERTIES = ("provisioningState", "runningStatus", "latestRevisionName", "latestReadyRevisionName",
                        "latestRevisionFqdn", "customDomainVerificationId", "outboundIpAddresses", "eventStreamEndpoint")


def probes() -> list[dict]:
    return [
        {"type": "Liveness", "httpGet": {"path": "/healthz", "port": PORT, "scheme": "HTTP"},
         "initialDelaySeconds": 10, "periodSeconds": 30, "timeoutSeconds": 5, "failureThreshold": 3},
        {"type": "Readiness", "httpGet": {"path": "/readyz", "port": PORT, "scheme": "HTTP"},
         "initialDelaySeconds": 5, "periodSeconds": 10, "timeoutSeconds": 6, "failureThreshold": 6},
        # the first start runs the migration and imports the ML libraries: up to about 3.5 minutes
        # (Container Apps allows failureThreshold 1-10 and initialDelaySeconds 0-60)
        {"type": "Startup", "httpGet": {"path": "/healthz", "port": PORT, "scheme": "HTTP"},
         "initialDelaySeconds": 10, "periodSeconds": 20, "timeoutSeconds": 5, "failureThreshold": 10},
    ]


def patch(doc: dict, role: str, storage: str) -> dict:
    for key in READ_ONLY_TOP:
        doc.pop(key, None)
    props = doc.setdefault("properties", {})
    for key in READ_ONLY_PROPERTIES:
        props.pop(key, None)
    for secret in (props.get("configuration") or {}).get("secrets") or []:
        secret.pop("value", None)  # never write a value into this file, even if a future CLI returns one
    template = props.setdefault("template", {})
    containers = template.get("containers") or []
    if not containers:
        raise SystemExit("the YAML has no container: is this the output of `az containerapp show -o yaml`?")
    container = containers[0]

    volumes = [v for v in template.get("volumes") or [] if v.get("name") != VOLUME]
    volumes.append({"name": VOLUME, "storageType": "AzureFile", "storageName": storage,
                    "mountOptions": f"uid={UID},gid={UID},dir_mode=0700,file_mode=0600,nobrl"})
    template["volumes"] = volumes
    mounts = [m for m in container.get("volumeMounts") or [] if m.get("volumeName") != VOLUME]
    mounts.append({"volumeName": VOLUME, "mountPath": MOUNT})
    container["volumeMounts"] = mounts

    if role == "app":
        container["probes"] = probes()
    else:
        container.pop("probes", None)
        container["command"] = list(WORKER_COMMAND)
        container.pop("args", None)
    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", help="the YAML file from `az containerapp show -o yaml`; edited in place")
    parser.add_argument("--role", choices=("app", "worker"), required=True)
    parser.add_argument("--storage", default="workspace", help="the environment's storage name (ENV_STORAGE)")
    args = parser.parse_args(argv)
    with open(args.path, encoding="utf-8") as handle:
        doc = yaml.safe_load(handle)
    if not isinstance(doc, dict):
        print("not a Container App YAML", file=sys.stderr)
        return 2
    patch(doc, args.role, args.storage)
    with open(args.path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(doc, handle, sort_keys=False)
    print(f"{args.path}: workspace share mounted at {MOUNT}" + (", probes /healthz and /readyz" if args.role == "app" else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
