#!/usr/bin/env bash
# DCLab on Azure, section 3: are the tools here, and which account and subscription would be used?
# Read-only. It creates, changes and costs nothing, and prints no secret.
#   bash deploy/azure/preflight.sh
set -u

ok=0
need() {  # need <command> <why>
  if command -v "$1" >/dev/null 2>&1; then
    printf 'ok    %-9s %s\n' "$1" "$2"
  else
    printf 'MISS  %-9s %s\n' "$1" "$2"; ok=1
  fi
}

need az       "Azure CLI: every Azure step"
need docker   "builds the image on this computer (section 5, path B)"
need openssl  "makes random secrets"
need curl     "the checks of sections 11 and 15"
need python3  "edits the Container Apps YAML (patch_containerapp.py)"
need neonctl  "only if DB_PROVIDER=neon"

if command -v docker >/dev/null 2>&1; then
  if docker buildx version >/dev/null 2>&1; then echo "ok    buildx    docker buildx is installed"; else echo "MISS  buildx    docker buildx (needed for --platform linux/amd64)"; ok=1; fi
fi

if command -v python3 >/dev/null 2>&1; then
  if python3 -c "import yaml" >/dev/null 2>&1; then echo "ok    pyyaml    python3 can read YAML"; else echo "MISS  pyyaml    python3 -m pip install pyyaml (or use .venv/bin/python)"; ok=1; fi
fi

if command -v az >/dev/null 2>&1; then
  if az extension show --name containerapp >/dev/null 2>&1; then
    echo "ok    extension containerapp $(az extension show --name containerapp --query version -o tsv 2>/dev/null)"
  else
    echo "MISS  extension containerapp: az extension add --name containerapp --upgrade"; ok=1
  fi
  if account=$(az account show --query '{name:name, user:user.name, state:state}' -o tsv 2>/dev/null); then
    echo "ok    signed in (subscription name, user, state): $account"
    echo "      Check that this is the subscription you mean before any step that creates something."
  else
    echo "MISS  not signed in: az login"; ok=1
  fi
  for ns in Microsoft.App Microsoft.OperationalInsights Microsoft.ContainerRegistry Microsoft.Storage Microsoft.DBforPostgreSQL; do
    state=$(az provider show --namespace "$ns" --query registrationState -o tsv 2>/dev/null || echo unknown)
    printf '      provider %-32s %s\n' "$ns" "$state"
  done
  echo "      A provider that is not 'Registered' needs: az provider register --namespace <name> (ask the owner first)."
fi

if [ -f "$(dirname "$0")/deploy-state.env" ]; then
  echo "ok    inventory deploy/azure/deploy-state.env exists"
else
  echo "MISS  inventory: cp deploy/azure/deploy-state.env.example deploy/azure/deploy-state.env"; ok=1
fi

exit $ok
