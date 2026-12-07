# Deploying DCLab to Azure

This folder is the Azure guide for DCLab: the API server with its web pages, PostgreSQL, the file storage and the job
worker. It follows the owner's Azure playbook, section by section, with DCLab's real names, ports and commands.

Unlike `deploy/aws` and `deploy/gcp`, this folder has no OpenTofu code. It is a step-by-step guide that a person runs
with the Azure CLI. Nothing here has been run against an Azure account yet. No session ever runs it.

Files in this folder:

| File | What it is |
|---|---|
| `README.md` | this guide |
| `deploy-state.env.example` | the inventory template: names and addresses of every resource, never a secret |
| `preflight.sh` | read-only check of the tools, the sign-in and the subscription (section 3) |
| `patch_containerapp.py` | edits a Container App's YAML on your computer: the shared folder and the health probes (section 9) |
| `verify.sh` | read-only check of a running deployment from outside (sections 11 and 15) |

---

## 0. Rules for whoever runs this guide (a person or an agent)

1. **Ask before anything that creates, changes or costs.** Every command that creates, changes, deletes or costs
   money is marked **[asks]**. An agent stops before each one, shows the command, and waits for the owner's clear OK.
   Commands marked **[read]** only look; they may run without asking.
2. **Never print a secret.** Secrets go from a file into a command through `$(cat file)`, never typed on a command
   line, never echoed, never pasted into chat, never written into a file in the repository. If a command's output
   would show a secret (for example `az storage account keys list`), it is always piped into the next command.
3. **Keep the inventory.** Copy `deploy-state.env.example` to `deploy-state.env` (git ignores it). Write each
   resource's name or address there as soon as it exists. Load it in every new terminal:
   ```bash
   set -a; . deploy/azure/deploy-state.env; set +a
   ```
4. **Never delete.** No resource, revision, secret or role is deleted without the owner's OK for that one deletion.
   Deleting the resource group deletes everything in it, including the database.
5. **Secrets live in two places only:** the Container Apps secret store in Azure, and files with mode 600 in
   `$SECRETS_DIR` on the owner's computer (outside the repository). Never in Key Vault, `.env`, YAML or Git.

## 1. Architecture

```
 browser ──HTTPS──► Container Apps ingress (TLS, *.azurecontainerapps.io)
                        │
                        ▼
              ca-dclab-app   (uvicorn on 8765, 0–2 replicas)          ca-dclab-worker (no ingress, 1 replica)
              python -m dclab_rnd.agentic.server                       python -m dclab_rnd.worker
                 │      │        │                                        │      │
                 │      │        ├──── /workspace: Azure Files share ─────┤      │
                 │      │        │     (stdclab<suffix>/dclab-workspace)  │      │
                 │      │        └──── files of record: Blob container ───┘      │
                 │      │              (az://stdclab<suffix>/dclab-files, managed identity)
                 │      └── PostgreSQL 16 (Flexible Server B1ms, or Neon) ───────┘
                 │
                 ├── Anthropic API (the product's model; key in the secret store)
                 └── Entra ID (OpenID Connect sign-in)

 Pulls its image from Azure Container Registry (Basic) with its own managed identity (AcrPull).
 Logs (JSON lines) go to Log Analytics.
```

| Part | Azure service | Notes for DCLab |
|---|---|---|
| App | Container Apps, consumption plan | one image; system-assigned managed identity |
| Worker | a second Container App, same image | runs the job table (stage runs, pipelines, agent turns); no ingress |
| Image | Azure Container Registry, Basic | pulled with the identity's `AcrPull` role; no registry password |
| Database | PostgreSQL Flexible Server 16, Burstable B1ms (paid), or Neon (free trial) | projects, drafts, sessions, accounts, jobs |
| Shared folder | Azure Files share, mounted at `/workspace` in the app and the worker | DCLab's workspace folder (`DCLAB_AGENT_HOME`): uploads, tables, artifacts, logs |
| Object storage | Blob container `dclab-files`, private, versioned | the files of record (tables, exports, artifacts): `DCLAB_FILES_URL=az://…`, reached with the managed identity |
| Sign-in | Entra ID app registration, OpenID Connect | `DCLAB_AUTH=oidc`; groups decide roles |
| Model | Anthropic API, called directly | `ANTHROPIC_API_KEY` in the secret store; no Azure AI service |
| Logs | Log Analytics workspace | made by the Container Apps environment |

**Why there is a file share and not only Blob.** DCLab keeps its working files in a folder. The app writes an upload
there, and the worker reads it from there. Two containers can only share a folder through a mounted share. AWS uses
EFS and Google Cloud a mounted bucket for the same reason (`deploy/README.md`). The files of record (every table,
export and artifact recorded with its SHA-256) also go to the Blob container (`DCLAB_FILES_URL=az://…`, F1): it is
versioned, reached with the managed identity, and a replica that lacks a local copy fetches it from there and checks
its hash. The share is the working folder; the container is the durable copy.

**The one key that is not a managed identity.** Container Apps mounts an Azure Files share with the storage
account's key. The key is given once to the Container Apps environment (step 9.2), piped from Azure to Azure, never
printed. Everything else uses the managed identity or a secret in the secret store.

## 2. Is DCLab ready for this? (the app-readiness gap check)

Checked on 2026-12-07 against the playbook's section 2, by reading the code. **Met** means it works on Azure as it
is. **Partly** means it works with a setting or a workaround in this guide. **Not met** means code must change first
(a follow-up below); this guide works around it where it can.

| # | Playbook requirement | DCLab | Where it shows |
|---|---|---|---|
| 1 | One Dockerfile builds the API and the frontend | **Met.** One multi-stage image runs the API and, with another command, the worker. The frontend is built by `make web` into `dclab_rnd/agentic/static/app/` (committed) and copied into the image; the image does not run the frontend build itself. | `Dockerfile`, `Makefile` (`web`) |
| 2 | Listens on `$PORT` and `0.0.0.0` | **Partly.** Listens on `0.0.0.0`, but on a fixed port 8765; `$PORT` is not read. Container Apps does not need `$PORT`: ingress `--target-port 8765` is enough. | `Dockerfile` (`CMD`) |
| 3 | Settings by environment variables | **Met.** One typed settings object; secrets can also come from `NAME_FILE` files. | `dclab_rnd/settings.py`, `dclab_rnd/secret_files.py`, `.env.example` |
| 4 | Health endpoint that checks the database | **Met.** `/healthz` = process up (liveness); `/readyz` = database answers and the workspace folder can be written (readiness), answers in 5 s, never shows data. Both pass the host check. | `dclab_rnd/agentic/routers/core.py`, `dclab_rnd/agentic/server.py` (`HostCheck`) |
| 5 | Migrations safe when several copies start at once | **Met.** `python -m dclab_rnd.storage upgrade` takes a PostgreSQL advisory lock; the app and the worker both run it at start. | `dclab_rnd/storage/db.py` (`MIGRATION_LOCK`) |
| 6 | Uploaded files in object storage (Azure Blob, `DefaultAzureCredential`) | **Met (F1, built 2026-12-07).** `DCLAB_FILES_URL=az://account/container/prefix` keeps every recorded file in a private Blob container, signed in with `DefaultAzureCredential` (the managed identity; never a key; one client per process). The workspace folder (the share) stays as the working copy, as on AWS. A wrong address stops the server at start; `/readyz` asks the container and writes to the folder. | `dclab_rnd/storage/files.py` (`AzureBlobFiles`, `bucket_files`), `dclab_rnd/settings.py` (`problems`), `requirements/product.txt`, `tests/test_file_storage.py` (`AzureBlobTests`) |
| 7 | Logs to stdout/stderr | **Met.** `DCLAB_LOG_FORMAT=json` writes one JSON line per event to stderr with a request id; Container Apps sends both streams to Log Analytics. | `dclab_rnd/observe.py` |
| 8 | Image runs as a non-root user | **Met.** User `dclab`, uid 10001; `.env` files never enter the image. | `Dockerfile`, `.dockerignore` |
| 9 | Production refuses unsafe settings | **Partly.** The server refuses to start with: other host names but no sign-in; sign-in without PostgreSQL; an unknown `DCLAB_AUTH`; incomplete OIDC settings; a database schema behind the code; malformed numbers. It does **not** refuse a public host with `DCLAB_COOKIE_SECURE` off: this guide sets it to `1`. | `dclab_rnd/settings.py` (`problems`) |
| 10 | Trusts the proxy's `X-Forwarded-*` headers | **Partly.** uvicorn is started without `--forwarded-allow-ips`, so behind Container Apps' proxy the app sees `http://`. Workaround: set `DCLAB_OIDC_REDIRECT` to the `https://` callback (the server demands it when `DCLAB_COOKIE_SECURE=1`). The host name itself arrives correctly. | `Dockerfile` (`CMD`), `dclab_rnd/accounts/api.py` (`oidc_start`) |
| 11 | A public base URL setting | **Partly.** No general setting. `DCLAB_OIDC_REDIRECT` covers sign-in. The intern's MCP address is built from the request, so it shows `http://` behind the proxy. | `dclab_rnd/accounts/oidc.py`, `dclab_rnd/agentic/routers/intern.py` |
| 12 | Sign-in through the company's identity provider | **Met, with Entra notes.** `DCLAB_AUTH=oidc`: authorization code with PKCE, ID token checked (signature, issuer, audience, expiry, nonce), groups map to roles. Entra sends no `email_verified`, so DCLab never links an Entra sign-in to an existing account by email (it makes a new user by subject; fine when everyone signs in through Entra). DCLab does not send `prompt=select_account`. | `dclab_rnd/accounts/oidc.py`, `dclab_rnd/accounts/api.py` |
| 13 | Background work outside the web process | **Met.** `DCLAB_WORKER=external` makes the app only queue jobs; `python -m dclab_rnd.worker` runs them. | `dclab_rnd/settings.py`, `dclab_rnd/worker.py`, `dclab_rnd/jobs/` |
| 14 | No secret in the image or the repository | **Met.** `.dockerignore` keeps every `.env` out; `make scan-secrets`. | `.dockerignore`, `scripts/scan_secrets.py` |

### Follow-ups (product code; not changed by this guide)

| Id | What is missing | What it needs | Until then |
|---|---|---|---|
| ~~F1~~ | Azure Blob file storage | **Done 2026-12-07**: `AzureBlobFiles` in `dclab_rnd/storage/files.py`, used by the server, the worker and `storage migrate`. Tested with a stand-in client; the real SDK's client was built and its call signatures read offline, but no request has reached a real account yet: the first deployment is its first real test. | — |
| **F2** | `$PORT` | `CMD` uses `--port ${PORT:-8765}`. Small, but `docker-compose.yml`, the AWS and GCP code and the health checks must agree. | `--target-port 8765`. |
| **F3** | Proxy headers | Start uvicorn with `--proxy-headers --forwarded-allow-ips` set from a new setting (for example `DCLAB_TRUSTED_PROXIES`), off by default; only safe where the proxy is the only way in, as on Container Apps. | `DCLAB_OIDC_REDIRECT` set by hand. |
| **F4** | Public base URL | One setting (for example `DCLAB_PUBLIC_URL`) used for the OIDC callback default, the MCP address and any link the server writes. | `DCLAB_OIDC_REDIRECT`; the MCP address on the intern page is wrong (`http://`). |
| **F5** | Refuse an insecure cookie on a public host | `Settings.problems()`: when `DCLAB_ALLOWED_HOSTS` names a host and sign-in is on, refuse `DCLAB_COOKIE_SECURE` off (allow `localhost` only). The AWS and GCP code already sets it, so check their tests. | This guide sets `DCLAB_COOKIE_SECURE=1`. |
| **F6** | `prompt=select_account` | An optional `DCLAB_OIDC_PROMPT` added to the authorization request in `oidc.start`. | Someone signed in to Entra with another account must sign out of Microsoft first. |
| **F7** | Entra email linking | Accept Entra's `xms_edov` claim (email domain verified) as `email_verified` when the issuer is Entra; a test with an Entra-shaped token. | New users by subject; set their email and name from the token as now. |

---

## 3. Tools

On the owner's computer (macOS here):

| Tool | Why | Install |
|---|---|---|
| Azure CLI 2.60+ with the `containerapp` extension | every step | `brew install azure-cli`, then `az extension add --name containerapp --upgrade` **[asks: installs software]** |
| Docker with buildx | path B of the image build (section 5) | Docker Desktop |
| openssl | random secrets | already on macOS |
| curl, python3 with PyYAML | checks and the YAML edit | `.venv/bin/python` has PyYAML |
| neonctl | only with Neon | `npm i -g neonctl` **[asks]** |

Then:

```bash
az login                                        # [asks: opens the browser to sign in]
bash deploy/azure/preflight.sh                  # [read]
```

`preflight.sh` shows the subscription name and user. Check it is the subscription you mean. If several exist:
`az account set --subscription <id>` **[asks]**.

## 4. Names, providers, regions

1. `cp deploy/azure/deploy-state.env.example deploy/azure/deploy-state.env`.
2. Fill `ENV_NAME`, `LOCATION`, `SUBSCRIPTION_ID`, `TENANT_ID`, `SUFFIX` and `DB_PROVIDER`. The region has no default
   on purpose (the owner decides; the same rule as AWS and GCP). Choose one region close to the users where Container
   Apps and PostgreSQL Flexible Server both exist, and keep every resource in it.
3. Make the secrets folder:
   ```bash
   set -a; . deploy/azure/deploy-state.env; set +a
   mkdir -p "$SECRETS_DIR" && chmod 700 "$SECRETS_DIR"
   ```
4. Register the resource providers if `preflight.sh` showed one not `Registered` **[asks; free]**:
   ```bash
   for ns in Microsoft.App Microsoft.OperationalInsights Microsoft.ContainerRegistry Microsoft.Storage Microsoft.DBforPostgreSQL; do
     az provider register --namespace "$ns"
   done
   ```

Names (from the inventory; global names need `SUFFIX`):

| Resource | Name |
|---|---|
| Resource group | `rg-dclab-<env>` |
| Container registry | `acrdclab<suffix>` |
| Log Analytics | `log-dclab-<env>` |
| Container Apps environment | `cae-dclab-<env>` |
| App / worker | `ca-dclab-app-<env>` / `ca-dclab-worker-<env>` |
| Storage account / share / blob container | `stdclab<suffix>` / `dclab-workspace` / `dclab-files` |
| PostgreSQL server / database | `psql-dclab-<suffix>` / `dclab` |

## 5. Resource group, registry and the image

```bash
az group create --name "$RG" --location "$LOCATION" \
  --tags app=dclab env="$ENV_NAME"                                        # [asks; free]
az acr create --name "$ACR" --resource-group "$RG" --location "$LOCATION" \
  --sku Basic --admin-enabled false                                       # [asks; ACR Basic costs about 5 USD a month]
```

Every release gets a **new tag** (the short commit). Never reuse a tag: a revision must always name exactly one image.

```bash
IMAGE_TAG=$(git rev-parse --short HEAD)       # write it into deploy-state.env too
IMAGE="$ACR_SERVER/dclab:$IMAGE_TAG"
```

Build from a clean checkout of the commit you mean (`git status` shows nothing that should not ship). `make web`
must have been run and committed: the image copies `dclab_rnd/agentic/static/app/` as it is.

**Path A: build in Azure** (the image is built on an amd64 machine in Azure; no Docker needed here).
ACR Tasks are refused on some subscriptions (`TasksOperationsNotAllowed`: free trials, and others; DCLab's first
deployment on 2026-12-07 was refused too). Then use path B.

```bash
az acr build --registry "$ACR" --image "dclab:$IMAGE_TAG" \
  --build-arg DCLAB_COMMIT="$(git rev-parse HEAD)" --platform linux/amd64 .   # [asks; a few cents of build time]
```

**Path B: build here and push** (free trial, or Apple silicon). A Mac with Apple silicon builds arm64 by default,
which Container Apps does not run, so `--platform linux/amd64` is required.

```bash
az acr login --name "$ACR"                                                # [read: a short-lived Docker login]
docker buildx build --platform linux/amd64 \
  --build-arg DCLAB_COMMIT="$(git rev-parse HEAD)" \
  -t "$IMAGE" --push .                                                    # [asks: uploads the image]
```

Check: `az acr repository show-tags --name "$ACR" --repository dclab -o table` **[read]**.

## 6. The database

DCLab needs PostgreSQL 16 and a URL of this exact form (the `+psycopg` part is required: the image has psycopg 3,
not psycopg2):

```
postgresql+psycopg://USER:PASSWORD@HOST:5432/dclab?sslmode=require
```

The URL is a secret. It is written to `$SECRETS_DIR/database-url` and nowhere else on this computer.

### Option A: Azure Database for PostgreSQL Flexible Server (paid)

```bash
openssl rand -hex 24 > "$SECRETS_DIR/pg-admin-password"; chmod 600 "$SECRETS_DIR/pg-admin-password"
az postgres flexible-server create --name "$PG" --resource-group "$RG" --location "$LOCATION" \
  --tier Burstable --sku-name Standard_B1ms --version 16 --storage-size 32 \
  --admin-user "$PG_ADMIN" --admin-password "$(cat "$SECRETS_DIR/pg-admin-password")" \
  --public-access 0.0.0.0 --backup-retention 7 --yes                      # [asks; about 15–25 USD a month]
az postgres flexible-server db create --server-name "$PG" --resource-group "$RG" --name "$DB_NAME"   # [asks]
```

- `--public-access 0.0.0.0` lets **Azure services** reach the server (Container Apps on the consumption plan has
  no fixed address), and no one else. A hex password needs no URL escaping.
- Production: `--backup-retention 35`, and consider `--high-availability ZoneRedundant` (doubles the price).

Write the URL without printing it:

```bash
umask 077
printf 'postgresql+psycopg://%s:%s@%s.postgres.database.azure.com:5432/%s?sslmode=require' \
  "$PG_ADMIN" "$(cat "$SECRETS_DIR/pg-admin-password")" "$PG" "$DB_NAME" > "$SECRETS_DIR/database-url"
```

### Option B: Neon (free trial)

Use the **direct** address, not the pooler (`-pooler` in the host name). DCLab's migration takes an advisory lock,
and a transaction pooler does not keep it.

```bash
neonctl auth                                                              # [asks: browser sign-in]
neonctl projects create --name dclab-"$ENV_NAME" --region-id <aws-region-near-LOCATION>   # [asks; free tier]
neonctl databases create --name "$DB_NAME"                                # [asks]
umask 077
neonctl connection-string --database-name "$DB_NAME" \
  | sed -e 's#^postgres://#postgresql+psycopg://#' -e 's#^postgresql://#postgresql+psycopg://#' \
  > "$SECRETS_DIR/database-url"
grep -q 'sslmode=require' "$SECRETS_DIR/database-url" || echo "add ?sslmode=require to the URL in the file"
grep -q -- '-pooler' "$SECRETS_DIR/database-url" && echo "this is the pooler address: use the direct one"
```

A Neon free project sleeps when idle; the first request after a pause waits a few seconds.

### The schema

The app creates the schema itself at start (`python -m dclab_rnd.storage upgrade`, under a lock). Nothing to run here.

## 7. Storage

```bash
az storage account create --name "$ST" --resource-group "$RG" --location "$LOCATION" \
  --sku Standard_LRS --kind StorageV2 --https-only true --min-tls-version TLS1_2 \
  --allow-blob-public-access false --allow-shared-key-access true        # [asks; pennies a month at small size]
az storage share-rm create --storage-account "$ST" --resource-group "$RG" \
  --name "$SHARE" --quota 100 --enabled-protocols SMB                    # [asks] the workspace folder
az storage container-rm create --storage-account "$ST" --resource-group "$RG" \
  --name "$BLOB_CONTAINER" --public-access off                           # [asks] the files of record; private
az storage account blob-service-properties update --account-name "$ST" --resource-group "$RG" \
  --enable-versioning true --enable-delete-retention true --delete-retention-days 14   # [asks] a changed or deleted blob can be recovered
```

- `--allow-shared-key-access true` is needed because Container Apps mounts Azure Files with the account key. DCLab
  itself never uses a key: it reaches the Blob container with its managed identity.
- `container-rm` and `share-rm` use the management plane (your Azure sign-in), so no key is ever handled here.
- Turn on soft delete for shares (a deleted share can be recovered for 14 days) **[asks]**:
  `az storage account file-service-properties update --account-name "$ST" --resource-group "$RG" --enable-delete-retention true --delete-retention-days 14`

## 8. Optional AI service

**Skip.** DCLab calls Anthropic's API directly (`DCLAB_LLM_PROVIDER=anthropic`) with `ANTHROPIC_API_KEY` from the
secret store. No Azure AI resource and no `Cognitive Services User` role are needed. (If one day the model is served
through an Azure endpoint, it is a change in `dclab_rnd/models/`, not in this guide.)

Make the remaining secrets now:

```bash
umask 077
openssl rand -hex 32 > "$SECRETS_DIR/secret-key"                     # DCLAB_SECRET_KEY: signs the login cookie
# the model key: paste it into the file with an editor, never on a command line
${EDITOR:-nano} "$SECRETS_DIR/anthropic-api-key"
chmod 600 "$SECRETS_DIR"/*
```

## 9. Container Apps

### 9.1 The environment (with its Log Analytics workspace)

```bash
az monitor log-analytics workspace create --resource-group "$RG" --workspace-name "$LOG" \
  --location "$LOCATION" --retention-time 30                              # [asks; pay per GB of logs]
LOG_ID=$(az monitor log-analytics workspace show -g "$RG" -n "$LOG" --query customerId -o tsv)
az containerapp env create --name "$CAE" --resource-group "$RG" --location "$LOCATION" \
  --logs-workspace-id "$LOG_ID" \
  --logs-workspace-key "$(az monitor log-analytics workspace get-shared-keys -g "$RG" -n "$LOG" --query primarySharedKey -o tsv)"
                                                                          # [asks; the environment itself is free]
```

### 9.2 The shared folder in the environment

The storage key goes from Azure to Azure, never printed:

```bash
az containerapp env storage set --name "$CAE" --resource-group "$RG" \
  --storage-name "$ENV_STORAGE" --access-mode ReadWrite \
  --azure-file-account-name "$ST" --azure-file-share-name "$SHARE" \
  --azure-file-account-key "$(az storage account keys list -g "$RG" -n "$ST" --query '[0].value' -o tsv)" \
  --output none                                                           # [asks]
```

### 9.3 The app and the worker

Both start with Microsoft's public placeholder image. The real image comes in section 10, after the identity may
pull from the registry. (Creating with the real image first fails: the identity does not exist before the app.)

The first start uses **password sign-in** (`DCLAB_AUTH=password`), so the deployment can be checked before Entra is
set up. The host name is not known yet, so `DCLAB_ALLOWED_HOSTS` gets a placeholder and is fixed in 9.5.

```bash
PLACEHOLDER=mcr.microsoft.com/k8se/quickstart:latest

az containerapp create --name "$APP" --resource-group "$RG" --environment "$CAE" \
  --image "$PLACEHOLDER" --system-assigned \
  --ingress external --target-port 8765 --transport auto \
  --cpu 1.0 --memory 2.0Gi --min-replicas 0 --max-replicas 2 \
  --secrets \
    database-url="$(cat "$SECRETS_DIR/database-url")" \
    secret-key="$(cat "$SECRETS_DIR/secret-key")" \
    anthropic-api-key="$(cat "$SECRETS_DIR/anthropic-api-key")" \
  --env-vars \
    DCLAB_DATABASE_URL=secretref:database-url \
    DCLAB_SECRET_KEY=secretref:secret-key \
    ANTHROPIC_API_KEY=secretref:anthropic-api-key \
    DCLAB_LLM_PROVIDER=anthropic \
    DCLAB_BLOCK_PROVIDERS=openai \
    DCLAB_AUTH=password \
    DCLAB_ALLOWED_HOSTS=placeholder.invalid \
    DCLAB_COOKIE_SECURE=1 \
    DCLAB_WORKER=external \
    DCLAB_LOG_FORMAT=json \
    DCLAB_AGENT_HOME=/workspace \
    DCLAB_FILES_URL="az://$ST/$BLOB_CONTAINER/$ENV_NAME" \
    DCLAB_RESEARCH_DB=/tmp/research.sqlite3 \
  --output none                                                           # [asks; billed only while a replica runs]

az containerapp create --name "$WORKER" --resource-group "$RG" --environment "$CAE" \
  --image "$PLACEHOLDER" --system-assigned \
  --cpu 1.0 --memory 2.0Gi --min-replicas 1 --max-replicas 1 \
  --secrets \
    database-url="$(cat "$SECRETS_DIR/database-url")" \
    anthropic-api-key="$(cat "$SECRETS_DIR/anthropic-api-key")" \
  --env-vars \
    DCLAB_DATABASE_URL=secretref:database-url \
    ANTHROPIC_API_KEY=secretref:anthropic-api-key \
    DCLAB_LLM_PROVIDER=anthropic \
    DCLAB_BLOCK_PROVIDERS=openai \
    DCLAB_AUTH=password \
    DCLAB_WORKER=external \
    DCLAB_LOG_FORMAT=json \
    DCLAB_AGENT_HOME=/workspace \
    DCLAB_FILES_URL="az://$ST/$BLOB_CONTAINER/$ENV_NAME" \
    DCLAB_RESEARCH_DB=/tmp/research.sqlite3 \
  --output none                                                           # [asks; always on: up to about 75 USD a month at 1 vCPU]
```

Why these values:

- `--target-port 8765`: the port in the `Dockerfile`. `--transport auto` keeps HTTP/1.1 and HTTP/2.
- `--min-replicas 0` for the app: no cost while nobody uses it; the first request after a pause waits for a start
  (the migration check and the ML libraries: about 20–60 s). Set 1 if that wait is not acceptable.
- The worker has **no ingress** and runs always (`min 1, max 1`): it must be up to claim queued jobs. One worker
  runs `DCLAB_WORKER_THREADS` (default 4) jobs at once. 1 vCPU / 2 GiB is enough for staging; model trainings run
  faster at 2 vCPU / 4 GiB (`az containerapp update -n "$WORKER" -g "$RG" --cpu 2.0 --memory 4.0Gi`). The
  consumption plan allows up to 4 vCPU / 8 GiB.
- Cost of an always-on replica, at list prices (about 0.000024 USD per vCPU-second and 0.000003 per GiB-second, less
  a monthly free grant): up to about 75 USD a month at 1 vCPU / 2 GiB and 150 USD at 2 vCPU / 4 GiB when busy. Azure
  bills a replica much less while it is idle, but a worker that polls the database may not count as idle.
- `DCLAB_WORKER=external` on both: the app only queues jobs, so a scaled-down app never kills a running job.
- `DCLAB_AUTH=password` on the worker too. It serves no page and signs nobody in: the value tells it that this is a
  server with accounts, so it checks a job's person again before running it (a removed member's queued job fails) and
  runs the jobs of every workspace. It stays `password` when section 12 moves the app to Entra ID.
- `DCLAB_FILES_URL=az://…`: the files of record go to the Blob container with the managed identity (F1). The
  identity needs its role first (section 10): until it arrives, saving a table fails with a permission error.
- `DCLAB_RESEARCH_DB` on the container's own disk: the research campaign's SQLite file must not live on a network
  share (the same rule as on Google Cloud).
- `DCLAB_BLOCK_PROVIDERS=openai`: the owner's rule; Anthropic is the product's model.
- `DCLAB_METRICS_PORT` is not set: the Prometheus counters stay off (nothing in Azure would scrape them).
- Secrets pass through `$(cat …)`. They are visible for a moment in this computer's process list; do this on your
  own computer only.

Write the identities into the inventory:

```bash
az containerapp show -n "$APP" -g "$RG" --query identity.principalId -o tsv        # [read] → APP_PRINCIPAL_ID
az containerapp show -n "$WORKER" -g "$RG" --query identity.principalId -o tsv     # [read] → WORKER_PRINCIPAL_ID
az containerapp show -n "$APP" -g "$RG" --query properties.configuration.ingress.fqdn -o tsv   # [read] → APP_FQDN
```

### 9.4 The shared folder and the health probes

`az containerapp create` cannot mount a share or set probes by flags, and cannot pass the worker's command
(`sh -c "python -m dclab_rnd.storage upgrade && exec python -m dclab_rnd.worker"`: it reads `-c` as its own option). Export the YAML, patch it on your computer,
apply it. The exported YAML holds secret **names**, never values; the temporary file is removed afterwards.

```bash
for pair in "${APP}:app" "${WORKER}:worker"; do
  name=${pair%%:*}; role=${pair##*:}
  f=$(mktemp); chmod 600 "$f"
  az containerapp show -n "$name" -g "$RG" -o yaml > "$f"                              # [read]
  .venv/bin/python deploy/azure/patch_containerapp.py "$f" --role "$role" --storage "$ENV_STORAGE"
  az containerapp update -n "$name" -g "$RG" --yaml "$f" --output none                 # [asks]
  rm -f "$f"
done
```

The share is mounted with `uid=10001,gid=10001` because the image runs as user 10001; without it the app cannot
write to `/workspace` and `/readyz` reports the files check as failed.

### 9.5 The real host name

```bash
az containerapp update -n "$APP" -g "$RG" \
  --set-env-vars DCLAB_ALLOWED_HOSTS="$APP_FQDN" --output none                         # [asks]
```

## 10. Identity roles

Give each managed identity only what it needs, then switch the apps to the real image.

```bash
ACR_ID=$(az acr show -n "$ACR" -g "$RG" --query id -o tsv)
ST_ID=$(az storage account show -n "$ST" -g "$RG" --query id -o tsv)
for principal in "$APP_PRINCIPAL_ID" "$WORKER_PRINCIPAL_ID"; do
  az role assignment create --assignee-object-id "$principal" --assignee-principal-type ServicePrincipal \
    --role AcrPull --scope "$ACR_ID"                                                     # [asks; free]
  az role assignment create --assignee-object-id "$principal" --assignee-principal-type ServicePrincipal \
    --role "Storage Blob Data Contributor" --scope "$ST_ID/blobServices/default/containers/$BLOB_CONTAINER"   # [asks; free]
done
```

- `Storage Blob Data Contributor` is scoped to the one container, not the account. Both the app and the worker need
  it: either may save or fetch a file of record.
- No `Cognitive Services User`: there is no Azure AI service (section 8).

Role assignments take **2 to 10 minutes** to reach the registry. Wait, then:

```bash
for name in "$APP" "$WORKER"; do
  az containerapp registry set -n "$name" -g "$RG" --server "$ACR_SERVER" --identity system --output none   # [asks]
  az containerapp update -n "$name" -g "$RG" --image "$IMAGE" --output none                                 # [asks]
done
```

If the new revision says it cannot pull the image (`unauthorized`), the role has not arrived yet: wait a few
minutes and restart the revision:

```bash
az containerapp revision restart -n "$APP" -g "$RG" \
  --revision "$(az containerapp show -n "$APP" -g "$RG" --query properties.latestRevisionName -o tsv)"   # [asks]
```

## 11. First check: health and logs

```bash
bash deploy/azure/verify.sh "$APP_URL"                                    # [read]
az containerapp revision list -n "$APP" -g "$RG" -o table                 # [read] the revision is Running and Healthy
az containerapp logs show -n "$APP" -g "$RG" --tail 50                    # [read] the app's JSON lines
az containerapp logs show -n "$WORKER" -g "$RG" --tail 50                 # [read] the worker's
az containerapp logs show -n "$APP" -g "$RG" --type system --tail 50      # [read] pulls, probes, restarts
```

What a good start looks like:

- `/healthz` → `{"status":"ok"}`; `/readyz` → `{"status":"ready","checks":{...all "ok"}}`.
- The app's log has no line with "DCLab cannot start". If the server refuses to start, that line says why in plain
  words (from `Settings.problems()`): read it, fix the setting, update.
- The worker's revision is `Running` and its log shows no traceback.

Later, the logs in Log Analytics (KQL) **[read]**:

```
ContainerAppConsoleLogs_CL
| where ContainerAppName_s == "ca-dclab-app-staging"
| project TimeGenerated, Log_s
| order by TimeGenerated desc
```

## 12. Entra ID sign-in

DCLab signs people in with OpenID Connect, authorization code with PKCE. Entra groups decide each person's role.

1. **Register the app** (single tenant) **[asks; free]**:
   ```bash
   REDIRECT="https://$APP_FQDN/api/auth/oidc/callback"
   az ad app create --display-name "DCLab $ENV_NAME" --sign-in-audience AzureADMyOrg \
     --web-redirect-uris "$REDIRECT" --query appId -o tsv              # → ENTRA_APP_ID
   az ad sp create --id "$ENTRA_APP_ID" --output none                   # the enterprise app in your tenant
   ```
2. **Send groups in the ID token** (as object ids) **[asks]**:
   ```bash
   az ad app update --id "$ENTRA_APP_ID" --set groupMembershipClaims=SecurityGroup
   ```
   If people belong to more than 200 groups, Entra sends a link instead of the list and DCLab refuses them. Then use
   "Groups assigned to the application" (`ApplicationGroup`) and assign only DCLab's groups to the app.
3. **Ask for the email claim** **[asks]**:
   ```bash
   f=$(mktemp)
   printf '%s' '{"idToken":[{"name":"email","essential":false}]}' > "$f"
   az ad app update --id "$ENTRA_APP_ID" --optional-claims @"$f"; rm -f "$f"
   ```
   DCLab asks for `openid email profile`. Entra sends no `email_verified`, so DCLab keeps each person by their Entra
   subject id (see F7).
4. **The groups** **[asks]**: make (or choose) one Entra security group for owners and one for data scientists;
   write their object ids into the inventory. DCLab's roles are `owner`, `data_scientist`, `reviewer`, `viewer`.
   A person in no mapped group is refused.
5. **The client secret into the secret store** (never printed, never on disk except the 600 file) **[asks]**:
   ```bash
   umask 077
   az ad app credential reset --id "$ENTRA_APP_ID" --display-name "dclab-$ENV_NAME" --years 1 \
     --query password -o tsv > "$SECRETS_DIR/oidc-client-secret"
   az containerapp secret set -n "$APP" -g "$RG" \
     --secrets oidc-client-secret="$(cat "$SECRETS_DIR/oidc-client-secret")" --output none
   ```
   The secret expires in one year: write the date in the inventory's history.
6. **Switch the app to Entra** **[asks]**:
   ```bash
   az containerapp update -n "$APP" -g "$RG" --output none --set-env-vars \
     DCLAB_AUTH=oidc \
     DCLAB_OIDC_ISSUER="https://login.microsoftonline.com/$TENANT_ID/v2.0" \
     DCLAB_OIDC_CLIENT_ID="$ENTRA_APP_ID" \
     DCLAB_OIDC_CLIENT_SECRET=secretref:oidc-client-secret \
     DCLAB_OIDC_REDIRECT="$REDIRECT" \
     DCLAB_OIDC_GROUPS_CLAIM=groups \
     DCLAB_OIDC_ROLES="$ENTRA_OWNERS_GROUP_ID=owner,$ENTRA_MEMBERS_GROUP_ID=data_scientist"
   ```
   `DCLAB_OIDC_REDIRECT` is required: behind Container Apps' proxy the app sees `http://` (F3), and the server
   refuses the sign-in without it when `DCLAB_COOKIE_SECURE=1`. If the server refuses to start after this, its log
   names the missing setting.
7. **MFA**: require it in Entra, not in DCLab. With Entra ID P1: a Conditional Access policy "Require MFA" for the
   enterprise app "DCLab <env>". Without P1: Security defaults (on by default in new tenants) **[asks: tenant-wide]**.
8. **Choosing the account** (`prompt=select_account`): DCLab does not send it yet (F6). A person signed in to
   Microsoft with another account signs out at `https://login.microsoftonline.com/logout.srf` first.

Check: open `$APP_URL`, choose "Sign in", sign in with a member of the owners group, and see the Home page as owner.

## 13. Seed

**With Entra (section 12), nothing to seed:** the first person from the owners group becomes an owner at their first
sign-in.

**With password sign-in** (the first check in section 9, or if Entra is not used), accounts are made **inside the
worker**. The worker already has the database URL and the workspace folder, so nothing is opened to the internet, no
firewall rule is needed, and the account lands in the server's own workspace by itself. This is how DCLab's first
deployment made its accounts (2026-12-07).

1. Make the first owner **[asks]**. The command connects to the running worker and asks for the password twice. It
   is typed by the person who will use the account, never an argument; nothing shows while it is typed:
   ```bash
   az containerapp exec -n "$WORKER" -g "$RG" \
     --command "python -m dclab_rnd.accounts add --username <you> --role owner"
   ```
   Success ends with `<you> is owner of workspace w…`. A password shorter than 10 characters is refused with "a
   password has at least 10 characters", and no account is made: run the command again.
2. More people the same way, with the role they need: `viewer` (looks only), `reviewer` (looks and approves),
   `data_scientist` (builds and runs; spends model money), `owner` (everything, including accounts). Once an owner can
   sign in, **Admin → Members** in the app does the same.
3. Check who exists **[read]**:
   ```bash
   az containerapp exec -n "$WORKER" -g "$RG" --command "python -m dclab_rnd.accounts list"
   ```

Notes:
- `az containerapp exec` needs a running replica. The worker always runs (min 1); the app may be scaled to zero, so
  use the worker.
- A demo account on a public address: give it `viewer`, and a password that is not easy to guess. Anyone on the
  internet can reach the sign-in page.
- **Without exec** (for example a worker that will not start): open the database firewall for your own address for a
  few minutes, run `python -m dclab_rnd.accounts add … --workspace <id>` on your computer with
  `DCLAB_DATABASE_URL` read from `$SECRETS_DIR/database-url` (`accounts workspaces` gives the id; `--workspace` is
  required, or the command makes a new workspace), then delete the firewall rule **[asks, both]**:
  `az postgres flexible-server firewall-rule create|delete -g "$RG" --name "$PG" --rule-name seed-$(date +%Y%m%d) …`.

**Your own user and the Blob container.** The apps reach the container with their identities. Your own `az login`
user has no data role on it, so `az storage blob list --auth-mode login` and a `storage migrate` from your computer
answer 403. Give yourself a role only while you need it, then take it away **[asks, both]**:

```bash
ME=$(az ad signed-in-user show --query id -o tsv)
SCOPE="$(az storage account show -n "$ST" -g "$RG" --query id -o tsv)/blobServices/default/containers/$BLOB_CONTAINER"
az role assignment create --assignee-object-id "$ME" --assignee-principal-type User \
  --role "Storage Blob Data Contributor" --scope "$SCOPE"          # wait 2–10 minutes before using it
# … the check or the migration …
az role assignment delete --assignee "$ME" --role "Storage Blob Data Contributor" --scope "$SCOPE"
```

**Moving an existing workspace** (projects made on the Mac) is not part of a first deployment. It needs
`python -m dclab_rnd.storage migrate SOURCE --to TARGET` with `DCLAB_FILES_URL=az://…` set (the files of record reach
the container) and the share mounted on this computer as TARGET (for the logs and the rest). Plan it as
its own step with the owner.

## 14. Scheduled jobs and the worker

- **The worker** is the only background process DCLab needs. It is the second Container App (9.3), always on.
  Jobs (stage runs, data pipelines, synthetic data, intern turns) wait in the PostgreSQL job table; the worker
  claims them; Stop works between steps.
- **Retention** (`DCLAB_RETENTION_RAW_DAYS`, `DCLAB_RETENTION_EVENT_DAYS`, `DCLAB_RETENTION_MODEL_TEXT_DAYS`) is off
  until set. Set them on both apps if the owner wants them.
- **Backups** need no job: Flexible Server keeps 7 days of point-in-time backups (35 in production); Neon keeps its
  own history. The share is protected by snapshots (section 16).
- **A scheduled job, if one is ever needed** (for example a nightly report), is a Container Apps job with the same
  image and secrets **[asks]**:
  ```bash
  az containerapp job create -n job-dclab-nightly-"$ENV_NAME" -g "$RG" --environment "$CAE" \
    --trigger-type Schedule --cron-expression "30 1 * * *" --replica-timeout 3600 \
    --image "$IMAGE" --registry-server "$ACR_SERVER" --registry-identity system --mi-system-assigned \
    --cpu 1.0 --memory 2.0Gi --command sh --args -c "python -m <the module>"
  ```
  It needs its own `AcrPull` role and its own secrets, as in sections 9 and 10.

## 15. Verification checklist

Tick every line before calling a deployment done:

- [ ] `bash deploy/azure/verify.sh "$APP_URL"` prints only `ok` lines.
- [ ] `/readyz` shows every check `ok` (database and files).
- [ ] `az containerapp revision list` shows one active revision per app, `Running`, with the tag in the inventory.
- [ ] `az containerapp show -n "$APP" -g "$RG" --query properties.template.containers[0].env` shows every secret as
      `secretRef`, never as `value`.
- [ ] Sign-in through Entra works for a member of the owners group; someone in no mapped group is refused.
- [ ] A small upload on Home becomes a draft, and a stage run finishes (it is the worker that runs it: check its log).
- [ ] After `az containerapp revision restart`, the uploaded file is still there (it is on the share, not the container).
- [ ] The Blob container holds the project's table: `az storage blob list --account-name "$ST" -c "$BLOB_CONTAINER" --prefix "$ENV_NAME/" --auth-mode login -o table` **[read; needs the temporary data role for your own user, section 13]**.
- [ ] The registry has no admin user: `az acr show -n "$ACR" --query adminUserEnabled` is `false`.
- [ ] The storage account has no public blob access: `az storage account show -n "$ST" --query allowBlobPublicAccess` is `false`.
- [ ] `git status` shows no `deploy-state.env`, no secrets file, no YAML from section 9.4.
- [ ] The inventory has every name and the image tag; the owner has the secrets folder.

## 16. Day 2

**Release a new version** **[asks]**: build a new tag (section 5), then update the worker first and the app second
(both run the migration under the lock; whichever starts first does it):

```bash
for name in "$WORKER" "$APP"; do az containerapp update -n "$name" -g "$RG" --image "$IMAGE" --output none; done
bash deploy/azure/verify.sh "$APP_URL"
```

Write the old tag into `PREVIOUS_IMAGE_TAG` and the new one into `IMAGE_TAG`. A running job on the worker ends
interrupted by the update and can be run again from the Compute page.

**Roll back** **[asks]**: the same command with the previous tag. A migration is not undone by a rollback: an older
image refuses to start against a newer schema (its log says so). Restore the database to before the release
(Flexible Server point-in-time restore makes a **new** server) only with the owner.

**Revisions** **[read]**: `az containerapp revision list -n "$APP" -g "$RG" -o table`. Single-revision mode (the
default) keeps one active revision; older ones stay listed and inactive.

**Change a secret** **[asks]**: `az containerapp secret set …` (as in 12.5), then restart the revision: a running
replica keeps the old value until it restarts.

**Share snapshots** (the working folder; the files of record are versioned in Blob already) **[asks]**:
`az storage share-rm snapshot --storage-account "$ST" -g "$RG" --name "$SHARE"`. Azure Backup can take them on a
schedule (it costs a little).

**Costs** (rough, per month, small use): ACR Basic about 5 USD; worker always on at 1 vCPU / 2 GiB up to about 75 USD;
app at min 0 a few USD; Flexible Server B1ms about 15–25 USD (Neon free: 0); storage and logs a few USD. The model's
spend is separate (Anthropic). Set a budget alert in Cost Management **[asks]**. To save money in staging:
`az containerapp update -n "$WORKER" -g "$RG" --min-replicas 0` stops the worker (jobs then wait) **[asks]**.

**Delete** **[asks, each one, with the owner's OK]**: an app with `az containerapp delete`; everything with
`az group delete --name "$RG"`. The second deletes the database and the share for good (soft delete keeps the share
for 14 days, not the database). Write it in the inventory's history.

## 17. Known problems

| What you see | Why | What to do |
|---|---|---|
| New revision: `unauthorized` or `manifest unknown` pulling the image | `AcrPull` not arrived yet; or the tag was never pushed; or an arm64 image | Wait 2–10 min and restart the revision; `az acr repository show-tags`; rebuild with `--platform linux/amd64` |
| App log: "DCLab cannot start: DCLAB_ALLOWED_HOSTS serves this server under other names, but without sign-in…" | `DCLAB_AUTH=none` with a host name | Set `DCLAB_AUTH=password` or `oidc` |
| App log: "the database … does not answer" | Wrong URL, no `+psycopg`, missing `sslmode=require`, firewall without Azure services, Neon pooler address | Rewrite `$SECRETS_DIR/database-url`, `az containerapp secret set`, restart |
| App log: "the database's schema is at …, this code needs …" | An older image against a newer schema (after a rollback) | Roll forward, or restore the database with the owner |
| `/readyz` 503 with the files check failed, the share mounted fine; saving a table fails with `AuthorizationPermissionMismatch` (403); a file with no local copy is "missing" | The identity's `Storage Blob Data Contributor` has not arrived, or was given on another scope (the readiness probe asks the container too) | Section 10; wait 2–10 min; restart |
| The server refuses to start: "DCLAB_FILES_URL must start with s3:// or az://" or "must look like az://account/container/prefix" | A typing mistake, or `$ST` was empty when the command ran | `az://<account>/<container>/<prefix>`, lower case |
| `/readyz` 503 with the files check failed | The share is not mounted, or mounted as root | Section 9.4; check the `uid=10001` mount options |
| Every request gets 400 "Invalid host header" | `DCLAB_ALLOWED_HOSTS` is still the placeholder, or a custom domain is not in it | Section 9.5; add every host name, comma separated |
| Sign-in: 503 "Set DCLAB_OIDC_REDIRECT…" | The proxy makes the app see `http://` (F3) | Set `DCLAB_OIDC_REDIRECT` to the `https://` callback |
| Entra: `AADSTS50011` redirect URI mismatch | The registered redirect differs from `DCLAB_OIDC_REDIRECT` | Make both exactly `https://<fqdn>/api/auth/oidc/callback` |
| Entra sign-in works but DCLab refuses the person | No mapped group in the token: groups claim off, the group not in `DCLAB_OIDC_ROLES`, or over 200 groups | Section 12 steps 2 and 4 |
| First page after a pause takes 30–60 s | The app scaled to zero (min 0) and starts again | Accept it, or `--min-replicas 1` (costs more) |
| Jobs stay queued | The worker is stopped (min 0), crashed, or on a different database | Worker logs; `--min-replicas 1`; same `database-url` secret on both apps |
| `az acr build` refused: `TasksOperationsNotAllowed` | ACR Tasks are not allowed on this subscription (free trials and some others) | Path B (build here, push); Docker Desktop must be running |
| `az containerapp env create`: `MaxNumberOfGlobalEnvironmentsInSubExceeded` | Some subscriptions allow only one Container Apps environment, and another project already has it (DCLab's first deployment, 2026-12-07) | Check first: `az containerapp env list -o table` **[read]**. Then the owner decides: free the slot, ask Azure for a higher quota, or share the environment |
| `az postgres flexible-server db create`: "the following arguments are required: --name" | Newer CLI versions renamed `--database-name` | Use `--name` (this guide does) |
| A secret change is not seen | Running replicas keep their old value | Restart the revision |

## 18. Hand-back

When a deployment is done, the person who ran it gives the owner:

1. The app's address (`APP_URL`) and the result of `verify.sh` (all `ok`).
2. `deploy/azure/deploy-state.env`, complete, with its history lines (it holds no secret).
3. Where the secrets are: `$SECRETS_DIR` on which computer, which files; the Entra client secret's expiry date.
4. The image tag running on each app, and the previous one for a rollback.
5. What was made, with the cost of each part (section 16), and what is billed always (the worker, the database).
6. What was **not** done, and why: for example the MFA policy, custom domain, budget alert, a
   moved workspace.
7. Anything temporary still open (a seed firewall rule, a temporary data role, a second client secret) — there should be none.
8. Every command marked [asks] that was run, with the owner's OK for it.
