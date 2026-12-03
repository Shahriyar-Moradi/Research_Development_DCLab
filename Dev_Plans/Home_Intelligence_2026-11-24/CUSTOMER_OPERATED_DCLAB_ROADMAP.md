# Operating DCLab on the customer's own systems

**Implementation roadmap and customer acceptance guide · 4 December 2026 · Proposed**

The deliverable is a DCLab installation that a data scientist can run on one workstation and an ML engineering team can operate inside its own infrastructure. A customer must be able to install, use Home, delegate through Lead, run data services, build its own model, inspect every destination, stop processing and recover its work without contacting DCLab. The test of delivery is whether the customer can perform these operations with its own credentials and evidence.

The [enterprise delivery design](PRIVATE_ENTERPRISE_DELIVERY.md) compares industry offerings and defines the deployment boundary. This roadmap specifies the operator experience, implementation order and acceptance procedure. Its controls apply to every future agent, model, connector and service before it joins the private edition. The steps below describe work to build and qualify.

## 1. Agree on the installation the customer will own

| Customer | Deliver this profile | Customer controls and first proof |
|---|---|---|
| Individual data scientist | Single-user installer, loopback-only UI and API, local file store, local inference and optional trainer. Supply an offline Python client and an example notebook. | The scientist selects an encrypted workspace outside synced folders, chooses a local checkpoint, disconnects the workstation, starts from empty runtime caches and completes a synthetic case. Local model and hardware compatibility must be demonstrated for each supported profile. |
| ML engineering team | Internal service endpoint, separate job workers, private model and package registry, project identities, internal audit and backup destinations. | An engineer imports a release and runs a training job. A colleague with access to a different project cannot list, read, query or restore its outputs. |
| Enterprise platform team | Dedicated on-premises cluster or approved customer cloud account, private ingress, customer identity provider, keys, internal mirrors and customer security monitoring. | Platform staff operate it without a vendor identity. Security observes the boundary and can disable connectors, jobs and model serving independently. The customer records any cloud services, accounts, regions and administrators inside its chosen boundary. |

Ship three independently installable capabilities: local model serving, Home and Lead with their data and agent services, and the private training kit. Publish a versioned compatibility table for each supported combination of hardware, operating system, runtime and model. A workstation with insufficient memory should receive a preflight estimate and a supported smaller profile or an option to move the job to the customer's internal worker.

## 2. Put the controls in the customer's hands

| Control | Responsible person | Observable behavior |
|---|---|---|
| Installation and upgrades | Customer operator | Verify signatures against a separately trusted key, inspect dependency inventory, model licenses, permission changes and destination changes, then import a pinned release. Preserve a rollback version and a tested database recovery point. |
| Identities and projects | Customer administrator | Create, scope, revoke and inspect user and service identities. Bind each tool invocation to the requesting user, project and authorized operation. The Lead can delegate a subset of that authority. Revocation reaches queued and running work at its next access check. |
| Data and evidence | Data owner | Grant named views or files, select local retention and approved fields, inspect lineage and revoke access. Apply project scope to search, vector retrieval, downloads and backups as well as to raw tables. |
| Model use and promotion | ML engineer and designated model owner | Register a compatible base, set compute limits, compare runs, approve a version and threshold, revert to an earlier version, or stop serving. An agent can propose promotion. Only the assigned customer role can activate it. |
| Network and secrets | Security or workstation owner | Default-deny outbound connections outside the agreed boundary, including DNS and proxy paths. Allow named internal dependencies. Keep keys in the customer's secret store, with scoped identities and rotation. A customer-administered firewall or isolated network enforces the boundary independently of DCLab settings. |
| Support and incident handling | Customer operator | Inspect logs locally, revoke credentials, cancel work and preserve audit evidence. Default support uses synthetic reproductions. The customer previews any optional diagnostic export, chooses its destination and records who released it. Vendor access is absent in the reference installation. |

Provide a local administration view showing the effective policy, allowed destinations, active jobs, mounted sources, model versions, grants, retention settings and last restore test. Include a downloadable local inventory so security can compare the declared settings to network and storage observations. A single-user installation can assign the management roles to one person. In a company, separate platform administration, data grants and model promotion.

## 3. Follow one request from Home to a company-owned GLiNER model

1. **Import.** The customer verifies the release and model provenance on an import machine. Stage the images, tokenizer, exact base revision, libraries, training recipe, synthetic fixture and reference outputs in its own registry or offline directory. The package includes architecture-specific dependencies and all assets required for a cold start. The runtime can start without license callbacks or registry credentials for internet services.
2. **Open a project.** In Home, the scientist selects an authorized local churn dataset, identifies the customer entity and defines the label, prediction moment and operating capacity. The data service issues a project-scoped dataset reference. Home and Lead store the request and permitted decision evidence locally.
3. **Delegate.** Lead sends the business agent the target definition and sends the data agent the authorized dataset reference. The data scientist receives the resulting schema, feature availability and split proposal. The ML worker receives the approved training view. The coding agent gets a short-lived workspace with only the files needed for its job. Every handoff has a local identity, artifact reference, scope, expiry and audit receipt. A denied read is visible to the user.
4. **Train.** First run the pinned GLiNER decision classifier unchanged. Then train a customer-specific adapter and compare it with the base and an XGBoost baseline using identical eligible rows and splits. For a predictive churn claim, require features observable at the cutoff, a defined forecast horizon and mature outcomes. A snapshot without dates supports a retrospective benchmark. Keep preprocessing, model selection, calibration and threshold selection inside the development partition. Open the held-out partition once after the candidate and rule are frozen.
5. **Accept or decline.** Set a business gate before scoring, such as minimum precision at the team's contact capacity and minimum recall. Record positive class, threshold, confusion counts, precision, recall, support and uncertainty for each arm. If the candidate fails, retain the approved serving model. The customer can still inspect the failed run. Use the existing [GLiNER time-feature experiment](../../research/tabular-classification/experiments/gliner_time_ablation/README.md) as a starting recipe. Its development results do not qualify a customer's model.
6. **Serve and learn.** Publish the approved version to the internal registry. Home and internal applications call its private endpoint. Store predictions, later outcomes and overrides locally. Link each prediction to a model version and the data available at that moment. Customer labels, conversations and adapters remain inside the installation, including during maintenance. Enabling local training does not grant DCLab permission to use these records.

The training kit should include a guided synthetic lab, a worked notebook, a dataset contract template, expected intermediate outputs, a troubleshooting guide that works offline and a model card template. The acceptance exercise ends when a customer engineer can repeat it with a second authorized dataset using only the delivered materials.

## 4. Track every place a copy can exist

| Material | Permitted location and access | Lifecycle proof |
|---|---|---|
| Tables, labels, features and split manifests | Customer project storage and job-specific temporary volumes. Connectors use scoped read credentials. | Inventory the original and derived copies. Close job grants and clear scratch space after success, failure or cancellation. |
| Chats, agent handoffs, tools, traces and errors | Customer-local evidence and audit stores. Default to scoped references and operational metadata. Enable permitted full-content capture under the customer's project policy. | Exercise an exception containing a synthetic marker. Verify the permitted evidence, redacted logs, local retention and absence from support exports. |
| Models, adapters, embeddings, checkpoints and optimizer state | Customer registry, temporary trainer volume and customer backup. Treat learned artifacts as sensitive. | Record dataset lineage and access. On removal of source data, identify affected versions and have the model owner quarantine, retrain or retire them as required. |
| Metrics, backups and customer diagnostics | Explicitly named internal stores. Customer controls encryption keys, read access, regions and backup lifetime. | Restore to a second authorized host, replay deletion records, verify access scopes and prove the old version can be retired. Cover snapshots, replicas and queued exports. |

Separate two failures when reporting results. A privacy incident means information crossed an unauthorized boundary or became visible to an unauthorized principal. Prediction leakage means a training or evaluation example contained information unavailable at prediction time. A release needs independent evidence for both.

## 5. Deliver in phases

| Order | Owner and work | Exit evidence |
|---|---|---|
| 1. Define the boundary | Platform and customer security map users, stores, credentials, internal endpoints, device sync, DNS, backup, support and update channels. Inventory the existing [gateway](../../dclab_rnd/models/gateway.py), [consent and export rules](../../dclab_rnd/consent.py), [observer](BACKGROUND_OBSERVER_AND_DECISION_ARCHIVE.md) and [cloud templates](../../deploy/README.md). | Approved boundary diagram and destination list. Each data class has an owner, purpose, location and deletion path. |
| 2. Build the single-user release | Release engineer packages a signed offline model and client, synthetic fixture, operator instructions and preflight checks. | A scientist installs on a clean machine, predicts, restarts and reproduces the reference result while disconnected. Missing files and altered signatures give actionable local errors. |
| 3. Deliver Home, Lead and data services | Agent and platform engineers bind the gateway, workers, connectors, execution sandbox and observer to local infrastructure. Disable external fallbacks, analytics and research sharing. | Complete a Home request, reject an out-of-scope tool action and inspect its local receipt. Pause and resume workers while offline. |
| 4. Deliver the training kit | ML engineer ships the GLiNER lab, evaluation harness and promotion workflow. | Customer trains a model, reviews its precision and recall, signs off or rejects it, serves the approved version and rolls back. No model download or upload is needed during the exercise. |
| 5. Qualify enterprise operation | Customer platform team tests private ingress, SSO, separate identities, storage permissions, limits, backups and updates. | Security and ML owners independently sign the customer-run acceptance record below. Customer keeps the evidence. |
| 6. Admit future services | Each feature owner supplies a manifest covering reads, writes, runtime identity, network, dependencies, capture, retention, deletion, failure and recovery. Review the manifest for every version that changes a permission or destination. | An unregistered feature stays disabled. A new tool, hosted teacher, retriever or agent enters the private catalog only after passing the affected offline, isolation and recovery cases. |

## 6. Customer-run acceptance and recurring operations

Use invented records with distinct markers in a row, chat, job error and model artifact name. Customer security owns the observation point and captures both successful connections and blocked attempts. Establish visibility with a harmless synthetic probe to a customer-controlled sink, then restore the deny policy before the product run. Include the user's browser and notebook kernel, child processes, scheduled jobs, cloud storage policies and the backup agent.

| Exercise | Pass condition |
|---|---|
| Cold install and normal use | No successful unapproved transfers and no unexplained outside connection attempts. With internet unavailable, sign in locally or through the internal identity provider, complete a Home workflow, train and serve. Missing local assets fail locally. |
| Access and revocation | A second project cannot discover or retrieve the first project's data, model, chat or embeddings. Revoke an active connector grant and verify that subsequent reads and queued retries are denied. |
| Failure and recovery | Induce an internal model outage and restart the observer. No cloud fallback or delayed upload occurs, including after reconnecting the customer network. Inspect DNS, firewall and application evidence together. |
| Data lifecycle | Cancel a training job. Confirm scratch cleanup and retained audit metadata. Restore a backup, enforce deletion records and demonstrate the disposition of affected model versions. |
| Support and updates | Inspect a candidate support bundle locally. Confirm the synthetic sensitive markers are absent. Reject an unsigned update and an unapproved permission expansion. Restore the prior service and compatible schema after a failed upgrade. |
| Handover | Customer records release digests, hardware, topology, allowed destinations, cases, observations, gaps, named approvers and date in its own evidence store. Release-blocking findings get a fix and a customer-run retest. |

After acceptance, the operator reviews access and failed transfers on the customer's schedule. Repeat affected tests after dependency, destination, infrastructure or permission changes. During a suspected disclosure, the customer can pause jobs and serving, isolate the deployment, rotate credentials, preserve evidence, identify affected data and restore from a known release. On termination, the customer exports its own permitted assets, retires endpoints, revokes identities and verifies expiry or destruction of remaining copies according to its retention policy.

## Additional implementation references

For an enterprise cluster, Red Hat documents mirroring images and model assets into the disconnected environment before serving. Include accelerator operators and platform dependencies in DCLab's release inventory when the selected platform requires them. [Red Hat disconnected model serving](https://docs.redhat.com/en/documentation/red_hat_ai_inference/3.5/html/deploy_the_standalone_red_hat_ai_inference_container_in_a_disconnected_environment/inference-serving-the-model-disconnected-environment_disconnected-deploy)

For a workstation or training worker using Transformers, Hugging Face documents preloading model files and enabling offline or local-only loading. Pair this application setting with the customer's network policy and a clean-cache acceptance test covering the whole workflow. [Hugging Face offline installation](https://huggingface.co/docs/transformers/installation)
