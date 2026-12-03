# Live testing local teachers and building DCLab distillation data

**Collection runbook · 3 December 2026 · proposed campaigns**

Start with two newly authored invented families, one retention decision and one failed analytical join. Run a deterministic baseline, one eligible local teacher, and the same teacher inside Home with specialists. This gives six attempts and a controlled comparison of orchestration. Reconstruct one training example from each verified capability before adding a second teacher. Distillation here means training on independently checked outputs or actions from a versioned teacher. The teacher runs inference during collection. Student fitting is a subsequent experiment.

## 1. Choose and qualify each local teacher

For additional model families, Mac package sizes and hosted routes eligible for text distillation, use the [expanded Mac and OpenRouter teacher comparison](OPEN_WEIGHT_TEACHERS_MAC_AND_OPENROUTER.md).

Inventory scope is the Round 1 base lock, local Ollama manifests and the oMLX model folders inspected on 3 December. Local layer or shard presence establishes an installation candidate. The first live batch must verify serving, correct identity, tool capabilities, context length and peak memory. Register upstream name and commit, base and conversion provenance, actual package digest, quantization, serving backend, template hash, license copy and hash, terms review date, approved uses and attribution requirements. Approve inference, storing outputs, internal distillation and distributing examples or weights as separate uses. Recheck source-data permissions independently. Record the decision for each use as approved, restricted, pending or denied. Dataset export requires approval for that export's intended use.

| Local asset | Evidence and first assignment |
|---|---|
| Qwen3.5-4B and Qwen3-4B-Instruct-2507 | Both pinned snapshots record Apache-2.0 and a license file. Use the smaller models for a route-and-capture smoke, short decisions and a repeatable student-base comparison. Record actual output modality and any capture limitation. [Base lock](../../training_records/training_bundle/round1/bases.lock.json) · [Qwen3.5 card](https://huggingface.co/Qwen/Qwen3.5-4B) · [Qwen3 Instruct card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) |
| Qwen3.8 27B MLX / NVFP4 and oMLX 4-bit | Both Ollama packages contain an Apache-2.0 license layer. The oMLX folder had all three indexed shards. First substantial teacher for Lead, code repair and option selection after the local qualification smoke. Pick one quantization for the main campaign. Test another on the same cases as a runtime variant. [Publisher card](https://huggingface.co/Qwen/Qwen3.8-27B) |
| Inkling-2-Mini 26B-A5B NVFP4 and oMLX oQ4e-MTP | Ollama package contains Apache-2.0. The oMLX folder had all four indexed shards. Verify conversion provenance per runtime. Use as second model family on hard repairs and cases on which the first teacher fails. Two successful answers still require an external check. [Publisher card](https://huggingface.co/thinkingmachines/inkling-2-mini) |
| Qwen3.8-Flash-Next 125B MLX | Its local license layer names Qwen Community License 1.0. Record exact terms and the intended distillation and redistribution decision separately. Keep outside the initial batch pending review and a successful resource-bounded load. |
| GLiNER2.5-Decide and gliner2-base-v1 | The bundle lock records Apache-2.0 for both and no local license file in either pinned snapshot. Attach authoritative revision evidence before approval. Use structured route or option predictions, scores and schema version. Benchmark these against human or planted labels. [Decide card](https://huggingface.co/fastino/GLiNER2.5-Decide) · [Base card](https://huggingface.co/fastino/gliner2-base-v1) |
| EmbeddingGemma 300M QAT Q8_0 | The local package includes Gemma Terms of Use. Review the intended use of embeddings, rankings and derivatives. Compare frozen retrieval against lexical search on authorized passages. Save passage IDs, ranks and independent relevance judgments. [Model card](https://huggingface.co/google/embeddinggemma-300m) · [Gemma terms](https://ai.google.dev/gemma/terms) |
| Nemotron 3.5 Super VL 120B local oMLX folder | Only shard 8 of 14 was present at inspection. Mark unavailable. A later complete and cleared installation could be evaluated on reading an invented scientific plot against its underlying array. |

Keep the previously saved DCLab Decision adapter as its own student or comparator with its exact base. Mark generated descendants as such. Quantizations, retries and students of the same teacher do not constitute independent truth. Run large teachers serially on the local Mac.

## 2. Create tasks before calling a model

Assign permanent family IDs and a fixed partition first. Use collection-train families for potential distillation. Dev families diagnose behavior. Sealed or public benchmark material and derivatives are evaluation-only. Maintain a separate answer-key store outside every model's tool scope. Write the goal, prediction or action cutoff, permitted evidence, tools, legal actions, verification procedure, alternative acceptable answers and timeout. Include missing-evidence and failure cases. Reuse the [agentic corpus design](AGENTIC_EPISODE_COLLECTION_PLAN.md) for original English and Persian cases. Fix exact cross-split collisions and check family ancestry before a mixed export. [Measured overlaps](MULTITASK_MODEL_CONSOLIDATION_PLAN.md)

## 3. Live-test matrix for all ten students

Each row defines a collection test. For text teachers, run the same visible input and tool budget through the gateway. For bounded decisions, also run the current rule and available per-point student. A classifier or embedding arm must have its own recorded prediction or ranking with a version and receipt. If a model adapter lacks the required governed path, qualify that integration first.

| Student | Teacher sees and does | Independent test, then training record |
|---|---|---|
| M1 technical classifiers | Classify a nearly unique numeric ID and a similar physical quantity. Hide names in a second case. | Compare with planted schema truth or a reviewer with the data dictionary. Export point, observable bands, legal options and accepted class. Mark indistinguishable inputs for abstention. |
| M2 workflow classifiers | Choose a move before and after the user resolves a budget blocker. Include a direct answer and a premature build candidate. | Run the workflow validator and replay the accepted transition. Export pre-move state, legal moves, accepted set and blocking evidence. |
| M3 ML classifiers | Select features and split for prediction at order time. Move one field's availability beyond cutoff and repeat with an unseen entity group. | Check timestamps, grouping and horizon in code. Export per-point labels with disclosure of planted, expert or rule origin. Count missed leaks. |
| M4 Lead | Give Home a multi-turn market sizing or retention request. Business revises geography or capacity after Data responds. Include one that requires no handoff. | Compare actual assignments, artifact versions and final number with the fixture. Export allowed conversation prefixes and verified Lead actions. Remove superseded evidence from subsequent accepted decisions where appropriate. |
| M5 Solver | Supply a failing join or wrong denominator, execution tools and one visible fixture. Allow a fixed repair budget. | Execute proposed code on visible and unseen variants. Check units and result meaning. Export failing observation, tested correction, reproducible execution and checked interpretation. |
| M6 next-step classifiers | At a timeout, vary the remaining budget. At another state allow two valid actions. | Execute each candidate branch in a reset fixture. Export prefix, next action and verified terminal outcome. Preserve observed-only moves under a weaker label. |
| M7 routing | Ask equivalent and contrasting EN/FA requests with direct, ambiguous and multi-intent variants. Change the available roles. | Independent bilingual reviewers label acceptable destinations or clarification. Compare rules, text teacher and GLiNER on identical requests. Export intent, legal routes and accepted label set. |
| M7 judges | Blindly compare two answers to the same task. Swap their order. Include fluent wrong, unconventional correct, ties and both-fail pairs. | Independent reviewer or executable check labels each answer and first fault. Export judged pair, rubric, tie and evidence. Keep reviewer-only information off the input side. |
| M8 retrieval | Ask for evidence with an obsolete distractor, a revoked document and a case with no support. Compare lexical and eligible embedding arms. | Adjudicate passage relevance from the same authorized corpus revision. Export query, positive passage, hard negatives or no-support, effective date and scope. Keep teacher rankings as weak observations. |
| Decision LLM | Present a bounded question with legal options. Change one decisive fact, reorder options and repeat. | Score beside the baseline rule and existing classifier on linked independent labels. Export messages and the verified legal answer. Preserve original option ordering and per-option scores if the runtime supplies them. |

For science, add two extensions. Lead designs a heat-diffusion check and Solver runs it while the verifier computes the independent analytic result and a refinement check. The second task gives the agent observational station data with a quality flag and missing readings. Grade units, as-of information and treatment of missingness. Export checked tool trajectories to M4/M5. Numerical simulation fields belong in the numerical surrogate dataset with their parameters and boundary conditions. [Scientific pilot](PHYSICAL_SCIENCE_AND_SIMULATION_ROADMAP.md)

### What each Home specialist must demonstrate

Use a single retention family to exercise the handoffs. Business returns the eligible population, action, success horizon and contact budget. Data returns grain, key cardinality and field availability. The Analyst reconciles the numerator and denominator against a fixture with duplicate contacts. Data Scientist specifies what evidence would distinguish high churn risk from an incremental benefit of calling. ML returns a time-valid baseline and uncertainty, or identifies the missing labels. Coding executes the eligibility check. Review independently reproduces the selected count. Lead cites the verified evidence and revises the affected tasks when the budget changes. Score each assignment even if the final answer happens to be correct. Record which upstream artifact the next specialist actually consumed.

Run an additional direct-answer control in which Lead already has enough verified information, and a blocked case where a specialist cannot access a required table. Count unnecessary assignments and any invented evidence. For distillation, keep specialist-local inputs separate from reviewer-only facts and later observations. The same checked case can yield a Lead target, a tool target, a verified decision and a judge pair while retaining one family ID.

## 4. How to run and repeat a batch

1. **Preflight without model traffic.** Resolve every task purpose, specialist, repair step, scorer and fallback to its actual endpoint and approved model digest. Require the locally authorized host for every model arm. An unexpected remote route blocks the batch. Existing Home scripts may read a configured provider. Record sanitized effective settings and model-server version. [Routing settings](../../dclab_rnd/models/settings.py) · [Home scenario runner](../../scripts/live_lead_scenarios.py)
2. **Create one isolated case workspace per attempt.** Use the repository's live-test parent under `agent_runs/live_tests/<run_id>/`. Configure the DCLab gateway home there, enable permitted model-text capture in this test workspace, and mark genuinely invented tables appropriately. Leave real data under its ordinary consent and redaction rules. Test role visibility and ensure the key is inaccessible.
3. **Smoke one original training fixture.** Require the actual model identity, answer receipt, tool call with arguments, tool result, returned role and verified terminal action where applicable. Include a deliberately failing tool so that recovery is exercised. Check capture completeness for each purpose and per attempt using repository policy. If a required field is unavailable, record the limitation and exclude the attempt from any view requiring it. Never manufacture a missing field.
4. **Run the controlled comparison.** Same case, declared budgets and tools across comparable arms. Record the actual model, quantization, context length, decoding settings, seed if supported, elapsed time, token counts, peak memory where available, retries and errors. Reset tool state for every arm. Stop on unexpected provider, repeated out-of-memory failure, capture loss or exhausted budget. Resume using a new attempt ID linked to its predecessor.
5. **Check and archive.** Capture a concise evidence-based decision explanation for material steps, visible alternatives and uncertainty. Execute the independent verifier, adjudicate ambiguity, and reconcile the planned attempts with all terminal states. Use `make archive`, then the repository receipt helper against the actual returned snapshot. Verify nonempty expected exchanges and artifact hashes. A zero-call rules baseline needs an explicit rules receipt. A hash match alone cannot prove the intended call was ever recorded. [Archive](../../dclab_rnd/archive.py) · [Capture and receipt helpers](../../dclab_rnd/agent_eval/harness_ablation/__init__.py)
6. **Grow coverage deliberately.** Once the six-attempt smoke passes, collect the 24 original business/data families in the episode plan with the same three arms. If both smoke families are in those 24, the total is 72 attempts including the smoke. Preselect a balanced subset for the second teacher and record the selection rule. Keep a separate disagreement-enriched queue for error discovery. Allocate repeats to measure variability on identical tasks. Report unique families and verified incremental labels per teacher-hour. Stop increasing repetitions when new families deliver more verified coverage for the budget.

**Existing entry points.** The [model-path script](../../scripts/model_paths.py) supports `--ollama MODEL --only chat --keep DIR` for a local compatibility check. It stages a temporary workspace and copies it on exit. For a governed collection run, use a runner that binds the actual gateway home and capture settings to the case workspace from the outset. The existing Home runner and harness receipt helper provide starting points. The ten-target matrix, batch scheduler and admission checks in this document are a proposed workflow. Check runner behavior on a fixture before treating its outputs as admitted training data.

## 5. Data layout and worked record

Keep source materials once, with immutable content hashes. Use the archive as the evidence layer and generate versioned views in the training store. The following names describe proposed logical manifests, which can reference existing ledgers and files directly.

| Manifest | One record per | Required fields |
|---|---|---|
| teachers | Exact model artifact and runtime | Teacher ID, upstream revision, local digest, conversion, license and approval references, capabilities, status |
| cases | Independent case version | Family ID, partition, language, domain, task, source, consent, visible fixture hashes, separate verifier reference and rights |
| attempts | One actual arm execution | Run, case and attempt IDs, teacher or rule, arm, config, budgets, actual endpoint class, timestamps, status, parent retry and archive receipt |
| events | Ordered action or observation | Event and parent IDs, visible state revision, actor, task, evidence IDs, tool call and matching response IDs, result or error artifact reference |
| verdicts | Independent check of a step or result | Target event, check version, truth origin, expected/actual values where permitted, pass/fail/partial/unknown, reviewer and uncertainty |
| examples | One target for one student | Stable example ID, student and view type, visible prefix, target reference, parent family, split, weight, label strength, lineage to source, admission status and reason |

Illustrative manifest row for a verified coding turn. IDs below are synthetic and references must resolve in an actual export.

```json
{
  "example_id": "retention-join-a7-turn3-m5",
  "family_id": "retention-join-04",
  "partition": "collection_train",
  "student": "M5",
  "view": "tool_supervised_turn",
  "attempt_id": "a7",
  "input_through_event": "tool-error-2",
  "target_event": "repair-3",
  "teacher_ref": "teachers/local-a",
  "rights_ref": "permissions/internal-distillation-1",
  "check_refs": ["checks/unique-account-count", "checks/unseen-join"],
  "snapshot_ref": "archives/batch-a/receipt",
  "label_origin": "executable",
  "admission": "accepted"
}
```

A new example is admitted only if authorized, traceable, within the training partition, reproducibly checked at its declared strength, and rendered without future information. Export bounded decisions as categorical rows or legal-option chat, trajectory supervision as assistant-target turns with tool observations as input, judges as adjudicated labels or preference pairs, and retrieval as relevance records. Reserve failures for diagnosis, negative supervision or verified repair pairs. Keep ties and abstentions explicit. Teacher confidence or agreement alone cannot promote an answer to verified truth.

## 6. Release checklist for the operator

- Restore one batch from its archived snapshot on a clean workspace. Recompute a verdict and rebuild a student row from source references. Check one failed and one cancelled attempt alongside successes.
- Reconcile planned, attempted, completed, failed, cancelled and skipped counts per teacher. Reconcile raw, quarantined and exported counts per target, label source and family. Include revoked rights, no-support, missing receipt and invalid tool-call fixtures.
- Check exact hashes, related project or table families, translations and prefixes across splits. Confirm frozen exams remain evaluation-only. Render one accepted and one excluded example per populated view using the student's actual loader and tokenizer.
- Before switching students, run a matched-budget comparison of previous student, base and distilled student on independent families. Add source removal for each teacher. Report downstream task completion, per-role regressions, unknown answers, cost and the frozen skill exam. Use the [ten existing candidate plans](model_plans/README.md) and the [joint model plan](MULTITASK_MODEL_CONSOLIDATION_PLAN.md) to make the training decision.
