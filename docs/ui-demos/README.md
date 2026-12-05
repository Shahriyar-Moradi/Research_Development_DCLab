# DCLab demos

## Open a demo

Open the HTML file from a local checkout in your browser. Keep each demo's files together.

| Demo | What you can explore |
|---|---|
| [Twenty DCLab practice cases](practice-cases/README.md) | Copy-ready prompts, an offline runner and optional invented input tables for business, Sales, Marketing, data science and ML. |
| [Home and Lead worked decisions](../../dclab_rnd/agentic/static/app/worked-cases.html) | Fraud detection, renewal-risk prediction, customer segmentation, retention strategy, market sizing and marketing incrementality. The reports are browsable as HTML. Use Home in the running DCLab app to continue a case with Lead. |
| [Team workspace](team-workspace/index.html) · [Delivery workspace](team-workspace/delivery.html) | Scripted team handoffs for renewal retention and food delivery. |
| [Renewal simulation](retention-simulation/index.html) · [Walkthrough](retention-simulation/walkthrough.html) | Take a capacity-limited renewal recommendation from analysis to approval. |
| [Recorded AI team cases](retention-simulation/ai-room.html) · [Live scenario lab guide](retention-simulation/GUIDE.md) | Replay renewal outreach, dinner rush ETA and a pricing experiment. The guide covers the local server for live turns. |
| [Notebook review](../copilot_demo.html) · [Pipeline redesign](../../notebook_copilot_pipeline_redesign.html) · [Studio prototype](../../research/agentic-ml-copilot/experiments/prototype_sept22/dclab_studio.html) | Earlier notebook, copilot and Studio demos. |

## React prototype exports

These are the original source files. They export an `App` component for a React project with `lucide-react` and Tailwind CSS. They load fonts from Google Fonts. Dates come from the saved files.

| Date | Original source |
|---|---|
| 2026-11-10 | [dclab_polished_ui_prototype.tsx](react-prototypes/dclab_polished_ui_prototype.tsx) |
| 2026-11-14 | [dclab_polished_ui_prototype-2.tsx](react-prototypes/dclab_polished_ui_prototype-2.tsx) |

## UI design versions

Each version of the product's UI design is kept here as a whole, standalone page. A new version is a new
folder (`v4/`, `v5/`, …); an old version is never edited, so any two can be compared side by side. A demo
changes no product code: the code follows a version only after the owner approves it.

| Version | Date | What it is | Files | Online copy | Code |
|---|---|---|---|---|---|
| v1 | 2026-10 | The first product demo, the frozen reference | [Open v1](../product-demo/index.html) (tag `demo-v1`) | — | the product before the redesign |
| v2 | 2026-11-19 | Same layout, fixed: one name per page, a one-line project bar never made up, one main button, sample marked, Home's reply box opaque | [Open v2](v2/index.html) (clickable, before/after), [review](v2/review.html) (the ten problems) | [demo](https://claude.ai/artifact/SmaSQYpaaP7YF7c2wcddsN) · [review](https://claude.ai/artifact/MDpwiCbBgE26nnZNKQyMNZ) | built on branch `ui-redesign`, commit `87b03509`, not merged |
| v3 | 2026-11-20 | Minimal and chat-first: sidebar of projects and recent chats, Library and Settings at the foot; no box above the chat; no machine facts in the top bar; a project is a page with tabs; a new Features tab | [Open v3](v3/index.html) | [demo](https://claude.ai/artifact/YBGBRV8Hp4cN8xhQw9yQSA) | not built |
| v4 | 2026-11-20 | Three looks for one screen (the chat of a project), after the owner rejected v3's cream-and-terracotta look: A Bench (light, steps as a scale on the right), B Notebook (no side panels, turns as cells, yellow marks what needs an answer), C Control room (dark, a meter of passed checks) | [Open v4](v4/index.html) | — | not built |
| v5 | 2026-11-20 | The owner rejected v4 too and gave a reference: a dashboard with a profile-topped sidebar, soft white cards, pill segmented tabs, green buttons and a grey-framed table. v5 applies that style to every page (Home, Chat, a project with Overview, Data, Features, Models and Report, Library, Settings), on a warmer background | [Open v5](v5/index.html) | — | not built |
| v6 | 2026-11-20 | v5's style kept. Chat is Home; the dashboard moved into each project (Dashboard tab); a project has five tabs (Dashboard, Workflow, Data, Models, Brief), each with a page picker for its views; the owner's example pages (More tools, Workflow agents, Project overview, Experiment results) in that style; Library hidden, not deleted; a "Where everything went" page maps every page of today's product to its new place | [Open v6](v6/index.html) | — | brought into the product in commit `9863a0b9` |

## v3 in short

- **Removed:** the Data · Plan · Run · Evidence box above the chat; `exp/churn`, `Py3.11 · DuckDB` and the search box in
  the top bar; the sidebar's group headers; the Developer / Data science switch in the sidebar.
- **Moved:** Compute & jobs → Settings → Jobs & usage. Workflow DAG, Datasets, Notebook, Leakage, Models → tabs of a
  project (the graph stays, as "Steps" on the Overview). Evidence library, Research lab, Benchmark, Policy model → one
  Library entry. Intern → "Let DCLab run it" inside the chat. Domain packs, Integrations, Admin → Settings.
- **Added:** a Features tab (each feature, how it is made, from which columns, known in time or not, kept or dropped
  and why, its importance, and the recipes compared); a Claude-style chat (centred column, solid composer at the
  bottom, questions answered by a click, the problem card in a side panel).
- **Numbers** in v3 are examples shaped like the Telco churn project, not measured results.

## Adding a version

1. Copy the last version's folder to the next number and change the copy.
2. Put the version and date in the page (v3: the "What changed" button, bottom right).
3. Add a row to the table above: what changed, and where the code stands.
