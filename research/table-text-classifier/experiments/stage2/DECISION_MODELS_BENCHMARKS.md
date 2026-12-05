# Open decision models: published benchmark results (web research, 2026-12-05)

Collected by a research agent from papers, model cards and leaderboards; not re-checked number by number. **[P]** =
the authors' own number (paper, model card, README); **[T]** = a third party. "Vendor" = measured on the maker's own
benchmark. Our own measurements on our 55 selection tables are in `EXPERIMENTS.md` (experiments Z and Z-FT).

## What AnyJev and Kev are

Both are open copies of **Jev**, a closed hosted decision model (TypeSafe AI): it writes no text and returns a typed
answer (yes/no, a choice, a score) with a probability.

- **AnyJev** (`nokia-applied-research/AnyJev`, Apache-2.0, pre-alpha 0.3.0): a method, not a small model. It reads an
  open language model's next-token probabilities for each option, once per order of the options, with a correction from
  the batch. No training. Its own trained "Tacit" checkpoints are 1.7B to 31B.
- **Kev** (`jaredpalmer/kev-*`, Apache-2.0): LoRA rank 16 plus a pointer head on Qwen3.5 bases: 0.8B, 4B, 9B, 27B.

## Results

| Model | Size | Task | Benchmark | Metric | Score | Source |
|---|---|---|---|---|---|---|
| Kev-0.8B | 0.8B | typed decisions | breadth-v1, 14 held-out sets | chance-corrected index | 23.3 (Jev 54.0) [P] | huggingface.co/jaredpalmer/kev-0.8b |
| Kev-0.8B | 0.8B | typed decisions | breadth-v1 test | accuracy | 0.586 (Jev 0.757) [P] | same |
| Kev-27B | 27B | typed decisions | breadth-v1 | index | 52.3 [P] | github.com/jaredpalmer/kev |
| AnyJev L0 on Qwen3-8B | 8B | 20-way choice | BANKING77 subset | accuracy | 0.803 (raw 0.747) [P] | pypi.org/project/anyjev |
| AnyJev L0 on Qwen3-8B | 8B | yes/no | 500 headlines | accuracy | 68.6 % (Jev 80.2 %) [T] | betterstack.com |
| GLiNER2.5-Decide | 340M | operational decisions | fast-decisions (vendor) | exact match | 60.2 % [P] | huggingface.co/fastino/gliner2.5-decide |
| GLiNER2.5-Decide | 340M | judge decisions | safeagents-judge-bench (public) | AUROC | 0.52 [P] | same card |
| GLiNER2 | 205M | zero-shot classification | 7 sets | accuracy | 0.72 (GPT-4o 0.84) [P] | arxiv.org/abs/2507.18546 |
| GLiClass-large-v3 | 439M | zero-shot classification | 14 sets | F1 | 0.719 [P] | huggingface.co/knowledgator/gliclass-modern-large-v3.0 |
| DeBERTa-v3-large-zeroshot-v2.0 | 0.4B | NLI classification | 28 tasks | f1_macro | 0.673 zero-shot, 0.846 with up to 500 a class [P] | huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v2.0 |
| bart-large-mnli | 0.4B | NLI classification | same 28 tasks | f1_macro | 0.497 [T] | same card |
| SetFit-RoBERTa | 355M | few-shot classification | RAFT | score | 71.3 (GPT-3 62.7) [P, blog] | huggingface.co/blog/setfit |
| Arch-Router | 1.5B | routing | 4 relabelled sets | accuracy | 93.17 (Claude 3.7 Sonnet 92.79) [P] | arxiv.org/abs/2506.16655 |
| TabPFN-2.5 | — | tables | TabArena | win rate vs XGBoost | 100 % small, 87 % large [P]; non-commercial weights | arxiv.org/abs/2511.08667 |
| TabPFN v2 | — | tables | 18 large sets | average rank | 3.97 (CatBoost 1.89) [T] | arxiv.org/abs/2502.17361 |
| TabICL | — | tables | TALENT, 200 sets | relative | on par with TabPFN v2 [P] | arxiv.org/abs/2502.05564 |
| TabLLM (T0) | 11B | few-shot rows | Income, 4 shots | AUC | 0.84 (XGBoost 0.50) [P] | arxiv.org/abs/2210.10723 |
| TabuLa-8B | 8B | few-shot rows | 329 sets | accuracy gap | +5 to 15 points [P], disputed [T] | arxiv.org/abs/2406.12031, arxiv.org/abs/2602.04031 |

## What it means for us

1. AnyJev and Kev answer typed questions about text, not table rows. Their fair test is DCLab's decision sets; on our
   tables they show only a starting point.
2. Small Jev copies are weak: Kev-0.8B scores less than half of Jev's index. Quality starts at 4B.
3. GLiNER2.5-Decide's lead is on its maker's benchmark only; its one public result is near chance.
4. A few hundred labels matter more than the model: DeBERTa goes 0.67 to 0.85 with them.
5. On small tables, tabular foundation models (TabPFN, TabICL) and trees win; text models help only below about 16
   labelled rows, and those gains are disputed.
6. No public benchmark compares GLiNER2.5-Decide, Kev and AnyJev head to head; our own sets could.

## Not found or not verified

TabArena Elo values; the TALENT rank table; the full Decision Index table; what "JevK5", "SemIf" and "Laya Router"
on the Fastino card are; GLiNER multitask numbers; several licences.
