"""Training Round 1 (2026-12-01): everything a training run needs before it starts, and the records it leaves.

- ``inventory``: every row's source class, licence, allowed use and weight (``dclab_core.rights``);
- ``check``: the one check before any training (rights, contamination, splits, near duplicates, quality, a verdict per set);
- ``recipes``: one recipe per model type (data, base model at a revision, settings, machine, evaluation);
- ``gate``: ``training_gate_v1``, pinned before any run;
- ``bundle``: the self-contained folder the M1 Max trains from (data, repository, environment, scripts, runbook);
- ``runs``: a training run's record, collected back from the bundle.

``python -m dclab_rnd.training inventory|check|recipes|gate|bundle|collect|dryrun``; the guide is
``docs/guides/TRAINING_RUNBOOK.md``.
"""
