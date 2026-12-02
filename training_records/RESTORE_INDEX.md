# DCLab: everything moved to the ADATA drive, and how to bring it back

Start here. Written 2026-11-20. The same file is on the drive as `/Volumes/ADATA PRO/DCLAB_RESTORE_INDEX.md` and on the
Mac as `training_records/RESTORE_INDEX.md`. Plug in the drive (it mounts as `ADATA PRO`), open a terminal in the
repository folder, and run the command of the row you need. Nothing here is ever deleted from the drive.

Every item was copied, checked file by file against the Mac copy, indexed on both sides and read back before the Mac copy
was removed. A restore test on 2026-11-20 (snapshot `20261112T162722Z`) brought back 136 of 136 files with matching
SHA-256.

## 0. 2026-12-02: everything is back on the Mac; the drive is the backup

The owner asked to bring every DCLab record back and keep the drive only as a backup. `scripts/restore_from_adata.py`
copied 54 jobs (1,173,257 files, 123.8 GB) without changing the drive: every snapshot tar and the disk image into
`training_records/snapshots/`; the moved record folders to their places in `agent_runs/` and `research/`; the older
backups (store 11-03, agent_runs and research 11-03, database 10-16, the `DCLab/` copy, the 10-22 zips) into
`training_records/restored_from_adata/` so they never mix with newer files. Every tar's SHA-256 matched its
`.verify.json`; every snapshot was checked against its `MANIFEST.json` (only `.DS_Store` files differ). Report:
`training_records/RESTORE_FROM_ADATA_20261202.json`. Still only on the drive: Docker's disk and the unused Ollama models
(sections 3 and 4). The commands below still work if the Mac copy is ever lost.

## 1. Training snapshots (`make archive`), 54 of them, and one incomplete one

- Detailed list, one row per snapshot with its file and its check: `training_records/snapshots/SNAPSHOT_LOCATIONS.md`
  (Mac) and `/Volumes/ADATA PRO/dclab_training_records/SNAPSHOT_LOCATIONS.md` (drive).
- On the Mac: none (2026-11-30). The newest, `20261123T235058Z`, was checked again against its tar
  `training_snapshot_20261123.tar` (30,073 files, 0 missing, 0 different, tar SHA-256 unchanged) and removed from the Mac
  at the owner's request. The next `make archive` copies every file (about 3.8 GB) because no earlier snapshot is left
  to link to. Bring it back:

      tar -xf "/Volumes/ADATA PRO/dclab_training_records/training_snapshot_20261123.tar" -C training_records/snapshots
- 2026-11-24: 4 more copied with `scripts/offload_snapshots.py --keep-hours 0 --remove` (`20261122T214946Z`,
  `20261122T215704Z`, `20261122T215912Z`, and the newest `20261123T235058Z` copied only), and `20261122T100106Z` checked
  again: every file checked, 0 missing, 0 different; 4 removed from the Mac. A first run was cut off by a session end
  during the last check; the second run re-checked every tar from the start.
- 2026-11-24: the incomplete snapshot `20261119T115941Z` (an archive stopped on 2026-11-19 when the disk was full; it has
  no `MANIFEST.json`, so the script skips it) was moved by hand:
  `training_snapshot_20261119T115941Z_incomplete.tar` (2.84 GB), every one of its 24,927 files compared with the Mac
  copy by SHA-256 (0 missing, 0 different; the check is in the `.verify.json` beside the tar), then removed from the
  Mac. Its content is also in the later snapshots. Bring it back:

      tar -xf "/Volumes/ADATA PRO/dclab_training_records/training_snapshot_20261119T115941Z_incomplete.tar" -C training_records/snapshots

- 2026-11-22: 8 more moved with `scripts/offload_snapshots.py --keep-hours 0 --remove` (`20261119T180610Z`,
  `20261121T070440Z`, `20261121T132438Z`, `20261121T135516Z`, `20261121T165647Z`, `20261122T004727Z`,
  `20261122T055222Z`, and `20261122T100106Z` copied only): every file checked, 0 missing, 0 different; 7 removed from the
  Mac (free space 2.6 GB to 10 GB).
- Bring one back (the tar named in its row; a snapshot of a day with several has its time in the name):

      tar -xf "/Volumes/ADATA PRO/dclab_training_records/training_snapshot_<YYYYMMDD or YYYYMMDDTHHMMSSZ>.tar" -C training_records/snapshots

- The seven oldest (2026-10-17 to 2026-10-18) are in a disk image:

      hdiutil attach -readonly "/Volumes/ADATA PRO/DCLab/dclab_snapshots.sparsebundle"
      cp -R "/Volumes/<mounted name>/snapshots/<snapshot>" training_records/snapshots/

- Check a restore: each snapshot's `MANIFEST.json` lists every file with its SHA-256; `<tar>.verify.json` beside each tar
  is the check made when it was moved.

## 2. Finished record folders (`scripts/offload_folders.py`), in `/Volumes/ADATA PRO/dclab_offload/`

| What | Size | Bring back (in the repository folder) |
|---|---|---|
| Old live tests and journey plays (2026-10-23 to 10-29) | 0.8 GB | `tar -xf "/Volumes/ADATA PRO/dclab_offload/agent_runs_old_records_20261102.tar" -C .` |
| Experiments: twin, e2e, fraud decisions, bake-off | 1.2 GB | `tar -xf "/Volumes/ADATA PRO/dclab_offload/agent_runs_experiments_20261103.tar" -C .` |
| The training store as of 2026-11-03 | 5.1 GB | `tar -xf "/Volumes/ADATA PRO/dclab_offload/store_backup_20261103.tar" -C .` |
| Finished campaigns: search v2-v3, time decisions v1-v4 | 0.8 GB | `tar -xf "/Volumes/ADATA PRO/dclab_offload/finished_campaigns_20261103.tar" -C .` |
| Backup of `agent_runs` and `research` (2026-11-03) | 3.9 GB | `tar -xf "/Volumes/ADATA PRO/dclab_offload/agent_runs_research_backup_20261103.tar" -C .` |
| Old database backup (2026-10-16) | 0.1 GB | `tar -xf "/Volumes/ADATA PRO/dclab_offload/old_db_backup_20261016.tar" -C .` |
| Raw development transcripts (to 2026-11-04) | 1.8 GB | `tar -xf "/Volumes/ADATA PRO/dclab_offload/dev_trajectories_raw_20261104.tar" -C .` |
| Live-test records, 171 folders dated 2026-10-21 to 2026-11-19 (moved 2026-11-28; 18,057 files checked, 0 missing, 0 different; also inside snapshot `20261123T235058Z`) | 1.2 GB | `tar -xf "/Volumes/ADATA PRO/dclab_offload/live_tests_20261021-20261119.tar" -C .` |

Details and checks: `dclab_offload/OFFLOAD_INDEX.md` on the drive, `agent_runs/OFFLOAD_INDEX.md` on the Mac; each tar's
`<name>.verify.json` beside it.

## 3. Local AI models (Ollama), in `/Volumes/ADATA PRO/dclab_offload/`

| What | Size | Bring back |
|---|---|---|
| `bge-m3:567m`, `qwen3-embedding:0.6b` (lost the memory-embedding bake-off) | 1.8 GB | `tar -xf "/Volumes/ADATA PRO/dclab_offload/ollama_unused_models_20261103.tar" -C /tmp && cp -n /tmp/ollama_models/blobs/* ~/.ollama/models/blobs/ && cp -Rn /tmp/ollama_models/manifests/ ~/.ollama/models/manifests/` (or `ollama pull` each) |
| `qwen3.5:4b` (partial: blobs verified, two manifests not) and its 16k Modelfile | 4.0 GB | easiest: `ollama pull qwen3.5:4b`, then `ollama create qwen3.5:4b-16k -f "/Volumes/ADATA PRO/dclab_offload/ollama_qwen35_4b-16k.Modelfile"` |

Details: `dclab_offload/OLLAMA_OFFLOAD_INDEX.json`.

## 4. Docker Desktop's disk (2026-11-04)

`/Volumes/ADATA PRO/dclab_offload/docker_disk_20261104.raw.gz` (2.8 GB; its SHA-256 was checked). Docker Desktop starts
with an empty disk without it. To bring it back: quit Docker Desktop, then

    gunzip -c "/Volumes/ADATA PRO/dclab_offload/docker_disk_20261104.raw.gz" > ~/Library/Containers/com.docker.docker/Data/vms/0/data/Docker.raw

## 5. Older copies (before the indexed moves)

- `/Volumes/ADATA PRO/DCLab/`: a copy of `training_records/` (store, datasets, test runs, logs) and the disk image of
  the seven oldest snapshots (section 1). Copy back what you need with `cp -R`.
- `/Volumes/ADATA PRO/dclab_data_22OCT/`: zips of `agent_runs`, `lake` and `research` as of 2026-10-22. Bring back:
  `unzip "/Volumes/ADATA PRO/dclab_data_22OCT/<name>.zip" -d /tmp/restore` and copy what you need.
- `/Volumes/ADATA PRO/DCLab_backup_2026-10-22/`: empty.

## When something new moves

Snapshots: `python scripts/offload_snapshots.py --keep-hours 0 --remove` (copies, verifies, indexes, reads back, then
removes; never the newest). Folders: `python scripts/offload_folders.py NAME FOLDER... --remove`. Then add a line here.
