# Colab guide: the stage 2b big training (one page)

**What it is.** One training of GLiNER2.5-Decide on our training tables, on a rented NVIDIA GPU, with the recipe the
sprint chose (Days 1–3, `EXPERIMENTS.md`). The Mac cannot do a full fine-tuning of the whole data in good time; an A100
does it in hours.

**What leaves the Mac.** Only training rows of training tables, the recipe and `colab_train.py`. No row of a
selection, dev or test table. Scores are made on the Mac only.

## Steps (about 10 minutes of your time; the run itself takes hours)

1. Claude makes the bundle: `training_records/.../stage2/exp/colab/<name>/` (`exp.py colab-bundle`).
2. Upload that whole folder to Google Drive as `MyDrive/dclab_stage2b/<name>/`.
3. Open `stage2b_colab.ipynb` in Colab (File → Upload notebook).
4. Runtime → Change runtime type → **G4** (RTX PRO 6000, 96 GB; about 10 units an hour) if it is offered, else **A100 GPU** (or L4). Google AI Pro gives 200 units a month: about 20 GPU hours.
5. In cell 2, set `BUNDLE = "<name>"`. Leave `METHOD = None` unless Claude says otherwise.
6. Run cells 1 to 5. Cell 5 is a 50-step probe: it prints `seconds_per_step`, `peak_gpu_gb` and
   `projected_hours_for_train`. If the projection is longer than your session can run, stop and tell Claude.
7. Run cells 6, 7 and 8. Keep the browser tab open. Cell 7 copies the models to Drive (`out_<method>/`, about 4 GB); cell 8 ends the runtime so units stop burning.
8. Tell Claude it finished. Claude brings the models back and scores them.

## If something goes wrong

- `SHA-256 ... is not the manifest's`: a file changed during upload. Upload the folder again.
- Out of memory: tell Claude the `peak_gpu_gb` from the probe; the fix is a smaller batch with gradient accumulation.
- `qlora needs an NVIDIA GPU`: the runtime has no GPU; change the runtime type.
- The session was cut: start again from cell 1; the bundle is still on Drive. Partial runs are not resumed.

## Why two models come back

`whole_best` is the copy with the lowest loss on dev rows; `whole_final` is the last one. Dev rows come from tables the
model trains on (lesson L20), and in a short dry run the "best" copy was the untrained one. So both come back and the
Mac's scores on unseen tables decide.
