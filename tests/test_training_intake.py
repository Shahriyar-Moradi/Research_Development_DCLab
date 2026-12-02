"""Training Round 1, T2: bringing the drive's data back (dclab_rnd.training.intake), on a fake drive."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("DCLAB_NO_LIVE_MODELS", "1")

from dclab_rnd.store.layout import Layout  # noqa: E402
from dclab_rnd.training import intake  # noqa: E402

SNAP = "20261101T000000Z"


def make_tar(path: Path, files: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))


def snapshot_files(manifest_sha: dict[str, str] | None = None) -> dict[str, bytes]:
    a = b'{"request": 1}\n'
    b = b'{"decision": "x"}\n'
    files = {f"{SNAP}/live_tests/live_tests/runa/workspace/model_requests.jsonl": a,
             f"{SNAP}/live_tests/live_tests/runb/workspace/ledger/decisions/2026/11/01.jsonl": b,
             f"{SNAP}/lake_bronze/answers/x.jsonl": b"lake\n"}
    hashes = {"live_tests/live_tests/runa/workspace/model_requests.jsonl": hashlib.sha256(a).hexdigest(),
              "live_tests/live_tests/runb/workspace/ledger/decisions/2026/11/01.jsonl": hashlib.sha256(b).hexdigest()}
    hashes.update(manifest_sha or {})
    files[f"{SNAP}/MANIFEST.json"] = json.dumps({"files": [{"path": k, "sha256": v} for k, v in hashes.items()]}).encode()
    return files


class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.drive = root / "ADATA"
        self.layout = Layout(root / "store")
        raw = self.layout.tier("raw") / "model_requests"
        raw.mkdir(parents=True)
        entries = [{"workspace": "live_tests__runa__workspace", "source": "model_requests.jsonl",
                    "whole_sha256": hashlib.sha256(b'{"request": 1}\n').hexdigest(), "bytes": 15},
                   {"workspace": "dev", "source": "ledger/decisions/2026/10/01.jsonl"},
                   {"workspace": "dev", "source": "experience/2026/10/01.jsonl"}]
        (raw / "index.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
        make_tar(self.drive / "dclab_training_records" / "training_snapshot_20261101.tar", snapshot_files())
        make_tar(self.drive / "dclab_offload" / "live_tests_old.tar",
                 {"agent_runs/live_tests/runc/experience/2026/10/02.jsonl": b'{"event": 1}\n',
                  "agent_runs/live_tests/runc/notes.txt": b"not a record the store reads\n",
                  "agent_runs/live_tests/scripted.json": b"{}\n"})
        self.mac_runs = root / "mac_agent_runs"

    def tearDown(self):
        self.tmp.cleanup()

    def test_paths_map_to_the_workspace_the_store_names(self):
        self.assertEqual(intake.agent_runs_path("agent_runs/live_tests/x/ledger/a.jsonl"), "live_tests/x/ledger/a.jsonl")
        self.assertEqual(intake.agent_runs_path(f"{SNAP}/live_tests/live_tests/x/a"), "live_tests/x/a")
        self.assertIsNone(intake.agent_runs_path(f"{SNAP}/decision_sets/generated_v1/a"))
        self.assertEqual(intake.store_name("live_tests/runa/workspace"), "live_tests__runa__workspace")
        self.assertEqual(intake.store_name(""), "dev")
        roots = intake.workspace_roots(["a/ledger/x", "a/b/experience/y", "c/z"])
        self.assertEqual(roots, {"a", "a/b"})
        self.assertEqual(intake.owner_of("a/b/experience/y", roots), "a/b")  # the nested workspace owns its files

    def test_the_plan_names_what_is_in_the_store_what_is_new_and_what_is_never_staged(self):
        doc = intake.plan(self.drive, self.layout)
        by = {t["tar"]: t for t in doc["tars"]}
        snap = by["training_snapshot_20261101.tar"]
        self.assertEqual(snap["state"], "partly")
        self.assertEqual(snap["to_stage"], ["live_tests/runb/workspace"])
        self.assertEqual(snap["workspaces"]["live_tests__runa__workspace"], {"in_store": 1})
        self.assertIn("lake_bronze", snap["outside"])
        old = by["live_tests_old.tar"]
        self.assertEqual((old["state"], old["to_stage"]), ("new", ["live_tests/runc"]))
        self.assertEqual(old["workspaces"]["live_tests__runc"]["not_read_by_the_store"], 1)

    def test_the_drives_appledouble_files_are_never_read_as_tars(self):
        # the drive is exFAT: macOS writes a 4 KB "._<name>" beside every file; the first intake on the M1 Max crashed on them
        (self.drive / "dclab_training_records" / "._training_snapshot_20261101.tar").write_bytes(b"\x00\x05\x16\x07" + b"\x00" * 4092)
        names = [p.name for p in intake.tars(self.drive)]
        self.assertNotIn("._training_snapshot_20261101.tar", names)
        self.assertIn("training_snapshot_20261101.tar", names)
        intake.plan(self.drive, self.layout)  # reads every header without an error

    def test_an_unmounted_drive_is_said_plainly(self):
        doc = intake.plan(Path(self.tmp.name) / "nowhere", self.layout)
        self.assertFalse(doc["mounted"])
        self.assertIn("plug it in", doc["note"])

    def test_staging_writes_only_the_wanted_workspaces_each_checked(self):
        stage = Path(self.tmp.name) / "stage"
        done = intake.stage_tar(self.drive / "dclab_training_records" / "training_snapshot_20261101.tar", ["live_tests/runb/workspace"], stage)
        self.assertEqual(done["checked_by_manifest"], 1)
        files = sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file())
        self.assertEqual(files, ["agent_runs/live_tests/runb/workspace/ledger/decisions/2026/11/01.jsonl"])

    def test_a_file_that_differs_from_its_manifest_stops_the_stage(self):
        bad = self.drive / "dclab_training_records" / "training_snapshot_20261102.tar"
        make_tar(bad, snapshot_files({"live_tests/live_tests/runb/workspace/ledger/decisions/2026/11/01.jsonl": "0" * 64}))
        with self.assertRaises(intake.StageError):
            intake.stage_tar(bad, ["live_tests/runb/workspace"], Path(self.tmp.name) / "stage")

    def test_run_stages_then_runs_the_store_over_the_stage_then_the_other_sources(self):
        calls: list[list[str]] = []
        report = intake.run(self.drive, self.layout, yes=True, mac=Path(self.tmp.name), runner=lambda a, log: calls.append(a) or 0,
                            min_free_gb=0.0, mac_runs=self.mac_runs)
        self.assertTrue(all(s["ok"] for s in report["steps"]), report["steps"])
        store_runs = [c for c in calls if c[1:4] == ["-m", "dclab_rnd.store", "run"]]
        stage = Path(self.tmp.name) / "training_records" / intake.STAGE_NAME  # on the Mac by default: the drive is only read
        self.assertEqual(store_runs[0][-2:], ["--agent-runs", str(stage / "agent_runs")])
        self.assertEqual(calls[-1][-2:], ["dclab_rnd.training", "check"])
        self.assertTrue((stage / "agent_runs" / "live_tests" / "runc" / "experience").is_dir())
        self.assertFalse((self.drive / intake.STAGE_NAME).exists())

    def test_a_stage_folder_on_the_mac_takes_the_files_and_the_drive_gets_nothing(self):
        calls: list[list[str]] = []
        stage = Path(self.tmp.name) / "mac_stage"
        report = intake.run(self.drive, self.layout, yes=True, mac=Path(self.tmp.name), runner=lambda a, log: calls.append(a) or 0,
                            min_free_gb=0.0, mac_runs=self.mac_runs, stage_dir=stage)
        self.assertTrue(all(s["ok"] for s in report["steps"]), report["steps"])
        store_runs = [c for c in calls if c[1:4] == ["-m", "dclab_rnd.store", "run"]]
        self.assertEqual(store_runs[0][-2:], ["--agent-runs", str(stage / "agent_runs")])
        self.assertTrue((stage / "agent_runs" / "live_tests" / "runc" / "experience").is_dir())
        self.assertFalse((self.drive / intake.STAGE_NAME).exists())

    def test_without_yes_nothing_is_staged(self):
        report = intake.run(self.drive, self.layout, yes=False, runner=lambda a, log: self.fail("ran"))
        self.assertEqual(report["steps"], [])
        self.assertFalse((self.drive / intake.STAGE_NAME).exists())

    def test_a_full_disk_stops_before_the_store_runs(self):
        calls: list[list[str]] = []
        with mock.patch.object(intake, "free_gb", side_effect=lambda p: 50.0 if "ADATA" in str(p) else 1.0):
            report = intake.run(self.drive, self.layout, yes=True, mac=Path(self.tmp.name), runner=lambda a, log: calls.append(a) or 0,
                                mac_runs=self.mac_runs)
        self.assertFalse(report["steps"][-1]["ok"])
        self.assertIn("GB free", report["steps"][-1]["why"])
        self.assertEqual(calls, [])

    def test_a_file_that_grew_after_the_store_kept_it_is_staged_again(self):
        raw = self.layout.tier("raw") / "model_requests" / "index.jsonl"
        with raw.open("a", encoding="utf-8") as fh:  # the store kept an earlier, shorter version of runb's ledger file
            fh.write(json.dumps({"workspace": "live_tests__runb__workspace", "source": "ledger/decisions/2026/11/01.jsonl",
                                 "whole_sha256": "1" * 64, "bytes": 5}) + "\n")
        snap = {t["tar"]: t for t in intake.plan(self.drive, self.layout)["tars"]}["training_snapshot_20261101.tar"]
        self.assertEqual(snap["to_stage"], ["live_tests/runb/workspace"])

    def test_the_drives_scripted_marks_come_back_so_written_people_never_count_as_humans(self):
        intake.run(self.drive, self.layout, yes=True, mac=Path(self.tmp.name), runner=lambda a, log: 0, min_free_gb=0.0, mac_runs=self.mac_runs)
        self.assertTrue((self.mac_runs / "live_tests" / "scripted.json").is_file())
        from dclab_rnd.store.keepers import workspaces
        self.assertTrue(workspaces.scripted(self.mac_runs / "live_tests" / "runc", self.mac_runs))

    def test_once_the_store_has_the_files_a_second_plan_stages_nothing(self):
        raw = self.layout.tier("raw") / "model_requests" / "index.jsonl"
        with raw.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"workspace": "live_tests__runb__workspace", "source": "ledger/decisions/2026/11/01.jsonl",
                                 "whole_sha256": hashlib.sha256(b'{"decision": "x"}\n').hexdigest()}) + "\n")
            fh.write(json.dumps({"workspace": "live_tests__runc", "source": "experience/2026/10/02.jsonl", "bytes": 13}) + "\n")
        doc = intake.plan(self.drive, self.layout)
        self.assertEqual(doc["to_stage"], [])
        self.assertTrue(all(t["state"] == "in the store" for t in doc["tars"]))


if __name__ == "__main__":
    unittest.main()
