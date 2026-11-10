#!/usr/bin/env python3
"""S5-19 S19-9 phase 2: synthetic checks of stage5_s5_19_s19_9_phase2_extract.py and stage5_s5_19_s19_9_phase2_check.py
(report 284.4). Standard library only.

Synthetic run directories in a temporary directory are written in the form of the training entry after phase 1 and
the resume to epoch 20 (run.json; ledger a001 + a002 with run_complete; manifests 1..20 chained; checkpoints, metrics,
fixed-epoch evaluations, provisional-best evaluations pruned under retention records; pointers; aux_best.json). The
extract runs on them as a separate process. The phase-2 checks run IN THIS PROCESS on the loaded checker module, with
its accepted phase-1 hashes replaced by the synthetic ones (test side only: the checker itself has no such option);
phase1_baseline is also run, unchanged, on the real accepted phase-1 session when the test runs from Stage5/.
No real private record, no Stage5 code, no GPU.

    cd Stage5 && python3 -I ../docs/stage5/s5-19/stage5_s5_19_s19_9_phase2_check_test.py; echo "exit=$?"
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXTRACT1 = HERE / "stage5_s5_19_s19_9_extract.py"
EXTRACT2 = HERE / "stage5_s5_19_s19_9_phase2_extract.py"
_spec = importlib.util.spec_from_file_location("p2check", HERE / "stage5_s5_19_s19_9_phase2_check.py")
chk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chk)

INIT = "55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b"
E4_RECORD = "d818730bd3f0b47050214baf657f0abed7f0449260414246d4e67e2748e70622"
E4_FP = "e7ea4b9f5d058f86539e86f7ec398df726d89a50a8c2291282514a2da8eea1b9"
APPROVED = hashlib.sha256(b"approved pins").hexdigest()
HEAD1, HEAD2 = "c" * 40, "e" * 40
FIXED = (5, 10, 20)
# an AP sequence with best updates at 1, 2, 3 (pruned by 4? no: 4 lower), 6 (prunes 3), 10 (fixed), 13 (keeps 6's prune)
APS = [0.30, 0.35, 0.40, 0.38, 0.39, 0.45, 0.44, 0.43, 0.42, 0.50, 0.49, 0.48, 0.55, 0.54, 0.53, 0.52, 0.51, 0.50,
       0.49, 0.48]
LEAK_PATH = "/mnt/data/3d_projects/pseudo3d_dataset/leak_video.h5"
RESULTS: list[tuple[str, bool, object]] = []


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case(name: str, good: bool, detail: object = None) -> None:
    RESULTS.append((name, bool(good), None if good else detail))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def utc(minutes: int) -> str:
    return f"2026-11-11T{minutes // 60:02d}:{minutes % 60:02d}:00+00:00"


RES = {"rss_bytes": 3_000_000_000, "rss_high_water_bytes": 3_400_000_000, "ram_total_bytes": 67_000_000_000,
       "ram_available_bytes": 56_000_000_000, "disk_free_bytes": 4_700_000_000_000, "disk_total_bytes": 5_900_000_000_000,
       "gpu_peak_reserved_bytes": 7_100_000_000, "gpu_peak_allocated_bytes": 5_400_000_000,
       "gpu_free_bytes": 25_000_000_000, "gpu_total_bytes": 33_600_000_000}


def write_evaluation(run: Path, e: int, *, preset: str, attempt: str, ckpt_sha: str, defect: str | None = None) -> dict:
    """An evaluation directory as stage5/s519/records.write_evaluation_directory writes it (synthetic contents), or one
    that breaks the evaluation contract in the named way while staying consistent with its own hashes. Returns
    {path relative to the run: SHA-256} of every file written."""
    fixed = e in FIXED
    label = f"{preset}_s042_e{e:02d}" + ("" if fixed else "_best")
    directory = run / "epochs" / f"epoch_{e:04d}" / "evaluation"
    splits = ["train_sanity", "validation"] if fixed and defect != "no_sanity" else ["validation"]
    collection = "validation+train_sanity" if len(splits) == 2 else "validation"
    counts = {"validation": 18, "train_sanity": 3}
    predictions, videos = {}, {}
    for split in splits:
        n = counts[split] - (1 if defect == "validation_short" and split == "validation" else 0)
        for i in range(n):
            out = directory / "predictions" / split / f"{split}_{i:02d}.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(f"{split} {i} {e}".encode() * 40)
            predictions[str(out.relative_to(directory))] = sha(out)
        videos[split] = {"listed": counts[split], "predicted": n, "empty": 0, "empty_video_names": []}
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "summary.json", {"checkpoint_epoch": e, "s519": {"label": label, "collection": collection,
                                                                             "preset": preset, "run_seed": 42}})
    (directory / "h5_metrics.csv").write_text("checkpoint,split\n" + "x,validation\n" * 18)
    if defect != "no_window_metrics":
        (directory / "window_metrics.csv").write_text("checkpoint,split,window_id\n" + "x,validation,0\n" * 20)
    artifacts = {n: sha(directory / n) for n in ("summary.json", "h5_metrics.csv", "window_metrics.csv")
                 if (directory / n).is_file()}
    ids = [f"id{i:02d}" for i in range(sum(counts[sp] for sp in splits))]
    write_json(directory / "artifact_coverage_DO_NOT_SHARE.json",
               {"schema": "coverage", "entries": [{"artifact_name": n, "sha256": d, "video_identities": ids}
                                                  for n, d in artifacts.items()]})
    record = {"schema": "stage5_s5_19_evaluation_provenance_v1", "producer": "train_stage5_s5_19",
              "generation": "training_retained", "label": label if defect != "other_label" else f"C2-4_s042_e{e:02d}",
              "videos": videos, "collection": collection,
              "checkpoint": {"epoch": e - 1 if defect == "other_epoch" else e,
                             "sha256": "0" * 64 if defect == "other_checkpoint" else ckpt_sha, "file_name": "checkpoint.pt"},
              "run": {"logical_run_id": f"s519_{preset}_seed42", "attempt_id": attempt, "preset": preset,
                      "run_seed": 42, "active_sha256": "a" * 64, "training_contract_sha256": "b" * 64},
              "split_manifest": "s5_16_bprime", "split_manifest_sha256": "d" * 64,
              "roles": {"train_core": {"identity_sha256": "1" * 64},
                        "validation": {"identity_sha256": "2" * 64, "n_videos": 18},
                        "train_sanity": ({"list_file_sha256": "3" * 64, "identity_set_fingerprint": "4" * 64,
                                          "n_videos": 3} if "train_sanity" in splits else None)},
              "window": {"size": 16, "stride": 8, "include_tail": True}, "aggregation": "mean",
              "artifacts_sha256": artifacts, "predictions_sha256": predictions,
              "coverage_sha256": sha(directory / "artifact_coverage_DO_NOT_SHARE.json"), "git": {"head": HEAD2}}
    write_json(directory / "evaluation_provenance.json", record)
    return {str(p.relative_to(run)): sha(p) for p in sorted(directory.rglob("*")) if p.is_file()}


def build(root: Path, preset: str = "C0", aps=APS, *, stop_after: int = 20, prune: bool = True,
          defects: dict | None = None) -> Path:
    """The run after phase 1 (stop_after=1) or after phase 2 (stop_after=20), as the training entry writes it.
    `defects` = {epoch: kind} writes that epoch's evaluation broken in that way (consistent with its manifest)."""
    run_id = f"s519_{preset}_seed42"
    run = root / run_id
    ident = {"active_sha256": "a" * 64, "training_contract_sha256": "b" * 64, "split_manifest_sha256": "d" * 64}
    write_json(run / "run.json", {"schema": "s519-run-v1", "logical_run_id": run_id, "preset": preset, "run_seed": 42,
                                  **ident, "settings": {"output_dir": str(root.resolve()), "verbosity": "normal"},
                                  "base": {"init_artifact": {"artifact_sha256": INIT}}, "created_utc": utc(0)})
    events = [{"utc": utc(0), "event": "attempt_start", "attempt_id": "a001", "mode": "new", "next_epoch": 1,
               "stop_after_epoch": 1, "resumed_from_epoch": None, "active_sha256": "a" * 64,
               "training_contract_sha256": "b" * 64, "changed_settings": {},
               "startup": {"main_entry_to_attempt_start_seconds": 1.6},
               "input_check": {"record_sha256": E4_RECORD, "input_content_fingerprint": E4_FP,
                               "pins_sha256": APPROVED, "recompute_seconds": 0.36},
               "git": {"head": HEAD1, "dirty": False}}]
    previous, running, best_epoch = None, None, None
    retention = []
    for e in range(1, stop_after + 1):
        if e == 2:
            events.append({"utc": utc(30), "event": "attempt_end", "attempt_id": "a001",
                           "status": "stopped_at_epoch_boundary", "last_complete_epoch": 1,
                           "process_memory": {"rss_high_water_bytes": 3_400_000_000}})
            events.append({**events[0], "utc": utc(60), "attempt_id": "a002", "mode": "resume", "next_epoch": 2,
                           "stop_after_epoch": 20, "resumed_from_epoch": 1, "git": {"head": HEAD2, "dirty": False}})
        attempt = "a001" if e == 1 else "a002"
        ap = aps[e - 1]
        update = ap is not None and (running is None or ap > running)
        ep = run / "epochs" / f"epoch_{e:04d}"
        ep.mkdir(parents=True)
        (ep / "checkpoint.pt").write_bytes(f"checkpoint {e} ".encode() * 500)
        write_json(ep / "metrics.json", {"epoch": e, "validation": {"ap": ap}})
        permanent = {f"epochs/epoch_{e:04d}/checkpoint.pt": sha(ep / "checkpoint.pt"),
                     f"epochs/epoch_{e:04d}/metrics.json": sha(ep / "metrics.json")}
        prunable, evaluation = {}, None
        if e in FIXED or update:
            files = write_evaluation(run, e, preset=preset, attempt=attempt,
                                     ckpt_sha=permanent[f"epochs/epoch_{e:04d}/checkpoint.pt"],
                                     defect=(defects or {}).get(e))
            (permanent if e in FIXED else prunable).update(files)
            evaluation = {"label": f"{preset}_s042_e{e:02d}", "collection": "complete",
                          "retained_as": "fixed_epoch" if e in FIXED else "provisional_best",
                          "directory": f"epochs/epoch_{e:04d}/evaluation"}
        listed = {**permanent, **prunable}
        manifest = {"schema": "s519-epoch-manifest-v1", "epoch": e, "attempt_id": attempt, "logical_run_id": run_id,
                    "preset": preset, "run_seed": 42, **ident, "previous_manifest_sha256": previous,
                    "checkpoint": {"path": f"epochs/epoch_{e:04d}/checkpoint.pt",
                                   "sha256": permanent[f"epochs/epoch_{e:04d}/checkpoint.pt"]},
                    "files": {"permanent": permanent, "prunable": prunable},
                    "file_bytes": {k: (run / k).stat().st_size for k in listed}, "evaluation": evaluation,
                    "validation_ap": ap, "best_update": update, "created_utc": utc(e)}
        mpath = run / "manifests" / f"epoch_{e:04d}_complete.json"
        write_json(mpath, manifest)
        msha = sha(mpath)
        write_json(run / "pointers" / "latest.json", {"epoch": e, "manifest_sha256": msha})
        if update:
            write_json(run / "pointers" / "best.json", {"epoch": e, "ap": ap, "manifest_sha256": msha,
                                                        "evaluation_label": f"{preset}_s042_e{e:02d}_best"})
            if prune and best_epoch is not None and best_epoch not in FIXED:
                old = json.loads((run / "manifests" / f"epoch_{best_epoch:04d}_complete.json").read_text())
                if old["files"]["prunable"]:
                    retention.append({"utc": utc(60 + e), "attempt_id": attempt, "epoch": best_epoch,
                                      "reason": "superseded_provisional_best", "superseded_by_epoch": e,
                                      "superseded_by_manifest_sha256": msha, "files": old["files"]["prunable"]})
                    shutil.rmtree(run / "epochs" / f"epoch_{best_epoch:04d}" / "evaluation")
            running, best_epoch = ap, e
        events.append({"utc": utc(60 + 30 * e), "event": "epoch_complete", "attempt_id": attempt, "epoch": e,
                       "manifest_sha256": msha, "validation_ap": ap, "new_best": update,
                       "seconds": {"train": 1440.0, "validation": 110.0 + (20.0 if e in FIXED else 0.0), "save": 3.0,
                                   "epoch_total": 1555.0 + (20.0 if e in FIXED else 0.0)},
                       "resources": dict(RES), "disk_need": {"remaining_bytes": 400_000_000 - e},
                       "resource_stops": []})
        previous = msha
    if stop_after == 1:
        events.append({"utc": utc(30), "event": "attempt_end", "attempt_id": "a001",
                       "status": "stopped_at_epoch_boundary", "last_complete_epoch": 1,
                       "process_memory": {"rss_high_water_bytes": 3_400_000_000}})
    else:
        pick = max(range(20), key=lambda i: (aps[i], -i)) + 1
        alias = pick in FIXED
        manifest_sha = sha(run / "manifests" / f"epoch_{pick:04d}_complete.json")
        write_json(run / "aux_best.json", {"status": "selected", "epoch": pick, "ap": aps[pick - 1],
                                           "manifest_sha256": manifest_sha, "label": f"{preset}_s042_e{pick:02d}_best",
                                           "alias_of_fixed_epoch": alias,
                                           "evaluation_label": f"{preset}_s042_e{pick:02d}" + ("" if alias else "_best")})
        events.append({"utc": utc(60 + 30 * 20 + 1), "event": "run_complete", "attempt_id": "a002",
                       "aux_best_sha256": sha(run / "aux_best.json"), "aux_status": "selected", "repaired_pointers": []})
        events.append({"utc": utc(60 + 30 * 20 + 2), "event": "attempt_end", "attempt_id": "a002", "status": "completed",
                       "last_complete_epoch": 20, "process_memory": {"rss_high_water_bytes": 3_500_000_000}})
    (run / "ledger.jsonl").write_text("".join(json.dumps(ev) + "\n" for ev in events))
    if retention:
        (run / "retention.jsonl").write_text("".join(json.dumps(r) + "\n" for r in retention))
    return run


def ledger(run: Path) -> list[dict]:
    return [json.loads(l) for l in (run / "ledger.jsonl").read_text().splitlines() if l.strip()]


def set_ledger(run: Path, events: list[dict]) -> None:
    (run / "ledger.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def run_extract(script: Path, root: Path, preset: str = "C0") -> tuple[int, str]:
    done = subprocess.run([sys.executable, "-I", str(script), "--run-root", str(root), "--preset", preset, "--seed", "42"],
                          capture_output=True, text=True, check=False)
    return done.returncode, done.stdout + done.stderr


def call(fn, **kw) -> dict:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            result = fn(argparse.Namespace(**kw))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            result = {"problems": [f"exception:{type(exc).__name__}"]}
    result["ok"] = not result["problems"]
    return result


def no_leak(text: str) -> bool:
    return "/" not in text and "0.55" not in text and "validation_ap" not in text and '"ap"' not in text \
        and "leak_video" not in text


class World:
    """A phase-1 session (synthetic, under the accepted name) and the run root, with the checker's accepted phase-1
    hashes replaced by those of the synthetic session (in this process only)."""

    def __init__(self, base: Path, preset: str = "C0", aps=APS, prune: bool = True, defects: dict | None = None) -> None:
        self.base, self.preset = base, preset
        p1root = base / "phase1_root"
        build(p1root, preset, aps, stop_after=1)
        self.session = base / chk.PHASE1_SESSION
        self.session.mkdir()
        rc, out = run_extract(EXTRACT1, p1root, preset)
        (self.session / f"run_{preset}.json").write_text(out)
        self.root = base / "root"
        build(self.root, preset, aps, stop_after=20, prune=prune, defects=defects)
        self.saved = dict(chk.PHASE1_EXTRACTS)
        chk.PHASE1_EXTRACTS.clear()
        chk.PHASE1_EXTRACTS[preset] = sha(self.session / f"run_{preset}.json")

    def restore(self) -> None:
        chk.PHASE1_EXTRACTS.clear()
        chk.PHASE1_EXTRACTS.update(self.saved)

    def check(self, text: str, **kw) -> dict:
        path = self.base / "extract.json"
        path.write_text(text)
        return call(chk.cmd_phase2_run, extract=str(path), preset=kw.get("preset", self.preset),
                    approved=kw.get("approved", APPROVED), head=kw.get("head", HEAD2),
                    limit_seconds=kw.get("limit", 37800), session=str(self.session))


def world(fn, **kw) -> None:
    base = Path(tempfile.mkdtemp(prefix="s19_9_p2_test_"))
    w = World(base, **kw)
    try:
        fn(w)
    finally:
        w.restore()
        shutil.rmtree(base)


# ---- the complete run ----------------------------------------------------------------------------------------------


def complete(w: World) -> None:
    rc, out = run_extract(EXTRACT2, w.root)
    x = json.loads(out) if out.strip().startswith("{") else {}
    case("extract2:complete", rc == 0 and x.get("status") == "phase2_complete", out[-400:])
    case("extract2:no_ap_no_best_epoch_no_path", no_leak(out) and "best_epoch" not in out and "pruned" not in out, out[-400:])
    case("extract2:three_fixed_evaluations_verified", x.get("fixed_evaluations_verified") == 3, out[-200:])
    r = w.check(out)
    case("phase2_run:complete", r["ok"] is True, r)
    case("phase2_run:fixed_epoch_validation_reported", r.get("fixed_epoch_validation_and_sanity3_seconds") == {"5": 130.0, "10": 130.0,
                                                                                                  "20": 130.0}, r)
world(complete)


def best_at_fixed(w: World) -> None:      # the aux best at a fixed epoch (an alias), and no pruning at all
    rc, out = run_extract(EXTRACT2, w.root)
    case("phase2_run:best_at_a_fixed_epoch", rc == 0 and w.check(out)["ok"] is True, out[-300:])
world(best_at_fixed, aps=[0.1 + 0.01 * i for i in range(10)] + [0.05] * 10)


def tie(w: World) -> None:                # a tie keeps the earlier epoch
    rc, out = run_extract(EXTRACT2, w.root)
    case("phase2_run:tie_keeps_the_earlier_epoch", rc == 0 and w.check(out)["ok"] is True, out[-300:])
world(tie, aps=[0.2, 0.6, 0.3, 0.6] + [0.1] * 16)


# ---- the extract refuses ------------------------------------------------------------------------------------------


def refuse(name: str, alter, code: str, **kw) -> None:
    def body(w: World) -> None:  # kw goes to the World (aps, prune, defects)
        alter(w.root / f"s519_{w.preset}_seed42")
        rc, out = run_extract(EXTRACT2, w.root)
        x = json.loads(out) if out.strip().startswith("{") else {}
        case(f"extract2:{name}", rc == 4 and x.get("failure_code") == code and no_leak(out), out[-300:])
        case(f"phase2_run:{name}_refused", w.check(out)["ok"] is False)
    world(body, **kw)


def ev(change):
    def alter(run: Path) -> None:
        events = ledger(run)
        change(events)
        set_ledger(run, events)
    return alter


refuse("end_before_run_complete", ev(lambda e: e.__setitem__(slice(-2, None), [e[-1], e[-2]])), "ledger_order")
refuse("an_epoch_twice", ev(lambda e: e.insert(10, dict(e[10]))), "ledger_order")
refuse("a002_not_a_resume", ev(lambda e: e[3].update(mode="new")), "attempt_start_a002")
refuse("a002_resumed_from_0", ev(lambda e: e[3].update(resumed_from_epoch=0)), "attempt_start_a002")
refuse("a002_changed_settings", ev(lambda e: e[3].update(changed_settings={"verbosity": ["normal", "quiet"]})),
       "attempt_start_changed_settings")
refuse("a002_another_active_hash", ev(lambda e: e[3].update(active_sha256="f" * 64)), "attempt_start_identity")
refuse("repaired_pointer", ev(lambda e: e[-2].update(repaired_pointers=["best"])), "run_complete_record")
refuse("epoch_float", ev(lambda e: e[8].update(epoch=float(e[8]["epoch"]))), "ledger_epochs")
refuse("new_best_disagrees", ev(lambda e: e[8].update(new_best=not e[8]["new_best"])),
       "best_update_disagrees_with_the_ap_sequence")
refuse("resource_a_path", ev(lambda e: e[8]["resources"].update(disk_free_bytes=LEAK_PATH)), "epoch_resources")


def rewrite_manifest(run: Path, epoch: int, change) -> None:
    """Change one manifest and keep the ledger naming it (the chain after it then breaks, as it would)."""
    path = run / "manifests" / f"epoch_{epoch:04d}_complete.json"
    m = json.loads(path.read_text())
    change(m)
    write_json(path, m)
    events = ledger(run)
    for e in events:
        if e["event"] == "epoch_complete" and e["epoch"] == epoch:
            e["manifest_sha256"] = sha(path)
    set_ledger(run, events)


refuse("chain_broken", lambda run: rewrite_manifest(run, 7, lambda m: m.update(created_utc="x")),
       "manifest_identity_or_chain")
refuse("manifest_not_the_ledger_one", lambda run: (run / "manifests" / "epoch_0009_complete.json").write_text("{}\n"),
       "manifest_hash_differs_from_ledger")


def checkpoint_changed(run: Path) -> None:
    (run / "epochs" / "epoch_0012" / "checkpoint.pt").write_bytes(b"changed")
refuse("checkpoint_changed", checkpoint_changed, "manifest_file_differs")


def fixed_eval_missing(run: Path) -> None:
    shutil.rmtree(run / "epochs" / "epoch_0010" / "evaluation")
refuse("fixed_epoch_evaluation_missing", fixed_eval_missing, "path_missing")


def prunable_missing(run: Path) -> None:   # the current best's evaluation removed without a record
    shutil.rmtree(run / "epochs" / "epoch_0013" / "evaluation")
refuse("current_best_evaluation_missing", prunable_missing, "prunable_file_missing_without_record")


def retention_forged(run: Path) -> None:   # a pruning record of the current best
    lines = (run / "retention.jsonl").read_text().splitlines()
    rec = json.loads(lines[0])
    m13 = json.loads((run / "manifests" / "epoch_0013_complete.json").read_text())
    rec.update(epoch=13, superseded_by_epoch=14, files=m13["files"]["prunable"],
               superseded_by_manifest_sha256=sha(run / "manifests" / "epoch_0014_complete.json"))
    (run / "retention.jsonl").write_text("\n".join([*lines, json.dumps(rec)]) + "\n")
refuse("pruning_record_of_a_later_lower_ap", retention_forged, "retention_record")


def pruned_without_record(run: Path) -> None:
    (run / "retention.jsonl").unlink()
refuse("pruned_without_a_record", pruned_without_record, "prunable_file_missing_without_record")


def aux_changed(run: Path) -> None:
    aux = json.loads((run / "aux_best.json").read_text())
    aux["epoch"] = 6
    write_json(run / "aux_best.json", aux)
    events = ledger(run)
    events[-2]["aux_best_sha256"] = sha(run / "aux_best.json")
    set_ledger(run, events)
refuse("aux_best_not_the_policy_selection", aux_changed, "aux_best_not_the_policy_selection")


def aux_not_named(run: Path) -> None:
    (run / "aux_best.json").write_text((run / "aux_best.json").read_text() + " ")
refuse("aux_best_not_the_named_file", aux_not_named, "aux_best_not_the_one_run_complete_names")


def best_pointer(run: Path) -> None:
    write_json(run / "pointers" / "best.json", {"epoch": 10, "manifest_sha256": sha(run / "manifests" / "epoch_0010_complete.json")})
refuse("best_pointer_not_the_last_update", best_pointer, "pointer_best")


def incomplete_dir(run: Path) -> None:
    (run / "epochs" / "epoch_0007.incomplete_before_a002").mkdir()
refuse("an_incomplete_epoch_set_aside", incomplete_dir, "epoch_directories_not_1_to_20")


def link_out(run: Path) -> None:
    target = run / "epochs" / "epoch_0015" / "metrics.json"
    outside = run.parent / "outside.json"
    outside.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(outside)
refuse("a_listed_file_links_out", link_out, "path_outside_the_run")


# ---- report 288.2 P2-R1: an evaluation that hashes as listed but breaks the evaluation contract -----------------


def contract(name: str, epoch: int, defect: str, code: str) -> None:
    refuse(f"evaluation_{name}", lambda run: None, code, defects={epoch: defect})


contract("fixed_epoch_without_sanity", 10, "no_sanity", "evaluation_label_or_collection")
contract("validation_one_video_short", 5, "validation_short", "evaluation_videos")
contract("another_epoch", 20, "other_epoch", "evaluation_checkpoint")
contract("another_checkpoint", 10, "other_checkpoint", "evaluation_checkpoint")
contract("an_artifact_missing", 5, "no_window_metrics", "evaluation_artifacts")
contract("another_label", 20, "other_label", "evaluation_label_or_collection")
contract("kept_best_another_checkpoint", 13, "other_checkpoint", "evaluation_checkpoint")


def extra_eval_file(run: Path) -> None:   # a file in the evaluation directory that the manifest does not list
    (run / "epochs" / "epoch_0010" / "evaluation" / "notes.txt").write_text("x")
refuse("evaluation_an_unlisted_file", extra_eval_file, "evaluation_files_not_the_manifest_ones")


# ---- reported, then refused by phase2_run --------------------------------------------------------------------------


def report(name: str, alter, status: str, must: str) -> None:
    def body(w: World) -> None:
        alter(w.root / f"s519_{w.preset}_seed42")
        rc, out = run_extract(EXTRACT2, w.root)
        x = json.loads(out) if rc == 0 else {}
        r = w.check(out)
        case(f"extract2:{name}", rc == 0 and x.get("status") == status and no_leak(out), out[-300:])
        case(f"phase2_run:{name}", r["ok"] is False and any(must in p for p in r["problems"]), r)
    world(body)


def stops_at_20(run: Path) -> None:   # report 284.4: the last epoch may end with resource_stops and exit 0
    events = ledger(run)
    events[-3]["resource_stops"] = ["resource_disk_low"]
    set_ledger(run, events)
report("resource_stops_at_epoch_20", stops_at_20, "phase2_complete", "epoch_20:resource_stops")


def held(run: Path) -> None:          # held for resources after epoch 12: no run_complete
    events = ledger(run)
    keep = events[:4 + 11]
    keep.append({"utc": utc(500), "event": "attempt_end", "attempt_id": "a002", "status": "held_for_resources",
                 "last_complete_epoch": 12, "reasons": ["resource_ram_low"]})
    set_ledger(run, keep)
report("held_for_resources", held, "phase2_not_completed", "not_complete:phase2_not_completed")


def third_attempt(run: Path) -> None:
    events = ledger(run)
    set_ledger(run, [*events, {**events[3], "attempt_id": "a003"}])
report("a_third_attempt", third_attempt, "not_two_attempts", "not_complete:not_two_attempts")


def phase2_alter(name: str, change, must: str, **kw) -> None:
    def body(w: World) -> None:
        rc, out = run_extract(EXTRACT2, w.root)
        x = json.loads(out)
        change(x)
        r = w.check(json.dumps(x), **kw)
        case(f"phase2_run:{name}", r["ok"] is False and any(must in p for p in r["problems"]), r)
    world(body)


phase2_alter("epoch_1_not_the_accepted", lambda x: x["epochs"][0].update(checkpoint_sha256="0" * 64),
             "epoch_1_not_the_accepted_one")
phase2_alter("a001_not_the_accepted", lambda x: x["a001"]["git"].update(head="1" * 40), "a001_not_the_accepted_phase1_attempt")
phase2_alter("a002_other_fingerprint", lambda x: x["a002"]["input_check"].update(input_content_fingerprint="0" * 64),
             "a002_input_check_not_the_accepted_e4")
phase2_alter("a002_other_pins", lambda x: None, "a002_pins_not_the_approved_digest", approved="9" * 64)
phase2_alter("a002_other_head", lambda x: None, "a002_git_state", head="7" * 40)
phase2_alter("an_epoch_over_the_limit", lambda x: None, "seconds", limit=1000)
phase2_alter("aux_undetermined", lambda x: x.update(aux_status="undetermined"), "aux_best")
phase2_alter("an_ap_added", lambda x: x.update(best_epoch=13), "extract_keys")
phase2_alter("an_epoch_key_added", lambda x: x["epochs"][4].update(validation_ap=0.4), "epochs_keys")
phase2_alter("fixed_flag_wrong", lambda x: x["epochs"][5].update(fixed=True), "epoch_6:identity")
phase2_alter("a_resource_missing", lambda x: x["epochs"][3]["resources"].update(gpu_peak_reserved_bytes=None),
             "epoch_4:resources_not_all_recorded")
phase2_alter("seconds_a_string", lambda x: x["epochs"][7]["seconds"].update(train="1440"), "epoch_8:seconds")


def other_session(w: World) -> None:
    rc, out = run_extract(EXTRACT2, w.root)
    renamed = w.base / "20261111T000000Z_phase1"
    w.session.rename(renamed)
    path = w.base / "x.json"
    path.write_text(out)
    r = call(chk.cmd_phase2_run, extract=str(path), preset="C0", approved=APPROVED, head=HEAD2, limit_seconds=37800,
             session=str(renamed))
    case("phase2_run:another_phase1_session_refused", r["ok"] is False
         and "phase1_session_not_the_accepted_one" in r["problems"], r)
world(other_session)


# ---- untouched, budget, the accepted phase-1 session ---------------------------------------------------------------


def untouched(w: World) -> None:
    # the same run written again under a root of the same name length: run.json (which holds the root) has the same
    # size, so run_dir_bytes agrees as it does when the real run directory is read again in place
    p1root = w.base / "phase1_rooX"
    build(p1root, "C0", APS, stop_after=1)
    rc, out = run_extract(EXTRACT1, p1root)
    path = w.base / "now.json"
    path.write_text(out)
    r = call(chk.cmd_untouched, extract=str(path), preset="C0", session=str(w.session))
    case("untouched:the_same_phase1_run", r["ok"] is True, r)
    ledger_path = p1root / "s519_C0_seed42" / "ledger.jsonl"
    events = ledger(p1root / "s519_C0_seed42")
    events[0]["startup"]["main_entry_to_attempt_start_seconds"] = 1.7
    set_ledger(p1root / "s519_C0_seed42", events)
    rc, out = run_extract(EXTRACT1, p1root)
    path.write_text(out)
    r = call(chk.cmd_untouched, extract=str(path), preset="C0", session=str(w.session))
    case("untouched:a_changed_phase1_run_refused", r["ok"] is False
         and "run_differs_from_the_accepted_phase1" in r["problems"], r)
    (w.session / "run_C0.json").write_text(out)
    r = call(chk.cmd_untouched, extract=str(path), preset="C0", session=str(w.session))
    case("untouched:a_replaced_baseline_refused", r["ok"] is False and any("phase1_extract_differs" in p
                                                                           for p in r["problems"]), r)
    del ledger_path
world(untouched)


for name, used, n, est, ok in (("first_run_fits", 0, 9, 29925, True), ("after_two_runs_fits", 60000, 7, 30000, True),
                               ("exactly_the_budget", 40200, 10, 30000, True), ("one_second_over", 40201, 10, 30000, False),
                               ("slow_runs_held", 100000, 6, 41000, False)):
    r = call(chk.cmd_budget, used=used, remaining_runs=n, estimate=est, budget=340200)
    case(f"budget:{name}", r["ok"] is ok, r)


def accepted_session() -> None:
    session = Path("../.tmp/s5_19_s19_9/20261110T050843Z_phase1")
    if not session.is_dir():
        case("phase1_baseline:run_from_stage5_with_the_accepted_session", False, "run this test from Stage5/")
        return
    r = call(chk.cmd_phase1_baseline, session=str(session))
    case("phase1_baseline:the_accepted_session_as_it_is", r["ok"] is True, r)
    tmp = Path(tempfile.mkdtemp(prefix="s19_9_p2_session_"))
    try:
        copy = tmp / session.name
        shutil.copytree(session, copy)
        for p in copy.rglob("*"):
            p.chmod(0o755 if p.is_dir() else 0o644)
        copy.chmod(0o755)
        (copy / "run_C1-3.json").write_text((copy / "run_C1-3.json").read_text() + " ")
        r = call(chk.cmd_phase1_baseline, session=str(copy))
        case("phase1_baseline:an_altered_extract_refused", r["ok"] is False
             and "phase1_extract_differs:C1-3" in r["problems"], r)
    finally:
        shutil.rmtree(tmp)
accepted_session()


def main() -> int:
    failed = [r for r in RESULTS if not r[1]]
    for name, good, detail in RESULTS:
        print(json.dumps({"case": name, "pass": good, **({} if good else {"detail": str(detail)[:600]})},
                         sort_keys=True))
    print(json.dumps({"summary": "s19_9_phase2_check_test", "cases": len(RESULTS), "failed": len(failed)}))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
