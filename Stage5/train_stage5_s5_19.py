from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from stage5.evaluation import provenance as prov  # noqa: E402
from stage5.evaluation import roles  # noqa: E402
from stage5.s519.config import active_record, build_training_contract, requested_record  # noqa: E402
from stage5.s519.geometry_memo import RECOMPUTE_MODES  # noqa: E402
from stage5.s519.errors import S519Error  # noqa: E402
from stage5.s519.evaluation import predict_split, split_metrics  # noqa: E402
from stage5.s519.init import initial_state_hashes  # noqa: E402
from stage5.s519.input_check import verify_entry, verify_history  # noqa: E402
from stage5.s519.model import build_initial_model  # noqa: E402
from stage5.s519.presets import ARM_ORDER, check_run_seed  # noqa: E402
from stage5.s519.records import RunIdentity, SplitInput, write_evaluation_directory  # noqa: E402
from stage5.s519.run_state import (  # noqa: E402
    FIXED_EPOCHS, RUN_SCHEMA, TOTAL_EPOCHS, RunDirectory, _hash_tree, _replace_json, _write_json_new,
    checkpoint_payload, estimate_remaining_bytes, logical_run_id, prune_provisional_best, read_completed_run,
    load_manifest, resume_run, run_is_complete, s519_epoch_record, save_checkpoint, select_aux_best, update_best, verify_run,
    write_epoch_manifest,
)
from stage5.s519.runtime import (  # noqa: E402
    check_resources, code_record, process_memory, resource_snapshot, runtime_record)
from stage5.s519.state import check_optimizer, check_resume_settings, load_initial_artifact  # noqa: E402
from stage5.s519.trainer import seed_global_rng, train_epoch  # noqa: E402
from stage5.s519.video_data import (  # noqa: E402
    VideoEpochSampler, VideoIndex, make_s519_dataset, ordered_index_fingerprint,
)
from stage5.utils.h5_io import read_path_list  # noqa: E402
from stage5.utils.split_contract import resolve_active_contract  # noqa: E402
from stage5.utils.split_identity import file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-19 S19-4c: training entry for one logical run (preset x seed).
#
# Accepts only the preset, the seed (42/100/200), new / resume, the epoch to
# stop after (1 for the first measurement segment, 20 otherwise), the input
# lists / manifest pin / initial artifact path, the output root and the log
# verbosity. Every model, loss, update, optimizer and window setting comes
# from the preset and the fixed training contract; there is no override flag.
# M-1 checkpointing is fixed on. The split / seal contract and the role
# allow-lists are checked before any H5 is opened.
#
# Entry order, in every mode (report 157 R2, 159.3): seal / role checks -> check A
# (the input_check record, with the SHA-256 of all 162 files read again as bytes;
# no H5 is interpreted) -> check B (resume only: the fingerprint of every earlier
# attempt of the run) -> the training Datasets -> attempt_start.
#
# New start: build the preset -> strict initial-artifact load -> seed the
# global RNG -> AdamW (+ contract check). Resume: the latest complete epoch of
# the run is verified and restored in the Policy 7.2.5 order (stage5.s519.
# run_state.resume_run). Each epoch: train -> validation (+ sanity3 at the
# fixed epochs) -> checkpoint -> metrics -> evaluation directory (fixed epoch
# or new provisional best) -> epoch-complete manifest -> pointers -> pruning
# of a superseded provisional best -> resource check at the epoch boundary.
# No early stopping on performance.
# ----------------------------------------------------------------------------

PRODUCER = "train_stage5_s5_19"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="S5-19 training of one preset x seed (fixed contract).")
    parser.add_argument("--preset", required=True, choices=ARM_ORDER)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--mode", required=True, choices=("new", "resume"))
    parser.add_argument("--stop_after_epoch", required=True, type=int)
    parser.add_argument("--recompute", required=True, choices=RECOMPUTE_MODES,
                        help="execution mode of the M-1 recompute (Policy I-7a); part of the training contract")
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--train_list", required=True)
    parser.add_argument("--val_list", required=True)
    parser.add_argument("--sanity_list", required=True)
    parser.add_argument("--split_manifest", required=True, help="approved pin name")
    parser.add_argument("--split_contract_pins", default=None)
    parser.add_argument("--init_artifact", required=True)
    parser.add_argument("--input_check_record", required=True,
                        help="the record written by checks/real_h5/check_stage5_s5_19_inputs.sh")
    parser.add_argument("--approved_pins_sha256", required=True,
                        help="SHA-256 of the whole pins file, as fixed by the approval record")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verbosity", default="normal", choices=("normal", "quiet"))
    return parser.parse_args(argv)


def _log(args: argparse.Namespace, message: str) -> None:
    if args.verbosity == "normal":
        print(message, flush=True)


def _setting_changes(saved: dict[str, Any], requested: dict[str, Any], changed: list[str]) -> dict[str, Any]:
    """What attempt_start keeps of the allowed changes against run.json (Policy 7.2.5): every attempt, at any verbosity."""
    return {name: {"saved": saved.get(name), "requested": requested.get(name)} for name in changed}


def _inputs(args: argparse.Namespace) -> dict[str, Any]:
    """Lists, contract and role checks -- before any H5 is opened."""
    train_paths = read_path_list(args.train_list)
    val_paths = read_path_list(args.val_list)
    sanity_paths = read_path_list(args.sanity_list)
    contract = resolve_active_contract(manifest_key=args.split_manifest, pins_path=args.split_contract_pins,
                                       coverage_path=None)
    contract.assert_new_training_allowed()
    contract.assert_paths_allowed(train_paths, purpose="training inputs")
    contract.assert_paths_allowed(val_paths, purpose="validation inputs")
    contract.assert_paths_allowed(sanity_paths, purpose="train_sanity inputs")
    roles.assert_training_roles(contract, train_paths=train_paths, val_paths=val_paths)
    roles.assert_step0_sanity(contract, Path(args.sanity_list), sanity_paths, train_paths)
    return {
        "train_paths": train_paths, "val_paths": val_paths, "sanity_paths": sanity_paths,
        "split_manifest": args.split_manifest, "split_manifest_sha256": contract.manifest.sha256,
        "train_identity_sha256": roles.manifest_identity(contract, "train_core"),
        "validation_identity_sha256": roles.manifest_identity(contract, "validation"),
        "sanity_list_sha256": file_sha256(args.sanity_list),
        "base_index_fingerprint": ordered_index_fingerprint(roles.list_identities(train_paths, label="train_core")),
    }


def _input_check(args: argparse.Namespace, inputs: dict[str, Any]) -> dict[str, Any]:
    """Check A: this launch's inputs are the ones input_check passed, by content. After the seal / role checks of
    _inputs, before anything else; a separate function so that a synthetic run replaces it as it replaces _inputs."""
    return verify_entry(args.input_check_record, approved_pins_sha256=args.approved_pins_sha256,
                        train_paths=inputs["train_paths"], val_paths=inputs["val_paths"],
                        split_manifest_sha256=inputs["split_manifest_sha256"],
                        train_identity_sha256=inputs["train_identity_sha256"],
                        validation_identity_sha256=inputs["validation_identity_sha256"])


def _make_optimizer(contract: dict[str, Any]):
    settings = contract["optimizer"]

    def make(model: torch.nn.Module) -> torch.optim.Optimizer:
        return torch.optim.AdamW(model.parameters(), lr=settings["lr"], betas=tuple(settings["betas"]),
                                 eps=settings["eps"], weight_decay=settings["weight_decay"],
                                 amsgrad=settings["amsgrad"])
    return make


def _attempt_id(run: RunDirectory) -> str:
    starts = 0
    if run.ledger.is_file():
        starts = sum(1 for line in run.ledger.read_text(encoding="utf-8").splitlines()
                     if '"event": "attempt_start"' in line)
    return f"a{starts + 1:03d}"


def _label(preset: str, seed: int, epoch: int, *, best: bool = False) -> str:
    """Report 11.1: fixed epochs <preset>_s<seed>_eNN; a best label adds _best (at a fixed epoch it is an alias)."""
    return f"{preset}_s{seed:03d}_e{epoch:02d}" + ("_best" if best else "")


def _startup(entry: dict[str, Any]) -> dict[str, Any]:
    """Report 195.3 (D-14): main_entry_utc is when main() was entered, not when the OS process started (the Python
    start and the imports come before it). The seconds to attempt_start are the start-up preparation (input checks,
    construction, record checks, restoring), measured on the monotonic clock; not a pure construction/restore time.
    An attempt that fails before attempt_start records none of this."""
    return {"main_entry_utc": entry["utc"], "clock": "time.monotonic",
            "main_entry_to_attempt_start_seconds": time.monotonic() - entry["monotonic"]}


def _record_failure(run: RunDirectory, attempt: str, epoch: int | None, error: BaseException) -> None:
    """Private stop record + ledger entry. If the run directory itself cannot be written, the exception that
    is re-raised by the caller is the only trace (a known limit: nothing can be recorded there)."""
    stop = {"attempt_id": attempt, "epoch": epoch, "type": type(error).__name__,
            "code": getattr(error, "code", None), "message": str(error)[:2000],
            "traceback": traceback.format_exc()[-8000:]}
    prov.write_private_json(run.root / "stops" / f"training_stop_{attempt}_DO_NOT_SHARE.json", stop)
    run.event({"event": "attempt_end", "attempt_id": attempt, "status": "technical_failure", "epoch": epoch,
               "type": stop["type"], "code": stop["code"], "process_memory": process_memory()})


def _expected_aux(run: RunDirectory, history: list[dict[str, Any]], best: dict[str, Any] | None, preset: str,
                  run_seed: int) -> dict[str, Any]:
    aux = select_aux_best(history)
    if aux["status"] == "selected" and (best is None or aux["epoch"] != best["epoch"]):
        raise S519Error("run_record_broken", "the running best differs from the auxiliary best selection")
    if aux["status"] == "selected":
        aux["manifest_sha256"] = file_sha256(run.manifest_path(aux["epoch"]))
        aux["label"] = _label(preset, run_seed, aux["epoch"], best=True)
        aux["alias_of_fixed_epoch"] = aux["epoch"] in FIXED_EPOCHS
        # The evaluation directory to read: the fixed label's at a fixed epoch, else the _best one.
        aux["evaluation_label"] = _label(preset, run_seed, aux["epoch"], best=not aux["alias_of_fixed_epoch"])
    return aux


def _expected_pointers(run: RunDirectory) -> dict[str, dict[str, Any]]:
    """latest -> the epoch-20 manifest; best -> the last best-update manifest (both from verified manifests)."""
    manifests = {e: load_manifest(run, e) for e in run.completed_epochs()}
    last = max(manifests)
    pointers = {"latest": {"epoch": last, "manifest_sha256": file_sha256(run.manifest_path(last))}}
    updates = [e for e, m in manifests.items() if m["best_update"]]
    if updates:
        epoch = updates[-1]
        pointers["best"] = {"epoch": epoch, "ap": manifests[epoch]["validation_ap"],
                            "manifest_sha256": file_sha256(run.manifest_path(epoch)),
                            "evaluation_label": manifests[epoch]["evaluation"]["label"]}
    return pointers


def _finalize(run: RunDirectory, identity: dict[str, Any], preset: str, run_seed: int, attempt: str) -> None:
    """After epoch 20, idempotent (report 33.2-R2a): from the verified manifests and the epoch-20 checkpoint,
    confirm or repair the latest / best pointers, write aux_best.json or check that an existing one equals the
    expected content (a mismatch stops), and only then record run_complete. Re-runnable after a failure at any
    point after the epoch-20 manifest; completed epochs are never retrained."""
    done = read_completed_run(run, identity)
    if done["completed_epoch"] != TOTAL_EPOCHS:
        raise S519Error("run_record_broken", "finalisation needs every epoch complete")
    pointers = _expected_pointers(run)
    if done["best"] is not None and pointers.get("best", {}).get("epoch") != done["best"]["epoch"]:
        raise S519Error("run_record_broken", "the checkpoint's best differs from the manifests' best updates")
    repaired = []
    for name, expected in pointers.items():
        path = run.pointer(name)
        current = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        if current != expected:
            _replace_json(path, expected)  # pointers are referring files; repairs are recorded below
            repaired.append(name)
    aux = _expected_aux(run, done["history"], done["best"], preset, run_seed)
    aux_path = run.root / "aux_best.json"
    if aux_path.is_file():
        if json.loads(aux_path.read_text(encoding="utf-8")) != aux:
            raise S519Error("run_record_broken", "an existing aux_best.json differs from the verified records")
    else:
        _write_json_new(aux_path, aux)
    run.event({"event": "run_complete", "attempt_id": attempt, "aux_best_sha256": file_sha256(aux_path),
               "aux_status": aux["status"], "repaired_pointers": repaired})


def main(argv: list[str] | None = None) -> int:
    main_entry = {"utc": prov.utc_now(), "monotonic": time.monotonic()}   # report 195.3 (D-14)
    args = parse_args(argv)
    run_seed = check_run_seed(args.seed)
    if isinstance(args.stop_after_epoch, bool) or not 1 <= args.stop_after_epoch <= TOTAL_EPOCHS:
        raise S519Error("config_invalid", f"--stop_after_epoch must be 1..{TOTAL_EPOCHS}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    inputs = _inputs(args)
    input_check = _input_check(args, inputs)

    # Structure and contract requested by this launch (compared with the saved ones at resume).
    model = build_initial_model(args.preset, run_seed)
    active = active_record(model.spec, model)
    contract = build_training_contract(
        run_seed=run_seed, split_manifest=inputs["split_manifest"],
        split_manifest_sha256=inputs["split_manifest_sha256"],
        train_identity_sha256=inputs["train_identity_sha256"],
        validation_identity_sha256=inputs["validation_identity_sha256"],
        base_index_fingerprint=inputs["base_index_fingerprint"], recompute=args.recompute)
    requested = requested_record(preset=args.preset, run_seed=run_seed, recompute=args.recompute, overrides={})
    run_id = logical_run_id(args.preset, run_seed)
    run = RunDirectory(Path(args.output_root) / run_id)
    identity = {"logical_run_id": run_id, "preset": args.preset, "run_seed": run_seed,
                "active_sha256": active["active_sha256"],
                "training_contract_sha256": contract["training_contract_sha256"],
                "split_manifest_sha256": inputs["split_manifest_sha256"]}
    settings = {"output_dir": str(Path(args.output_root).resolve()), "verbosity": args.verbosity}
    make_optimizer = _make_optimizer(contract["training_contract"])
    if args.mode == "resume":
        verify_history(run.ledger, input_check)  # check B: before the Datasets, in every resume kind

    train_dataset = make_s519_dataset(inputs["train_paths"])
    val_dataset = make_s519_dataset(inputs["val_paths"])
    sanity_dataset = make_s519_dataset(inputs["sanity_paths"])
    train_index, val_index, sanity_index = VideoIndex(train_dataset), VideoIndex(val_dataset), VideoIndex(sanity_dataset)

    def new_start(model):
        """Preset as built -> strict initial-artifact load -> global RNG seed -> AdamW + contract check."""
        init_record = load_initial_artifact(model, args.init_artifact)
        seed_global_rng(run_seed)  # after construction and the strict load (S19-4a)
        model.to(device)
        optimizer = make_optimizer(model)
        check_optimizer(optimizer, model, contract["training_contract"])
        sampler = VideoEpochSampler(run_seed=run_seed, num_videos=len(train_index),
                                    index_fingerprint=inputs["base_index_fingerprint"])
        base = {
            "schema": active["active"]["schema"], "requested": requested, "active": active["active"],
            "active_sha256": active["active_sha256"], "parameter_counts": active["parameter_counts"],
            "training_contract": contract["training_contract"],
            "training_contract_sha256": contract["training_contract_sha256"],
            "initial_state_hashes": initial_state_hashes(model), "init_artifact": init_record,
            "code": code_record(), "runtime": runtime_record(device),
        }
        return optimizer, sampler, base

    def run_base(base):
        return {k: base[k] for k in ("requested", "parameter_counts", "initial_state_hashes", "init_artifact")}

    mode = args.mode
    changed_settings: dict[str, Any] = {}   # a new start has nothing to differ from
    if args.mode == "new":
        if run.root.exists() and any(run.root.iterdir()):
            raise S519Error("record_exists", f"{run_id} already has records; use --mode resume or a new root")
        optimizer, sampler, base = new_start(model)
        _write_json_new(run.run_json, {"schema": RUN_SCHEMA, **identity, "settings": settings,
                                       "base": run_base(base), "created_utc": prov.utc_now()})
        next_epoch, counters, history, best = 1, {}, [], None
        resumed_from = None
    else:
        if not run.run_json.is_file():
            raise S519Error("run_identity_mismatch", f"{run_id} has no run.json to resume")
        saved_run = json.loads(run.run_json.read_text(encoding="utf-8"))
        differing = sorted(k for k, v in identity.items() if saved_run.get(k) != v)
        if differing:
            raise S519Error("run_identity_mismatch", f"the run directory differs in {differing}")
        completed = verify_run(run, identity)
        if not completed:
            # Report 31.1-R2: a failure before epoch 1 completed. A new attempt starts again from the same
            # initial artifact and seed; the earlier attempt's records and its incomplete epoch are kept.
            changed_settings = _setting_changes(saved_run.get("settings", {}), settings,
                                                check_resume_settings(saved_run.get("settings", {}), settings))
            optimizer, sampler, base = new_start(model)
            if run_base(base) != saved_run.get("base"):
                raise S519Error("run_identity_mismatch",
                                "the restarted run's initial state differs from the first attempt's")
            next_epoch, counters, history, best = 1, {}, [], None
            resumed_from, mode = 0, "restart_before_first_epoch"
        elif completed[-1] == TOTAL_EPOCHS:
            # Report 31.1-R2 / 33.2-R2a: every epoch is complete; only the finalisation is (re)done.
            if run_is_complete(run):
                raise S519Error("config_invalid", f"{run_id} is already complete")
            if args.stop_after_epoch != TOTAL_EPOCHS:
                raise S519Error("config_invalid", "finalisation runs with --stop_after_epoch 20")
            # A finalisation is a resume too: the same rule for what may change, and the same record.
            changed_settings = _setting_changes(saved_run.get("settings", {}), settings,
                                                check_resume_settings(saved_run.get("settings", {}), settings))
            attempt = _attempt_id(run)
            run.event({"event": "attempt_start", "attempt_id": attempt, "mode": "finalize_only",
                       "next_epoch": None, "stop_after_epoch": TOTAL_EPOCHS, "resumed_from_epoch": TOTAL_EPOCHS,
                       "active_sha256": identity["active_sha256"],
                       "training_contract_sha256": identity["training_contract_sha256"],
                       "changed_settings": changed_settings, "startup": _startup(main_entry),
                       "input_check": input_check, "git": code_record()["git"]})
            try:
                _finalize(run, identity, args.preset, run_seed, attempt)
            except BaseException as error:
                _record_failure(run, attempt, None, error)
                raise
            run.event({"event": "attempt_end", "attempt_id": attempt, "status": "completed",
                       "last_complete_epoch": TOTAL_EPOCHS, "process_memory": process_memory()})
            return 0
        else:
            del model
            resumed = resume_run(run=run, identity=identity, requested_active_sha256=active["active_sha256"],
                                 requested_contract=contract["training_contract"], requested_settings=settings,
                                 make_optimizer=make_optimizer, num_videos=len(train_index),
                                 index_fingerprint=inputs["base_index_fingerprint"], device=device)
            model, optimizer, sampler = resumed.model, resumed.optimizer, resumed.sampler
            next_epoch, counters, history, best = (resumed.next_epoch, resumed.counters, resumed.history,
                                                   resumed.best)
            base = {k: resumed.checkpoint_record[k] for k in (
                "schema", "requested", "active", "active_sha256", "parameter_counts", "training_contract",
                "training_contract_sha256", "initial_state_hashes", "init_artifact", "code", "runtime")}
            base["resumed_code"], base["resumed_runtime"] = code_record(), runtime_record(device)
            resumed_from = next_epoch - 1
            changed_settings = _setting_changes(saved_run.get("settings", {}), settings, resumed.changed_settings)
            if resumed.changed_settings:
                _log(args, f"changed settings (allowed): {resumed.changed_settings}")
    if next_epoch > args.stop_after_epoch:
        raise S519Error("config_invalid", f"the run already completed epoch {next_epoch - 1}")

    attempt = _attempt_id(run)
    run.event({"event": "attempt_start", "attempt_id": attempt, "mode": mode, "next_epoch": next_epoch,
               "stop_after_epoch": args.stop_after_epoch, "resumed_from_epoch": resumed_from,
               "active_sha256": identity["active_sha256"],
               "training_contract_sha256": identity["training_contract_sha256"],
               "changed_settings": changed_settings, "startup": _startup(main_entry),
               "input_check": input_check, "git": code_record()["git"]})
    run_identity = RunIdentity(run_id, attempt, args.preset, run_seed, identity["active_sha256"],
                               identity["training_contract_sha256"], inputs["split_manifest"],
                               inputs["split_manifest_sha256"], inputs["train_identity_sha256"],
                               inputs["validation_identity_sha256"])
    window = contract["training_contract"]["window"]
    config = {"s519": {"preset": args.preset, "run_seed": run_seed, "logical_run_id": run_id},
              "model": "pointnext_s", "run_profile": "s5_19"}
    git = code_record()["git"]
    epoch = next_epoch
    try:
        for epoch in range(next_epoch, args.stop_after_epoch + 1):
            run.set_aside_incomplete(epoch, attempt)
            epoch_dir = run.epoch_dir(epoch)
            epoch_dir.mkdir(parents=True)
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            train = train_epoch(model=model, optimizer=optimizer, dataset=train_dataset, index=train_index,
                                sampler=sampler, epoch=epoch, device=device, use_checkpoint=True,  # M-1 fixed
                                geometry_memo=args.recompute == "m1_geometry_memo")  # Policy I-7a
            t1 = time.perf_counter()
            val_prediction = predict_split(model, val_dataset, val_index, device)
            val_metrics = split_metrics(val_prediction)
            fixed = epoch in FIXED_EPOCHS
            sanity_prediction = predict_split(model, sanity_dataset, sanity_index, device) if fixed else None
            sanity_metrics = split_metrics(sanity_prediction) if sanity_prediction is not None else None
            t2 = time.perf_counter()
            ap = val_metrics["overall"]["pooled"]["ap"]["value"]
            new_best = update_best(best, epoch=epoch, ap=ap)
            previous_best = best
            best_after = {"epoch": epoch, "ap": ap} if new_best else best
            for key, value in (("visits", train.visits), ("updates", train.updates),
                               ("zero_denominator_skips", train.zero_denominator_skips),
                               ("remainder_groups", train.remainder_groups), ("windows", train.windows),
                               ("empty_videos", train.empty_videos)):
                counters[key] = counters.get(key, 0) + value
            history.append({"epoch": epoch, "train_loss": train.loss, "validation_loss": val_metrics["loss"],
                            "validation_ap": ap, "updates": train.updates, "order_sha256": train.order_sha256,
                            "attempt_id": attempt})
            s519 = s519_epoch_record(base=base, epoch=epoch, counters=counters, sampler=sampler, history=history,
                                     best=best_after, attempt_id=attempt)
            compact_val = {k: v for k, v in val_metrics.items() if k != "per_video"}
            payload = checkpoint_payload(model=model, optimizer=optimizer, epoch=epoch, config=config,
                                         train_metrics=train.to_record(), val_metrics=compact_val,
                                         best_score=best_after["ap"] if best_after else None, s519=s519)
            checkpoint_path = epoch_dir / "checkpoint.pt"
            checkpoint_sha = save_checkpoint(checkpoint_path, payload)
            metrics_path = epoch_dir / "metrics.json"
            _write_json_new(metrics_path, {"epoch": epoch, "attempt_id": attempt, "train": train.to_record(),
                                           "validation": val_metrics, "train_sanity": sanity_metrics})
            evaluation = None
            eval_files: dict[str, str] = {}
            if fixed or new_best:
                splits = [SplitInput("validation", val_prediction, val_dataset.h5_paths)]
                if fixed:
                    splits.insert(0, SplitInput("train_sanity", sanity_prediction, sanity_dataset.h5_paths))
                # A non-fixed epoch is retained only as a provisional best, under its _best label.
                label = _label(args.preset, run_seed, epoch, best=not fixed)
                eval_dir = epoch_dir / "evaluation"
                record = write_evaluation_directory(
                    eval_dir, label=label, epoch=epoch, checkpoint_path=checkpoint_path,
                    checkpoint_sha256=checkpoint_sha, run=run_identity, splits=splits,
                    sanity_list_sha256=inputs["sanity_list_sha256"] if fixed else None, window=window, git=git,
                    generation="training_retained")
                eval_files = _hash_tree(eval_dir, run.root)
                evaluation = {"label": label, "collection": record["collection"],
                              "retained_as": "fixed_epoch" if fixed else "provisional_best",
                              "directory": str(eval_dir.relative_to(run.root))}
            t3 = time.perf_counter()
            base_files = {str(p.relative_to(run.root)): file_sha256(p) for p in (checkpoint_path, metrics_path)}
            permanent = {**base_files, **(eval_files if fixed else {})}
            prunable = {} if fixed else eval_files
            manifest_sha = write_epoch_manifest(run, epoch=epoch, attempt_id=attempt, identity=identity,
                                                permanent=permanent, prunable=prunable,
                                                checkpoint_sha256=checkpoint_sha, evaluation=evaluation,
                                                validation_ap=ap, best_update=new_best)
            _replace_json(run.pointer("latest"), {"epoch": epoch, "manifest_sha256": manifest_sha})
            if new_best:
                _replace_json(run.pointer("best"), {"epoch": epoch, "ap": ap, "manifest_sha256": manifest_sha,
                                                    "evaluation_label": evaluation["label"]})
                if previous_best is not None:
                    prune_provisional_best(run, old_epoch=previous_best["epoch"], new_epoch=epoch,
                                           new_manifest_sha256=manifest_sha, attempt_id=attempt)
            best = best_after
            disk_need = estimate_remaining_bytes(run, epoch)  # report 31.1-R5: by component, with assumptions
            snapshot = resource_snapshot(run.root, device)
            stops = check_resources(snapshot, remaining_bytes=disk_need["remaining_bytes"])
            run.event({"event": "epoch_complete", "attempt_id": attempt, "epoch": epoch,
                       "manifest_sha256": manifest_sha, "validation_ap": ap, "new_best": new_best,
                       "seconds": {"train": t1 - t0, "validation": t2 - t1, "save": t3 - t2,
                                   "epoch_total": time.perf_counter() - t0},
                       "resources": snapshot, "disk_need": disk_need, "resource_stops": stops})
            _log(args, f"epoch {epoch:02d}: train loss {train.loss:.6f}, validation AP {ap}")
            if stops and epoch < args.stop_after_epoch:
                run.event({"event": "attempt_end", "attempt_id": attempt, "status": "held_for_resources",
                           "last_complete_epoch": epoch, "reasons": stops, "process_memory": process_memory()})
                return 3
        if args.stop_after_epoch == TOTAL_EPOCHS:
            _finalize(run, identity, args.preset, run_seed, attempt)
        run.event({"event": "attempt_end", "attempt_id": attempt,
                   "status": "completed" if args.stop_after_epoch == TOTAL_EPOCHS else "stopped_at_epoch_boundary",
                   "last_complete_epoch": args.stop_after_epoch, "process_memory": process_memory()})
        return 0
    except BaseException as error:  # OOM, non-finite, record failures: stop and record, never continue
        _record_failure(run, attempt, epoch, error)
        raise


if __name__ == "__main__":
    sys.exit(main())
