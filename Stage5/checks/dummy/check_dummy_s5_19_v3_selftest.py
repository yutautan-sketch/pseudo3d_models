"""S5-19 S19-4e-4: self-check of V3 (plan 8): the gates, the R-4 selection and the stages, on synthetic data with FX-STUB.

No real artifact, H5, checkpoint or pins; CPU only. Run by the V3 parent before its gate. CPU stubs cannot confirm the numbers
of V-INF-2: this checks the flow and the judgement, and replaces neither V-INF-1 (V2) nor V3. Not part of the 43 IDs. Prints one
JSON line per case and a summary line; exit 0 only when every case passed.

    CUDA_VISIBLE_DEVICES="" python checks/dummy/check_dummy_s5_19_v3_selftest.py; echo "exit=$?"
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import stat
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parents[1]
for _path in (str(STAGE5), str(HERE), str(STAGE5 / "checks" / "real_h5")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import check_dummy_s5_19_v2_g_selftest as gs  # noqa: E402
import check_stage5_s5_19_v3 as v3  # noqa: E402
import s5_19_real_common as rc  # noqa: E402
import s5_19_real_read_guard as rg  # noqa: E402
import s5_19_v2_g_path as gp  # noqa: E402
import s5_19_verify_common as vc  # noqa: E402
from stage5.s519 import input_check as ic  # noqa: E402
from stage5.s519.errors import S519Error  # noqa: E402
from stage5.utils.file_list_mode import list_identity_sha256  # noqa: E402

SEALED_ID = "20990101_999999_1"
# Frames per validation video -> M: 8 -> 1, 16 -> 1, 24 -> 2, 32 -> 3, 40 -> 4. In manifest order.
FRAMES = (24, 8, 40, 24, 32, 8)
SUM_M = 2 + 1 + 4 + 2 + 3 + 1


def code_of(fn: Callable[[], Any]) -> str | None:
    try:
        fn()
    except (rc.RealCheckError, S519Error) as error:
        return error.code
    return None


# ---- the selection ------------------------------------------------------------------------------------------------


def selection_cases(case) -> None:
    def picks(*ms: int) -> tuple[str, ...]:
        rows = [(f"v{i}", m) for i, m in enumerate(ms)]
        chosen = v3.select_videos(rows)
        return tuple(chosen[role]["identity"] for role in v3.ROLES)

    case("select:plain", picks(1, 2, 3, 4, 5) == ("v0", "v2", "v4"))
    case("select:min_tie_first_in_manifest", picks(1, 1, 3, 5, 9) == ("v0", "v2", "v4"))
    case("select:max_tie_first_in_manifest", picks(1, 3, 5, 9, 9) == ("v0", "v2", "v3"))
    case("select:median_tie_first_in_manifest", picks(1, 3, 5, 9) == ("v0", "v1", "v3"))
    case("select:even_count_median_between_two", picks(1, 2, 6, 7) == ("v0", "v1", "v3"))
    case("select:median_taken_gives_way", picks(2, 2, 2, 5) == ("v0", "v1", "v3"))
    case("select:all_equal_three_different", picks(4, 4, 4, 4) == ("v0", "v1", "v2"))
    case("select:manifest_order_decides_not_the_name", tuple(
        v3.select_videos([("z", 1), ("a", 1), ("m", 3), ("b", 3)])[r]["identity"] for r in v3.ROLES) == ("z", "a", "m"))
    case("select:s5_18_constants", v3.EXPECTED_SUM_M == 87 and v3.EXPECTED_VIDEOS == 18
         and v3.INIT_SHA256 == "55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b"
         and len(v3.INIT_SHA256) == 64)


# ---- the gates ------------------------------------------------------------------------------------------------------


def write_v2_run(directory: Path, *, coherent=None, tamper=None, after_cases=None) -> Path:
    """The G records of the G self-check -> the runner's case lines -> vc.summarize -> recheck_summary, kept on disk."""
    directory.mkdir(parents=True)
    lines, calls = gs.build(coherent, tamper)
    records, g_invocations = directory / "g_records.jsonl", directory / "g_invocations.jsonl"
    records.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in lines), encoding="utf-8")
    g_invocations.write_text("".join(json.dumps(x) + "\n" for x in calls), encoding="utf-8")
    evaluation, records_sha, invocations_sha, _ = gp._load_records(records, g_invocations, gs.RUN, gs.SOURCES)
    expected = vc.expected_cases("V2")
    rows = []
    for case_id in expected:
        outcome = (gp.case_outcome(case_id, evaluation, records_sha, invocations_sha)
                   if case_id in evaluation["conditions"] else {"status": "pass", "reasons": [], "values": {}})
        rows.append(vc.make_record(run_id=gs.RUN, stage="V2", case_id=case_id, status=outcome["status"],
                                   reasons=outcome["reasons"], values=outcome["values"], sources=gs.SOURCES,
                                   fixture_sha256=vc.FIXTURE_NOT_APPLICABLE, runtime={}))
    results, invocations = directory / "results.jsonl", directory / "invocations.jsonl"
    with results.open("w") as handle:
        for row in rows:
            vc.write_record(handle, row)
    invocations.write_text(json.dumps({"label": "all", "expected_ids": expected, "line_start": 0, "line_end": len(rows),
                                       "exit_code": vc.exit_code(r["status"] for r in rows)}) + "\n", encoding="utf-8")
    summary = vc.summarize(results, invocations, run_id=gs.RUN, stage="V2", sources=gs.SOURCES)
    summary = gp.recheck_summary(summary, results, records, g_invocations, gs.RUN, gs.SOURCES)
    path = directory / "summary.json"
    path.write_text(json.dumps(summary, sort_keys=True), encoding="utf-8")
    if after_cases:
        after_cases(directory)
    return path


def write_v1_run(directory: Path, *, sources: dict[str, str] | None = None, status: str = "pass") -> Path:
    """A V1 run whose source record is a real file of this repository, so the real gate_v1 can hash it now."""
    directory.mkdir(parents=True)
    name = "stage5/s519/errors.py"
    srcs = sources or {name: vc.file_sha256(STAGE5 / name)}
    expected = vc.expected_cases("V1")
    rows = [vc.make_record(run_id=gs.RUN, stage="V1", case_id=c, status="pass" if i else status, sources=srcs,
                           fixture_sha256=vc.FIXTURE_NOT_APPLICABLE, runtime={}) for i, c in enumerate(expected)]
    results, invocations = directory / "results.jsonl", directory / "invocations.jsonl"
    with results.open("w") as handle:
        for row in rows:
            vc.write_record(handle, row)
    invocations.write_text(json.dumps({"label": "all", "expected_ids": expected, "line_start": 0, "line_end": len(rows),
                                       "exit_code": vc.exit_code(r["status"] for r in rows)}) + "\n", encoding="utf-8")
    summary = vc.summarize(results, invocations, run_id=gs.RUN, stage="V1", sources=srcs)
    path = directory / "summary.json"
    path.write_text(json.dumps(summary, sort_keys=True), encoding="utf-8")
    return path


def _unchanged(_name: str) -> str:
    return "0" * 64  # gs.SOURCES is {"checks/dummy/x.py": "0" * 64}


def gate_cases(case) -> None:
    with tempfile.TemporaryDirectory(prefix="s519_v3_gate_") as tmp:
        root = Path(tmp)
        counter = [0]

        def v2(**kwargs: Any) -> dict[str, Any]:
            counter[0] += 1
            return v3.gate_v2(write_v2_run(root / f"v2_{counter[0]}", **kwargs), current_hash=_unchanged)

        normal = v2()
        case("gate_v2:consistent_run_passes", normal["status"] == "pass" and normal["run_id"] == gs.RUN,
             json.dumps(normal)[:600])
        condition = "V-VID-1:C0"

        def h4(by):
            by[f"P:{condition}"]["values"]["w2"]["rows"]["R"]["whole"].update(
                state="not_met_needs_investigation", across_max=2e-5, ratio=2e-5 / 1e-5, h4_review=True)
            by[f"P:{condition}"]["values"]["w2"]["h4_review_units"] = ["R:whole"]

        kept = v2(coherent=h4)
        summary = json.loads((root / f"v2_{counter[0]}" / "summary.json").read_text())
        case("gate_v2:h4_rows_are_not_a_refusal", kept["status"] == "pass" and len(summary["review_required"]["h4"]) == 1,
             json.dumps(kept)[:600])

        def rewrite(name: str, change: Callable[[Any], Any]) -> Callable[[Path], None]:
            def apply(directory: Path) -> None:
                path = directory / name
                path.write_text(change(path.read_text(encoding="utf-8")), encoding="utf-8")
            return apply

        def refused(name: str, check: str, **kwargs: Any) -> None:
            got = v2(**kwargs)
            case(f"gate_v2:{name}", got["status"] == "fail" and got["checks"].get(check) is False, json.dumps(got)[:600])

        directory = root / "changed_source"
        path = write_v2_run(directory)
        got = v3.gate_v2(path, current_hash=lambda _n: "1" * 64)
        case("gate_v2:source_differs_from_the_record", got["status"] == "fail"
             and got["checks"]["sources_unchanged_now"] is False)

        def edit_records(text: str) -> str:
            lines = text.splitlines()
            line = json.loads(lines[-1])
            line["tampered"] = True
            lines[-1] = json.dumps(line, sort_keys=True)
            return "\n".join(lines) + "\n"

        refused("g_records_altered_only", "g_evidence_ok", after_cases=rewrite("g_records.jsonl", edit_records))
        refused("g_records_missing", "g_files_present", after_cases=lambda d: (d / "g_records.jsonl").unlink())
        refused("g_invocations_missing", "g_files_present", after_cases=lambda d: (d / "g_invocations.jsonl").unlink())

        def edit_case(text: str) -> str:
            lines = [json.loads(line) for line in text.splitlines()]
            for line in lines:
                if line["id"] == condition:
                    line["values"]["g_evidence"]["g_records_sha256"] = "1" * 64
            return "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines)

        refused("case_differs_from_the_g_evidence", "g_evidence_ok", after_cases=rewrite("results.jsonl", edit_case))

        def edit_review(text: str) -> str:
            summary = json.loads(text)
            summary["review_required"]["h4"] = []
            return json.dumps(summary, sort_keys=True)

        got = v2(coherent=h4, after_cases=rewrite("summary.json", edit_review))
        case("gate_v2:review_list_differs", got["status"] == "fail" and got["checks"]["review_required_agrees"] is False,
             json.dumps(got)[:600])

        def edit_status(text: str) -> str:
            lines = [json.loads(line) for line in text.splitlines()]
            lines[0]["status"] = "fail"
            return "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines)

        refused("result_line_altered", "recomputed_all_required_pass", after_cases=rewrite("results.jsonl", edit_status))
        refused("summary_claims_altered", "summary_agrees", after_cases=rewrite(
            "summary.json", lambda t: json.dumps({**json.loads(t), "all_required_pass": False})))
        refused("summary_other_stage", "summary_schema", after_cases=rewrite(
            "summary.json", lambda t: json.dumps({**json.loads(t), "stage": "V1"})))
        case("gate_v2:not_readable", v3.gate_v2(root / "absent" / "summary.json")["status"] == "fail")

        # A run that started nothing: every G case not_run. It must not open real data even when its records agree.
        directory = root / "not_started"
        directory.mkdir()
        (directory / "g_records.jsonl").write_text("")
        (directory / "g_invocations.jsonl").write_text("")
        expected = vc.expected_cases("V2")
        rows = [vc.make_record(run_id=gs.RUN, stage="V2", case_id=c, status="not_run", reasons=["v1_gate_failed"],
                               sources=gs.SOURCES, fixture_sha256=vc.FIXTURE_NOT_APPLICABLE, runtime={}) for c in expected]
        results, invocations = directory / "results.jsonl", directory / "invocations.jsonl"
        with results.open("w") as handle:
            for row in rows:
                vc.write_record(handle, row)
        invocations.write_text(json.dumps({"label": "all", "expected_ids": expected, "line_start": 0,
                                           "line_end": len(rows), "exit_code": vc.exit_code(["not_run"])}) + "\n")
        summary = vc.summarize(results, invocations, run_id=gs.RUN, stage="V2", sources=gs.SOURCES)
        summary = gp.recheck_summary(summary, results, directory / "g_records.jsonl", directory / "g_invocations.jsonl",
                                     gs.RUN, gs.SOURCES)
        (directory / "summary.json").write_text(json.dumps(summary, sort_keys=True))
        got = v3.gate_v2(directory / "summary.json", current_hash=_unchanged)
        case("gate_v2:not_started_refused", got["status"] == "fail" and got["checks"]["g_started"] is False,
             json.dumps(got)[:600])

        v1_ok = v3.gate_v1(write_v1_run(root / "v1_ok"))
        case("gate_v1:passes", v1_ok["status"] == "pass" and v1_ok["run_id"] == gs.RUN, json.dumps(v1_ok)[:400])
        v1_fail = v3.gate_v1(write_v1_run(root / "v1_fail", status="fail"))
        case("gate_v1:a_failed_case", v1_fail["status"] == "fail")
        v1_src = v3.gate_v1(write_v1_run(root / "v1_src", sources={"stage5/s519/errors.py": "1" * 64}))
        case("gate_v1:source_changed", v1_src["status"] == "fail" and v1_src["checks"]["sources_unchanged_now"] is False)
        not_object = root / "v1_list" / "summary.json"
        not_object.parent.mkdir()
        not_object.write_text("[]")
        case("gate_v1:summary_not_an_object", v3.gate_v1(not_object)["status"] == "fail")
        case("gate_v1:shared_record_has_no_path", str(root) not in json.dumps(v1_ok) and str(root) not in json.dumps(v1_src))


# ---- the world of E1 to E3 --------------------------------------------------------------------------------------------


class World:
    def __init__(self, root: Path) -> None:
        import torch

        import s5_19_v1_fixtures as fx
        from stage5.evaluation import provenance as prov
        from stage5.s519.model import build_initial_model

        fx.install_stub_backbone()
        self.fx, self.root = fx, Path(root)
        self.val = fx.write_videos(self.root / "val", [(f, "mixed") for f in FRAMES], first=101)
        self.train = fx.write_videos(self.root / "train", [(8, "mixed")] * 3, first=1)
        self.val_list = self.root / "val.txt"
        self.write_val_list(self.val)
        sanity = self.root / "sanity.txt"
        sanity.write_text("".join(f"{p}\n" for p in self.train))
        directory = self.root / "contract"
        directory.mkdir()
        registry = directory / "registry.json"
        registry.write_text(json.dumps({"schema": "stage5_seal_registry_v1", "sealed_video_identities": [SEALED_ID],
                                        "sealed_list_identity_sha256": "sealed-list-hash"}))
        self.manifest = directory / "manifest.json"
        train_id, val_id = list_identity_sha256(self.train), list_identity_sha256(self.val)
        self.manifest.write_text(json.dumps({
            "schema": "stage5_split_contract_v1", "name": "synthetic", "allows_new_training": True,
            "lists": {"train_core": {"identity_sha256": train_id}, "validation": {"identity_sha256": val_id},
                      "internal_test": {"identity_sha256": "sealed-list-hash"}},
            "sealed_splits": ["internal_test"], "seal_registry_required": True,
            "input_sha256": {"sanity_list": ic.file_sha256(sanity)}}))
        self.split_pins = directory / "pins.json"
        self.split_pins.write_text(json.dumps({"schema": "stage5_split_contract_pins_v1", "pins": {
            "seal_registry": {"path": str(registry), "expected_sha256": ic.file_sha256(registry)},
            "synthetic": {"path": str(self.manifest), "expected_sha256": ic.file_sha256(self.manifest)}}}))
        self.artifact, self.artifact_sha = fx.write_init_artifact(self.root / "init.pt", extra={"config": {"x": 1}})

        self.run = self.root / "s5_18"
        self.run.mkdir()
        model = build_initial_model("C0", 42)
        fx.load_artifact(model, self.artifact, self.artifact_sha)
        self.config = {**v3.S5_18_CONFIG, "feature_names": ",".join(v3.F_FEATURES), "feature_dim": 2, "depth": 6}
        self.checkpoint = self.run / v3.S5_18_FILE_NAME
        torch.save({"model": model.state_dict(), "config": self.config, "epoch": 20}, self.checkpoint)
        provenance = prov.build_run_provenance(
            split_manifest="synthetic", manifest_sha256=ic.file_sha256(self.manifest), train_identity_sha256=train_id,
            val_identity_sha256=val_id, init_checkpoint_sha256=self.artifact_sha, config=self.config,
            loss_spec={"loss": "cross_entropy"}, git={})
        prov.record_checkpoint(provenance, self.checkpoint, epoch=20)
        self.provenance = self.run / prov.RUN_PROVENANCE_NAME
        self.provenance.write_text(json.dumps(provenance))
        self.pins = self.root / "real_pins.json"
        self.approve()

    def write_val_list(self, paths: list[Path]) -> None:
        self.val_list.write_text("".join(f"{p}\n" for p in paths))

    def approve(self, v1: tuple[Any, Any] = (None, None), v2: tuple[Any, Any] = (None, None)) -> None:
        self.pins.write_text(json.dumps({
            "schema": ic.PINS_SCHEMA, "status": "approved", "approval_report_section": "synthetic",
            "v1": {"run_id": v1[0], "summary_sha256": v1[1]}, "v2": {"run_id": v2[0], "summary_sha256": v2[1]},
            "teacher_expected": {"sha256": None, "independent_past_hash": None},
            "s5_18_checkpoint": {"sha256": ic.file_sha256(self.checkpoint), "epoch": 20,
                                 "file_name": v3.S5_18_FILE_NAME, "provenance_sha256": ic.file_sha256(self.provenance)}}))
        self.approved = ic.file_sha256(self.pins)  # what an approval record would state

    def cfg(self, **override: Any) -> v3.Config:
        values: dict[str, Any] = dict(
            val_list=self.val_list, split_manifest="synthetic", split_pins=self.split_pins, real_pins=self.pins,
            approved_pins_sha256=self.approved, init_artifact=self.artifact, init_sha256=self.artifact_sha, s5_18_run=self.run,
            private_root=self.root / "private", shared_root=self.root / "shared", device="cpu",
            expected_sum_m=SUM_M, expected_videos=len(FRAMES), selftest_argv=None, gpu_preflight_argv=None)
        values.update(override)
        return v3.Config(**values)

    def private(self, name: str) -> Path:
        path = self.root / "work" / name
        path.mkdir(parents=True)
        return path

    def selection(self, name: str = "e2") -> tuple[Path, str]:
        private = self.private(name)
        result = v3.stage_e2(self.cfg(), private)
        return private / v3.SELECTION_NAME, result["selection_record_sha256"]


@contextlib.contextmanager
def world() -> Any:
    with tempfile.TemporaryDirectory(prefix="s519_v3_") as tmp:
        yield World(Path(tmp))


# ---- E1 -------------------------------------------------------------------------------------------------------------


def e1_cases(case) -> None:
    with world() as w:
        result = v3.stage_e1(w.cfg())
        values = result["values"]
        case("e1:all_nine_presets_in_one_case", result["status"] == "pass" and set(values["presets"]) == set(vc.PRESETS)
             and all(p == {"strict_load": True, "pointnext_state_matches": True} for p in values["presets"].values()),
             json.dumps(result)[:400])
        case("e1:catalog_has_one_case", vc.V3_CASES["V-KEY-2"] == ("real_initial_artifact",))
        case("e1:listed_metadata_named", values["metadata_keys_allowed"] == ["config"] and values["metadata_keys_unlisted"] == 0)
        case("e1:fits_the_schema", v3.KEY_VALUES(values))
        other, sha = w.fx.write_init_artifact(w.root / "other.pt", extra={"source_path": "/secret/x", "/secret/key": 1})
        result = v3.stage_e1(w.cfg(init_artifact=other, init_sha256=sha))
        text = json.dumps(result)
        case("e1:unlisted_metadata_only_counted", result["values"]["metadata_keys_unlisted"] == 2
             and result["values"]["metadata_keys_allowed"] == [] and "secret" not in text and "source_path" not in text)
        result = v3.stage_e1(w.cfg(init_sha256="0" * 64))
        case("e1:hash_mismatch", result["status"] == "fail" and result["reasons"] == ["init_artifact_hash_mismatch"]
             and v3.KEY_VALUES(result["values"]) and result["values"]["key_count"] is None)
        result = v3.stage_e1(w.cfg(init_artifact=w.root / "absent.pt"))
        case("e1:missing_file_no_random_fallback", result["status"] == "fail" and result["reasons"] == ["init_artifact_missing"])
        extra, sha = w.fx.write_init_artifact(w.root / "extra_key.pt", transform=lambda s: {**s, "pointnext.extra": s[next(iter(s))]})
        result = v3.stage_e1(w.cfg(init_artifact=extra, init_sha256=sha))
        case("e1:keys_mismatch_not_relaxed", result["status"] == "fail" and result["reasons"] == ["init_artifact_keys_mismatch"])


# ---- E2 -------------------------------------------------------------------------------------------------------------


def e2_cases(case) -> None:
    import h5py

    with world() as w:
        private = w.private("normal")
        reads: list[str] = []
        real_getitem = h5py.Group.__getitem__

        def logged(self, name):
            item = real_getitem(self, name)
            if isinstance(item, h5py.Dataset):
                reads.append(item.name)
            return item

        h5py.Group.__getitem__ = logged
        try:
            result = v3.stage_e2(w.cfg(), private)
        finally:
            h5py.Group.__getitem__ = real_getitem
        record = json.loads((private / v3.SELECTION_NAME).read_text())
        case("e2:frame_order_only", set(reads) == {"/point_cloud/frame_order"} and len(reads) == len(FRAMES), str(reads[:6]))
        case("e2:selection", result["status"] == "pass" and (result["m_min"], result["m_median"], result["m_max"]) == (1, 2, 4)
             and result["sum_m"] == SUM_M and [record["selected"][r]["manifest_index"] for r in v3.ROLES] == [1, 0, 2],
             json.dumps(result))
        case("e2:hash_of_the_whole_record", result["selection_record_sha256"] == ic.file_sha256(private / v3.SELECTION_NAME))
        text = json.dumps(result)
        case("e2:shared_has_no_identity_no_per_video", "20990101" not in text and "m_by_video" not in text and "selected" not in text)
        case("e2:private_keeps_the_mapping", len(record["m_by_video"]) == len(FRAMES) and record["read_keys"] == [v3.READ_ONLY_KEY])
        private = w.private("sum")
        before = w.pins.read_bytes()
        result = v3.stage_e2(w.cfg(expected_sum_m=SUM_M + 1), private)
        case("e2:sum_mismatch_reported_not_adopted", result["status"] == "needs_review" and result["reason"] == "sum_m_mismatch"
             and result["selection_record_sha256"] is None and not (private / v3.SELECTION_NAME).exists()
             and w.pins.read_bytes() == before)

        def refused(name: str, change: Callable[[], None], want: str, restore: Callable[[], None]) -> None:
            change()
            private = w.private(f"refused_{name}")
            opened: list[int] = []
            real = h5py.File

            def counting(*args, **kwargs):
                opened.append(1)
                return real(*args, **kwargs)

            h5py.File = counting
            try:
                got = code_of(lambda: v3.stage_e2(w.cfg(), private))
            finally:
                h5py.File = real
                restore()
            case(f"e2:{name}", got == want and not opened, f"{got} {len(opened)}")

        sealed = w.fx.write_h5(w.root / "val" / f"{SEALED_ID}_s519_v1.h5", frames=8, seed=1)
        restore = lambda: w.write_val_list(w.val)  # noqa: E731
        refused("sealed_opens_nothing", lambda: w.write_val_list([*w.val[:-1], sealed]), "sealed_or_unidentified_input", restore)
        refused("role_opens_nothing", lambda: w.write_val_list(list(reversed(w.val))), "role_identity_mismatch", restore)
        got = code_of(lambda: v3.stage_e2(w.cfg(expected_videos=len(FRAMES) + 1), w.private("count")))
        case("e2:count", got == "input_set_mismatch")


# ---- E3 -------------------------------------------------------------------------------------------------------------


def e3_cases(case) -> None:
    with world() as w:
        record, frozen = w.selection()
        private = w.private("normal")
        result = v3.stage_e3(w.cfg(), private, frozen, record)
        cases = result["cases"]
        case("e3:three_videos_three_paths_pass", set(cases) == set(v3.ROLES)
             and all(c["status"] == "pass" and not c["reasons"] for c in cases.values()), json.dumps(result)[:800])
        one = cases["m_min"]["values"]
        case("e3:windows_points_votes", one["windows_match"] and one["point_indices_match"] and one["votes_match"])
        case("e3:both_old_paths_compared", one["predict_h5"]["status"] == "pass" and one["predict_frame_windows"]["status"] == "pass")
        case("e3:fits_the_schema", all(v3.INF_VALUES({**c["values"], "checkpoint_sha256": result["checkpoint_sha256"]})
                                       for c in cases.values()))
        case("e3:nothing_of_the_predictions_saved", sorted(p.name for p in private.iterdir()) == ["outcome_DO_NOT_SHARE.json"])

        def stopped(name: str, want: str, *, change: Callable[[], Any] = lambda: None, restore: Callable[[], Any] = lambda: None,
                    frozen_sha: str | None = None, cfg: v3.Config | None = None) -> None:
            change()
            try:
                got = code_of(lambda: v3.stage_e3(cfg or w.cfg(), w.private(f"stop_{name}"), frozen_sha or frozen, record))
            finally:
                restore()
            case(f"e3:{name}", got == want, str(got))

        stopped("selection_hash_differs", "selection_record_changed", frozen_sha="0" * 64)
        saved_record = record.read_bytes()
        stopped("selection_record_edited", "selection_record_changed", change=lambda: record.write_bytes(saved_record + b" "),
                restore=lambda: record.write_bytes(saved_record))
        sealed = w.fx.write_h5(w.root / "val" / f"{SEALED_ID}_s519_v1.h5", frames=8, seed=1)
        stopped("sealed_again", "sealed_or_unidentified_input", change=lambda: w.write_val_list([*w.val[:-1], sealed]),
                restore=lambda: w.write_val_list(w.val))
        stopped("role_again", "role_identity_mismatch", change=lambda: w.write_val_list(list(reversed(w.val))),
                restore=lambda: w.write_val_list(w.val))
        saved_pins = w.pins.read_bytes()

        def pins_edit(change: Callable[[dict[str, Any]], None]) -> Callable[[], None]:
            def apply() -> None:
                data = json.loads(saved_pins)
                change(data)
                w.pins.write_text(json.dumps(data))
                w.approved = ic.file_sha256(w.pins)  # approved here, so that each case is about the content
            return apply

        def restore_pins() -> None:
            w.pins.write_bytes(saved_pins)
            w.approved = ic.file_sha256(w.pins)

        def swap_without_approval() -> None:
            w.pins.write_bytes(saved_pins + b" ")

        stopped("pins_changed_after_the_approval", "pins_invalid", change=swap_without_approval, restore=restore_pins)

        stopped("pins_unapproved", "pins_invalid", change=pins_edit(lambda p: p.update(status="unapproved")), restore=restore_pins)
        stopped("pins_other_epoch", "pins_invalid", change=pins_edit(lambda p: p["s5_18_checkpoint"].update(epoch=19)), restore=restore_pins)
        stopped("pins_checkpoint_hash", "checkpoint_rejected", change=pins_edit(
            lambda p: p["s5_18_checkpoint"].update(sha256="1" * 64)), restore=restore_pins)
        stopped("pins_provenance_hash", "provenance_rejected", change=pins_edit(
            lambda p: p["s5_18_checkpoint"].update(provenance_sha256="1" * 64)), restore=restore_pins)
        saved_provenance = w.provenance.read_bytes()

        def provenance_edit(change: Callable[[dict[str, Any]], None]) -> Callable[[], None]:
            def apply() -> None:
                data = json.loads(saved_provenance)
                change(data)
                w.provenance.write_text(json.dumps(data))
                w.approve()
            return apply

        def restore_provenance() -> None:
            w.provenance.write_bytes(saved_provenance)
            w.approve()

        stopped("provenance_epoch_absent", "provenance_rejected", change=provenance_edit(
            lambda p: p["checkpoints"][0].update(epoch=19)), restore=restore_provenance)
        stopped("provenance_file_name", "provenance_rejected", change=provenance_edit(
            lambda p: p["checkpoints"][0].update(file_name="other.pt")), restore=restore_provenance)
        stopped("provenance_hash_of_the_checkpoint", "provenance_rejected", change=provenance_edit(
            lambda p: p["checkpoints"][0].update(sha256="1" * 64)), restore=restore_provenance)
        stopped("provenance_other_contract", "provenance_rejected", change=provenance_edit(
            lambda p: p.update(manifest_sha256="1" * 64)), restore=restore_provenance)

        import torch

        saved_checkpoint = w.checkpoint.read_bytes()

        def checkpoint_edit(change: Callable[[dict[str, Any]], None]) -> Callable[[], None]:
            def apply() -> None:
                data = torch.load(w.checkpoint, map_location="cpu")
                change(data)
                torch.save(data, w.checkpoint)
                provenance = json.loads(saved_provenance)
                provenance["checkpoints"][0]["sha256"] = ic.file_sha256(w.checkpoint)
                w.provenance.write_text(json.dumps(provenance))
                w.approve()
            return apply

        def restore_checkpoint() -> None:
            w.checkpoint.write_bytes(saved_checkpoint)
            w.provenance.write_bytes(saved_provenance)
            w.approve()

        stopped("s5_19_checkpoint_refused", "s5_19_checkpoint_refused", change=checkpoint_edit(lambda c: c.update(s519={})),
                restore=restore_checkpoint)
        stopped("other_saved_epoch", "checkpoint_rejected", change=checkpoint_edit(lambda c: c.update(epoch=19)),
                restore=restore_checkpoint)
        for key, value in (("pointnext_norm", "batchnorm"), ("window_stride_frames", 16), ("no_normalize_points", True),
                           ("width", 64), ("feature_names", "intensity")):
            stopped(f"config_{key}", "checkpoint_config_mismatch", restore=restore_checkpoint,
                    change=checkpoint_edit(lambda c, k=key, v=value: c["config"].update({k: v})))
        stopped("config_key_absent", "checkpoint_config_mismatch", restore=restore_checkpoint,
                change=checkpoint_edit(lambda c: c["config"].pop("include_tail_window")))
        stopped("state_keys_not_relaxed", "checkpoint_rejected", restore=restore_checkpoint, change=checkpoint_edit(
            lambda c: c["model"].update(extra_key=torch.zeros(1))))

        def scale(model: Any) -> None:
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.mul_(1.5)

        def before_check(moment: str, models: dict[str, Any]) -> None:
            if moment == "before_state_check":
                scale(models["predict_h5"])

        result = v3.stage_e3(w.cfg(model_hook=before_check), w.private("state"), frozen, record)
        case("e3:state_difference_fails_without_inference", all(
            c["status"] == "fail" and c["reasons"] == ["state_mismatch"] and c["values"] is None for c in result["cases"].values()))

        def after_check(moment: str, models: dict[str, Any]) -> None:
            if moment == "after_state_check":
                scale(models["predict_frame_windows"])

        result = v3.stage_e3(w.cfg(model_hook=after_check), w.private("weights"), frozen, record)
        one = result["cases"]["m_min"]
        case("e3:weight_difference_detected", one["status"] == "fail" and "predict_frame_windows:probability" in one["reasons"]
             and one["values"]["predict_h5"]["status"] == "pass", json.dumps(one)[:500])

        real_compare = vc.compare_labels

        def near_threshold(*args: Any) -> dict[str, Any]:
            real_compare(*args)
            return {"status": "needs_review", "reasons": ["label_difference_only_near_threshold"], "L_a_prob_max_abs": 1e-6,
                    "L_b_label_equal": False, "L_c_differences": 1, "L_c_all_in_band": True, "L_c_values": [[0.5, 0.5]]}

        vc.compare_labels = near_threshold
        try:
            result = v3.stage_e3(w.cfg(), w.private("needs_review"), frozen, record)
        finally:
            vc.compare_labels = real_compare
        one = result["cases"]["m_min"]
        case("e3:near_threshold_stays_needs_review", one["status"] == "needs_review"
             and one["values"]["predict_h5"]["near_threshold_only"] is True and "L_c_values" not in json.dumps(one))


# ---- the parent, end to end ----------------------------------------------------------------------------------------------


def _forbidden(w: World) -> list[str]:
    return [str(w.root), ".h5", "/tmp", "20990101_", "Traceback", "secret", "h5_path", "m_by_video", "fixture_content"]


def parent_cases(case) -> None:
    counter = [0]

    def fixture_worker(w: World, values: dict[str, Any]) -> Any:
        cfg_path = w.root / "worker_cfg.json"
        cfg_path.write_text(json.dumps({k: str(v) for k, v in values.items()}))
        script = str(Path(__file__).resolve())

        def argv(stage: str, private: Path, frozen: str | None, selection: Path | None) -> list[str]:
            extra = [frozen or "", str(selection) if selection else ""]
            return [sys.executable, script, "--fixture-worker", stage, str(private), str(cfg_path), *extra]
        return argv

    def run_parent(w: World, *, v1: Path, v2: Path, worker_values: dict[str, Any] | None = None, **cfg_override: Any
                   ) -> tuple[int, Path, str]:
        cfg = w.cfg(current_hash=_unchanged, **cfg_override)
        counter[0] += 1
        run_id = f"2099{counter[0]:04d}T000000Z"
        terminal = io.StringIO()
        base = dict(val_list=w.val_list, split_manifest="synthetic", split_pins=w.split_pins, real_pins=w.pins,
                    approved_pins_sha256=w.approved, init_artifact=w.artifact, init_sha256=w.artifact_sha, s5_18_run=w.run, expected_sum_m=SUM_M,
                    expected_videos=len(FRAMES))
        base.update(worker_values or {})
        with contextlib.redirect_stdout(terminal), contextlib.redirect_stderr(terminal):
            status = v3.supervise(cfg, run_id=run_id, v1_summary=v1, v2_summary=v2, worker_argv=fixture_worker(w, base))
        return status, Path(cfg.shared_root) / run_id, terminal.getvalue()

    def shared_text(directory: Path) -> str:
        return "".join(p.read_text() for p in directory.iterdir())

    def statuses(directory: Path) -> dict[str, str]:
        return {line["id"]: line["status"] for line in map(json.loads, (directory / "results.jsonl").read_text().splitlines())}

    with world() as w:
        v1_path = write_v1_run(w.root / "v1")
        v2_path = write_v2_run(w.root / "v2")
        accepted = dict(v1=(gs.RUN, ic.file_sha256(v1_path)), v2=(gs.RUN, ic.file_sha256(v2_path)))
        w.approve(**accepted)
        limits = {"selftest": rc.Limits(60.0, 10 ** 8), "E1": rc.Limits(300.0, 10 ** 7), "E2": rc.Limits(300.0, 10 ** 7),
                  "E3": rc.Limits(600.0, 10 ** 7)}

        def report(name: str, status: int, directory: Path, terminal: str, want_exit: int, want: dict[str, str]) -> None:
            text = shared_text(directory) + terminal
            leaks = [item for item in _forbidden(w) if item in text]
            got = statuses(directory)
            case(f"parent:{name}", status == want_exit and all(got.get(k) == v for k, v in want.items()) and not leaks,
                 f"exit={status} got={got} leaks={leaks}")

        status, directory, terminal = run_parent(w, v1=v1_path, v2=v2_path, limits=limits)
        report("all_stages_pass", status, directory, terminal, 0, {c: "pass" for c in vc.expected_cases("V3")})
        summary = json.loads((directory / "summary.json").read_text())
        case("parent:summary_collected", summary["collection_complete"] and summary["all_required_pass"]
             and summary["expected_cases"] == 4)
        case("parent:shared_files", sorted(p.name for p in directory.iterdir())
             == ["gate.json", "invocations.jsonl", "results.jsonl", "selection.json", "summary.json"])
        line = json.loads((directory / "results.jsonl").read_text().splitlines()[0])
        case("parent:line_keeps_the_fixed_fields", set(line) == set(vc.RECORD_FIELDS) and line["fixture_sha256"] == ic.file_sha256(STAGE5 / "checks/real_h5/s5_19_real_pins.json")
             and set(line["source_sha256"]) == set(v3.SOURCE_FILES) and set(line["runtime"]) == {"python", "torch", "cuda", "device", "gpu_name"})
        gate = json.loads((directory / "gate.json").read_text())
        case("parent:gate_recorded", gate["passed"] is True and gate["v1"]["status"] == "pass" and gate["v2"]["status"] == "pass"
             and gate["pins"]["status"] == "pass")
        selection = json.loads((directory / "selection.json").read_text())
        case("parent:selection_shared_only_as_allowed", set(selection) == {
            "schema", "status", "failure_code", "sum_m", "selection_record_sha256", "m_min", "m_median", "m_max"})

        everything_not_run = {c: "not_run" for c in vc.expected_cases("V3")}

        def gate_blocks(name: str, *, want_exit: int = 4, **kwargs: Any) -> None:
            status, directory, terminal = run_parent(w, limits=limits, worker_values={"fail_if_started": True}, **kwargs)
            report(name, status, directory, terminal, want_exit, everything_not_run)

        gate_blocks("selftest_failed_opens_nothing", v1=v1_path, v2=v2_path,
                    selftest_argv=(sys.executable, "-c", "raise SystemExit(4)"))
        gate_blocks("a_listed_source_missing_opens_nothing", want_exit=2, v1=v1_path, v2=v2_path, source_root=w.root)
        gate_blocks("v1_gate_failed_opens_nothing", v1=write_v1_run(w.root / "v1_bad", status="fail"), v2=v2_path)
        gate_blocks("v2_gate_failed_opens_nothing", v1=v1_path, v2=write_v2_run(
            w.root / "v2_bad", after_cases=lambda d: (d / "g_records.jsonl").unlink()))
        gate_blocks("summary_absent_opens_nothing", v1=w.root / "absent1.json", v2=w.root / "absent2.json")
        other_v2 = write_v2_run(w.root / "v2_other")
        (other_v2).write_text(other_v2.read_text() + " ")
        gate_blocks("v2_run_not_the_accepted_one", v1=v1_path, v2=other_v2)
        gate_blocks("gpu_record_failed", v1=v1_path, v2=v2_path, gpu_preflight_argv=(sys.executable, "-c", "raise SystemExit(1)"))
        accepted_pins, accepted_digest = w.pins.read_bytes(), w.approved
        pins = json.loads(accepted_pins)
        pins["status"] = "unapproved"
        w.pins.write_text(json.dumps(pins))
        w.approved = ic.file_sha256(w.pins)
        gate_blocks("pins_not_approved", v1=v1_path, v2=v2_path)
        w.pins.write_bytes(accepted_pins)
        w.approved = accepted_digest
        pins = json.loads(accepted_pins)
        pins["s5_18_checkpoint"]["sha256"] = "a" * 64  # it still says approved, with its section
        w.pins.write_text(json.dumps(pins))
        gate_blocks("pins_say_approved_but_another_digest", v1=v1_path, v2=v2_path)
        w.pins.write_bytes(accepted_pins)

        def stage_fails(name: str, behaviour: str, want: dict[str, str], *, want_exit: int) -> None:
            status, directory, terminal = run_parent(w, v1=v1_path, v2=v2_path, limits=limits,
                                                     worker_values={"behaviour": behaviour})
            report(name, status, directory, terminal, want_exit, want)

        key, *infs = vc.expected_cases("V3")
        stage_fails("e1_exception_text_hidden", "e1_raise", {key: "error", **{c: "not_run" for c in infs}}, want_exit=4)
        status, directory, terminal = run_parent(w, v1=v1_path, v2=v2_path, limits=limits, worker_values={"init_sha256": "0" * 64})
        report("e1_fail_stops_later_stages", status, directory, terminal, 4, {key: "fail", **{c: "not_run" for c in infs}})
        case("parent:e1_fail_no_selection_file", not (directory / "selection.json").exists())
        status, directory, terminal = run_parent(w, v1=v1_path, v2=v2_path, limits=limits, worker_values={"expected_sum_m": SUM_M + 1})
        report("sum_mismatch_stops_e3", status, directory, terminal, 4, {key: "pass", **{c: "not_run" for c in infs}})
        case("parent:sum_mismatch_reported", json.loads((directory / "selection.json").read_text())["status"] == "needs_review")
        stage_fails("e3_partial_results_kept_after_oom", "e3_oom_second",
                    {key: "pass", infs[0]: "error", infs[1]: "error", infs[2]: "error"}, want_exit=4)
        status, directory, terminal = run_parent(w, v1=v1_path, v2=v2_path, limits=limits,
                                                 worker_values={"behaviour": "e3_oom_second"})
        lines = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines()]
        case("parent:measured_values_kept_apart_from_the_verdict", lines[1]["values"].get("windows_match") is True
             and lines[1]["reasons"] == ["gpu_oom"] and lines[2]["values"] == {} and lines[2]["reasons"] == ["gpu_oom"])

        # Report 161 E4-R1: all three results saved as pass, and then the stage does not end well.
        def after_saving(name: str, behaviour: str, code: str, *, e3_limit: rc.Limits) -> None:
            status, directory, terminal = run_parent(w, v1=v1_path, v2=v2_path, limits={**limits, "E3": e3_limit},
                                                     worker_values={"behaviour": behaviour})
            report(f"saved_passes_{name}", status, directory, terminal, 4, {key: "pass", **{c: "error" for c in infs}})
            rows = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines()][1:]
            summary = json.loads((directory / "summary.json").read_text())
            case(f"parent:saved_passes_{name}_cause_and_values_kept", all(
                row["reasons"] == [code] and row["values"].get("windows_match") is True for row in rows)
                and summary["all_required_pass"] is False and summary["collection_complete"] is True,
                json.dumps(rows[0]["reasons"]))

        after_saving("timeout", "e3_saved_sleep", "walltime_exceeded", e3_limit=rc.Limits(20.0, 10 ** 7, poll_seconds=0.1,
                                                                                          term_grace_seconds=1.0))
        after_saving("abnormal_exit", "e3_saved_kill", "child_failed", e3_limit=limits["E3"])
        after_saving("output_limit", "e3_saved_flood", "private_file_limit_exceeded", e3_limit=rc.Limits(600.0, 10 ** 6))
        after_saving("exit_0_without_the_final_outcome", "e3_saved_exit_0", "child_failed", e3_limit=limits["E3"])
        status, directory, terminal = run_parent(w, v1=v1_path, v2=v2_path, limits=limits,
                                                 worker_values={"behaviour": "e3_saved_complete"})
        report("saved_passes_then_a_normal_end_is_the_control", status, directory, terminal, 0,
               {key: "pass", **{c: "pass" for c in infs}})
        swapped_at = w.pins.read_bytes()
        status, directory, terminal = run_parent(w, v1=v1_path, v2=v2_path, limits=limits,
                                                 worker_values={"behaviour": "swap_pins_after_gate"})
        w.pins.write_bytes(swapped_at)
        report("pins_replaced_after_the_gate", status, directory, terminal, 4, {key: "pass", **{c: "error" for c in infs}})
        line = json.loads((directory / "results.jsonl").read_text().splitlines()[1])
        case("parent:pins_replaced_after_the_gate_code", line["reasons"] == ["pins_invalid"], str(line["reasons"]))
        stage_fails("e3_exception_text_hidden", "e3_raise", {key: "pass", **{c: "error" for c in infs}}, want_exit=4)
        stage_fails("unlisted_value_stops_writing", "e1_unlisted_value", {}, want_exit=2)
        status, directory, terminal = run_parent(w, v1=v1_path, v2=v2_path, limits=limits, worker_values={"behaviour": "e1_unlisted_value"})
        failure = json.loads((directory / "failure.json").read_text())
        case("parent:schema_violation_is_the_fixed_error", failure["code"] == "shared_schema_violation"
             and "secret" not in shared_text(directory) and "secret" not in terminal)
        tight = {**limits, "E3": rc.Limits(0.5, 10 ** 7, poll_seconds=0.1, term_grace_seconds=1.0)}
        status, directory, terminal = run_parent(w, v1=v1_path, v2=v2_path, limits=tight, worker_values={"behaviour": "e3_sleep"})
        report("walltime_error_no_retry", status, directory, terminal, 4, {key: "pass", **{c: "error" for c in infs}})
        line = json.loads((directory / "results.jsonl").read_text().splitlines()[1])
        case("parent:walltime_code_in_the_line", line["reasons"] == ["walltime_exceeded"])
        invocations = (directory / "invocations.jsonl").read_text().splitlines()
        case("parent:one_invocation_per_id", len(invocations) == 2)


def run_fixture_worker(stage: str, private: str, cfg_path: str, frozen: str, selection: str) -> int:
    """A stage of the parent's end-to-end cases: FX-STUB and synthetic files, in a real child process."""
    import s5_19_v1_fixtures as fx

    fx.install_stub_backbone()
    values = json.loads(Path(cfg_path).read_text())
    behaviour = values.pop("behaviour", "normal")
    if values.pop("fail_if_started", None):
        raise SystemExit(70)
    for key in ("expected_sum_m", "expected_videos"):
        values[key] = int(values[key])
    for key in ("val_list", "split_pins", "real_pins", "init_artifact", "s5_18_run"):
        values[key] = Path(values[key])
    cfg = v3.Config(device="cpu", selftest_argv=None, gpu_preflight_argv=None, **values)
    if behaviour == "e1_raise" and stage == "E1":
        def work():
            raise ValueError("/secret/20990101_000001_1_s519_v1.h5")
        return rc.worker_guard(Path(private), work)
    if behaviour == "e1_unlisted_value" and stage == "E1":
        return rc.worker_guard(Path(private), lambda: {**v3.stage_e1(cfg), "values": {"path": "/secret/value"}})
    if behaviour == "swap_pins_after_gate" and stage == "E2":
        cfg.real_pins.write_bytes(cfg.real_pins.read_bytes() + b" ")
    if behaviour.startswith("e3_saved_") and stage == "E3":
        def saved(completed: bool) -> dict[str, Any]:
            route = {"status": "pass", "prob_max_abs": 0.0, "label_differences": 0, "near_threshold_only": None}
            values = {"windows_match": True, "point_indices_match": True, "votes_match": True, "predict_h5": dict(route),
                      "predict_frame_windows": dict(route), "seconds": 0.1}
            return {"cases": {role: {"status": "pass", "reasons": [], "values": dict(values)} for role in v3.ROLES},
                    "completed": completed, "checkpoint_sha256": "a" * 64,
                    "runtime": {"torch": None, "cuda": None, "gpu_name": None}}

        def work() -> dict[str, Any]:
            rc.write_outcome(Path(private), code=None, result=saved(False))  # as stage_e3 does after the third video
            if behaviour == "e3_saved_sleep":
                import time

                time.sleep(120)
            elif behaviour == "e3_saved_kill":
                os.kill(os.getpid(), 9)
            elif behaviour == "e3_saved_flood":
                (Path(private) / "large").write_bytes(b"x" * (10 ** 6 + 10))
            elif behaviour == "e3_saved_exit_0":
                os._exit(0)
            return saved(True)
        return rc.worker_guard(Path(private), work)
    if behaviour == "e3_raise" and stage == "E3":
        def work():
            raise ValueError("/secret/20990101_000001_1_s519_v1.h5")
        return rc.worker_guard(Path(private), work)
    if behaviour == "e3_sleep" and stage == "E3":
        import time

        time.sleep(120)
        return 0
    if behaviour == "e3_oom_second" and stage == "E3":
        real = v3.compare_one_video
        calls = [0]

        def second_fails(*args: Any) -> Any:
            calls[0] += 1
            if calls[0] == 2:
                raise RuntimeError("CUDA out of memory")
            return real(*args)

        v3.compare_one_video = second_fails
    return v3.worker_main(cfg, stage, Path(private), frozen_sha256=frozen or None,
                          selection_record=Path(selection) if selection else None)


# ---- the real main() and its worker branch (plan 4e-4 12, report 168.3) ---------------------------------------------------
#
# Isolation as in check_dummy_s5_19_input_check: Config is replaced by the synthetic one (FX-STUB, CPU) whose paths are checked
# before it starts, the worker command goes through a shim into the real main() with --worker, and parent and worker run under
# s5_19_real_read_guard (the guard's own cases are there). This connects the arguments; it does not show the real Config on real
# data, nor the real model's inference.

CONFIG_PATHS = ("val_list", "split_pins", "real_pins", "init_artifact", "s5_18_run", "private_root", "shared_root")


def main_worker(cfg_path: str, log: str, opens: str, argv: list[str]) -> int:
    """What `python check_stage5_s5_19_v3.py --worker ...` would run, on the synthetic Config."""
    import s5_19_v1_fixtures as fx

    with open(log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(argv) + "\n")
    fx.install_stub_backbone()
    values = json.loads(Path(cfg_path).read_text())
    for key in ("expected_sum_m", "expected_videos"):
        values[key] = int(values[key])
    for key in ("val_list", "split_pins", "real_pins", "init_artifact", "s5_18_run"):
        values[key] = Path(values[key])
    base = v3.Config(device="cpu", selftest_argv=None, gpu_preflight_argv=None, **values)
    v3.Config = lambda approved_pins_sha256="": dataclasses.replace(base, approved_pins_sha256=approved_pins_sha256)
    if argv[0] != str(Path(v3.__file__).resolve()):
        return 70
    guard = rg.Guard(record=opens, programs=(sys.executable, "git"))
    with guard.active():
        return v3.main(argv[1:])


def main_cases(case) -> None:
    violations = Path(tempfile.mkdtemp(prefix="s519_v3_guard_")) / "violations.txt"
    guard = rg.Guard(record=violations, programs=(sys.executable, "git"))
    with guard.active():
        _main_body(case, guard, violations)
    case("main:nothing_refused_in_any_parent_or_worker", not guard.violations and not violations.exists(),
         f"{guard.violations[:2]} {violations.read_text()[:300] if violations.exists() else ''}")


def _main_body(case, guard: rg.Guard, opens: Path) -> None:
    real_config, real_stamp = v3.Config, rc.utc_stamp
    counter = [0]

    def stamp() -> str:
        counter[0] += 1
        return f"2098{counter[0]:04d}T000000Z"

    with world() as w:
        v1_path = write_v1_run(w.root / "v1")
        v2_path = write_v2_run(w.root / "v2")
        w.approve(v1=(gs.RUN, ic.file_sha256(v1_path)), v2=(gs.RUN, ic.file_sha256(v2_path)))
        log = w.root / "worker_argv.jsonl"
        cfg_path = w.root / "main_cfg.json"
        cfg_path.write_text(json.dumps({key: str(value) for key, value in dict(
            val_list=w.val_list, split_manifest="synthetic", split_pins=w.split_pins, real_pins=w.pins, init_artifact=w.artifact,
            init_sha256=w.artifact_sha, s5_18_run=w.run, expected_sum_m=SUM_M, expected_videos=len(FRAMES)).items()}))
        shim = w.root / "python_shim.sh"
        shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{Path(__file__).resolve()}" --main-worker "{cfg_path}" "{log}" "{opens}" "$@"\n')
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
        failing = w.root / "failing_python.sh"
        failing.write_text("#!/bin/sh\nexit 9\n")
        failing.chmod(failing.stat().st_mode | stat.S_IXUSR)
        guard.allow(shim)
        guard.allow(failing)
        limits = {"selftest": rc.Limits(60.0, 10 ** 8), "E1": rc.Limits(300.0, 10 ** 7), "E2": rc.Limits(300.0, 10 ** 7),
                  "E3": rc.Limits(600.0, 10 ** 7)}

        def call(argv: list[str], python: Path = shim) -> tuple[int, str]:
            base = w.cfg(python=str(python), current_hash=_unchanged, limits=limits)
            problems = rg.outside(w.root, {name: getattr(base, name) for name in CONFIG_PATHS}) + rg.list_outside(w.root, base.val_list)
            if problems:
                raise RuntimeError(f"the case's Config is not synthetic: {problems}")
            v3.Config = lambda approved_pins_sha256="": dataclasses.replace(base, approved_pins_sha256=approved_pins_sha256)
            rc.utc_stamp = stamp
            terminal = io.StringIO()
            try:
                with contextlib.redirect_stdout(terminal), contextlib.redirect_stderr(terminal):
                    try:
                        return v3.main(argv), terminal.getvalue()
                    except SystemExit as stop:
                        return int(stop.code or 0), terminal.getvalue()
            finally:
                v3.Config, rc.utc_stamp = real_config, real_stamp

        def started() -> list[list[str]]:
            return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

        def latest_shared() -> Path:
            return w.root / "shared" / f"2098{counter[0]:04d}T000000Z"

        args = ["--v1_summary", str(v1_path), "--v2_summary", str(v2_path), "--approved_pins_sha256", w.approved]

        def refused(name: str, argv: list[str]) -> None:
            before = len(started())
            status, terminal = call(argv)
            case(f"main:{name}", status == 2 and len(started()) == before and str(w.root) not in terminal, f"{status} {terminal[:200]}")

        refused("no_v1_summary", args[2:])
        refused("no_v2_summary", args[:2] + args[4:])
        refused("no_digest", args[:4])
        refused("digest_malformed", [*args[:5], w.approved[:-1] + "Z"])

        status, terminal = call(args)
        calls = started()
        stages = [c[c.index("--worker") + 1] for c in calls if "--worker" in c]
        digests = {c[c.index("--approved_pins_sha256") + 1] for c in calls}
        case("main:connects_to_every_stage", status == 0 and stages == ["E1", "E2", "E3"] and digests == {w.approved}
             and all(c[1] == "--worker" for c in calls), f"{status} {stages} {digests}")
        e3 = calls[-1] if calls else []
        selection = json.loads((latest_shared() / "selection.json").read_text())
        case("main:e3_gets_the_frozen_selection", "--frozen" in e3 and e3[e3.index("--frozen") + 1] == selection["selection_record_sha256"]
             and "--selection" in e3 and Path(e3[e3.index("--selection") + 1]).name == v3.SELECTION_NAME, str(e3[-4:]))
        summary = json.loads((latest_shared() / "summary.json").read_text())
        case("main:the_control_passes_end_to_end", summary["all_required_pass"] is True and summary["received_cases"] == 4)
        case("main:terminal_is_fixed_lines", str(w.root) not in terminal and "Traceback" not in terminal
             and all(line.startswith("[v3] ") for line in terminal.splitlines()), terminal[:300])
        fields = {name: getattr(real_config(), name) for name in CONFIG_PATHS}   # compared only; a real Config is never started
        case("main:the_check_refuses_the_real_config", len(rg.outside(w.root, fields)) == len(CONFIG_PATHS))

        before = len(started())
        status, terminal = call([*args[:5], "0" * 64])
        got = {line["id"]: line["status"] for line in map(json.loads, (latest_shared() / "results.jsonl").read_text().splitlines())}
        case("main:unapproved_digest_opens_nothing", status == 4 and len(started()) == before and set(got.values()) == {"not_run"},
             f"{status} {got}")

        status, terminal = call(args, python=failing)
        got = {line["id"]: line["status"] for line in map(json.loads, (latest_shared() / "results.jsonl").read_text().splitlines())}
        case("main:worker_failure_reaches_the_caller", status == 4 and got["V-KEY-2:real_initial_artifact"] == "error"
             and got["V-INF-2:m_min"] == "not_run", f"{status} {got}")

        private = w.private("direct")
        base = w.cfg(current_hash=_unchanged)
        v3.Config = lambda approved_pins_sha256="": dataclasses.replace(base, approved_pins_sha256=approved_pins_sha256)
        previous = os.umask(0o022)   # worker_main sets the worker's umask; this process goes on afterwards
        try:
            status = v3.main(["--worker", "E2", "--private", str(private), "--approved_pins_sha256", w.approved])
        finally:
            v3.Config = real_config
            os.umask(previous)
        case("main:worker_branch_runs_the_stage", status == 0 and (private / v3.SELECTION_NAME).is_file(), str(status))
    case("main:config_restored", v3.Config is real_config and rc.utc_stamp is real_stamp)


# ---- running --------------------------------------------------------------------------------------------------------


def run_cases() -> dict[str, tuple[bool, str]]:
    out: dict[str, tuple[bool, str]] = {}

    def case(name: str, ok: Any, detail: str = "") -> None:
        if name in out:
            raise RuntimeError(f"case {name} twice")
        out[name] = (bool(ok), str(detail))

    for group in (selection_cases, gate_cases, e1_cases, e2_cases, e3_cases, parent_cases, main_cases):
        try:
            group(case)
        except Exception as error:  # noqa: BLE001 - a broken group is a failed case, not a crash of the self-check
            out[f"{group.__name__}:raised"] = (False, f"{type(error).__name__}: {error}\n{traceback.format_exc()[-1500:]}")
    return out


def main() -> int:
    if len(sys.argv) > 5 and sys.argv[1] == "--main-worker":
        return main_worker(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    if len(sys.argv) == 7 and sys.argv[1] == "--fixture-worker":
        return run_fixture_worker(*sys.argv[2:7])
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    results = run_cases()
    for name, (ok, detail) in results.items():
        print(json.dumps({"case": name, "status": "pass" if ok else "fail", "detail": "" if ok else detail[:1800]}))
    failed = [name for name, (ok, _) in results.items() if not ok]
    print(json.dumps({"summary": "s5_19_v3_selftest", "cases": len(results), "failed": failed,
                      "status": "pass" if not failed else "fail"}))
    return 0 if not failed else 4


if __name__ == "__main__":
    raise SystemExit(main())
