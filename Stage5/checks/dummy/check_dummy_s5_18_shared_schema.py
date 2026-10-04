from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stage5.evaluation import shared_schema as ss  # noqa: E402
from stage5.utils.split_identity import file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-18 S18-1: the shared-JSON item table (management document 4.3).
#
#   [1] a payload synthesised from each spec conforms;
#   [2] removing any single specified item (every expanded path is tried) is
#       reported under that item -- including the four S5-17 supplement items;
#   [3] the value checks: defined + undefined = total, undefined stays null,
#       non-finite numbers, denominator identities, pair counts, confusion counts;
#   [4] optional: the published S5-17 run.json + supplement.json conform to
#       S5_17_SPEC, and run.json alone (without the supplement) does NOT --
#       i.e. the table would have caught the S5-17 omission. Runs only when the
#       shared copies are reachable and their SHA-256 matches the recorded value;
#       otherwise it is reported as NOT RUN, never as passed.
#
# stdlib only. No real video data.
# ----------------------------------------------------------------------------

S5_17_SHARED_SHA256 = {
    "run.json": "3348f49823967676d2ded96504725b91e4dda8659def089a1094ecbfcfd9035d",
    "supplement.json": "0141d323f497245985709b0cadc3e72dcf241035bfb0ea4d3f4760d8db60c3f4",
}
DEFAULT_S5_17_SHARED = REPO_ROOT.parent / "research" / "stage5" / "s5-17" / "shared"

FAILURES: list[str] = []
CHECKS = 0


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


def summary(n_defined: int = 3, n_undefined: int = 1) -> dict:
    defined = n_defined > 0
    return {"n_total": n_defined + n_undefined, "n_defined": n_defined, "n_undefined": n_undefined,
            "median": 0.5 if defined else None, "q1": 0.25 if defined else None,
            "q3": 0.75 if defined else None, "p90": 0.9 if defined else None}


def value_for(kind: str):
    if kind == "number":
        return 1.5
    if kind == "count":
        return 7
    if kind == "summary":
        return summary()
    if kind == "denominators":
        return {"total": 18, "input_unevaluable": 1, "evaluable": 17, "success": 15, "method_failure": 2}
    if kind == "confusion4":
        return {"tp": 5, "fp": 3, "fn": 1, "tn": 9, "precision": 0.625, "recall": 5 / 6}
    if kind == "confusion3":
        return {"tp": 0, "fp": 0, "fn": 4, "precision": None, "recall": 0.0}
    if kind == "pairs":
        return {"n_pairs": 4, "n_videos_with_pairs": 2, **{m: summary(3, 1) for m in ss.PAIR_METRICS}}
    if kind == "object":
        return {"note": "x"}
    if kind == "list":
        return ["c_axis"]
    raise AssertionError(kind)


def put(payload: dict, path: str, value) -> None:
    node = payload
    keys = path.split(".")
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def delete(payload: dict, path: str) -> None:
    node = payload
    keys = path.split(".")
    for key in keys[:-1]:
        node = node[key]
    del node[keys[-1]]


def synthesize(spec: ss.Spec) -> dict:
    payload: dict = {}
    for item in spec.items:
        for path in ss._expand(item.path, spec.vocabulary):
            put(payload, path, copy.deepcopy(value_for(item.kind)))
    return payload


def test_synthetic(spec: ss.Spec) -> None:
    print(f"[1-2] {spec.name}: conforming payload, then every single item removed")
    base = synthesize(spec)
    check(ss.problems(base, spec) == [], f"{spec.name}: synthesised payload conforms")
    for item in spec.items:
        paths = ss._expand(item.path, spec.vocabulary)
        caught = 0
        for path in paths:
            broken = copy.deepcopy(base)
            delete(broken, path)
            found = ss.problems(broken, spec)
            caught += int(any(p.startswith(f"{item.item_id} @ {path}: missing") for p in found))
        check(caught == len(paths), f"{spec.name}: removing any of {len(paths)} path(s) of {item.item_id} is caught")
    try:
        ss.assert_conforms({}, spec)
        check(False, f"{spec.name}: an empty payload is refused")
    except ss.SharedSchemaError:
        check(True, f"{spec.name}: an empty payload is refused")


def test_value_checks() -> None:
    print("[3] value checks")
    spec = ss.Spec("unit", {}, (ss.Item("s", "s", "summary"), ss.Item("d", "d", "denominators"),
                                ss.Item("n", "n", "number"), ss.Item("c", "c", "count"),
                                ss.Item("p", "p", "pairs"), ss.Item("k", "k", "confusion4")))
    good = {"s": summary(), "d": value_for("denominators"), "n": 2.0, "c": 3, "p": value_for("pairs"),
            "k": value_for("confusion4")}
    check(ss.problems(good, spec) == [], "a correct unit payload conforms")

    def broken(mutate, label: str, item: str) -> None:
        payload = copy.deepcopy(good)
        mutate(payload)
        found = ss.problems(payload, spec)
        check(any(p.startswith(f"{item} @") for p in found), label)

    broken(lambda p: p["s"].update(n_undefined=2), "summary: defined + undefined != total", "s")
    broken(lambda p: p["s"].update(n_defined=0, n_undefined=4, n_total=4), "summary: statistics set while nothing defined", "s")
    broken(lambda p: p["s"].update(median=float("nan")), "summary: non-finite median", "s")
    broken(lambda p: p["s"].pop("p90"), "summary: a statistic key missing", "s")
    broken(lambda p: p["d"].update(success=16), "denominators: success + failure != evaluable", "d")
    broken(lambda p: p["d"].update(total=19), "denominators: unevaluable + evaluable != total", "d")
    broken(lambda p: p.update(n=float("inf")), "number: infinity", "n")
    broken(lambda p: p.update(n=True), "number: a boolean is not a number", "n")
    broken(lambda p: p.update(c=-1), "count: negative", "c")
    broken(lambda p: p.update(c=2.0), "count: a float is not a count", "c")
    broken(lambda p: p["p"].update(n_pairs=5), "pairs: metric totals != n_pairs", "p")
    broken(lambda p: p["p"].pop("abs_length_relative_error"), "pairs: a metric missing", "p")
    broken(lambda p: p["k"].pop("tn"), "confusion4: tn missing", "k")
    broken(lambda p: p["k"].update(precision=float("nan")), "confusion4: non-finite precision", "k")
    empty = copy.deepcopy(good)
    empty["s"] = summary(0, 4)
    check(ss.problems(empty, spec) == [], "summary with nothing defined and null statistics conforms")


def test_published_s5_17(directory: Path) -> str:
    print("[4] published S5-17 shared JSONs (optional)")
    paths = {name: directory / name for name in S5_17_SHARED_SHA256}
    if not all(p.is_file() for p in paths.values()):
        print("  NOT RUN: the S5-17 shared copies are not reachable here")
        return "not_run"
    if any(file_sha256(paths[name]) != digest for name, digest in S5_17_SHARED_SHA256.items()):
        print("  NOT RUN: the S5-17 shared copies differ from the recorded SHA-256")
        return "not_run"
    run = json.loads(paths["run.json"].read_text(encoding="utf-8"))
    supplement = json.loads(paths["supplement.json"].read_text(encoding="utf-8"))
    combined = {"run": run, "supplement": supplement}
    found = ss.problems(combined, ss.S5_17_SPEC)
    check(found == [], f"run.json + supplement.json conform to S5_17_SPEC ({found[:3]})")
    missing = ss.problems({"run": run}, ss.S5_17_SPEC)
    items = {p.split(" @ ")[0] for p in missing}
    check(items == {"e.pseudo3d_reference", "h17_1b.bbox_consistency", "h17_5.multiple_instances",
                    "h17_2.matched_pairs"},
          f"run.json alone is refused for exactly the four supplement items ({sorted(items)})")
    return "run"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s5_17_shared_dir", default=str(DEFAULT_S5_17_SHARED))
    args = parser.parse_args()
    test_synthetic(ss.S5_17_SPEC)
    test_synthetic(ss.S5_18_GEOMETRY_SPEC)
    test_value_checks()
    published = test_published_s5_17(Path(args.s5_17_shared_dir))
    print(f"checks: {CHECKS}, failures: {len(FAILURES)}; published S5-17 section: {published}")
    if FAILURES:
        return 1
    print("All S5-18 shared-schema checks passed." + (" (published S5-17 section NOT RUN)" if published != "run" else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
