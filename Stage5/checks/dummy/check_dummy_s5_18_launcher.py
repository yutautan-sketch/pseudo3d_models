from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from checks.dummy.check_dummy_launcher_env_passthrough import classify_assignments  # noqa: E402
from checks.real_h5 import check_stage5_s5_18_parity as parity  # noqa: E402
from stage5.utils.file_list_mode import list_identity_sha256  # noqa: E402
from stage5.utils.split_identity import file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-18 S18-3: the arm launcher, the evaluation launcher and the launch
# manifest writer (management document 3.1 / 6 / 8).
#
# The launchers hold real-machine constants, so they are NOT run against data
# here. Covered instead:
#   [1] the fixed conditions in the arm launcher equal management 3.1 / 5, and
#       none of them can be overridden from the environment;
#   [2] every launch token is honoured by train_stage5.sh and classified by the
#       parity checker (learning / loss / management);
#   [3] the argument checks that run before any file is touched: unknown ARM /
#       MODE / ROLE, a non-integer EPOCH, a non-dry-run mode without CONFIRM=1,
#       a fixed-role epoch outside {5, 10, 20}; and that those checks precede the
#       first file access in the script text;
#   [4] the manifest writer against a synthetic contract: roles and the
#       initial-weights hash gate the launch, the manifest is 0600 and records
#       the environment and the command as token lists, and the writer refuses
#       when its own environment is not exactly the recorded tokens;
#   [5] the child environment (report 14.11-1): only the listed system variables
#       and the tokens reach a child (env -i), controlled variables stop the
#       launchers by name before any file access, the refused list covers every
#       overridable train_stage5.sh variable, every Python process starts with
#       env -i, and train_stage5.sh itself refuses expectation writing and a
#       pins override under RUN_PROFILE=s5_18;
#   [6] the evaluation launcher's additions (report 14.28-3): MODE=agreement
#       (CONFIRM, no EPOCH/ROLE, overwrite refusal before the run, env -i, the
#       exit status passed on unchanged by s5_18_run_reporting_status for 0 /
#       1 / 2 / 3), and an auxiliary best at a fixed epoch that reuses the
#       fixed evaluation (nothing runs, no file is touched) while one at
#       another epoch still goes on to its own evaluation.
# ----------------------------------------------------------------------------

ARM_SH = REPO_ROOT / "checks" / "real_h5" / "run_stage5_s5_18_arm.sh"
EVAL_SH = REPO_ROOT / "checks" / "real_h5" / "run_stage5_s5_18_evaluate.sh"
TRAIN_SH = REPO_ROOT / "train_stage5.sh"
WRITER = REPO_ROOT / "checks" / "real_h5" / "write_stage5_s5_18_run_manifest.py"
SUFFIX = "_pointcloud_annotated_foreground_combined_v2_bboxrank_v7.h5"

FIXED = {
    "S5_18_CLASS_WEIGHT": "0.06023312732577324,1.9397668838500977",
    "EXPECTED_INIT_SHA256": "55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b",
    "S5_18_NORM": "groupnorm", "S5_18_NORM_GROUPS": "8", "S5_18_LABEL_POLICY": "bbox_noncontour_ignore",
    "S5_18_AUGMENTATION": "none", "S5_18_EPOCHS": "20", "S5_18_SAVE_EVERY": "1", "S5_18_SEED": "42",
    "S5_18_GRAD_CLIP_NORM": "10", "S5_18_BATCH_SIZE": "1", "S5_18_ACCUMULATION": "8", "S5_18_RUN_PROFILE": "s5_18",
    "S5_18_GPU_PREFLIGHT_UPDATES": "2", "S5_18_INPUT_FILES": "162", "SPLIT_MANIFEST_PIN": "s5_16_bprime",
}
FAILURES: list[str] = []
CHECKS = 0


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


def assignments(script: Path) -> dict[str, str]:
    out = {}
    for line in script.read_text(encoding="utf-8").splitlines():
        match = re.match(r'^([A-Z_][A-Z0-9_]*)="([^"]*)"$', line.strip())
        if match and match.group(1) not in out:
            out[match.group(1)] = match.group(2)
    return out


def test_fixed_conditions() -> None:
    print("[1] fixed conditions in the arm launcher")
    values = assignments(ARM_SH)
    for name, expected in FIXED.items():
        check(values.get(name) == expected, f"{name} = {expected}")
        check(not values.get(name, "").startswith("${"), f"{name} is not overridable from the environment")
    text = ARM_SH.read_text(encoding="utf-8")
    check('launch_env+=("DICE_LAMBDA=1.0" "DICE_EPSILON=1.0" "DICE_NEGATIVE_ONLY=exclude")' in text,
          "arm b adds exactly lambda 1.0, eps 1.0, D0 exclude")
    check("DICE_LAMBDA=\"${" not in text and "DICE_NEGATIVE_ONLY=\"${" not in text,
          "the Dice settings cannot be taken from the environment")
    check('a) LOSS_VALUE="cross_entropy"' in text and 'b) LOSS_VALUE="ce_dice"' in text, "ARM selects the loss only")


def launch_tokens() -> list[str]:
    text = ARM_SH.read_text(encoding="utf-8")
    block = re.search(r"^launch_env=\((.*?)^\)", text, re.MULTILINE | re.DOTALL)
    names = re.findall(r'"([A-Z_][A-Z0-9_]*)=', block.group(1))
    names += re.findall(r'"(DICE_[A-Z_]+)=', text)
    return sorted(set(names))


def test_tokens() -> None:
    print("[2] launch tokens: honoured by train_stage5.sh, classified by the parity checker")
    classified = classify_assignments(TRAIN_SH)
    tokens = launch_tokens()
    hard = [n for n in tokens if classified.get(n) == "hard_coded"]
    check(not hard, f"no launch token is a plain assignment in train_stage5.sh ({hard})")
    tables = parity.ENV_LEARNING | parity.ENV_LOSS | parity.ENV_MANAGEMENT
    check(set(tokens) <= tables, f"every token is in a parity category ({sorted(set(tokens) - tables)})")
    check(set(tokens) == tables, f"the parity tables name no token the launcher lacks ({sorted(tables - set(tokens))})")


def run(script: Path, env: dict[str, str]) -> subprocess.CompletedProcess:
    base = {k: v for k, v in os.environ.items() if k not in ("ARM", "MODE", "CONFIRM", "EX_DATE", "EPOCH", "ROLE")}
    return subprocess.run(["bash", str(script)], env={**base, **env}, capture_output=True, text=True)


def test_early_checks() -> None:
    print("[3] argument checks before any file access")
    for env, label in (({"ARM": "c", "EX_DATE": "260930"}, "unknown ARM"),
                       ({"ARM": "a", "EX_DATE": "260930", "MODE": "bogus"}, "unknown MODE"),
                       ({"ARM": "a", "EX_DATE": "260930", "MODE": "training"}, "training without CONFIRM=1"),
                       ({"ARM": "a", "EX_DATE": "260930", "MODE": "gpu_preflight", "CONFIRM": "0"},
                        "gpu_preflight without CONFIRM=1"),
                       ({"ARM": "a", "MODE": "dry_run"}, "EX_DATE missing")):
        result = run(ARM_SH, env)
        check(result.returncode != 0, f"arm launcher refuses: {label}")
    for env, label in (({"ARM": "a", "EX_DATE": "260930", "EPOCH": "7"}, "fixed role with epoch 7"),
                       ({"ARM": "a", "EX_DATE": "260930", "EPOCH": "x"}, "non-integer EPOCH"),
                       ({"ARM": "a", "EX_DATE": "260930", "EPOCH": "5", "ROLE": "other"}, "unknown ROLE"),
                       ({"ARM": "a", "EX_DATE": "260930", "EPOCH": "5", "MODE": "evaluate"}, "evaluate without CONFIRM")):
        result = run(EVAL_SH, env)
        check(result.returncode != 0, f"evaluation launcher refuses: {label}")
    for script in (ARM_SH, EVAL_SH):
        text = script.read_text(encoding="utf-8")
        first_file = text.index("for path in")
        check(text.index("needs CONFIRM=1") < first_file, f"{script.name}: CONFIRM is checked before any file access")
    eval_text = EVAL_SH.read_text(encoding="utf-8")
    check(eval_text.index("ROLE=fixed takes EPOCH") < eval_text.index('for path in "${RUN_PROVENANCE}"'),
          "evaluation launcher: the fixed-epoch rule is checked before any file access")


def contract(root: Path, train: list[Path], val: list[Path]) -> Path:
    registry = root / "registry.json"
    registry.write_text(json.dumps({"schema": "stage5_seal_registry_v1", "sealed_video_identities": ["5-6_78"],
                                    "sealed_list_identity_sha256": "sealed", "sealed_until": "S5-20c"}), encoding="utf-8")
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": "stage5_split_contract_v1", "name": "synthetic",
        "lists": {"train_core": {"identity_sha256": list_identity_sha256(train)},
                  "validation": {"identity_sha256": list_identity_sha256(val)},
                  "internal_test": {"identity_sha256": "sealed"}},
        "sealed_splits": ["internal_test"], "seal_registry_required": True, "allows_new_training": True,
        "allows_directory_mode": False}), encoding="utf-8")
    pins = root / "pins.json"
    pins.write_text(json.dumps({"schema": "stage5_split_contract_pins_v1", "pins": {
        "seal_registry": {"path": str(registry), "expected_sha256": file_sha256(registry)},
        "synthetic": {"path": str(manifest), "expected_sha256": file_sha256(manifest)}}}), encoding="utf-8")
    return pins


def test_writer(root: Path) -> None:
    print("[4] launch manifest writer")
    train = [root / "h5" / f"{i}{SUFFIX}" for i in ("20250101_100000_1", "1-2_34_56")]
    val = [root / "h5" / f"{i}{SUFFIX}" for i in ("20250201_090000_7",)]
    lists = {}
    for name, paths in (("train", train), ("val", val), ("val_wrong", train[:1])):
        lists[name] = root / f"{name}.txt"
        lists[name].write_text("\n".join(str(p) for p in paths) + "\n", encoding="utf-8")
    pins = contract(root, train, val)
    init = root / "init.pt"
    init.write_bytes(b"synthetic init")
    manifests = root / "manifests"

    def call(extra: list[str], *, val_list: Path = lists["val"], sha: str | None = None, process_env=None):
        argv = [sys.executable, str(WRITER), "--arm", "b", "--mode", "training", "--manifest_dir", str(manifests),
                "--output_dir", str(root / "run_b"), "--experiment_name", "exp_b", "--split_manifest", "synthetic",
                "--split_contract_pins", str(pins), "--train_list", str(lists["train"]), "--val_list", str(val_list),
                "--init_checkpoint", str(init), "--expected_init_sha256", sha or file_sha256(init),
                "--command", "bash /somewhere/train_stage5.sh", *extra]
        # As the launcher does it: the writer's whole environment is the recorded tokens (env -i).
        tokens = dict(extra[i + 1].split("=", 1) for i in range(len(extra) - 1)
                      if extra[i] == "--env" and "=" in extra[i + 1])
        return subprocess.run(argv, capture_output=True, text=True,
                              env=process_env if process_env is not None else tokens)

    env = ["--env", "LANG=C.UTF-8", "--env", "TRAIN_LIST=x", "--env", "LOSS=ce_dice", "--env", "DICE_LAMBDA=1.0"]
    result = call(env)
    written = sorted(manifests.glob("*.json")) if manifests.exists() else []
    check(result.returncode == 0 and len(written) == 1, f"a valid launch writes one manifest ({result.stderr[-200:]})")
    if written:
        payload = json.loads(written[0].read_text(encoding="utf-8"))
        check(stat.S_IMODE(os.stat(written[0]).st_mode) == 0o600, "the manifest is 0600")
        check(payload["launch_env"] == ["LANG=C.UTF-8", "TRAIN_LIST=x", "LOSS=ce_dice", "DICE_LAMBDA=1.0"],
              "tokens kept in order")
        check(payload["launch_env_verified_equal_to_process_environment"] is True
              and payload["python_locale_coercion_ignored"] is False,
              "the recorded tokens are verified equal to the writer's own environment")
        check(payload["command"] == ["bash", "/somewhere/train_stage5.sh"], "the command is a token list")
        check(payload["init_checkpoint"]["sha256"] == file_sha256(init) and payload["arm"] == "b"
              and payload["mode"] == "training", "initial weights hash, arm and mode recorded")
        check(set(payload) <= parity.MANIFEST_LEARNING | parity.MANIFEST_MANAGEMENT | parity.MANIFEST_TOKENS,
              "every manifest key is in a parity category")
    for extra, kwargs, label in (
        (env, {"val_list": lists["val_wrong"]}, "a validation list that is not the manifest's validation"),
        (env, {"sha": "0" * 64}, "initial weights with another SHA-256"),
        (["--env", "LOSS=a", "--env", "LOSS=b"], {}, "an environment key given twice"),
        (["--env", "NOT A TOKEN"], {}, "a token that is not KEY=VALUE"),
        (env, {"process_env": {"LANG": "C.UTF-8", "TRAIN_LIST": "x", "LOSS": "ce_dice", "DICE_LAMBDA": "1.0",
                               "EMIT_TEACHER_EXPECTED": "/tmp/would_write"}},
         "an inherited variable that is not among the recorded tokens"),
        (env, {"process_env": {"LANG": "C.UTF-8", "TRAIN_LIST": "y", "LOSS": "ce_dice", "DICE_LAMBDA": "1.0"}},
         "a process value that differs from the recorded token"),
    ):
        before = len(list(manifests.glob("*.json")))
        result = call(extra, **kwargs)
        check(result.returncode == 2 and len(list(manifests.glob("*.json"))) == before,
              f"refused without a manifest: {label}")


HELPER = REPO_ROOT / "checks" / "real_h5" / "s5_18_launch_env.sh"


def bash_with_helper(script: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", f'source "{HELPER}"; {script}'], env=env, capture_output=True, text=True)


def helper_array(name: str) -> list[str]:
    result = bash_with_helper(f'printf "%s\\n" "${{{name}[@]}}"', {"PATH": os.environ.get("PATH", "/usr/bin:/bin")})
    return [line for line in result.stdout.splitlines() if line]


def test_environment_isolation(root: Path) -> None:
    print("[5] the child environment (report 14.11-1)")
    injected = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/home/synthetic",
                "CUDA_VISIBLE_DEVICES": "1", "EMIT_TEACHER_EXPECTED": "/tmp/would_write",
                "SPLIT_CONTRACT_PINS": "/tmp/other_pins.json", "STAGE5_SPLIT_CONTRACT_PINS": "/tmp/other_pins.json",
                "CONDA_PREFIX": "/opt/other", "PYTHONPATH": "/opt/other", "LD_LIBRARY_PATH": "/opt/other",
                "MODE": "training", "SEED": "7"}
    result = bash_with_helper('s5_18_build_child_env A=1 "B=two words"; env -i "${S5_18_CHILD_ENV[@]}" env', injected)
    child = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    # bash itself may define listed system variables (e.g. TERM) even when the caller did not: those pass, as
    # the list intends. What must hold: the given ones arrive, nothing outside the list and the tokens does.
    system = set(helper_array("S5_18_SYSTEM_ENV_NAMES"))
    check({"PATH", "HOME", "CUDA_VISIBLE_DEVICES", "A", "B"} <= set(child) and set(child) <= system | {"A", "B"}
          and child["B"] == "two words",
          f"the child receives only listed system variables and the tokens ({sorted(child)})")
    for name in ("EMIT_TEACHER_EXPECTED", "SPLIT_CONTRACT_PINS", "STAGE5_SPLIT_CONTRACT_PINS", "CONDA_PREFIX",
                 "PYTHONPATH", "LD_LIBRARY_PATH", "MODE", "SEED"):
        check(name not in child, f"{name} set in the parent does not reach the child")
    refused = bash_with_helper("s5_18_refuse_controlled_env", injected)
    check(refused.returncode == 1 and "EMIT_TEACHER_EXPECTED" in refused.stderr
          and "STAGE5_SPLIT_CONTRACT_PINS" in refused.stderr and "SEED" in refused.stderr,
          "a controlled variable in the launcher environment is refused, by name")
    benign = {k: injected[k] for k in ("PATH", "HOME", "CUDA_VISIBLE_DEVICES", "CONDA_PREFIX", "PYTHONPATH",
                                       "LD_LIBRARY_PATH", "MODE")}
    check(bash_with_helper("s5_18_refuse_controlled_env", benign).returncode == 0,
          "an activated conda shell (CONDA_PREFIX, LD_LIBRARY_PATH) and the launcher inputs are not refused")

    names = set(helper_array("S5_18_REFUSED_ENV_NAMES"))
    overridable = {n for n, state in classify_assignments(TRAIN_SH).items() if state == "overridable"}
    uncovered = overridable - names - {"PYTHON", "EX_DATE", "MODE"}
    check(not uncovered, f"every overridable train_stage5.sh variable is refused or a launcher input ({sorted(uncovered)})")
    check({"STAGE5_SPLIT_CONTRACT_PINS", "STAGE5_SPLIT_MANIFEST", "EMIT_TEACHER_EXPECTED"} <= names,
          "the Python contract overrides and expectation writing are refused")
    check(set(helper_array("S5_18_SYSTEM_ENV_NAMES")) == parity.ENV_SYSTEM,
          "the system variables passed through equal the parity checker's ENV_SYSTEM")

    for script, extra in ((ARM_SH, {"ARM": "a", "EX_DATE": "260930"}),
                          (EVAL_SH, {"ARM": "a", "EX_DATE": "260930", "EPOCH": "5"})):
        result = run(script, {**extra, "EMIT_TEACHER_EXPECTED": str(root / "would_write.json"),
                              "STAGE5_SPLIT_CONTRACT_PINS": str(root / "other_pins.json")})
        check(result.returncode != 0 and "Refusing to start" in result.stderr,
              f"{script.name}: injected controlled variables stop it before anything runs")
        text = script.read_text(encoding="utf-8")
        check(text.index("s5_18_refuse_controlled_env") < text.index("for path in"),
              f"{script.name}: the refusal precedes the first file access")
        python_calls = text.count('"${PYTHON}"')
        isolated = text.count('env -i "${S5_18_CHILD_ENV[@]}" "${PYTHON}"')
        check(python_calls == isolated, f"{script.name}: every Python process starts with env -i ({isolated}/{python_calls})")
    arm_text = ARM_SH.read_text(encoding="utf-8")
    # a standalone `env` command with the bare tokens (not the helper call s5_18_build_child_env "${launch_env[@]}")
    inheriting = re.search(r'(?<![\w-])env "\$\{launch_env\[@\]\}"', arm_text)
    check('env -i "${S5_18_CHILD_ENV[@]}" bash "${SCRIPT_DIR}/train_stage5.sh"' in arm_text and inheriting is None,
          "train_stage5.sh is started with env -i, and no inheriting env call remains")
    check(not (root / "would_write.json").exists(), "no expectation file was written")

    # report 14.16: train_stage5.sh passes the contract selection to the trainer explicitly; under env -i
    # nothing else would carry it (the trainer stopped with "no split manifest selected")
    train_text = TRAIN_SH.read_text(encoding="utf-8")
    run_index = train_text.rindex('"${cmd[@]}"')
    for argument, variable in (("--split_manifest", "SPLIT_MANIFEST"), ("--split_contract_pins", "SPLIT_CONTRACT_PINS"),
                               ("--artifact_coverage", "ARTIFACT_COVERAGE")):
        line = f'cmd+=({argument} "${{{variable}}}")'
        check(line in train_text and train_text.index(line) < run_index,
              f"train_stage5.sh passes {argument} to the trainer (the same value its bash guard checked)")

    # the second layer inside train_stage5.sh (stops before any list or H5 is read)
    for name in ("EMIT_TEACHER_EXPECTED", "SPLIT_CONTRACT_PINS"):
        target = root / f"layer2_{name}.json"
        result = subprocess.run(["bash", str(TRAIN_SH)], capture_output=True, text=True,
                                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHON": sys.executable,
                                     "RUN_PROFILE": "s5_18", name: str(target)})
        check(result.returncode != 0 and f"refuses {name}" in result.stderr and not target.exists(),
              f"train_stage5.sh with RUN_PROFILE=s5_18 refuses {name}")


def test_evaluation_additions() -> None:
    print("[6] evaluation launcher: MODE=agreement and the auxiliary best at a fixed epoch")
    path_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    for status in (0, 1, 2, 3):
        result = bash_with_helper(f's5_18_run_reporting_status "agreement" bash -c "exit {status}"', path_env)
        reported = result.stdout if status == 0 else result.stderr
        check(result.returncode == status and f"agreement: exit {status}" in reported,
              f"the helper passes exit status {status} on unchanged and reports it")
    eval_text = EVAL_SH.read_text(encoding="utf-8")
    block = eval_text[eval_text.index('if [[ "${MODE}" == "agreement" ]]'):eval_text.index('ROLE="${ROLE:-fixed}"')]
    check(block and 'EPOCH' not in block.replace("EX_DATE", ""), "MODE=agreement runs before, and without, EPOCH / ROLE")
    check(block.index("Refusing to overwrite") < block.index('s5_18_run_reporting_status'),
          "MODE=agreement refuses an existing record before anything runs")
    check('agreement_cmd=(env -i "${S5_18_CHILD_ENV[@]}" "${PYTHON}"' in block, "MODE=agreement starts Python with env -i")
    run_line = 's5_18_run_reporting_status "T-plan agreement, arm ${ARM}" "${agreement_cmd[@]}" || status=$?'
    check(run_line in block and 'exit "${status}"' in block[block.index(run_line):],
          "MODE=agreement exits with the checker's own status")
    for name, flag in (("--arm", '"${ARM}"'), ("--run_dir", '"${RUN_DIR}"'), ("--evaluation_root", '"${EVAL_ROOT}"')):
        check(f"{name} {flag}" in block, f"MODE=agreement passes {name} from the launcher's fixed layout")
    common = {"ARM": "a", "EX_DATE": "000101"}
    result = run(EVAL_SH, {**common, "MODE": "agreement"})
    check(result.returncode != 0 and "needs CONFIRM=1" in result.stderr, "MODE=agreement without CONFIRM=1 is refused")
    result = run(EVAL_SH, {**common, "MODE": "agreement", "CONFIRM": "1"})
    check(result.returncode != 0 and "Required input not found" in result.stderr,
          "MODE=agreement needs no EPOCH and stops when the run's records are absent")
    for mode, extra in (("dry_run", {}), ("evaluate", {"CONFIRM": "1"}), ("geometry", {"CONFIRM": "1"})):
        result = run(EVAL_SH, {**common, "MODE": mode, "ROLE": "aux_best", "EPOCH": "10", **extra})
        check(result.returncode == 0 and "nothing to run" in result.stdout and "a_e10" in result.stdout,
              f"MODE={mode}: an auxiliary best at fixed epoch 10 reuses a_e10 and runs nothing")
    result = run(EVAL_SH, {**common, "ROLE": "aux_best", "EPOCH": "7"})
    check(result.returncode != 0 and "Required input not found" in result.stderr,
          "an auxiliary best at a non-fixed epoch goes on to its own evaluation (stops here on absent inputs)")
    check(eval_text.index("nothing to run") < eval_text.index('for path in "${RUN_PROVENANCE}"'),
          "the reuse decision precedes the first file access of an evaluation")


def main() -> int:
    test_fixed_conditions()
    test_tokens()
    test_early_checks()
    with tempfile.TemporaryDirectory(prefix="s5_18_launch_") as tmp:
        root = Path(tmp)
        (root / "h5").mkdir()
        test_writer(root)
        test_environment_isolation(root)
    test_evaluation_additions()
    print(f"checks: {CHECKS}, failures: {len(FAILURES)}")
    if FAILURES:
        return 1
    print("All S5-18 launcher checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
