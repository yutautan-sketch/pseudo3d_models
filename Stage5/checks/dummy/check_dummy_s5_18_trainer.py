from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

import train_stage5 as ts  # noqa: E402
from checks.dummy.frozen_train_stage5_run_one_epoch import frozen_run_one_epoch  # noqa: E402
from stage5.datasets import pad_point_window_collate  # noqa: E402
from stage5.evaluation import provenance as prov  # noqa: E402
from stage5.models import build_stage5_model  # noqa: E402
from stage5.models.mlp_baseline_segmentor import ConvBNAct1d, MLPBaselineSegmentor  # noqa: E402
from stage5.training.losses import CompositeCEDiceLoss, CrossEntropySegmentationLoss  # noqa: E402
from stage5.utils.file_list_mode import list_identity_sha256  # noqa: E402
from stage5.utils.split_identity import file_sha256  # noqa: E402

# ----------------------------------------------------------------------------
# S5-18 S18-2: the trainer (management document 5.3 / 5.4 / 6 / 10).
#
#   [1] CE-only parity: the current trainer (legacy AND s5_18 profile) equals the
#       frozen pre-S5-18 run_one_epoch -- parameters, optimizer state and every
#       existing history value, bit for bit, over two epochs with shuffling, a
#       tail group, an all-ignore window and a low-normalizer window;
#   [2] composite with lambda = 0 equals CE-only bit for bit: prefetching does not
#       change the batch order, the RNG stream or the CE computation;
#   [3] composite gradient = gradient of the group objective J_U computed in one
#       graph. float64: element-wise rtol 1e-10 / atol 1e-12. float32 (Q12 as
#       adopted in report 13.12): against a float64 reference on the same inputs,
#       global and per-tensor relative error <= 1e-5 (+1e-7 x global norm floor),
#       over 6 groups x lambda 0/1; zero reference norm, non-finite values and
#       key/shape mismatches refused; injected defects must fail it. One AdamW step
#       (S5-18 lr 1e-3, wd 1e-4): without global context element-wise with no
#       exception; with it, the structure-limited judge of report 13.15 (only the
#       fixed slice head.0.net.0.weight[:, width:, :] may differ, its whole float64
#       reference gradient <= 1e-12, structure / batch 1 / BN training checked
#       first); [3b] self-tests of that judge. N_pre == N_obs exactly on CPU;
#   [4] N_pre / N_obs tolerance: an injected 1e-5 difference stops BEFORE the step
#       (parameters untouched, stop record fields); 1e-7 passes and is counted;
#   [5] stops: non-finite loss / gradient, all-ignore epoch (train and val), a
#       training epoch without an update;
#   [6] history: keys, null when undefined, loss = loss_ce + lambda * loss_dice,
#       Dice-free epoch (loss_dice null, loss = loss_ce), validation steps 0,
#       legacy 'loss' (max(normalizer, 1)) kept apart from the exact loss_ce;
#   [7] profile / argument rules and the config's Dice keys (arm schema);
#   [8] end to end through the CLI on synthetic H5s: role refusal before any
#       output, run_provenance.json with each epoch checkpoint's SHA-256, config
#       hash reproducible, no best.pt, both arms.
#
# torch on CPU with a tiny mlp_baseline. Synthetic data only; no CUDA.
# ----------------------------------------------------------------------------

WEIGHT = [0.06023312732577324, 1.9397668838500977]
GROUP = 4
FAILURES: list[str] = []
CHECKS = 0


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


# ---- synthetic windows --------------------------------------------------------


class Windows(Dataset):
    """Windows shaped like Pseudo3DPointCloudDataset samples."""

    def __init__(self, kinds: list[str], *, seed: int = 0, dtype=torch.float32) -> None:
        rng = np.random.default_rng(seed)
        self.items = []
        for index, kind in enumerate(kinds):
            n = int(rng.integers(20, 60))
            if kind == "positive":
                labels = rng.choice([-1, 0, 1], size=n, p=[0.1, 0.6, 0.3])
                labels[0] = 1
            elif kind == "negative":
                labels = rng.choice([-1, 0], size=n, p=[0.1, 0.9])
                labels[0] = 0
            elif kind == "ignore":
                labels = np.full(n, -1)
            elif kind == "low":                          # few background points: normalizer < 1
                labels = np.full(n, -1)
                labels[:3] = 0
            else:
                raise ValueError(kind)
            labels = labels.astype(np.int64)
            self.items.append({
                "points": torch.tensor(rng.normal(size=(n, 3)), dtype=dtype),
                "features": torch.tensor(rng.random((n, 2)), dtype=dtype),
                "labels": torch.from_numpy(labels),
                "valid_mask": torch.from_numpy(labels != -1),
                "frame_order": torch.zeros(n, dtype=torch.long),
                "point_indices": torch.arange(n),
                "window_start": 0,
                "window_end": 0,
                "meta": {"h5_index": 0, "window_id": index},
            })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        return self.items[index]


TRAIN_KINDS = ["positive", "negative", "positive", "ignore", "positive", "low", "negative", "positive",
               "positive", "negative", "positive", "positive", "negative"]      # 13 windows: groups 4,4,4,1


def loader(kinds=TRAIN_KINDS, *, shuffle=True, seed=0, dtype=torch.float32) -> DataLoader:
    return DataLoader(Windows(kinds, seed=seed, dtype=dtype), batch_size=1, shuffle=shuffle, num_workers=0,
                      collate_fn=pad_point_window_collate)


def model_and_opt(seed: int = 7, dtype=torch.float32, use_global_context: bool = True):
    torch.manual_seed(seed)
    model = build_stage5_model("mlp_baseline", num_classes=2, feature_dim=2, width=8, depth=1, expansion=2,
                               dropout=0.0, use_global_context=use_global_context).to(dtype)
    return model, torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)


def ce_loss():
    return CrossEntropySegmentationLoss(class_weight=WEIGHT)


def composite(lam=1.0, mode="exclude"):
    return CompositeCEDiceLoss(class_weight=WEIGHT, dice_lambda=lam, dice_epsilon=1.0, dice_negative_only=mode)


def run(fn, model, opt, loss_fn, *, epochs=2, dl_seed=123, kinds=TRAIN_KINDS, val_kinds=None, **kwargs):
    histories = []
    torch.manual_seed(dl_seed)
    train_loader = loader(kinds)
    val_loader = loader(val_kinds, shuffle=False, seed=5) if val_kinds else None
    for epoch in range(1, epochs + 1):
        _, train = fn(model=model, loader=train_loader, loss_fn=loss_fn, optimizer=opt, device=torch.device("cpu"),
                      epoch=epoch, desc="train", grad_clip_norm=10.0, gradient_accumulation_steps=GROUP, **kwargs)
        val = None
        if val_loader is not None:
            with torch.no_grad():
                _, val = fn(model=model, loader=val_loader, loss_fn=loss_fn, optimizer=None,
                            device=torch.device("cpu"), epoch=epoch, desc="val", **kwargs)
        histories.append((train, val))
    return histories


def same_state(a, b) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def same_optimizer(a, b) -> bool:
    sa, sb = a.state_dict()["state"], b.state_dict()["state"]
    return sa.keys() == sb.keys() and all(
        all(torch.equal(sa[k][n], sb[k][n]) if torch.is_tensor(sa[k][n]) else sa[k][n] == sb[k][n] for n in sa[k])
        for k in sa)


def raises_stop(reason: str, fn) -> ts.TrainingStop | None:
    try:
        fn()
    except ts.TrainingStop as stop:
        return stop if stop.reason == reason else None
    return None


# ---- tests --------------------------------------------------------------------


def test_ce_parity() -> None:
    print("[1] CE-only parity with the frozen pre-S5-18 trainer")
    frozen_model, frozen_opt = model_and_opt()
    frozen = run(frozen_run_one_epoch, frozen_model, frozen_opt, ce_loss(), val_kinds=["positive", "low", "negative"])
    for profile in (ts.RUN_PROFILE_LEGACY, ts.RUN_PROFILE_S5_18):
        model, opt = model_and_opt()
        current = run(ts.run_one_epoch, model, opt, ce_loss(), val_kinds=["positive", "low", "negative"],
                      run_profile=profile)
        check(same_state(frozen_model, model), f"{profile}: parameters and buffers identical")
        check(same_optimizer(frozen_opt, opt), f"{profile}: optimizer state identical")
        for (ft, fv), (ct, cv) in zip(frozen, current):
            check(all(ct.get(k) == v for k, v in ft.items()), f"{profile}: every existing train history value identical")
            check(all(cv.get(k) == v for k, v in fv.items()), f"{profile}: every existing val history value identical")
        if profile == ts.RUN_PROFILE_S5_18:
            train, val = current[-1]
            check(train["optimizer_steps"] == int(train["debug_optimizer_step_count"]) >= 3
                  and train["all_ignore_windows"] == 1, "s5_18: update count matches the debug count; 1 all-ignore window")
            check(val["optimizer_steps"] == 0 and val["loss_objective_mean"] is None, "s5_18 val: 0 steps, objective null")
    # A set whose CE normalizer is below 1 (three background points x 0.06): only there does the legacy
    # max(normalizer, 1) denominator differ from the exact point-weighted mean.
    frozen_model, _ = model_and_opt()
    torch.manual_seed(9)
    with torch.no_grad():
        _, frozen_low = frozen_run_one_epoch(model=frozen_model, loader=loader(["low"], shuffle=False, seed=5),
                                             loss_fn=ce_loss(), optimizer=None, device=torch.device("cpu"), epoch=1,
                                             desc="val")
    model, _ = model_and_opt()
    with torch.no_grad():
        _, low = ts.run_one_epoch(model=model, loader=loader(["low"], shuffle=False, seed=5), loss_fn=ce_loss(),
                                  optimizer=None, device=torch.device("cpu"), epoch=1, desc="val",
                                  run_profile=ts.RUN_PROFILE_S5_18)
    check(low["debug_loss_normalizer"] < 1.0, "the low set's CE normalizer is below 1")
    check(low["loss"] == frozen_low["loss"], "s5_18 keeps the legacy 'loss' value on the low set")
    check(low["loss"] != low["loss_ce"] and abs(low["loss_ce"] * low["debug_loss_normalizer"] - low["loss"]) < 1e-9,
          "legacy 'loss' = sum/max(normalizer,1) differs from loss_ce = sum/normalizer on the low set")


def test_lambda_zero() -> None:
    print("[2] composite with lambda = 0 equals CE-only")
    ce_model, ce_opt = model_and_opt()
    ce_hist = run(ts.run_one_epoch, ce_model, ce_opt, ce_loss(), run_profile=ts.RUN_PROFILE_S5_18)
    c_model, c_opt = model_and_opt()
    c_hist = run(ts.run_one_epoch, c_model, c_opt, composite(lam=0.0), run_profile=ts.RUN_PROFILE_S5_18)
    check(same_state(ce_model, c_model), "parameters identical (order, RNG and CE unchanged by prefetching)")
    check(same_optimizer(ce_opt, c_opt), "optimizer state identical")
    check(ce_hist[-1][0]["loss_ce"] == c_hist[-1][0]["loss_ce"], "loss_ce identical")
    check(c_hist[-1][0]["loss"] == c_hist[-1][0]["loss_ce"], "lambda 0: loss equals loss_ce")


def direct_objective_grads(model, group, loss_fn):
    """J_U in one graph: sum CE_sum / sum N + lambda * mean over defined windows of L_dice."""
    model.zero_grad(set_to_none=True)
    ce_sum, norm, dice_sum, defined = 0.0, 0.0, 0.0, 0
    for batch in group:
        out = loss_fn(model(batch), batch)
        ce_sum = ce_sum + out["loss_sum"]
        norm += float(out["loss_normalizer"])
        dice_sum = dice_sum + out["dice_sum"]
        defined += int(out["dice_defined_count"])
    objective = ce_sum / norm + (loss_fn.dice_lambda * dice_sum / defined if defined else 0.0)
    objective.backward()
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def _errors(approx: dict, reference: dict) -> dict:
    """Maximum absolute difference, normwise relative error, and the reference gradient's scale."""
    diff = torch.cat([(approx[n].double() - reference[n].double()).flatten() for n in reference])
    ref = torch.cat([reference[n].double().flatten() for n in reference])
    return {"max_abs": float(diff.abs().max()), "normwise_rel": float(diff.norm() / ref.norm()),
            "max_ref": float(ref.abs().max()), "ref_norm": float(ref.norm())}


def _accumulated(model, group, loss_fn):
    model.zero_grad(set_to_none=True)
    stats = ts.accumulate_group(model=model, loss_fn=loss_fn, group=group, device=torch.device("cpu"))
    return {n: p.grad / stats.n_obs for n, p in model.named_parameters() if p.grad is not None}, stats


def _as_double(group):
    return [{k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in b.items()} for b in group]


# ---- the float32 gradient criterion (Q12, report 13.11 / 13.12) ------------------------------------

FLOAT32_REL_TOL = 1e-5          # global and per-tensor; not widened to 2e-5 (13.12)
FLOAT32_TENSOR_FLOOR = 1e-7     # x the global reference norm, for tensors whose own reference norm is 0 or tiny


def float32_criterion(approx: dict, reference: dict) -> tuple[bool, list[str]]:
    """Accumulated float32 gradient against the float64 reference computed on the same inputs and weights.

    Refused (never passed): differing keys or shapes, non-finite values, and a global reference norm of 0
    (the relative criterion is then undefined). Otherwise both must hold:
      ||D|| / ||g_ref|| <= 1e-5                      (global)
      ||D(p)|| <= 1e-5 ||g_ref(p)|| + 1e-7 ||g_ref||  (each parameter tensor p)
    """
    if approx.keys() != reference.keys():
        return False, ["the gradient keys differ"]
    reasons = []
    for n in reference:
        if approx[n].shape != reference[n].shape:
            reasons.append(f"{n}: shapes differ")
        elif not (bool(torch.isfinite(approx[n]).all()) and bool(torch.isfinite(reference[n]).all())):
            reasons.append(f"{n}: non-finite value")
    if reasons:
        return False, reasons
    ref_norm = float(torch.cat([reference[n].double().flatten() for n in reference]).norm())
    if ref_norm == 0.0:
        return False, ["the global reference norm is 0: the relative criterion is undefined (refused)"]
    diff_norm = float(torch.cat([(approx[n].double() - reference[n].double()).flatten() for n in reference]).norm())
    if diff_norm / ref_norm > FLOAT32_REL_TOL:
        reasons.append(f"global relative error {diff_norm / ref_norm:.2e} > {FLOAT32_REL_TOL:g}")
    for n in reference:
        d = float((approx[n].double() - reference[n].double()).norm())
        bound = FLOAT32_REL_TOL * float(reference[n].double().norm()) + FLOAT32_TENSOR_FLOOR * ref_norm
        if d > bound:
            reasons.append(f"{n}: {d:.2e} > {bound:.2e}")
    return not reasons, reasons


GRADIENT_GROUPS = (
    (["positive", "negative", "ignore", "positive"], 0),
    (["positive", "positive", "positive", "positive"], 11),
    (["negative", "negative", "positive", "low"], 12),
    (["positive", "low", "ignore", "negative"], 13),
    (["positive"], 14),                                  # a tail group of one window
    (["negative", "positive", "positive", "negative"], 15),
)
S5_18_ADAMW = {"lr": 1e-3, "weight_decay": 1e-4}     # the S5-18 fixed optimiser settings (management 3.1)


def _stepped(initial, gradients: dict, optimiser: str) -> dict:
    """Parameters after one step from `initial` with each gradient set: AdamW with the S5-18 settings, or SGD."""
    out = {}
    for label, grads in gradients.items():
        model = copy.deepcopy(initial)
        if optimiser == "adamw":
            opt = torch.optim.AdamW(model.parameters(), **S5_18_ADAMW)
        else:
            opt = torch.optim.SGD(model.parameters(), lr=S5_18_ADAMW["lr"])
        for n, p in model.named_parameters():
            p.grad = grads[n].clone() if n in grads else None
        opt.step()
        out[label] = {n: p.detach().clone() for n, p in model.named_parameters()}
    return out


def _adamw_localisation(tag: str, adam: dict, grads: dict, reference64: dict, rtol: float, atol: float,
                        *, global_half: tuple[str, int] | None) -> None:
    """Which elements differ after one AdamW step, with their accumulated / direct / reference gradients."""
    rows = []
    for n in adam["direct"]:
        a, b = adam["accumulated"][n].double(), adam["direct"][n].double()
        bad = (a - b).abs() > atol + rtol * b.abs()
        for index in bad.nonzero().tolist():
            idx = tuple(index)
            rows.append((n, idx, float(grads["accumulated"][n][idx]), float(grads["direct"][n][idx]),
                         float(reference64[n][idx]), float((a - b)[idx])))
    all_grads = torch.cat([reference64[n].double().abs().flatten() for n in reference64])
    total = int(all_grads.numel())
    print(f"  diag {tag} AdamW (lr {S5_18_ADAMW['lr']:g}, wd {S5_18_ADAMW['weight_decay']:g}) mismatches: "
          f"{len(rows)}/{total}; max |g_ref| there={max((abs(r[4]) for r in rows), default=0.0):.3e} "
          f"(median |g_ref| over all={float(all_grads.median()):.3e})")
    by_tensor: dict[str, int] = {}
    for row in rows:
        by_tensor[row[0]] = by_tensor.get(row[0], 0) + 1
    for name, count in by_tensor.items():
        print(f"    diag {tag} mismatch tensor {name}: {count} element(s)")
    if global_half is not None and rows:
        name, width = global_half
        inside = sum(1 for r in rows if r[0] == name and len(r[1]) >= 2 and r[1][1] >= width)
        print(f"    diag {tag} mismatches inside {name}[:, {width}:, :] (global-feature input channels): "
              f"{inside}/{len(rows)}")
    for row in rows[:8]:
        print(f"    diag {tag} element {row[0]}{list(row[1])}: g_acc={row[2]:.3e} g_dir={row[3]:.3e} "
              f"g_ref={row[4]:.3e} update_diff={row[5]:.3e}")


# ---- AdamW after-one-step judge, structure-limited (Q12 as approved in report 13.15) -----------------

ADAMW_EXCEPTION_TENSOR = "head.0.net.0.weight"
ADAMW_EXCEPTION_REF_MAX = 1e-12


def _check_exception_structure(model, group) -> list[str]:
    """The exception applies only to the default test MLP with the global-context structure, batch 1, BN training."""
    problems = []
    if type(model) is not MLPBaselineSegmentor:
        return ["the model is not the default test MLP (MLPBaselineSegmentor)"]
    if not model.use_global_context:
        problems.append("use_global_context is False")
    if not model.training:
        problems.append("the model is not in training mode")
    head0 = model.head[0] if len(model.head) else None
    if not isinstance(head0, ConvBNAct1d):
        return problems + ["head[0] is not ConvBNAct1d"]
    conv, norm = head0.net[0], head0.net[1] if len(head0.net) > 1 else None
    if not isinstance(conv, torch.nn.Conv1d) or not isinstance(norm, torch.nn.BatchNorm1d):
        return problems + ["head[0] is not Conv1d followed by BatchNorm1d"]
    if not norm.training:
        problems.append("the head BatchNorm is not in training mode")
    if tuple(conv.weight.shape) != (model.width, 2 * model.width, 1) or conv.bias is not None:
        problems.append("head[0] Conv weight shape differs from (width, 2 x width, 1) or it has a bias")
    for index, batch in enumerate(group):
        if batch["points"].shape[0] != 1:
            problems.append(f"batch #{index} is not physical batch 1")
    return problems


def adamw_structural_judge(model, group, adam: dict, reference64: dict, rtol: float, atol: float
                           ) -> tuple[bool, list[str], dict]:
    """Q12 AdamW item (report 13.15).

    Without global context: every element meets the element-wise tolerance, no exception.
    With it: only the fixed slice head.0.net.0.weight[:, width:, :] may differ, and only if the float64
    reference gradient over the WHOLE slice is <= 1e-12 in absolute value; every element outside must meet
    the tolerance. Keys, shapes, finiteness and the structure are checked first; a mismatch refuses.
    Nothing here is derived from where differences happened to occur.
    """
    record: dict = {}
    if adam["accumulated"].keys() != adam["direct"].keys() or adam["direct"].keys() != reference64.keys():
        return False, ["parameter / reference keys differ"], record
    for n in reference64:
        a, b, r = adam["accumulated"][n], adam["direct"][n], reference64[n]
        if a.shape != b.shape or a.shape != r.shape:
            return False, [f"{n}: shapes differ"], record
        if not (bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all()) and bool(torch.isfinite(r).all())):
            return False, [f"{n}: non-finite value"], record
    exception = getattr(model, "use_global_context", False) is True
    reasons = []
    width = None
    if exception:
        problems = _check_exception_structure(model, group)
        if problems:
            return False, [f"exception structure check: {p}" for p in problems], record
        width = model.width
        ref_slice = reference64[ADAMW_EXCEPTION_TENSOR].double()[:, width:, :]
        record["slice_ref_max"] = float(ref_slice.abs().max())
        if record["slice_ref_max"] > ADAMW_EXCEPTION_REF_MAX:
            reasons.append(f"slice reference gradient max {record['slice_ref_max']:.2e} > {ADAMW_EXCEPTION_REF_MAX:g}")
    inside = outside = 0
    max_update_diff = 0.0
    for n in reference64:
        a, b = adam["accumulated"][n].double(), adam["direct"][n].double()
        bad = (a - b).abs() > atol + rtol * b.abs()
        max_update_diff = max(max_update_diff, float((a - b).abs().max()))
        if exception and n == ADAMW_EXCEPTION_TENSOR:
            mask = torch.zeros_like(bad)
            mask[:, width:, :] = True
            inside += int((bad & mask).sum())
            outside += int((bad & ~mask).sum())
        else:
            outside += int(bad.sum())
    record.update({"mismatch_inside_slice": inside, "mismatch_outside_slice": outside,
                   "max_update_diff": max_update_diff})
    if outside:
        reasons.append(f"{outside} element(s) outside the exception slice exceed the tolerance")
    return not reasons, reasons, record


def _judge_and_record(tag: str, model, group, adam: dict, grads: dict, reference64: dict, rtol: float, atol: float
                      ) -> tuple[bool, list[str]]:
    ok, reasons, record = adamw_structural_judge(model, group, adam, reference64, rtol, atol)
    if getattr(model, "use_global_context", False) and "slice_ref_max" in record:
        width = model.width
        acc_slice = grads["accumulated"][ADAMW_EXCEPTION_TENSOR].double()[:, width:, :]
        dir_slice = grads["direct"][ADAMW_EXCEPTION_TENSOR].double()[:, width:, :]
        record["slice_acc_grad_max"] = float(acc_slice.abs().max())
        record["slice_dir_grad_max"] = float(dir_slice.abs().max())
    print(f"  record {tag} AdamW judge: " + ", ".join(f"{k}={v:.3e}" if isinstance(v, float) else f"{k}={v}"
                                                     for k, v in record.items()) + f"; reasons={reasons}")
    return ok, reasons


def test_adamw_judge_refusals() -> None:
    """The judge refuses what 13.15 item 4 lists, and accepts the structure-limited difference it is meant for."""
    print("[3b] AdamW judge self-tests")
    model, _ = model_and_opt(dtype=torch.float64)
    initial = copy.deepcopy(model)
    group = [b for b in loader(GRADIENT_GROUPS[0][0], shuffle=False, seed=GRADIENT_GROUPS[0][1], dtype=torch.float64)]
    acc, _ = _accumulated(copy.deepcopy(initial), group, composite(lam=1.0))
    ref = direct_objective_grads(copy.deepcopy(initial), group, composite(lam=1.0))
    width = model.width
    # a synthetic, structure-limited difference: only inside the slice
    base = _stepped(initial, {"accumulated": ref, "direct": ref}, "adamw")
    inside = copy.deepcopy(base)
    inside["accumulated"][ADAMW_EXCEPTION_TENSOR][0, width, 0] += 1e-4
    check(adamw_structural_judge(initial, group, inside, ref, 1e-10, 1e-12)[0],
          "judge: a difference only inside the slice, with a zero slice reference, is accepted")

    outside = copy.deepcopy(inside)
    outside["accumulated"][ADAMW_EXCEPTION_TENSOR][0, 0, 0] += 1e-4          # local-feature half: outside the slice
    check(not adamw_structural_judge(initial, group, outside, ref, 1e-10, 1e-12)[0],
          "judge: a difference outside the slice (same tensor, local channels) is refused")
    other = copy.deepcopy(inside)
    first = next(n for n in other["accumulated"] if n != ADAMW_EXCEPTION_TENSOR)
    other["accumulated"][first].view(-1)[0] += 1e-4
    check(not adamw_structural_judge(initial, group, other, ref, 1e-10, 1e-12)[0],
          "judge: a difference in another tensor is refused")

    large_ref = {n: v.clone() for n, v in ref.items()}
    large_ref[ADAMW_EXCEPTION_TENSOR][3, width + 1, 0] = 1e-9
    check(not adamw_structural_judge(initial, group, inside, large_ref, 1e-10, 1e-12)[0],
          "judge: a slice reference gradient above 1e-12 is refused")

    nan_inside = copy.deepcopy(inside)
    nan_inside["accumulated"][ADAMW_EXCEPTION_TENSOR][0, width, 0] = float("nan")
    check(not adamw_structural_judge(initial, group, nan_inside, ref, 1e-10, 1e-12)[0],
          "judge: a non-finite value inside the slice is refused")
    missing = copy.deepcopy(inside)
    missing["accumulated"].pop(first)
    check(not adamw_structural_judge(initial, group, missing, ref, 1e-10, 1e-12)[0], "judge: a missing key is refused")
    reshaped = copy.deepcopy(inside)
    reshaped["accumulated"][first] = reshaped["accumulated"][first].reshape(-1)
    check(not adamw_structural_judge(initial, group, reshaped, ref, 1e-10, 1e-12)[0], "judge: a shape mismatch is refused")

    evaluating = copy.deepcopy(initial).eval()
    check(not adamw_structural_judge(evaluating, group, inside, ref, 1e-10, 1e-12)[0],
          "judge: BatchNorm not in training mode is refused (structure)")
    batch_two = [{k: (torch.cat([v, v]) if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == 1 else v)
                  for k, v in group[0].items()}]
    check(not adamw_structural_judge(initial, batch_two, inside, ref, 1e-10, 1e-12)[0],
          "judge: a physical batch other than 1 is refused (structure)")
    plain, _ = model_and_opt(dtype=torch.float64, use_global_context=False)
    check(not adamw_structural_judge(plain, group, inside, ref, 1e-10, 1e-12)[0],
          "judge: without global context there is no exception (the slice difference is refused)")
    wide, _ = model_and_opt(dtype=torch.float64)
    wide.head[0].net[0] = torch.nn.Conv1d(2 * wide.width, wide.width, kernel_size=1, bias=True).double()
    check(not adamw_structural_judge(wide, group, inside, ref, 1e-10, 1e-12)[0],
          "judge: a changed head structure (Conv with bias) is refused (structure)")


def test_group_gradient() -> None:
    print("[3] composite gradient equals the group objective's gradient")
    base_kinds, base_seed = GRADIENT_GROUPS[0]

    # float64: element-wise (rtol 1e-10, atol 1e-12), unchanged (13.12 item 1)
    model, _ = model_and_opt(dtype=torch.float64)
    initial = copy.deepcopy(model)
    group = [b for b in loader(base_kinds, shuffle=False, seed=base_seed, dtype=torch.float64)]
    loss_fn = composite(lam=1.0)
    accumulated, stats = _accumulated(model, group, loss_fn)
    check(stats.n_pre == stats.n_obs, "float64: N_pre == N_obs exactly on CPU")
    check(stats.dice_defined == 2 and stats.negative_only_windows == 1 and stats.all_ignore_windows == 1,
          "float64: D0 defines the two GT windows only")
    direct = direct_objective_grads(copy.deepcopy(initial), group, loss_fn)
    check(accumulated.keys() == direct.keys() and all(torch.allclose(accumulated[n], direct[n], rtol=1e-10, atol=1e-12)
                                                      for n in direct), "float64: gradients agree (rtol 1e-10, atol 1e-12)")
    e = _errors(accumulated, direct)
    print(f"  diag float64 lambda=1 accumulated vs direct: max_abs={e['max_abs']:.3e} normwise_rel={e['normwise_rel']:.3e}")
    width = model.width
    adam = _stepped(initial, {"accumulated": accumulated, "direct": direct}, "adamw")
    ok, reasons = _judge_and_record("float64", initial, group, adam, {"accumulated": accumulated, "direct": direct},
                                    direct, 1e-10, 1e-12)
    check(ok, f"float64: one AdamW step, structure-limited judge (13.15) {reasons}")
    _adamw_localisation("float64", adam, {"accumulated": accumulated, "direct": direct}, direct, 1e-10, 1e-12,
                        global_half=("head.0.net.0.weight", width))

    # float32: the adopted criterion against the float64 reference, every group, lambda = 1 and 0 (13.12 item 2)
    model32, _ = model_and_opt(dtype=torch.float32)
    initial32 = copy.deepcopy(model32)
    for kinds, seed in GRADIENT_GROUPS:
        group32 = [b for b in loader(kinds, shuffle=False, seed=seed, dtype=torch.float32)]
        for lam in (1.0, 0.0):
            fn = composite(lam=lam)
            acc32, stats32 = _accumulated(copy.deepcopy(initial32), group32, fn)
            dir32 = direct_objective_grads(copy.deepcopy(initial32), group32, fn)
            ref = direct_objective_grads(copy.deepcopy(initial32).double(), _as_double(group32), fn)
            ok, reasons = float32_criterion(acc32, ref)
            name = f"{'+'.join(k[0] for k in kinds)} seed={seed} lambda={lam:g}"
            check(stats32.n_pre == stats32.n_obs, f"float32 {name}: N_pre == N_obs exactly on CPU")
            check(ok, f"float32 {name}: gradient criterion (global and per-tensor <= 1e-5) {reasons[:2]}")
            ea, ed = _errors(acc32, ref), _errors(dir32, ref)
            print(f"  diag float32 {name}: acc={ea['normwise_rel']:.2e} dir={ed['normwise_rel']:.2e} "
                  f"acc_max_abs={ea['max_abs']:.2e}")

    # the criterion refuses what it must refuse (13.12 item 2)
    ref_like = {n: torch.ones(3, dtype=torch.float64) for n in ("a", "b")}
    good = {n: torch.ones(3) for n in ("a", "b")}
    check(float32_criterion(good, ref_like)[0], "criterion: an exact float32 copy passes")
    check(not float32_criterion(good, {n: torch.zeros(3, dtype=torch.float64) for n in ("a", "b")})[0],
          "criterion: a zero global reference norm is refused, not passed")
    check(not float32_criterion({"a": torch.ones(3), "b": torch.tensor([1.0, float("nan"), 1.0])}, ref_like)[0],
          "criterion: a non-finite gradient is refused")
    check(not float32_criterion({"a": torch.ones(3)}, ref_like)[0], "criterion: a missing gradient key is refused")
    check(not float32_criterion({"a": torch.ones(3), "b": torch.ones(4)}, ref_like)[0],
          "criterion: a shape mismatch is refused")

    # deliberately injected defects must fail the adopted criterion (13.12 item 2)
    group32 = [b for b in loader(base_kinds, shuffle=False, seed=base_seed, dtype=torch.float32)]
    reference = direct_objective_grads(copy.deepcopy(initial32).double(), _as_double(group32), composite(lam=1.0))

    def injected(label: str, loss_fn, *, must_fail: bool = True) -> None:
        acc, _ = _accumulated(copy.deepcopy(initial32), group32, loss_fn)
        ok, _reasons = float32_criterion(acc, reference)
        print(f"  diag injected '{label}': global relative error {_errors(acc, reference)['normwise_rel']:.2e}, "
              f"criterion {'passes' if ok else 'fails'}")
        if must_fail:
            check(not ok, f"injected defect is caught by the criterion: {label}")

    def scaled_prefetch(factor=None, to_count=False):
        fn = composite(lam=1.0)
        original = fn.prefetch_normalizer

        def patched(*args, **kwargs):
            out = original(*args, **kwargs)
            out["normalizer"] = float(out["dice_defined_count"]) if to_count else out["normalizer"] * factor
            return out

        fn.prefetch_normalizer = patched
        return fn

    injected("Dice coefficient x 1.01", scaled_prefetch(factor=1.01))
    # Declared before any result as a sensitivity diagnostic, not pass/fail: whether a 0.1 % coefficient error
    # is visible depends on the Dice term's share of the gradient.
    injected("Dice coefficient x 1.001", scaled_prefetch(factor=1.001), must_fail=False)
    injected("Dice without the N_pre/|U_D| scale", scaled_prefetch(to_count=True))
    dropped = composite(lam=1.0)
    original_forward = dropped.forward
    state = {"dropped": False}

    def forward_dropping_first_window(output, batch):
        out = original_forward(output, batch)
        if not state["dropped"] and int(out["dice_defined_count"]) > 0:
            state["dropped"] = True
            out["dice_sum"] = out["dice_sum"] * 0.0
        return out

    dropped.forward = forward_dropping_first_window
    injected("one Dice window dropped", dropped)
    injected("negative-only window included (D1 in a D0 run)", composite(lam=1.0, mode="smooth"))

    # AdamW on float32 (approved element-wise item; on hold) with localisation
    acc32, _ = _accumulated(copy.deepcopy(initial32), group32, composite(lam=1.0))
    dir32 = direct_objective_grads(copy.deepcopy(initial32), group32, composite(lam=1.0))
    adam32 = _stepped(initial32, {"accumulated": acc32, "direct": dir32}, "adamw")
    ok, reasons = _judge_and_record("float32", initial32, group32, adam32, {"accumulated": acc32, "direct": dir32},
                                    reference, 1e-5, 1e-7)
    check(ok, f"float32: one AdamW step, structure-limited judge (13.15) {reasons}")
    _adamw_localisation("float32", adam32, {"accumulated": acc32, "direct": dir32}, reference, 1e-5, 1e-7,
                        global_half=("head.0.net.0.weight", width))

    # a model without the global-context structure: AdamW element-wise (13.12 item 4)
    for dtype, rtol, atol in ((torch.float64, 1e-10, 1e-12), (torch.float32, 1e-5, 1e-7)):
        tag = f"no-global {str(dtype).split('.')[-1]}"
        plain, _ = model_and_opt(dtype=dtype, use_global_context=False)
        plain_initial = copy.deepcopy(plain)
        g = [b for b in loader(base_kinds, shuffle=False, seed=base_seed, dtype=dtype)]
        acc, _ = _accumulated(copy.deepcopy(plain_initial), g, composite(lam=1.0))
        dirc = direct_objective_grads(copy.deepcopy(plain_initial), g, composite(lam=1.0))
        ref = dirc if dtype == torch.float64 else direct_objective_grads(copy.deepcopy(plain_initial).double(),
                                                                         _as_double(g), composite(lam=1.0))
        adam_plain = _stepped(plain_initial, {"accumulated": acc, "direct": dirc}, "adamw")
        check(all(torch.allclose(adam_plain["accumulated"][n], adam_plain["direct"][n], rtol=rtol, atol=atol)
                  for n in adam_plain["direct"]), f"{tag}: parameters agree after one AdamW step (rtol {rtol}, atol {atol})")
        _adamw_localisation(tag, adam_plain, {"accumulated": acc, "direct": dirc}, ref, rtol, atol, global_half=None)

    smooth_group = [b for b in loader(["negative", "positive"], shuffle=False, dtype=torch.float64)]
    m, _ = model_and_opt(dtype=torch.float64)
    stats = ts.accumulate_group(model=m, loss_fn=composite(mode="smooth"), group=smooth_group, device=torch.device("cpu"))
    check(stats.dice_defined == 2, "D1 (test only) defines the negative-only window too")


def test_normalizer_tolerance() -> None:
    print("[4] N_pre / N_obs tolerance")
    for factor, passes in ((1.0 + 1e-5, False), (1.0 + 1e-7, True)):
        model, opt = model_and_opt()
        before = copy.deepcopy(model.state_dict())
        loss_fn = composite()
        original = loss_fn.prefetch_normalizer

        def skewed(*args, **kwargs):
            out = original(*args, **kwargs)
            out["normalizer"] *= factor
            return out

        loss_fn.prefetch_normalizer = skewed
        if passes:
            hist = run(ts.run_one_epoch, model, opt, loss_fn, epochs=1, run_profile=ts.RUN_PROFILE_S5_18)
            train = hist[0][0]
            check(train["normalizer_groups_within_tolerance"] == train["optimizer_steps"] >= 3
                  and train["normalizer_groups_exact"] == 0,
                  "a 1e-7 difference passes and is counted as within tolerance")
            check(0 < train["normalizer_rel_diff_max"] <= ts.NORMALIZER_REL_TOL, "the largest relative difference is recorded")
        else:
            stop = raises_stop("normalizer_mismatch",
                               lambda: run(ts.run_one_epoch, model, opt, loss_fn, epochs=1, run_profile=ts.RUN_PROFILE_S5_18))
            check(stop is not None, "a 1e-5 difference stops")
            check(stop is not None and {"epoch", "group", "rel_diff", "tolerance"} <= set(stop.details),
                  "the stop records epoch, group, relative difference and tolerance")
            check(all(torch.equal(before[k], v) for k, v in model.state_dict().items() if "running" not in k
                      and "num_batches" not in k), "the stop happened before the optimizer step (parameters untouched)")
    model, opt = model_and_opt()
    hist = run(ts.run_one_epoch, model, opt, composite(), epochs=1, run_profile=ts.RUN_PROFILE_S5_18)
    check(hist[0][0]["normalizer_groups_exact"] == hist[0][0]["optimizer_steps"] >= 3
          and hist[0][0]["normalizer_rel_diff_max"] == 0.0,
          "without injection every group matches exactly")


def test_stops(tmp: Path) -> None:
    print("[5] stop conditions")
    for label, loss_fn in (("CE s5_18", ce_loss()), ("composite", composite())):
        model, opt = model_and_opt()
        with torch.no_grad():
            next(model.parameters()).fill_(float("nan"))
        stop = raises_stop("non_finite", lambda: run(ts.run_one_epoch, model, opt, loss_fn, epochs=1,
                                                     run_profile=ts.RUN_PROFILE_S5_18))
        check(stop is not None, f"{label}: a non-finite loss stops")
        model, opt = model_and_opt()
        stop = raises_stop("empty_epoch", lambda: run(ts.run_one_epoch, model, opt, loss_fn, epochs=1,
                                                      kinds=["ignore"] * 5, run_profile=ts.RUN_PROFILE_S5_18))
        check(stop is not None, f"{label}: an all-ignore training epoch stops")
        model, opt = model_and_opt()
        stop = raises_stop("empty_epoch", lambda: run(ts.run_one_epoch, model, opt, loss_fn, epochs=1,
                                                      val_kinds=["ignore", "ignore"], run_profile=ts.RUN_PROFILE_S5_18))
        check(stop is not None, f"{label}: an all-ignore validation epoch stops")
    # legacy keeps its old behaviour on an all-ignore epoch (no stop, loss 0.0)
    model, opt = model_and_opt()
    hist = run(ts.run_one_epoch, model, opt, ce_loss(), epochs=1, kinds=["ignore"] * 5)
    check(hist[0][0]["loss"] == 0.0 and "loss_ce" not in hist[0][0], "legacy: all-ignore epoch unchanged (loss 0.0, no new keys)")
    # the stop record
    stop = ts.TrainingStop("normalizer_mismatch", "x", epoch=3, group=7, rel_diff=2e-5, tolerance=1e-6)
    ts._write_training_stop(tmp, stop)
    record = json.loads((tmp / ts.TRAINING_STOP_NAME).read_text(encoding="utf-8"))
    check(record["details"] == {"epoch": 3, "group": 7, "rel_diff": 2e-5, "tolerance": 1e-6}, "stop record fields")


def test_history() -> None:
    print("[6] history keys and undefined values")
    model, opt = model_and_opt()
    hist = run(ts.run_one_epoch, model, opt, composite(), epochs=1, val_kinds=["positive", "negative"],
               run_profile=ts.RUN_PROFILE_S5_18)
    train, val = hist[0]
    for key in ("loss", "loss_ce", "loss_dice", "loss_objective_mean", "optimizer_steps", "all_ignore_windows",
                "dice_defined_windows", "dice_excluded_negative_only_windows", "updates_without_dice",
                "normalizer_rel_diff_max", "normalizer_groups_exact", "dice_lambda"):
        check(key in train, f"train history has {key}")
    check(abs(train["loss"] - (train["loss_ce"] + 1.0 * train["loss_dice"])) < 1e-12, "loss = loss_ce + lambda * loss_dice")
    check(train["dice_defined_windows"] == 7 and train["dice_excluded_negative_only_windows"] == 5,
          "7 GT windows defined, 5 negative-only (4 negative + 1 low-normalizer) excluded")
    check(isinstance(train["optimizer_steps"], int) and train["optimizer_steps"] == int(train["debug_optimizer_step_count"]),
          "optimizer_steps is an integer equal to the debug count")
    check(val["optimizer_steps"] == 0 and val["loss_objective_mean"] is None and "normalizer_rel_diff_max" not in val,
          "validation: 0 steps, objective null, no normalizer bookkeeping")
    model, opt = model_and_opt()
    hist = run(ts.run_one_epoch, model, opt, composite(), epochs=1, kinds=["negative"] * 6,
               run_profile=ts.RUN_PROFILE_S5_18)
    train = hist[0][0]
    check(train["loss_dice"] is None and train["loss"] == train["loss_ce"], "no Dice window: loss_dice null, loss = loss_ce")
    check(train["updates_without_dice"] == train["optimizer_steps"] == 2, "every update counted as without Dice")
    json.dumps(train)   # None -> null; must be serialisable


def parse(argv: list[str]):
    saved = sys.argv
    try:
        sys.argv = ["train_stage5.py", *argv]
        return ts.parse_args()
    finally:
        sys.argv = saved


def test_profile_rules() -> None:
    print("[7] profile and argument rules; the config's Dice keys")
    base = ["--train_list", "t.txt", "--val_list", "v.txt", "--output_dir", "o", "--save_every", "1",
            "--class_weight", "0.06,1.94"]
    dice = ["--loss", "ce_dice", "--dice_lambda", "1.0", "--dice_epsilon", "1.0", "--dice_negative_only", "exclude"]
    cases = (
        (base + dice, "ce_dice outside the s5_18 profile"),
        (base + ["--run_profile", "s5_18", "--loss", "ce_dice", "--dice_lambda", "1.0", "--dice_negative_only",
                 "exclude"], "ce_dice without dice_epsilon"),
        (base + ["--dice_lambda", "1.0"], "a Dice value without ce_dice"),
        (["--train_list", "t.txt", "--val_list", "v.txt", "--output_dir", "o", "--class_weight", "0.06,1.94",
          "--run_profile", "s5_18"], "s5_18 with save_every other than 1"),
        (["--train_list", "t.txt", "--val_list", "v.txt", "--output_dir", "o", "--save_every", "1",
          "--class_weight", "auto", "--run_profile", "s5_18"], "s5_18 with an auto class weight"),
        (["--train_dir", "d", "--output_dir", "o", "--save_every", "1", "--class_weight", "0.06,1.94",
          "--run_profile", "s5_18"], "s5_18 with a directory scan"),
    )
    for argv, label in cases:
        try:
            ts.validate_args(parse(argv))
            check(False, f"refused: {label}")
        except ValueError:
            check(True, f"refused: {label}")
    try:
        ts.validate_args(parse(base + ["--preflight_updates", "2"]))
        check(False, "refused: --preflight_updates outside the s5_18 profile")
    except ValueError:
        check(True, "refused: --preflight_updates outside the s5_18 profile")
    try:
        ts.validate_args(parse(base + ["--run_profile", "s5_18", "--label_policy", "bbox_noncontour_background"]))
        check(False, "refused: s5_18 with a label policy other than bbox_noncontour_ignore")
    except ValueError:
        check(True, "refused: s5_18 with a label policy other than bbox_noncontour_ignore")
    ts.validate_args(parse(base + ["--run_profile", "s5_18"] + dice))
    check(True, "accepted: the S5-18 Dice arm")
    aug = ts.AugmentationConfig.resolve(mode="none", train_seed=42)
    info = {"mode": "manual", "resolved": WEIGHT}
    ce_config = ts.build_config(parse(base + ["--run_profile", "s5_18"]), feature_dim=2, class_weight_info=info,
                                augmentation=aug)
    check(not any(k in ce_config for k in ts.DICE_ARG_NAMES) and "loss_history_definition" not in ce_config,
          "CE arm: no Dice keys in the config (not even null)")
    dice_config = ts.build_config(parse(base + ["--run_profile", "s5_18"] + dice), feature_dim=2,
                                  class_weight_info=info, augmentation=aug)
    check(dice_config["dice_lambda"] == 1.0 and dice_config["dice_negative_only"] == "exclude"
          and "loss_history_definition" in dice_config, "Dice arm: Dice keys and the loss definition recorded")


# ---- end to end through the CLI ------------------------------------------------

SUFFIX = "_pointcloud_annotated_foreground_combined_v2_bboxrank_v7.h5"
TRAIN_IDS = ["20250101_100000_1", "20250101_100000_1_02", "1-2_34_56"]
VAL_IDS = ["20250201_090000_7", "3-4_56"]


def write_h5(path: Path, identity: str, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    n_frames, per = 20, 30
    n = n_frames * per
    labels = rng.choice([-1, 0, 1], size=n, p=[0.05, 0.75, 0.20]).astype(np.int8)
    labels[: 8 * per] = np.where(labels[: 8 * per] == 1, 0, labels[: 8 * per])      # GT-free early frames
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        pc = f.create_group("point_cloud")
        pc["points"] = rng.normal(size=(n, 3)).astype(np.float32)
        pc["intensity"] = rng.integers(0, 256, size=n, dtype=np.uint8)
        pc["alpha"] = rng.integers(0, 256, size=n, dtype=np.uint8)
        pc["confidence"] = rng.random(n).astype(np.float32)
        pc["frame_order"] = np.repeat(np.arange(n_frames), per).astype(np.int32)
        pc["pixel_xy"] = rng.integers(0, 256, size=(n, 2)).astype(np.float32)
        an = f.create_group("annotation")
        an["point_label"] = labels
        an["valid_mask"] = labels != -1
        f.attrs["video_name"] = identity
    return path


def cli_world(root: Path) -> dict:
    teacher = {i: write_h5(root / "h5" / f"{i}{SUFFIX}", i, k) for k, i in enumerate(TRAIN_IDS + VAL_IDS)}

    def write_list(name, ids):
        path = root / "lists" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(str(teacher[i]) for i in ids) + "\n", encoding="utf-8")
        return path

    lists = {"train": write_list("train.txt", TRAIN_IDS), "val": write_list("val.txt", VAL_IDS),
             "val_reordered": write_list("val_reordered.txt", list(reversed(VAL_IDS)))}
    contract = root / "contract"
    contract.mkdir()
    registry = contract / "registry.json"
    registry.write_text(json.dumps({"schema": "stage5_seal_registry_v1", "sealed_video_identities": ["5-6_78"],
                                    "sealed_list_identity_sha256": "sealed", "sealed_until": "S5-20c"}), encoding="utf-8")
    manifest = contract / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": "stage5_split_contract_v1", "name": "synthetic",
        "lists": {"train_core": {"identity_sha256": list_identity_sha256([teacher[i] for i in TRAIN_IDS])},
                  "validation": {"identity_sha256": list_identity_sha256([teacher[i] for i in VAL_IDS])},
                  "internal_test": {"identity_sha256": "sealed"}},
        "sealed_splits": ["internal_test"], "seal_registry_required": True, "allows_new_training": True,
        "allows_directory_mode": False}), encoding="utf-8")
    pins = contract / "pins.json"
    pins.write_text(json.dumps({"schema": "stage5_split_contract_pins_v1", "pins": {
        "seal_registry": {"path": str(registry), "expected_sha256": file_sha256(registry)},
        "synthetic": {"path": str(manifest), "expected_sha256": file_sha256(manifest)}}}), encoding="utf-8")
    return {"lists": lists, "pins": pins, "manifest": manifest}


def cli_args(world: dict, out: Path, *, val: str = "val", extra: list[str] = ()) -> list[str]:
    return [sys.executable, str(REPO_ROOT / "train_stage5.py"),
            "--train_list", str(world["lists"]["train"]), "--val_list", str(world["lists"][val]),
            "--split_manifest", "synthetic", "--split_contract_pins", str(world["pins"]), "--output_dir", str(out),
            "--model", "mlp_baseline", "--width", "8", "--depth", "1", "--expansion", "2", "--dropout", "0.0",
            "--window_mode", "overlap", "--window_size_frames", "16", "--window_stride_frames", "8",
            "--batch_size", "1", "--gradient_accumulation_steps", "4", "--epochs", "2", "--save_every", "1",
            "--class_weight", ",".join(str(w) for w in WEIGHT), "--device", "cpu", "--num_workers", "0",
            "--grad_clip_norm", "10", "--run_profile", "s5_18", *extra]


def test_cli(tmp: Path) -> None:
    print("[8] end to end through the CLI")
    world = cli_world(tmp / "cli")
    dice = ["--loss", "ce_dice", "--dice_lambda", "1.0", "--dice_epsilon", "1.0", "--dice_negative_only", "exclude"]
    for arm, extra in (("a", []), ("b", dice)):
        out = tmp / "cli" / f"run_{arm}"
        result = subprocess.run(cli_args(world, out, extra=extra), capture_output=True, text=True)
        check(result.returncode == 0, f"arm {arm}: training completes (exit {result.returncode}: {result.stderr[-300:]})")
        if result.returncode != 0:
            continue
        record = prov.load_run_provenance(out / prov.RUN_PROVENANCE_NAME)
        epochs = sorted(e["epoch"] for e in record["checkpoints"])
        check(epochs == [1, 2], f"arm {arm}: both epoch checkpoints recorded")
        check(all(file_sha256(out / e["file_name"]) == e["sha256"] for e in record["checkpoints"]),
              f"arm {arm}: recorded SHA-256 equals each checkpoint file")
        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        check(prov.config_sha256(config) == record["config_sha256"], f"arm {arm}: config hash reproducible from config.json")
        check(record["manifest_sha256"] == file_sha256(world["manifest"]), f"arm {arm}: manifest hash recorded")
        check(not (out / "best.pt").exists() and (out / "last.pt").exists(), f"arm {arm}: no best.pt, last.pt kept")
        check(record["loss_spec"]["loss"] == ("ce_dice" if arm == "b" else "cross_entropy"), f"arm {arm}: loss spec")
        check(("dice_lambda" in config) == (arm == "b"), f"arm {arm}: Dice keys only in the Dice arm's config")
        history = json.loads((out / "history.json").read_text(encoding="utf-8"))
        check(all("loss_ce" in h["train"] and "loss_ce" in h["val"] for h in history), f"arm {arm}: loss_ce in history")
        # S18-3: the T-plan aggregation in every validation epoch, and the auxiliary best from it
        aggregated = [h["val"].get("aggregated") for h in history]
        check(all(a is not None and a["n_videos"] == 2 and a["n_windows"] > 0 for a in aggregated),
              f"arm {arm}: every validation epoch carries the mean-aggregated metrics")
        aps = {h["epoch"]: h["val"]["aggregated"]["ap"] for h in history}
        aux = json.loads((out / ts.AUX_BEST_NAME).read_text(encoding="utf-8"))
        best_ap = max(aps.values())
        expected_epoch = min(e for e, v in aps.items() if v == best_ap)
        check(aux["status"] == "selected" and aux["epoch"] == expected_epoch and aux["ap"] == best_ap,
              f"arm {arm}: auxiliary best = max AP, earliest on ties")
        check(aux["checkpoint_sha256"] == prov.checkpoint_entry(prov.load_run_provenance(out / prov.RUN_PROVENANCE_NAME),
                                                                expected_epoch)["sha256"],
              f"arm {arm}: auxiliary best carries its checkpoint's recorded hash")
        check(prov.load_run_provenance(out / prov.RUN_PROVENANCE_NAME)["aux_best"]["epoch"] == expected_epoch,
              f"arm {arm}: run_provenance.json records the auxiliary best")
        # the evaluator accepts the recorded checkpoint
        entry = prov.checkpoint_entry(record, 2)
        prov.verify_checkpoint(record, checkpoint_sha256=file_sha256(out / "checkpoint_epoch_0002.pt"),
                               file_name="checkpoint_epoch_0002.pt", epoch=2)
        check(entry["file_name"] == "checkpoint_epoch_0002.pt", f"arm {arm}: the evaluator-side check accepts epoch 2")
    # S18-3: GPU preflight mode (run here on CPU): N updates on the largest windows, a report, no checkpoint
    pre = tmp / "cli" / "run_preflight"
    result = subprocess.run(cli_args(world, pre, extra=dice + ["--preflight_updates", "2"]), capture_output=True, text=True)
    check(result.returncode == 0, f"preflight completes (exit {result.returncode}: {result.stderr[-300:]})")
    if result.returncode == 0:
        report = json.loads((pre / ts.PREFLIGHT_REPORT_NAME).read_text(encoding="utf-8"))
        check(report["preflight_updates_done"] == 2 and report["checkpoints_written"] is False,
              "preflight: 2 updates, no checkpoint")
        check(not list(pre.glob("*.pt")) and not (pre / "history.json").exists(), "preflight: no .pt file, no history")
        check(report["normalizer_groups_exact"] == 2 and report["normalizer_rel_diff_max"] == 0.0,
              "preflight: N_pre == N_obs in every group on this device")
        check(report["updates_per_epoch"] == -(-report["train_windows"] // 4) and report["largest_train_window_points"] > 0,
              "preflight: updates per epoch and the largest window are reported")
        composition = report["train_window_composition"]
        check(sum(composition.values()) == report["train_windows"] and composition["with_gt"] > 0,
              "preflight: the training windows are counted by Dice relevance (with GT / negative-only / all-ignore)")
        check(report["train_negative_only_window_rate"] == composition["negative_only"] / report["train_windows"],
              "preflight: the negative-only window rate is reported")

    out = tmp / "cli" / "run_refused"
    result = subprocess.run(cli_args(world, out, val="val_reordered"), capture_output=True, text=True)
    check(result.returncode != 0 and "not the manifest's validation list" in result.stderr,
          "validation in another order is refused")
    check(not (out / "config.json").exists() and not (out / prov.RUN_PROVENANCE_NAME).exists(),
          "the refusal happens before any output is written")


def main() -> int:
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="s5_18_trainer_") as tmp:
        test_ce_parity()
        test_lambda_zero()
        test_group_gradient()
        test_adamw_judge_refusals()
        test_normalizer_tolerance()
        test_stops(Path(tmp))
        test_history()
        test_profile_rules()
        test_cli(Path(tmp))
    print(f"checks: {CHECKS}, failures: {len(FAILURES)}")
    if FAILURES:
        return 1
    print("All S5-18 trainer checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
