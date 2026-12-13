"""Win-plan v5 Step 4: validation-only Bayesian tuning of `Exp_diag_v3` (the explicit anchored path-sheaf encoder).

Derived from `scripts/run_h2snn_v4_tuning.py` (wp-v4, card V4 Stage 1b), same machinery: one trial = one run on seed 0;
the sweep objective is `val_mean1`, that run's validation selection score at its selected checkpoint (NC
`val_smoothed_score`, LP `val_auroc`), maximised; `test_mean1` (NC `test_macro_f1`, LP `test_random_auroc`) is logged
beside it and is never used for selection; claims, deadline and W&B agents as in v4; `final` = the best-val trial on
seeds 1-4, reusing its seed-0 run (5-seed mean). Changed: one arm `Exp_diag_v3` with the Step 4 order's fixed keys and
its own search space (docs/winplan/next_order.md, 2026-12-06), 50 trials per cell; the v4 arms, `import`, `gate` and the
test-selected finals are removed.

A failed trial (stop condition, T_max, non-finite, OOM, invalid configuration) reports no objective and is recorded.
Every trial appends one JSON line to `<out>/results_v4.jsonl` (the v4 file name, kept for the shared readers).

Subcommands (all take --out, the sweep directory):
  create  --config BASE.yaml --cell acm|dblp|imdb|imdb_ma [--run_cap N]
  agent   [--count N] [--deadline EPOCH] [--est_trial_seconds S]      one W&B agent: trials until the cap
  final   [--seeds 1 2 3 4] [--min_trials N]                          the best-val trial on these extra seeds
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.configs.config import TrainConfig  # noqa: E402
from scripts.run_h2snn_wandb_tuning import load_raw_config  # noqa: E402

OBJECTIVE = "val_mean1"
TEST_MEAN = "test_mean1"
TRIAL_SEEDS: tuple[int, ...] = (0,)
RUN_CAP = 100
RESULTS_NAME = "results_v4.jsonl"
BRAKE_FAILURES = 6
# The W&B sweep's own run_cap counts crashed runs (a trial killed by h_rt). The trial cap is enforced here, on recorded
# trials only plus live claims of running trials; the W&B run_cap is WANDB_CAP_FACTOR x the trial cap.
WANDB_CAP_FACTOR = 3
CLAIMS_DIR = "claims"
DEADLINE_MARGIN_S = 600
TRIAL_TIME_FACTOR = 1.3
CELLS = ("acm", "dblp", "imdb", "imdb_ma")
ARM = "Exp_unified"

# Unified v5 model fixed keys (identical architecture & input policy across all datasets/tasks).
FIXED: dict[str, dict[str, Any]] = {
    "model": {
        "propagation": "explicit_anchored",
        "explicit_map_type": "diag",
        "explicit_alpha_init": 0.1,
        "featureless_init": "type_only",
        "use_label_reuse": False,
    },
    "data": {"feature_normalization": "none"},
}
FIXED_LP: dict[str, dict[str, Any]] = {"model": {"lp_shared_head": True}, "data": {"decoder_type": "distmult"}}

# sweep parameter name -> (config section, key, cast)
PARAM_PATHS: dict[str, tuple[str, str, type]] = {
    "d": ("model", "d", int),
    "lr": ("optim", "lr", float),
    "weight_decay": ("optim", "weight_decay", float),
    "input_dropout": ("model", "input_dropout", float),
    "encoder_dropout": ("model", "encoder_dropout", float),
    "explicit_layer_dropout": ("model", "explicit_layer_dropout", float),
    "classifier_dropout": ("model", "classifier_dropout", float),
    "explicit_layers": ("model", "explicit_layers", int),
    "featureless_init": ("model", "featureless_init", str),
    "wisp_max_length": ("data", "wisp_max_length", int),
    "wisp_walks_per_anchor": ("data", "wisp_walks_per_anchor", int),
}


def space(task_type: str) -> dict[str, Any]:
    """Unified expanded search space (wp-v5-unified); `classifier_dropout` is NC only (fixed 0.1 on LP)."""
    parameters: dict[str, Any] = {
        "d": {"values": [32, 64, 128, 256, 512]},
        "lr": {"distribution": "log_uniform_values", "min": 1e-4, "max": 2e-2},
        "weight_decay": {"values": [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 0.5, 0.8]},
        "input_dropout": {"distribution": "uniform", "min": 0.0, "max": 0.9},
        "encoder_dropout": {"distribution": "uniform", "min": 0.0, "max": 0.9},
        "explicit_layer_dropout": {"distribution": "uniform", "min": 0.0, "max": 0.6},
        "classifier_dropout": {"distribution": "uniform", "min": 0.0, "max": 0.85},
        "explicit_layers": {"values": [2, 4, 6]},
        "wisp_max_length": {"values": [2, 3, 4, 5]},
        "wisp_walks_per_anchor": {"values": [8, 16, 32, 64]},
    }
    if task_type == "link_prediction":
        del parameters["classifier_dropout"]
    return parameters


def arm_base(raw_control: dict[str, Any]) -> dict[str, Any]:
    """The T-control base configuration of the cell with the Step 4 fixed keys."""
    raw = copy.deepcopy(raw_control)
    lp = raw["data"].get("task_type") == "link_prediction"
    for fixed in (FIXED, FIXED_LP) if lp else (FIXED,):
        for section, values in fixed.items():
            raw.setdefault(section, {}).update(values)
    TrainConfig.from_dict(copy.deepcopy(raw))
    return raw


def build_sweep_config(raw_base: dict[str, Any], name: str, run_cap: int = RUN_CAP) -> dict[str, Any]:
    cfg = TrainConfig.from_dict(copy.deepcopy(raw_base))
    return {"name": name, "method": "bayes", "metric": {"name": OBJECTIVE, "goal": "maximize"},
            "run_cap": int(run_cap), "parameters": space(cfg.task_type)}


def apply_params(raw_base: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(params) - set(PARAM_PATHS))
    if unknown:
        raise ValueError(f"unknown parameter(s): {unknown}")
    payload = copy.deepcopy(raw_base)
    for name, value in params.items():
        section, key, cast = PARAM_PATHS[name]
        payload.setdefault(section, {})[key] = cast(value)
    return payload


def seed_config(raw_trial: dict[str, Any], *, cell: str, trial_id: str, seed: int, out: Path) -> dict[str, Any]:
    raw = copy.deepcopy(raw_trial)
    raw["seed"] = int(seed)
    raw["use_wandb"] = False
    raw["exp_name"] = f"{cell}__{trial_id}__seed{seed}"
    raw["output_dir"] = str(out / "runs" / trial_id)
    TrainConfig.from_dict(copy.deepcopy(raw))  # an invalid combination fails here, before any GPU work
    return raw


def read_run(exp_dir: Path) -> dict[str, float]:
    """The run's record at its validation-selected checkpoint. `val` is the selection score: NC
    `val_smoothed_score` (`val_macro_f1` without smoothing), LP `val_auroc`. `test` is reported only."""
    with (exp_dir / "best_test_metrics.json").open("r", encoding="utf-8") as handle:
        m = json.load(handle)
    if "val_auroc" in m and "val_macro_f1" not in m:  # link prediction
        val, test = float(m["val_auroc"]), float(m["test_random_auroc"])
    else:
        val = float(m.get("val_smoothed_score", m["val_macro_f1"]))
        test = float(m["test_macro_f1"])
    return {"best_epoch": int(m.get("best_epoch", m.get("epoch", -1))), "val": val, "test": test}


def trial_means(per_seed: dict[str, dict[str, float]], n: int | None = None) -> dict[str, float]:
    runs = list(per_seed.values())
    k = n or len(runs)
    return {f"val_mean{k}": sum(r["val"] for r in runs) / len(runs),
            f"test_mean{k}": sum(r["test"] for r in runs) / len(runs)}


def _threads(parallel_runs: int) -> int:
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:
        cores = os.cpu_count() or 4
    per_run = max(1, cores // max(1, parallel_runs))
    env_omp = os.environ.get("OMP_NUM_THREADS", "").strip()
    if env_omp.isdigit() and int(env_omp) > 0:
        return min(int(env_omp), per_run)
    return min(8, per_run)


def _launch(cfg_path: Path, log_path: Path, threads: int) -> subprocess.Popen:
    t = str(threads)
    env = dict(
        os.environ,
        OMP_NUM_THREADS=t,
        MKL_NUM_THREADS=t,
        OPENBLAS_NUM_THREADS=t,
        NUMEXPR_NUM_THREADS=t,
        WANDB_MODE="disabled",
    )
    log = log_path.open("w", encoding="utf-8")
    return subprocess.Popen([sys.executable, str(PROJECT_ROOT / "scripts" / "train_h2snn.py"), "--config", str(cfg_path)],
                            cwd=str(PROJECT_ROOT), stdout=log, stderr=subprocess.STDOUT, env=env)


def run_trial(raw_base: dict[str, Any], params: dict[str, Any], *, cell: str, trial_id: str, out: Path,
              seeds: tuple[int, ...] = TRIAL_SEEDS, parallel: bool = True, launch=_launch,
              keep_checkpoints: bool = False) -> dict[str, Any]:
    """Train one configuration on `seeds`; returns the trial record (also on failure, with `failed` set)."""
    started = time.time()
    record: dict[str, Any] = {"cell": cell, "trial_id": trial_id, "params": dict(params), "seeds": list(seeds),
                              "failed": False}
    try:
        raw_trial = apply_params(raw_base, params)
        configs = {s: seed_config(raw_trial, cell=cell, trial_id=trial_id, seed=s, out=out) for s in seeds}
    except Exception as exc:  # invalid combination: recorded, no GPU work
        record.update(failed=True, error=f"invalid config: {type(exc).__name__}: {exc}"[:1000],
                      trial_seconds=time.time() - started)
        return record
    record["config"] = raw_trial
    threads = _threads(len(seeds) if parallel else 1)
    runs: dict[int, tuple[subprocess.Popen, Path, float]] = {}
    seconds: dict[str, float] = {}
    errors: list[str] = []

    def _start(s: int) -> None:
        exp_dir = Path(configs[s]["output_dir"]) / configs[s]["exp_name"]
        exp_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = exp_dir / "v4_input_config.yaml"
        with cfg_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(configs[s], handle, sort_keys=False)
        runs[s] = (launch(cfg_path, exp_dir / "stdout.log", threads), exp_dir, time.time())

    def _finish(s: int) -> None:
        proc, exp_dir, t0 = runs[s]
        code = proc.wait()
        seconds[f"seed{s}"] = time.time() - t0
        if code != 0:
            tail = ""
            try:
                tail = (exp_dir / "stdout.log").read_text(encoding="utf-8", errors="replace")[-600:]
            except OSError:
                pass
            errors.append(f"seed{s} exit {code}: {tail}")

    if parallel:
        for s in seeds:
            _start(s)
        for s in seeds:
            _finish(s)
    else:
        for s in seeds:
            _start(s)
            _finish(s)
    record["run_seconds"] = seconds
    record["trial_seconds"] = time.time() - started
    per_seed: dict[str, dict[str, float]] = {}
    for s in seeds:
        try:
            per_seed[f"seed{s}"] = read_run(runs[s][1])
        except (OSError, KeyError, ValueError) as exc:
            errors.append(f"seed{s} no record: {type(exc).__name__}: {exc}")
        if not keep_checkpoints:
            for ckpt in runs[s][1].rglob("*.pt"):
                ckpt.unlink(missing_ok=True)
    record["per_seed"] = per_seed
    if errors or len(per_seed) != len(seeds):
        record.update(failed=True, error=" | ".join(errors)[:2000])
        return record
    record.update(trial_means(per_seed))
    return record


def append_result(path: Path, record: dict[str, Any]) -> None:
    line = (json.dumps(record, sort_keys=True, default=str) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError:
            pass
        os.write(fd, line)
    finally:
        os.close(fd)


def read_results(out: Path) -> list[dict[str, Any]]:
    path = out / RESULTS_NAME
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def select_best(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The trial with the highest `val_mean1` (sweep trials; never a confirmation record)."""
    ok = [r for r in rows if not r.get("failed") and r.get("source") != "final" and OBJECTIVE in r]
    return max(ok, key=lambda r: r[OBJECTIVE]) if ok else None


def _load_sweep(out: Path) -> dict[str, Any]:
    with (out / "sweep.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def cmd_create(args: argparse.Namespace) -> None:
    out: Path = args.out
    if (out / "sweep.json").exists():
        raise SystemExit(f"{out / 'sweep.json'} exists; refusing to create a second sweep")
    raw_base = arm_base(load_raw_config(args.config))
    sweep_config = build_sweep_config(raw_base, f"v5_{ARM}_{args.cell}_val", WANDB_CAP_FACTOR * args.run_cap)
    import wandb  # type: ignore[import-not-found]

    sweep_id = wandb.sweep(sweep_config, project=args.wandb_project, entity=args.wandb_entity or None)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "sweep.json").open("w", encoding="utf-8") as handle:
        json.dump({"cell": args.cell, "arm": ARM, "sweep_id": sweep_id, "wandb_project": args.wandb_project,
                   "wandb_entity": args.wandb_entity, "base_config": Path(args.config).name, "raw_base": raw_base,
                   "trial_cap": int(args.run_cap), "sweep_config": sweep_config,
                   "selection": "val_mean1 = seed-0 validation score (validation only)",
                   "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, handle, indent=2)
    print(f"sweep {ARM} {args.cell}: {len(sweep_config['parameters'])} parameters, run_cap {args.run_cap}")


def median_trial_seconds(rows: list[dict[str, Any]]) -> float | None:
    times = sorted(float(r["trial_seconds"]) for r in rows if r.get("source") == "sweep" and "trial_seconds" in r
                   and not str(r.get("error", "")).startswith("invalid config"))
    return times[len(times) // 2] if times else None


def _live_claims(out: Path, now: float) -> list[Path]:
    live = []
    for claim in (out / CLAIMS_DIR).glob("*.json"):
        try:
            if float(json.loads(claim.read_text(encoding="utf-8"))["deadline"]) > now:
                live.append(claim)
        except (OSError, ValueError, KeyError):
            continue
    return live


def claim_trial(out: Path, trial_cap: int, deadline: float, token: str) -> bool:
    """Under a lock: recorded trials + live claims < trial_cap -> write a claim, True."""
    (out / CLAIMS_DIR).mkdir(parents=True, exist_ok=True)
    fd = os.open(out / CLAIMS_DIR / ".lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        rows = [r for r in read_results(out) if r.get("source") in ("sweep", "import")]
        if len(rows) + len(_live_claims(out, time.time())) >= trial_cap:
            return False
        (out / CLAIMS_DIR / f"{token}.json").write_text(json.dumps({"deadline": deadline}), encoding="utf-8")
        return True
    finally:
        os.close(fd)


def cmd_agent(args: argparse.Namespace) -> None:
    sweep = _load_sweep(args.out)
    trial_cap = int(sweep.get("trial_cap", sweep["sweep_config"]["run_cap"]))
    deadline = float(args.deadline) if args.deadline else float("inf")
    import wandb  # type: ignore[import-not-found]

    def objective() -> None:
        all_rows = read_results(args.out)
        rows = [r for r in all_rows if r.get("source") == "sweep"]
        if sum(bool(r.get("failed")) for r in rows) >= BRAKE_FAILURES and not any(not r.get("failed") for r in rows):
            print(f"brake: {BRAKE_FAILURES}+ failed sweep trials and no success; agent stops", flush=True)
            os._exit(3)
        expected = median_trial_seconds(all_rows) or float(args.est_trial_seconds)
        if time.time() + TRIAL_TIME_FACTOR * expected > deadline - DEADLINE_MARGIN_S:
            print(f"deadline: no time for another trial ({expected:.0f} s expected); agent exits", flush=True)
            os._exit(0)
        token = f"{os.environ.get('JOB_ID', 'local')}_{os.environ.get('SGE_TASK_ID', '0')}_{os.getpid()}_{time.time():.0f}"
        if not claim_trial(args.out, trial_cap, deadline, token):
            print(f"trial cap {trial_cap} reached (recorded + running); agent exits", flush=True)
            os._exit(0)
        with wandb.init(project=sweep["wandb_project"], tags=["v5", sweep["arm"], "val-selected"]) as run:
            params = dict(run.config)
            trial_id = f"t_{run.id}"
            try:
                record = run_trial(sweep["raw_base"], params, cell=sweep["cell"], trial_id=trial_id, out=args.out,
                                   parallel=not args.sequential)
                record.update(source="sweep", wandb_run_id=run.id, job=os.environ.get("JOB_ID", ""),
                              task=os.environ.get("SGE_TASK_ID", ""))
                append_result(args.out / RESULTS_NAME, record)  # recorded before the claim is released
            finally:
                (args.out / CLAIMS_DIR / f"{token}.json").unlink(missing_ok=True)
            if record["failed"]:
                run.summary["failed"] = True
                run.summary["error"] = str(record.get("error", ""))[:500]
                print(f"trial {trial_id} failed: {str(record.get('error'))[:300]}", flush=True)
                return
            log = {OBJECTIVE: record[OBJECTIVE], TEST_MEAN: record[TEST_MEAN],
                   "trial_seconds": record["trial_seconds"]}
            for key, r in record["per_seed"].items():
                log[f"{key}/val"] = r["val"]
                log[f"{key}/test"] = r["test"]
                log[f"{key}/best_epoch"] = r["best_epoch"]
            wandb.log(log)
            print(f"trial {trial_id}: val {record[OBJECTIVE]:.4f} ({record['trial_seconds']:.0f} s)", flush=True)

    wandb.agent(sweep["sweep_id"], function=objective, count=args.count, project=sweep["wandb_project"],
                entity=sweep.get("wandb_entity") or None)


def cmd_final(args: argparse.Namespace) -> None:
    """The best-val trial on `--seeds` (the extra seeds); seed 0 is the trial's own run. Refuses (exit 4) while fewer
    than `--min_trials` sweep trials are recorded, so a final never selects from a partial sweep."""
    sweep = _load_sweep(args.out)
    rows = read_results(args.out)
    recorded = [r for r in rows if r.get("source") == "sweep"]
    if len(recorded) < args.min_trials:
        print(f"only {len(recorded)} of {args.min_trials} sweep trials recorded; no finals yet", flush=True)
        raise SystemExit(4)
    best = select_best(rows)
    if best is None:
        raise SystemExit("no successful trial")
    if any(r.get("source") == "final" and r.get("selected_trial") == best["trial_id"] and not r.get("failed")
           for r in rows):
        print(f"finals of {best['trial_id']} already recorded")
        return
    record = run_trial(sweep["raw_base"], best["params"], cell=sweep["cell"], trial_id=f"final_{best['trial_id']}",
                       out=args.out, seeds=tuple(args.seeds), parallel=not args.sequential, keep_checkpoints=True)
    record.update(source="final", selection="val-selected", selected_trial=best["trial_id"],
                  selected_val_mean1=best[OBJECTIVE], selected_test_mean1=best[TEST_MEAN])
    for key in [k for k in record if k.startswith(("val_mean", "test_mean"))]:
        record.pop(key)
    merged = dict(best["per_seed"])
    merged.update(record.get("per_seed", {}))
    record["per_seed_all"] = merged
    if not record["failed"]:
        record.update(trial_means(merged, len(merged)))
    append_result(args.out / RESULTS_NAME, record)
    print(json.dumps({k: v for k, v in record.items() if k != "config"}, default=str)[:2000])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("create", "agent", "final"):
        s = sub.add_parser(name)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--sequential", action="store_true", help="run the seeds one after another")
        if name == "create":
            s.add_argument("--config", type=Path, required=True)
            s.add_argument("--cell", choices=CELLS, required=True)
            s.add_argument("--run_cap", type=int, default=RUN_CAP)
            s.add_argument("--wandb_project", default="h2snn_v5")
            s.add_argument("--wandb_entity", default="")
        if name == "agent":
            s.add_argument("--count", type=int, default=None)
            s.add_argument("--deadline", type=float, default=None,
                           help="epoch seconds when the task ends (h_rt): no trial starts that would end after it")
            s.add_argument("--est_trial_seconds", type=float, default=1800.0,
                           help="trial time used until the sweep has a recorded median")
        if name == "final":
            s.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
            s.add_argument("--min_trials", type=int, default=RUN_CAP)
    args = p.parse_args(argv)
    {"create": cmd_create, "agent": cmd_agent, "final": cmd_final}[args.cmd](args)


if __name__ == "__main__":
    main()
