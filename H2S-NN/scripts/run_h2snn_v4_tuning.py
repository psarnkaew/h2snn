"""Win-plan card V4 Stage 1b: W&B Bayesian tuning of the v4 arms with a VALIDATION objective.

Ported from card BOT's tuner (`wp-bot` 937f742, `scripts/run_h2snn_test_tuning.py`) with these changes (card
`docs/winplan/card_V4_stage1b.md`):
- (2026-12-02 revision) one trial = one run on seed 0, as the protocol tuner; the sweep objective is `val_mean1`, that
  run's validation selection score at its selected checkpoint (NC `val_smoothed_score` (`val_macro_f1` without smoothing), LP `val_auroc`), maximised;
  `test_mean1` (NC `test_macro_f1`, LP `test_random_auroc`) is logged beside it and is never used for selection;
- the search space is the control's: `scripts/run_h2snn_wandb_tuning.build_sweep_config` with the control base config
  (NC cells: the card-23 regularisation-pack space; LP: the spec 1.30 LP space), plus the arm's extra keys;
- the arm's switches are fixed in the base config (`ARMS`); the space and the protocol (epochs, patience, checkpoint
  rule, evaluation draws, LP head) are not otherwise changed;
- the Stage 1 runs (control configuration with the arm's switches, seed 0) can be imported as trials
  (`import`), outside the W&B sweep, as BOT's `base` trial was;
- `final` confirms the best trial by `val_mean1` on seeds 1-4, reusing its seed-0 run (5-seed mean).

One trial = one configuration trained on seed 0 (one `scripts/train_h2snn.py` process).
A failed trial (stop condition, T_max, non-finite, OOM, invalid configuration) reports no objective and is recorded.
Every trial appends one JSON line to `<out>/results_v4.jsonl`.

Subcommands (all take --out, the sweep directory):
  create  --config BASE.yaml --cell acm|dblp|imdb|imdb_ma --arm T-control|T-V2|T-V3|T-V4b|T-V1V4b [--run_cap N]
  import  --runs DIR_SEED0 --trial_id ID                          a finished seed-0 run (Stage 1 / wave C) as a trial
  agent   [--count N]                                            one W&B agent: trials until the sweep's run_cap
  final   [--seeds 1 2 3 4]                                      best trial by val_mean1 on these extra seeds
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

from src.configs.config import TrainConfig, regularisation_pack_keys_set  # noqa: E402
from scripts.run_h2snn_wandb_tuning import build_sweep_config as control_sweep_config  # noqa: E402
from scripts.run_h2snn_wandb_tuning import load_raw_config  # noqa: E402
from src.baselines.search_grids import HIDDEN  # noqa: E402

# 2026-12-02 revision (author): one trial = one run on seed 0, as the protocol tuner (TUNING_SEED = 0); the objective
# is that run's validation score; 100 trials per sweep.
OBJECTIVE = "val_mean1"
TEST_MEAN = "test_mean1"
TRIAL_SEEDS: tuple[int, ...] = (0,)
RUN_CAP = 100
RESULTS_NAME = "results_v4.jsonl"
BRAKE_FAILURES = 6
# The W&B sweep's own run_cap counts crashed runs (a trial killed by h_rt or preemption). The trial cap is therefore
# enforced here, on recorded trials only (finished, or failed with a record), plus live claims of running trials;
# the W&B run_cap is set to WANDB_CAP_FACTOR x the trial cap so it never stops the sweep first.
WANDB_CAP_FACTOR = 3
CLAIMS_DIR = "claims"
DEADLINE_MARGIN_S = 600  # the agent does not start a trial that would end later than the deadline minus this
TRIAL_TIME_FACTOR = 1.3  # as BOT: agents stop when a sweep has this many failed trials and no successful one
CELLS = ("acm", "dblp", "imdb", "imdb_ma")

# Card V4 Stage 1b §2: fixed switches and extra search keys per arm.
ARMS: dict[str, dict[str, Any]] = {
    # the v3b control (no v4 switch) re-tuned on the same space (author, 2026-12-02)
    "T-control": {"switches": {}, "extra": {}},
    "T-V2": {"switches": {}, "extra": {"geom_dropout": {"values": [0.0, 0.2, 0.5, 0.8]}}},
    "T-V3": {"switches": {"featureless_init": "type_only"},
             "extra": {"featureless_anchor_weight": {"values": [1.0, 0.2, 0.05]}}},
    "T-V4b": {"switches": {"num_solves": 2}, "extra": {}},
    "T-V1V4b": {"switches": {"sheaf_stalk_dim": 4, "num_solves": 2}, "extra": {}},
    # 2026-12-02 night (author): V1 + V4b + V2 + V3 as one architecture; V2 / V3 settings searched ("off" = no V2).
    "T-all": {"switches": {"sheaf_stalk_dim": 4, "num_solves": 2, "featureless_init": "type_only"},
              "extra": {"geom_dropout": {"values": ["off", 0.0, 0.2, 0.5, 0.8]},
                        "featureless_anchor_weight": {"values": [1.0, 0.2, 0.05]}}},
    # Card V4-S (2026-12-03): structural D3 input for featureless types.
    "T-controlS": {"switches": {"featureless_init": "structural_d3"}, "extra": {}},
    "T-allS": {"switches": {"sheaf_stalk_dim": 4, "num_solves": 2, "featureless_init": "structural_d3"},
               "extra": {"geom_dropout": {"values": ["off", 0.0, 0.2, 0.5, 0.8]},
                         "featureless_anchor_weight": {"values": [1.0, 0.2, 0.05]}}},
}


def _optional_float(value: Any) -> float | None:
    """`off` / None -> None (the switch off); else a float."""
    return None if value is None or value == "off" else float(value)

# sweep parameter name -> (config section or "" for top level, key, cast)
PARAM_PATHS: dict[str, tuple[str, str, type]] = {
    "d": ("model", "d", int),
    "lr": ("optim", "lr", float),
    "weight_decay": ("optim", "weight_decay", float),
    "wisp_max_length": ("data", "wisp_max_length", int),
    "wisp_walks_per_anchor": ("data", "wisp_walks_per_anchor", int),
    "encoder_dropout": ("model", "encoder_dropout", float),
    "input_dropout": ("model", "input_dropout", float),
    "classifier_dropout": ("model", "classifier_dropout", float),
    "ema_decay": ("optim", "ema_decay", float),
    "decoder_type": ("data", "decoder_type", str),
    "geom_dropout": ("model", "geom_dropout", _optional_float),
    "featureless_anchor_weight": ("model", "featureless_anchor_weight", float),
}


def arm_base(raw_control: dict[str, Any], arm: str) -> dict[str, Any]:
    """The control configuration with the arm's switches."""
    raw = copy.deepcopy(raw_control)
    raw.setdefault("model", {}).update(ARMS[arm]["switches"])
    TrainConfig.from_dict(copy.deepcopy(raw))
    return raw


def build_sweep_config(raw_base: dict[str, Any], arm: str, name: str, run_cap: int = RUN_CAP) -> dict[str, Any]:
    """The control's space (`run_h2snn_wandb_tuning.build_sweep_config` on the base config) plus the arm's keys."""
    cfg = TrainConfig.from_dict(copy.deepcopy(raw_base))
    space = control_sweep_config(
        task_type=cfg.task_type, metric=cfg.checkpoint_metric, epochs=cfg.epochs,
        decoder_type=cfg.data.decoder_type if cfg.task_type == "link_prediction" else None,
        dataset_name=cfg.data.dataset_name, regularisation_pack=bool(regularisation_pack_keys_set(cfg)),
        training_mode=cfg.data.training_mode)
    parameters = dict(space["parameters"])
    # Author 2026-12-02: d in the baselines' HIDDEN grid {16, 32, 64, 128, 256} on every cell (replaces the pack's
    # {16..128} on NC and {16, 32, 64} on LP); every other key is the control's.
    parameters["d"] = {"values": list(HIDDEN["values"])}
    if cfg.model.sheaf_stalk_dim is not None:  # V1 needs d % 4 == 0 (every value of the control spaces is)
        bad = [v for v in parameters["d"]["values"] if int(v) % cfg.model.sheaf_stalk_dim]
        if bad:
            raise ValueError(f"d values {bad} are not multiples of sheaf_stalk_dim")
    parameters.update(copy.deepcopy(ARMS[arm]["extra"]))
    unknown = sorted(set(parameters) - set(PARAM_PATHS))
    if unknown:
        raise ValueError(f"search keys without a config path: {unknown}")
    return {"name": name, "method": "bayes", "metric": {"name": OBJECTIVE, "goal": "maximize"},
            "run_cap": int(run_cap), "parameters": parameters}


def apply_params(raw_base: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(params) - set(PARAM_PATHS))
    if unknown:
        raise ValueError(f"unknown parameter(s): {unknown}")
    payload = copy.deepcopy(raw_base)
    for name, value in params.items():
        section, key, cast = PARAM_PATHS[name]
        payload.setdefault(section, {})[key] = cast(value)
    return payload


def config_params(raw: dict[str, Any], names) -> dict[str, Any]:
    """A configuration expressed in the sweep's parameters (resolved values)."""
    cfg = TrainConfig.from_dict(copy.deepcopy(raw))
    out = {n: PARAM_PATHS[n][2](getattr(getattr(cfg, PARAM_PATHS[n][0]), PARAM_PATHS[n][1])) for n in names}
    return {n: ("off" if v is None else v) for n, v in out.items()}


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
    `val_smoothed_score` (the C6 score; `val_macro_f1` without smoothing), LP `val_auroc`. `test` is reported
    only: NC `test_macro_f1`, LP `test_random_auroc`."""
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
    return max(1, cores // max(1, parallel_runs))


def _launch(cfg_path: Path, log_path: Path, threads: int) -> subprocess.Popen:
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), WANDB_MODE="disabled")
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
            for ckpt in runs[s][1].rglob("*.pt"):  # disk: 30 trials x 3 runs per sweep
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
    """The trial with the highest `val_mean1` (sweep and imported trials; never a confirmation record)."""
    ok = [r for r in rows if not r.get("failed") and r.get("source") != "final" and OBJECTIVE in r]
    return max(ok, key=lambda r: r[OBJECTIVE]) if ok else None


def _load_sweep(out: Path) -> dict[str, Any]:
    with (out / "sweep.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def cmd_create(args: argparse.Namespace) -> None:
    out: Path = args.out
    if (out / "sweep.json").exists():
        raise SystemExit(f"{out / 'sweep.json'} exists; refusing to create a second sweep")
    raw_base = arm_base(load_raw_config(args.config), args.arm)
    sweep_config = build_sweep_config(raw_base, args.arm, f"v4_{args.arm}_{args.cell}_val",
                                      WANDB_CAP_FACTOR * args.run_cap)
    import wandb  # type: ignore[import-not-found]

    sweep_id = wandb.sweep(sweep_config, project=args.wandb_project, entity=args.wandb_entity or None)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "sweep.json").open("w", encoding="utf-8") as handle:
        json.dump({"cell": args.cell, "arm": args.arm, "sweep_id": sweep_id, "wandb_project": args.wandb_project,
                   "wandb_entity": args.wandb_entity, "base_config": Path(args.config).name, "raw_base": raw_base,
                   "trial_cap": int(args.run_cap), "sweep_config": sweep_config, "selection": "val_mean1 = seed-0 validation score (validation only)",
                   "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, handle, indent=2)
    print(f"sweep {args.arm} {args.cell}: {len(sweep_config['parameters'])} parameters, run_cap {args.run_cap}")


def cmd_import(args: argparse.Namespace) -> None:
    """A finished seed-0 run of one configuration as a trial outside the sweep."""
    sweep = _load_sweep(args.out)
    if any(r.get("trial_id") == args.trial_id for r in read_results(args.out)):
        print(f"{args.trial_id} already recorded"); return
    names = list(sweep["sweep_config"]["parameters"])
    record: dict[str, Any] = {"cell": sweep["cell"], "trial_id": args.trial_id, "seeds": list(TRIAL_SEEDS),
                              "failed": False, "source": "import", "run_dirs": [Path(p).name for p in args.runs]}
    with (Path(args.runs[0]) / "config.yaml").open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    record["params"] = config_params(raw, names)
    per_seed, errors = {}, []
    for s, d in zip(TRIAL_SEEDS, args.runs):
        try:
            per_seed[f"seed{s}"] = read_run(Path(d))
        except (OSError, KeyError, ValueError) as exc:
            errors.append(f"seed{s} no record: {type(exc).__name__}: {exc}")
    record["per_seed"] = per_seed
    if errors:
        record.update(failed=True, error=" | ".join(errors)[:2000])
    else:
        record.update(trial_means(per_seed))
    append_result(args.out / RESULTS_NAME, record)
    print(json.dumps({k: record.get(k) for k in ("trial_id", "failed", OBJECTIVE, TEST_MEAN, "error")}))


def median_trial_seconds(rows: list[dict[str, Any]]) -> float | None:
    """Median wall time of the recorded sweep trials (None before the first)."""
    times = sorted(float(r["trial_seconds"]) for r in rows if r.get("source") == "sweep" and "trial_seconds" in r
                   and not str(r.get("error", "")).startswith("invalid config"))
    return times[len(times) // 2] if times else None


def _live_claims(out: Path, now: float) -> list[Path]:
    """Claims of trials that may still be running: a claim holds its task's deadline; past it, the task is gone."""
    live = []
    for claim in (out / CLAIMS_DIR).glob("*.json"):
        try:
            if float(json.loads(claim.read_text(encoding="utf-8"))["deadline"]) > now:
                live.append(claim)
        except (OSError, ValueError, KeyError):
            continue
    return live


def claim_trial(out: Path, trial_cap: int, deadline: float, token: str) -> bool:
    """Under a lock: recorded trials (sweep + imported) + live claims < trial_cap -> write a claim, True."""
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
        with wandb.init(project=sweep["wandb_project"], tags=["v4", sweep["arm"], "val-selected"]) as run:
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
            if record["failed"]:  # no objective value: the Bayesian search ignores the run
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


def select_best_test(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """2026-12-02 evening (author): the TEST-SELECTED trial, the highest `test_mean1`. Only the choice of a finals
    configuration (labelled "test-selected"); never the sweep objective, the §4 rule or the gate."""
    ok = [r for r in rows if not r.get("failed") and r.get("source") != "final" and TEST_MEAN in r]
    return max(ok, key=lambda r: r[TEST_MEAN]) if ok else None


def cmd_final(args: argparse.Namespace) -> None:
    """The selected trial (`--select val`: best val_mean1; `test`: best test_mean1, labelled test-selected) on
    `--seeds` (the extra seeds); seed 0 is the trial's own run. If the other selection already ran the same trial,
    its finals are recorded again under this label (run once)."""
    sweep = _load_sweep(args.out)
    rows = read_results(args.out)
    best = select_best(rows) if args.select == "val" else select_best_test(rows)
    if best is None:
        raise SystemExit("no successful trial")
    label = {"val": "val-selected", "test": "test-selected"}[args.select]
    done = [r for r in rows if r.get("source") == "final" and r.get("selected_trial") == best["trial_id"]
            and not r.get("failed")]
    if any(r.get("selection") == label for r in done):
        print(f"{label} finals of {best['trial_id']} already recorded"); return
    if done:  # same trial as the other selection: record it under this label too, no rerun
        record = dict(done[0]); record["selection"] = label; record["alias_of"] = done[0].get("selection")
        append_result(args.out / RESULTS_NAME, record)
        print(f"{label}: same trial as {done[0].get('selection')} ({best['trial_id']}); recorded once more"); return
    raw_base = sweep["raw_base"]
    params = best["params"]  # an imported (Stage 1) trial carries its configuration's own values
    record = run_trial(raw_base, params, cell=sweep["cell"], trial_id=f"final_{best['trial_id']}", out=args.out,
                       seeds=tuple(args.seeds), parallel=not args.sequential)
    record.update(source="final", selection=label, selected_trial=best["trial_id"],
                  selected_val_mean1=best[OBJECTIVE], selected_test_mean1=best[TEST_MEAN])
    for key in [k for k in record if k.startswith(("val_mean", "test_mean"))]:
        record.pop(key)
    merged = dict(best["per_seed"])
    merged.update(record.get("per_seed", {}))
    record["per_seed_all"] = merged
    n = len(merged)
    if not record["failed"]:
        record.update(trial_means(merged, n))
    append_result(args.out / RESULTS_NAME, record)
    print(json.dumps({k: v for k, v in record.items() if k != "config"}, default=str)[:2000])


# Card V4 §6 gate arms, applied to the val-selected configuration of the sweep.
GATE_VARIANTS: dict[str, dict[str, dict[str, Any]]] = {
    "full": {},
    "no_path_cells": {"model": {"arm": "no_path_cells"}},
    "S2": {"ablation": {"fact_maps_identity": True}},
    "endpoints": {"ablation": {"path_weight_input": "endpoints"}},
}


def cmd_gate(args: argparse.Namespace) -> None:
    """Card V4 §6 (Stage 1b §4.6): the val-selected trial's configuration with one gate variant on `--seeds`."""
    sweep = _load_sweep(args.out)
    best = select_best(read_results(args.out))
    if best is None:
        raise SystemExit("no successful trial")
    raw_base = copy.deepcopy(sweep["raw_base"])
    for section, values in GATE_VARIANTS[args.variant].items():
        raw_base.setdefault(section, {}).update(values)
    trial_id = f"gate_{args.variant}_{best['trial_id']}"
    record = run_trial(raw_base, best["params"], cell=sweep["cell"], trial_id=trial_id, out=args.out,
                       seeds=tuple(args.seeds), parallel=not args.sequential)
    record.update(source="gate", variant=args.variant, selected_trial=best["trial_id"])
    for key in [k for k in record if k.startswith(("val_mean", "test_mean"))]:
        record.pop(key)
    append_result(args.out / RESULTS_NAME, record)
    print(json.dumps({k: v for k, v in record.items() if k != "config"}, default=str)[:1500])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("create", "import", "agent", "final", "gate"):
        s = sub.add_parser(name)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--sequential", action="store_true", help="run the seeds one after another")
        if name == "create":
            s.add_argument("--config", type=Path, required=True)
            s.add_argument("--cell", choices=CELLS, required=True)
            s.add_argument("--arm", choices=sorted(ARMS), required=True)
            s.add_argument("--run_cap", type=int, default=RUN_CAP)
            s.add_argument("--wandb_project", default="h2snn_v4")
            s.add_argument("--wandb_entity", default="")
        if name == "import":
            s.add_argument("--runs", nargs=len(TRIAL_SEEDS), required=True,
                           help="run directories of the trial seeds (seed 0)")
            s.add_argument("--trial_id", required=True)
        if name == "agent":
            s.add_argument("--count", type=int, default=None)
            s.add_argument("--deadline", type=float, default=None,
                           help="epoch seconds when the task ends (h_rt): no trial starts that would end after it")
            s.add_argument("--est_trial_seconds", type=float, default=3600.0,
                           help="trial time used until the sweep has a recorded median")
        if name == "final":
            s.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
            s.add_argument("--select", choices=("val", "test"), default="val")
        if name == "gate":
            s.add_argument("--variant", choices=sorted(GATE_VARIANTS), required=True)
            s.add_argument("--seeds", type=int, nargs="+", required=True)
    args = p.parse_args(argv)
    {"create": cmd_create, "import": cmd_import, "agent": cmd_agent, "final": cmd_final,
     "gate": cmd_gate}[args.cmd](args)


if __name__ == "__main__":
    main()
