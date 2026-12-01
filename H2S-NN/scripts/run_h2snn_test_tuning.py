"""Win-plan card BOT: W&B Bayesian search of H2S-NN on ACM, DBLP, IMDB NC with a TEST objective.

Author decision 2026-11-30 (explicit): this search selects configurations on the test score. It is a separate tuner;
`scripts/run_h2snn_wandb_tuning.py` (val-selected, the protocol tuner) is unchanged and only imported from.

One trial = one configuration, trained on seeds 0, 1, 2 (3 `scripts/train_h2snn.py` processes, in parallel on one GPU by
default). Inside each run early stopping and the best-epoch choice stay on validation exactly as in every other run. The
trial reports to the sweep `test_macro_f1_mean3` (the mean test Macro-F1 at the 3 val-selected epochs, maximised) and logs
`val_macro_f1_mean3` (the mean of the runs' val selection score: `val_smoothed_score` when checkpoint_smoothing > 1, the
score the epoch selection and the protocol tuner rank by) and the per-seed values. Every trial appends one JSON line to
`<out>/results_bot.jsonl` (config, per-seed val/test, both means, run seconds; failures as well).

Subcommands (all take --out, the cell directory):
  create  --config BASE.yaml --cell acm|dblp|imdb   writes <out>/sweep.json and creates the W&B sweep (method bayes)
  base                                               trial "base": the base configuration, outside the sweep (W&B
                                                     sweeps cannot enqueue a fixed point)
  agent   [--count N]                                one W&B sweep agent: trials back to back until the sweep's run_cap
  final   --select test-selected|val-selected --seeds 0 1 2 3 4   the selected trial's configuration on these seeds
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
from scripts.run_h2snn_wandb_tuning import (  # noqa: E402  (the card-23 ranges of the existing tuner, by import)
    SPACE_DROPOUT,
    SPACE_PACK_EMA_DECAY,
    SPACE_PACK_ENCODER_DROPOUT,
    SPACE_PACK_INPUT_DROPOUT,
    SPACE_WEIGHT_DECAY,
    load_raw_config,
)

OBJECTIVE = "test_macro_f1_mean3"
VAL_MEAN = "val_macro_f1_mean3"
TRIAL_SEEDS: tuple[int, ...] = (0, 1, 2)
RUN_CAP = 100
RESULTS_NAME = "results_bot.jsonl"
BRAKE_FAILURES = 6  # agents stop when a cell has this many failed sweep trials and no successful one
SELECTIONS = ("test-selected", "val-selected")

# Author-approved space (2026-11-30, amended the same day: d adds 16 and 32, lr from 1e-5).
SPACE_D = [16, 32, 64, 128, 192, 256, 384]
SPACE_WALKS = [2, 4, 8, 16, 32, 64]
SPACE_MAX_LENGTH = [2, 3, 4, 5, 6, 7]
SPACE_LR = {"distribution": "log_uniform_values", "min": 1e-5, "max": 6e-2}
# The author's "classifier_layers {1, 2}" read as 1 or 2 hidden blocks: the code's classifier_layers counts Linear
# layers and is >= 2 (2 = the current head with one hidden block, 3 = two hidden blocks); 1 is refused by the config.
SPACE_CLASSIFIER_LAYERS = [2, 3]
SPACE_SHEAF_CHANNELS = [1, 2, 4]
LABEL_INPUT_HOPS = {"acm": [0, 1], "dblp": [0, 2], "imdb": [0, 2]}

# sweep parameter name -> (config section or "" for top level, key, cast)
PARAM_PATHS: dict[str, tuple[str, str, type]] = {
    "d": ("model", "d", int),
    "wisp_walks_per_anchor": ("data", "wisp_walks_per_anchor", int),
    "wisp_max_length": ("data", "wisp_max_length", int),
    "lr": ("optim", "lr", float),
    "classifier_layers": ("model", "classifier_layers", int),
    "sheaf_channels": ("model", "sheaf_channels", int),
    "label_input_hops": ("data", "label_input_hops", int),
    "encoder_dropout": ("model", "encoder_dropout", float),
    "input_dropout": ("model", "input_dropout", float),
    "classifier_dropout": ("model", "classifier_dropout", float),
    "weight_decay": ("optim", "weight_decay", float),
    "ema_decay": ("optim", "ema_decay", float),
    # round 2 (IMDB, author 2026-12-01): card NCL's multi-label loss; posweight_power acts only with bce_posweight
    "multilabel_loss": ("optim", "multilabel_loss", str),
    "posweight_power": ("optim", "posweight_power", float),
}
SPACE_NCL = {"multilabel_loss": {"values": ["bce", "bce_posweight"]},
             "posweight_power": {"distribution": "uniform", "min": 0.25, "max": 1.0}}


def build_sweep_config(cell: str, name: str, ncl: bool = False) -> dict[str, Any]:
    if cell not in LABEL_INPUT_HOPS:
        raise ValueError(f"cell must be one of {sorted(LABEL_INPUT_HOPS)}, got {cell!r}")
    parameters = {
        "d": {"values": list(SPACE_D)},
        "wisp_walks_per_anchor": {"values": list(SPACE_WALKS)},
        "wisp_max_length": {"values": list(SPACE_MAX_LENGTH)},
        "lr": dict(SPACE_LR),
        "classifier_layers": {"values": list(SPACE_CLASSIFIER_LAYERS)},
        "sheaf_channels": {"values": list(SPACE_SHEAF_CHANNELS)},
        "label_input_hops": {"values": list(LABEL_INPUT_HOPS[cell])},
        "encoder_dropout": dict(SPACE_PACK_ENCODER_DROPOUT),
        "input_dropout": dict(SPACE_PACK_INPUT_DROPOUT),
        "classifier_dropout": dict(SPACE_DROPOUT),
        "weight_decay": {"values": list(SPACE_WEIGHT_DECAY["values"])},
        "ema_decay": {"values": list(SPACE_PACK_EMA_DECAY["values"])},
    }
    if ncl:  # round 2: the multi-label loss of card NCL (multi-label cells only)
        parameters.update(copy.deepcopy(SPACE_NCL))
    return {"name": name, "method": "bayes", "metric": {"name": OBJECTIVE, "goal": "maximize"},
            "run_cap": RUN_CAP, "parameters": parameters}


def apply_params(raw_base: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(params) - set(PARAM_PATHS))
    if unknown:
        raise ValueError(f"unknown BOT parameter(s): {unknown}")
    payload = copy.deepcopy(raw_base)
    for name, value in params.items():
        section, key, cast = PARAM_PATHS[name]
        payload.setdefault(section, {})[key] = cast(value)
    return payload


def base_params(raw_base: dict[str, Any]) -> dict[str, Any]:
    """The base configuration expressed in the sweep's parameters (its values, defaults where the YAML omits them)."""
    cfg = TrainConfig.from_dict(raw_base)
    out = {}
    for name, (section, key, cast) in PARAM_PATHS.items():
        out[name] = cast(getattr(getattr(cfg, section), key))
    return out


def seed_config(raw_trial: dict[str, Any], *, cell: str, trial_id: str, seed: int, out: Path) -> dict[str, Any]:
    raw = copy.deepcopy(raw_trial)
    raw["seed"] = int(seed)
    raw["use_wandb"] = False
    raw["exp_name"] = f"{cell}__{trial_id}__seed{seed}"
    raw["output_dir"] = str(out / "runs" / trial_id)
    TrainConfig.from_dict(raw)  # an invalid combination fails here, before any GPU work
    return raw


def read_run(exp_dir: Path) -> dict[str, float]:
    """The run's val-selected record: test Macro-F1 at the val-selected epoch, and its val selection score."""
    with (exp_dir / "best_test_metrics.json").open("r", encoding="utf-8") as handle:
        m = json.load(handle)
    val_sel = float(m.get("val_smoothed_score", m["val_macro_f1"]))
    return {"best_epoch": int(m.get("best_epoch", m.get("epoch", -1))), "val_macro_f1": val_sel,
            "val_macro_f1_raw": float(m["val_macro_f1"]), "test_macro_f1": float(m["test_macro_f1"])}


def trial_means(per_seed: dict[str, dict[str, float]]) -> dict[str, float]:
    runs = list(per_seed.values())
    return {OBJECTIVE: sum(r["test_macro_f1"] for r in runs) / len(runs),
            VAL_MEAN: sum(r["val_macro_f1"] for r in runs) / len(runs)}


def _launch(cfg_path: Path, log_path: Path, threads: int) -> subprocess.Popen:
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), WANDB_MODE="disabled")
    log = log_path.open("w", encoding="utf-8")
    return subprocess.Popen([sys.executable, str(PROJECT_ROOT / "scripts" / "train_h2snn.py"), "--config", str(cfg_path)],
                            cwd=str(PROJECT_ROOT), stdout=log, stderr=subprocess.STDOUT, env=env)


def run_trial(raw_base: dict[str, Any], params: dict[str, Any], *, cell: str, trial_id: str, out: Path,
              seeds: tuple[int, ...] = TRIAL_SEEDS, parallel: bool = True, launch=_launch) -> dict[str, Any]:
    """Train one configuration on `seeds`; returns the trial record (also on failure, with `failed` set)."""
    started = time.time()
    record: dict[str, Any] = {"cell": cell, "trial_id": trial_id, "params": dict(params), "seeds": list(seeds),
                              "failed": False}
    try:
        raw_trial = apply_params(raw_base, params)
        configs = {s: seed_config(raw_trial, cell=cell, trial_id=trial_id, seed=s, out=out) for s in seeds}
    except Exception as exc:  # invalid combination: recorded, no GPU work
        record.update(failed=True, error=f"invalid config: {type(exc).__name__}: {exc}"[:1000],
                      run_seconds=time.time() - started)
        return record
    record["config"] = raw_trial
    threads = max(1, (os.cpu_count() or 4) // max(1, len(seeds) if parallel else 1))
    runs: dict[int, tuple[subprocess.Popen, Path, float]] = {}
    seconds: dict[str, float] = {}
    errors: list[str] = []

    def _start(s: int) -> None:
        exp_dir = Path(configs[s]["output_dir"]) / configs[s]["exp_name"]
        exp_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = exp_dir / "bot_input_config.yaml"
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
        for ckpt in runs[s][1].rglob("*.pt"):  # keep disk small: 100 trials x 3 runs per cell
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
            pass  # a file system without flock: one O_APPEND write of one line
        os.write(fd, line)
    finally:
        os.close(fd)


def _load_sweep(out: Path) -> dict[str, Any]:
    with (out / "sweep.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def cmd_create(args: argparse.Namespace) -> None:
    out: Path = args.out
    if (out / "sweep.json").exists():
        raise SystemExit(f"{out / 'sweep.json'} exists; refusing to create a second sweep for this cell")
    raw_base = load_raw_config(args.config)
    TrainConfig.from_dict(raw_base)
    if args.ncl and args.cell != "imdb":
        raise SystemExit("--ncl: the multi-label loss exists on the multi-label cell (imdb) only")
    sweep_config = build_sweep_config(args.cell, f"bot_{args.cell}{'_ncl' if args.ncl else ''}_test-selected",
                                      ncl=args.ncl)
    import wandb  # type: ignore[import-not-found]

    sweep_id = wandb.sweep(sweep_config, project=args.wandb_project, entity=args.wandb_entity or None)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "sweep.json").open("w", encoding="utf-8") as handle:
        json.dump({"cell": args.cell, "sweep_id": sweep_id, "wandb_project": args.wandb_project,
                   "wandb_entity": args.wandb_entity, "base_config": str(args.config), "raw_base": raw_base,
                   "sweep_config": sweep_config, "selection": "test-selected (author 2026-11-30)",
                   "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, handle, indent=2)
    print(f"sweep {args.cell}: created, {len(sweep_config['parameters'])} parameters, run_cap {RUN_CAP}")


def cmd_base(args: argparse.Namespace) -> None:
    sweep = _load_sweep(args.out)
    if any(r.get("trial_id") == "base" and not r.get("failed") for r in read_results(args.out)):
        print("base trial already recorded"); return
    raw_base = sweep["raw_base"]
    record = run_trial(raw_base, base_params(raw_base), cell=sweep["cell"], trial_id="base", out=args.out,
                       parallel=not args.sequential)
    record["source"] = "base (outside the sweep)"
    append_result(args.out / RESULTS_NAME, record)
    print(json.dumps({k: record.get(k) for k in ("trial_id", "failed", OBJECTIVE, VAL_MEAN, "error")}))


def cmd_agent(args: argparse.Namespace) -> None:
    sweep = _load_sweep(args.out)
    import wandb  # type: ignore[import-not-found]

    def objective() -> None:
        rows = [r for r in read_results(args.out) if r.get("source") == "sweep"]
        if sum(bool(r.get("failed")) for r in rows) >= BRAKE_FAILURES and not any(not r.get("failed") for r in rows):
            # a systematic failure must not use up the sweep's run_cap: stop this agent before it takes a run
            print(f"brake: {BRAKE_FAILURES}+ failed sweep trials and no success in {args.out}; agent stops", flush=True)
            os._exit(3)
        with wandb.init(project=sweep["wandb_project"], tags=["bot", "test-selected"]) as run:
            params = dict(run.config)
            trial_id = f"t_{run.id}"
            record = run_trial(sweep["raw_base"], params, cell=sweep["cell"], trial_id=trial_id, out=args.out,
                               parallel=not args.sequential)
            record.update(source="sweep", wandb_run_id=run.id, host=os.uname().nodename,
                          job=os.environ.get("JOB_ID", ""), task=os.environ.get("SGE_TASK_ID", ""))
            append_result(args.out / RESULTS_NAME, record)
            if record["failed"]:  # no objective value: the Bayesian search ignores the run
                run.summary["failed"] = True
                run.summary["error"] = str(record.get("error", ""))[:500]
                print(f"trial {trial_id} failed: {str(record.get('error'))[:300]}", flush=True)
                return
            log = {OBJECTIVE: record[OBJECTIVE], VAL_MEAN: record[VAL_MEAN], "trial_seconds": record["trial_seconds"]}
            for key, r in record["per_seed"].items():
                log[f"{key}/test_macro_f1"] = r["test_macro_f1"]
                log[f"{key}/val_macro_f1"] = r["val_macro_f1"]
                log[f"{key}/best_epoch"] = r["best_epoch"]
            wandb.log(log)
            print(f"trial {trial_id}: test mean3 {record[OBJECTIVE]:.4f} val mean3 {record[VAL_MEAN]:.4f} "
                  f"({record['trial_seconds']:.0f} s)", flush=True)

    wandb.agent(sweep["sweep_id"], function=objective, count=args.count, project=sweep["wandb_project"],
                entity=sweep.get("wandb_entity") or None)


def read_results(out: Path) -> list[dict[str, Any]]:
    path = out / RESULTS_NAME
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def select_best(rows: list[dict[str, Any]], selection: str) -> dict[str, Any] | None:
    """`test-selected`: the trial with the highest test_macro_f1_mean3; `val-selected`: the highest val_macro_f1_mean3
    among the same trials (sweep trials and the base trial; trials of the 5-seed finals are not candidates)."""
    key = {"test-selected": OBJECTIVE, "val-selected": VAL_MEAN}[selection]
    ok = [r for r in rows if not r.get("failed") and r.get("source") != "final" and key in r]
    return max(ok, key=lambda r: r[key]) if ok else None


def cmd_final(args: argparse.Namespace) -> None:
    sweep = _load_sweep(args.out)
    best = select_best(read_results(args.out), args.select)
    if best is None:
        raise SystemExit("no successful trial")
    record = run_trial(sweep["raw_base"], best["params"], cell=sweep["cell"],
                       trial_id=f"final_{args.select}_{best['trial_id']}", out=args.out, seeds=tuple(args.seeds),
                       parallel=not args.sequential)
    record.update(source="final", selection=args.select, selected_trial=best["trial_id"])
    n = len(args.seeds)
    if not record["failed"]:
        record[f"test_macro_f1_mean{n}"] = record.pop(OBJECTIVE)
        record[f"val_macro_f1_mean{n}"] = record.pop(VAL_MEAN)
    append_result(args.out / RESULTS_NAME, record)
    print(json.dumps({k: v for k, v in record.items() if k not in ("config",)}, default=str)[:2000])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("create", "base", "agent", "final"):
        s = sub.add_parser(name)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--sequential", action="store_true", help="run the seeds one after another")
        if name == "create":
            s.add_argument("--config", type=Path, required=True)
            s.add_argument("--cell", choices=sorted(LABEL_INPUT_HOPS), required=True)
            s.add_argument("--wandb_project", default="h2snn_bot")
            s.add_argument("--wandb_entity", default="")
            s.add_argument("--ncl", action="store_true", help="round 2: add multilabel_loss and posweight_power")
        if name == "agent":
            s.add_argument("--count", type=int, default=None, help="trials for this agent (default: until run_cap)")
        if name == "final":
            s.add_argument("--select", choices=SELECTIONS, required=True)
            s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = p.parse_args(argv)
    {"create": cmd_create, "base": cmd_base, "agent": cmd_agent, "final": cmd_final}[args.cmd](args)


if __name__ == "__main__":
    main()
