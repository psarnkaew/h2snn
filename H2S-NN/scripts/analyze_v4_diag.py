"""Card V4-diag Phase 1, diagnostics A and C: paired analysis (analysis only; nothing adopted).

Pairs each diag run <diag>/experiments/<cell>__diag_<variant>__seed<s>/best_test_metrics.json with T-control's
val-selected 5-seed finals (<tcontrol>/<cell>/results_v4.jsonl: source=final, selection=val-selected,
per_seed_all.seed0..4; seed 0 = the trial run). Points x100. Validation is the reading metric; test is reported.

    python scripts/analyze_v4_diag.py --diag <V4/diag> --tcontrol <V4/tune4/T-control>

Pure Python (json only).
"""
import argparse
import json
import math
from pathlib import Path

CELLS = {  # cell -> (val key, test key)
    "acm": ("val_smoothed_score", "test_macro_f1"),
    "dblp": ("val_smoothed_score", "test_macro_f1"),
    "imdb": ("val_smoothed_score", "test_macro_f1"),
    "imdb_ma": ("val_auroc", "test_random_auroc"),
}
VARIANTS = ("no_path_cells", "S2", "h0only", "lowtau")
SEEDS = range(5)
TIE = 1.0  # points


def control(tc_dir, cell):
    recs = [json.loads(l) for l in open(Path(tc_dir) / cell / "results_v4.jsonl") if l.strip()]
    recs = [r for r in recs if r.get("source") == "final" and r.get("selection") == "val-selected"]
    if len(recs) != 1:
        raise SystemExit(f"{cell}: expected 1 val-selected final record, found {len(recs)}")
    r = recs[0]
    out = {}
    for s in SEEDS:
        p = r["per_seed_all"].get(f"seed{s}")
        out[s] = (100 * p["val"], 100 * p["test"]) if p else None
    return r["selected_trial"], out


def diag_run(diag_dir, cell, variant, s):
    f = Path(diag_dir) / "experiments" / f"{cell}__diag_{variant}__seed{s}" / "best_test_metrics.json"
    if not f.exists():
        return None, "missing"
    m = json.load(open(f))
    vk, tk = CELLS[cell]
    v, t = m.get(vk), m.get(tk)
    if v is None or t is None or not (math.isfinite(v) and math.isfinite(t)):
        return None, "failed"
    return (100 * v, 100 * t, m.get("best_epoch")), None


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", required=True)
    ap.add_argument("--tcontrol", required=True)
    a = ap.parse_args()
    sel = Path(a.diag) / "tcontrol_val_selected.json"
    chosen = json.load(open(sel)) if sel.exists() else {}
    summary = {}
    print("# V4-diag Phase 1: diagnostics A and C, paired with T-control val-selected 5-seed finals")
    print("Points x100. d = diag - control, paired by seed. Val selects/reads; test reported. "
          f"Tie = |d val| <= {TIE} and |d test| <= {TIE}.\n")
    for cell, (vk, tk) in CELLS.items():
        trial, ctl = control(a.tcontrol, cell)
        if chosen and chosen.get(cell, {}).get("trial") != trial:
            raise SystemExit(f"{cell}: diag configs built from {chosen[cell]['trial']}, final record is {trial}")
        cv = [ctl[s][0] for s in SEEDS if ctl[s]]
        ct = [ctl[s][1] for s in SEEDS if ctl[s]]
        print(f"## {cell} (val = {vk}, test = {tk}; T-control trial {trial})")
        print(f"T-control 5-seed: val {mean(cv):.2f}  test {mean(ct):.2f}  "
              f"per-seed test {' '.join(f'{x:.2f}' for x in ct)}\n")
        print("| variant | val | test | d val | d test | per-seed d test (s0..s4) | best_epoch (s0..s4) | fail/missing |")
        print("|---|---|---|---|---|---|---|---|")
        for v in VARIANTS:
            dv, dt, vv, tt, per, ep, bad = [], [], [], [], [], [], []
            for s in SEEDS:
                r, err = diag_run(a.diag, cell, v, s)
                if err or ctl[s] is None:
                    bad.append(f"s{s} {err or 'no control'}")
                    per.append("NA"); ep.append("NA")
                    continue
                vv.append(r[0]); tt.append(r[1])
                dv.append(r[0] - ctl[s][0]); dt.append(r[1] - ctl[s][1])
                per.append(f"{dt[-1]:+.2f}"); ep.append(str(r[2]))
            md_v, md_t = mean(dv), mean(dt)
            summary[(cell, v)] = (md_v, md_t)
            print(f"| {v} | {mean(vv):.2f} | {mean(tt):.2f} | {md_v:+.2f} | {md_t:+.2f} | {' '.join(per)} | "
                  f"{' '.join(ep)} | {len(bad)}{' (' + ', '.join(bad) + ')' if bad else ''} |")
        print()
    print("## Reading rule (card V4-diag Phase 1 item 5)")
    print("(i)/(ii) = h0only / lowtau: fires if 5-seed val d > +1.0 on imdb or imdb_ma.")
    for v in ("h0only", "lowtau"):
        hits = [c for c in ("imdb", "imdb_ma") if summary[(c, v)][0] > TIE]
        print(f"- {v}: d val imdb {summary[('imdb', v)][0]:+.2f}, imdb_ma {summary[('imdb_ma', v)][0]:+.2f} -> "
              f"{'FIRES on ' + ', '.join(hits) if hits else 'does not fire'}")
    print("no_path_cells / S2: fires if tie-or-beat on >= 3 of 4 cells.")
    for v in ("no_path_cells", "S2"):
        for name, ok in (("val only (d val >= -1.0)", lambda dv, dt: dv >= -TIE),
                         ("val and test (d val >= -1.0 and d test >= -1.0)", lambda dv, dt: dv >= -TIE and dt >= -TIE)):
            cells = [c for c in CELLS if ok(*summary[(c, v)])]
            print(f"- {v}, {name}: {len(cells)}/4 ({', '.join(cells) or '-'}) -> "
                  f"{'FIRES' if len(cells) >= 3 else 'does not fire'}")


if __name__ == "__main__":
    main()
