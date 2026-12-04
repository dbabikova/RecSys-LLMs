"""Lock stage-five choices on VAL and evaluate the chosen caps on DEV."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from classical_data import load_window
from report_classical import baseline_predictions, time_baseline
from run_classical import BASELINES, GRID, VAL_RESULTS, inputs, read_json, save, sha256, write_json
from stage5_caps import CAP_METHODS, evaluate
from stage5_segments import select_v2, stages
from validate_predictions import PROJECT


STAGE_GRID = PROJECT / "STAGE5_GRID.json"
RULES = PROJECT / "results/STAGE5_RULES.md"
LOCK = PROJECT / "results/stage5_val_lock.json"
DEV = PROJECT / "results/stage5_dev_evidence.json"
DIAGNOSTICS = PROJECT / "outputs/diagnostics"
COMPARE_TO = ("latest_buy_or_sell", "repeat_pop")


def stage2_choices():
    stage2 = read_json(VAL_RESULTS)
    if stage2["grid_sha256"] != sha256(GRID):
        raise ValueError("Stage-two VAL choices differ from the frozen grid")
    return stage2["selected"]


def cap_params(method, cap, selected):
    original = selected[method.removesuffix("_cap")]
    params = {"cap": cap, "half_life_days": original["half_life_days"]}
    if method == "repeat_ppr_cap":
        if original["base"] != selected["ppr"]:
            raise ValueError("Stage-two PPR selections disagree")
        params["base"] = original["base"]
    return params


def method_order(rows, tolerance):
    highest = max(row["ndcg_at_10"] for row in rows.values())
    shortlist = [method for method, row in rows.items() if highest - row["ndcg_at_10"] < tolerance]
    return sorted(shortlist, key=lambda name: (rows[name]["recommend_seconds"], -rows[name]["ndcg_at_10"], name))


def run_val(data, truth, source_dir, grid, prior):
    segments = stages("val", data, truth, source_dir, prior["ppr"])
    allowed, segment = select_v2(segments, grid["segment_min_val_nonempty"])
    if prior["repeat_pop"]["half_life_days"] != prior["repeat_ppr"]["half_life_days"]:
        raise ValueError("Frozen repeat decay differs between methods")

    out = PROJECT / "outputs/val"
    baseline = read_json(out / "baselines/metrics.json")["methods"]
    saved, _ = baseline_predictions(out / "baselines", data.users, set(data.assets))
    candidates = {
        method: {**baseline[method], **time_baseline(method, data, saved[method])}
        for method in BASELINES
    }
    for method, params in prior.items():
        candidates[method] = read_json(out / method / "metrics.json")
        if candidates[method]["params"] != params:
            raise ValueError(f"{method}: saved VAL output differs from the frozen configuration")
    trials, picked = {}, {}
    for method in CAP_METHODS:
        evaluated = [evaluate(method, cap_params(method, cap, prior), data, truth) for cap in grid["caps"]]
        trials[method] = [trial[0] for trial in evaluated]
        best = min(evaluated, key=lambda trial: (-trial[0]["ndcg_at_10"], trial[0]["params"]["cap"]))
        save("val", method, data, best)
        candidates[method] = best[0]
        picked[method] = best[0]["params"]
    shortlist = method_order(candidates, grid["method_ndcg_tolerance_exclusive"])
    write_json(LOCK, {
        "stage5_grid_sha256": sha256(STAGE_GRID), "rules_sha256": sha256(RULES),
        "stage2_selection_sha256": sha256(VAL_RESULTS),
        "segment": segment, "allowed_segments": allowed, "cap_trials": trials,
        "chosen_caps": picked, "candidates": candidates, "shortlist": shortlist,
        "team_method": shortlist[0],
    })
    print(f"VAL team method: {shortlist[0]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", choices=("val",))
    parser.add_argument("--starter", type=Path)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    protocol, starter, source_dir = inputs(args.starter, args.data_dir)
    grid, prior = read_json(STAGE_GRID), stage2_choices()
    with threadpool_limits(limits=1):
        data, truth = load_window(args.window, protocol["windows"][args.window], starter, source_dir)
        run_val(data, truth, source_dir, grid, prior)


if __name__ == "__main__":
    main()
