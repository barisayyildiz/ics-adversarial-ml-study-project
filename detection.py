"""Task 1 d/e: CUSUM / EWMA of sheet 2 in scenario 1 with the k folds, Task 2 c: runtime and memory.

The rows of the windows are put one after another. Per sensor, beta / alpha and theta are learned on the training
windows; the parameter with the fewest false alerts and tau come from the normal validation windows (sheet 2).
A test window is an attack when the fused score of one of its rows is above tau.
--synthetic train (e): the training windows are replaced by over-sampled ones (sheet 1 over-sampler, k=5).

usage: python toolbox.py -s s4-detection --method cusum|ewma [--synthetic none|train] [--year 2017] [--k 8]
"""
import argparse
import json
import os

import common
import sheet2_task2 as s2
import sheet3_task2_classify as s3c

OUT = "results/s4_experiments"


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=("cusum", "ewma"))
    ap.add_argument("--synthetic", default="none", choices=("none", "train"),
                    help="none: real training data (d), train: over-sampled training data (e)")
    ap.add_argument("--year", type=int, default=2017, choices=(2017, 2019))
    ap.add_argument("--k", type=int, default=8, help="number of folds of the cross-validation")
    ap.add_argument("--M", type=int, default=5, help="readings per window (sample)")
    ap.add_argument("--normal-windows", type=int, default=4000, help="normal windows used (spread over all normal data)")
    ap.add_argument("--oversample-k", type=int, default=5, help="neighbours of the over-sampler")
    ap.add_argument("--margin", type=float, default=0.1, help="theta = (1 + margin) * max training statistic")
    ap.add_argument("--hold", type=int, default=5, help="rows an alert stays active for the fusion")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    d, normal_folds, attack_folds, windows = common.load_folds(a.year, a.M, a.k, a.normal_windows)
    cols = d["cols"]
    out = f"{OUT}/{a.year}_M{a.M}_k{a.k}/{a.synthetic}/scenario1_raw_{a.method}"
    os.makedirs(out, exist_ok=True)

    all_y, all_pred, per_fold, resources = [], [], [], []
    with open(f"{out}/predictions.csv", "w") as f:
        f.write("fold,window,source,first_row,time,label,attack_type,prediction\n")
        for fold in range(a.k):
            train, val, test = common.split_val(normal_folds, attack_folds, 1, fold)
            val_normal = []
            for s in val:
                if s[2] == -1:
                    val_normal.append(s)

            # "features" = the input tables (and the over-sampling in e)
            start = common.measure_start()
            if a.synthetic == "train":
                syn = common.oversample_windows(windows, train, cols, a.oversample_k, seed=fold)
                train_table = common.windows_table(syn, list(syn), cols)
            else:
                train_table = common.windows_table(windows, train, cols)
            val_table = common.windows_table(windows, val_normal, cols)
            test_table = common.windows_table(windows, test, cols)
            resources.append({"fold": fold + 1, "phase": "features", **common.measure_stop(start)})

            start = common.measure_start()
            models = s2.learn(a.method, train_table, val_table, a.margin)
            weights = {}
            for m in models:
                weights[m["col"]] = 1.0 / (1.0 + m["val_fa"])
            tau = max(s2.combined_score(s2.detect(models, val_table), weights, a.hold, common.n_rows(val_table)))
            resources.append({"fold": fold + 1, "phase": "train", **common.measure_stop(start)})

            start = common.measure_start()
            score = s2.combined_score(s2.detect(models, test_table), weights, a.hold, common.n_rows(test_table))
            pred, y = [], []
            for i, s in enumerate(test):
                pred.append(int(max(score[i * a.M:(i + 1) * a.M]) > tau))
                y.append(int(s[2] >= 0))
            resources.append({"fold": fold + 1, "phase": "test", **common.measure_stop(start)})

            for i, ((src, first, t), p) in enumerate(zip(test, pred)):
                f.write(f"{fold + 1},{i},{src},{first + 1},{common.format_seconds(d[src + '_ts'][first])},"
                        f"{int(t >= 0)},{t},{p}\n")
            # chosen parameter (b or alpha) -> number of sensors
            grid = {}
            for m in models:
                grid[str(m["grid"])] = grid.get(str(m["grid"]), 0) + 1
            m = s3c.counts(y, pred)
            per_fold.append({"fold": fold + 1, "tau": tau, "params": grid, **m})
            print(f"fold {fold + 1}/{a.k}: tau {tau:.3f}  params {grid}  test {s3c.line(m)}")
            all_y += y
            all_pred += pred

    total = s3c.counts(all_y, all_pred)
    print(f"\n== {a.method} scenario 1, synthetic={a.synthetic}, {a.k} folds")
    print(f"all: {s3c.line(total)}")
    with open(f"{out}/metrics.json", "w") as f:
        json.dump({"scenario": 1, "clf": a.method, "features": "raw", "synthetic": a.synthetic,
                   "all": total, "folds": per_fold}, f, indent=1)
    common.write_rows(f"{out}/resources.csv", resources)
    print(f"results in {out}/")


if __name__ == "__main__":
    main()
