"""Tasks 1 a-c and 3: classifiers of sheet 3 with a grid search on the validation fold, precision and recall per
fold, predictions, permutation feature importance (Task 2 a), runtime and memory of training / testing (Task 2 c).

--synthetic none: Task 1, train: Task 3 a-c (over-sampled training data), test: Task 3 d-f (synthetic normal test data)

usage: python toolbox.py -s s4-classify --scenario 1|2|3 --clf ocsvm|elliptic|lof|svm|rf|knn
                         --features pca_beta0.895|vae_dense_relu [--synthetic none|train|test] [--year 2017]
"""
import argparse
import itertools
import json
import os
import random

import numpy as np

import common
import sheet3_task2_classify as s3c
from wadi_types import Params

FEATURES = "results/s4_features"
OUT = "results/s4_experiments"
GRID = {
    "ocsvm": {"nu": [0.01, 0.05, 0.1, 0.2], "gamma": ["scale", 0.01, 0.1, 1.0]},
    "elliptic": {"contamination": [0.01, 0.02, 0.05, 0.1, 0.2]},
    "lof": {"n_neighbors": [5, 20, 50], "contamination": [0.01, 0.05, 0.1, 0.2]},
    "svm": {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1.0]},
    "rf": {"n_estimators": [50, 100, 200], "max_depth": [None, 5, 10]},
    "knn": {"n_neighbors": [1, 3, 5, 11, 21], "weights": ["uniform", "distance"]},
}
# feature file used for training / testing in each setting
TRAIN = {"none": "train", "train": "train_syn", "test": "train"}
TEST = {"none": "test", "train": "test", "test": "test_syn"}


def fit(clf: str, params: Params, x: list[list[float]], y: list[int]):
    """Pipeline of sheet 3 with params; one-class models only see the normal samples."""
    model = s3c.make(clf)
    model.steps[-1][1].set_params(**params)
    if clf in s3c.ONE_CLASS:
        normal = []
        for xi, yi in zip(x, y):
            if yi == 0:
                normal.append(xi)
        model.fit(np.array(normal))
    else:
        model.fit(np.array(x), np.array(y))
    return model


def search(clf: str, x: list[list[float]], y: list[int], x_val: list[list[float]],
           y_val: list[int]) -> tuple[Params, float]:
    """Grid search -> (params, f1) with the best F1 on the validation fold."""
    names = list(GRID[clf])
    best = None
    for values in itertools.product(*GRID[clf].values()):
        params = dict(zip(names, values))
        f1 = s3c.counts(y_val, s3c.predict(fit(clf, params, x, y), clf, x_val))["f1"]
        if best is None or f1 > best[1]:
            best = (params, f1)
    return best


def importance(model, clf: str, x: list[list[float]], y: list[int], seed: int) -> list[float]:
    """Permutation importance: F1 drop when the values of one feature are shuffled."""
    rnd = random.Random(seed)
    base = s3c.counts(y, s3c.predict(model, clf, x))["f1"]
    drops = []
    for j in range(len(x[0])):
        column = []
        for row in x:
            column.append(row[j])
        rnd.shuffle(column)
        x_perm = []
        for row, v in zip(x, column):
            row = list(row)
            row[j] = v
            x_perm.append(row)
        drops.append(base - s3c.counts(y, s3c.predict(model, clf, x_perm))["f1"])
    return drops


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", type=int, required=True, choices=(1, 2, 3),
                    help="1: no attacks in training, 2: half of the attack types, 3: one attack type")
    ap.add_argument("--clf", required=True, choices=s3c.ONE_CLASS + s3c.BINARY,
                    help="one-class (scenario 1): ocsvm, elliptic, lof; binary (scenarios 2, 3): svm, rf, knn")
    ap.add_argument("--features", required=True, help="feature folder of s4-features, e.g. pca_beta0.895, vae_dense_relu")
    ap.add_argument("--synthetic", default="none", choices=("none", "train", "test"),
                    help="none: real data, train: over-sampled training data, test: synthetic normal test data")
    ap.add_argument("--year", type=int, default=2017, choices=(2017, 2019))
    ap.add_argument("--k", type=int, default=8, help="number of folds (as used for the features)")
    ap.add_argument("--M", type=int, default=5, help="readings per window (as used for the features)")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.clf not in s3c.VALID[a.scenario]:
        raise SystemExit(f"{a.clf} does not fit scenario {a.scenario}: scenario 1 -> {', '.join(s3c.ONE_CLASS)}; "
                         f"scenarios 2, 3 -> {', '.join(s3c.BINARY)}")
    src = common.features_dir(FEATURES, a.year, a.M, a.k, a.scenario, a.features)
    if not os.path.exists(f"{src}/fold1_train.csv"):
        raise SystemExit(f"{src} missing, run  python toolbox.py -s s4-features  first")

    out = f"{OUT}/{a.year}_M{a.M}_k{a.k}/{a.synthetic}/scenario{a.scenario}_{a.features}_{a.clf}"
    os.makedirs(out, exist_ok=True)
    all_y, all_pred, per_fold, resources = [], [], [], []
    imp = []
    with open(f"{out}/predictions.csv", "w") as f:
        f.write("fold,window,source,first_row,time,label,attack_type,prediction\n")
        for fold in range(1, a.k + 1):
            _, x_train, y_train = common.read_features(f"{src}/fold{fold}_{TRAIN[a.synthetic]}.csv")
            _, x_val, y_val = common.read_features(f"{src}/fold{fold}_val.csv")
            info, x_test, y_test = common.read_features(f"{src}/fold{fold}_{TEST[a.synthetic]}.csv")

            start = common.measure_start()
            params, val_f1 = search(a.clf, x_train, y_train, x_val, y_val)
            model = fit(a.clf, params, x_train, y_train)
            resources.append({"fold": fold, "phase": "train", **common.measure_stop(start)})
            start = common.measure_start()
            pred = s3c.predict(model, a.clf, x_test)
            resources.append({"fold": fold, "phase": "test", **common.measure_stop(start)})

            for i, p in zip(info, pred):
                f.write(f"{fold},{i['window']},{i['source']},{i['first_row']},{i['time']},"
                        f"{int(i['attack_type']) >= 0:d},{i['attack_type']},{p}\n")
            m = s3c.counts(y_test, pred)
            per_fold.append({"fold": fold, "params": params, "val_f1": val_f1, **m})
            print(f"fold {fold}/{a.k}: train {len(y_train)} ({sum(y_train)} attack)  params {params}  "
                  f"val f1 {val_f1:.3f}  test {s3c.line(m)}")
            all_y += y_test
            all_pred += pred

            drops = importance(model, a.clf, x_test, y_test, fold)
            while len(imp) < len(drops):         # with PCA, K can change from fold to fold
                imp.append(0.0)
            for j, v in enumerate(drops):
                imp[j] += v / a.k

    total = s3c.counts(all_y, all_pred)
    print(f"\n== {a.clf} on {a.features}, scenario {a.scenario}, synthetic={a.synthetic}, {a.k} folds")
    print(f"all: {s3c.line(total)}")
    with open(f"{out}/metrics.json", "w") as f:
        json.dump({"scenario": a.scenario, "clf": a.clf, "features": a.features, "synthetic": a.synthetic,
                   "all": total, "folds": per_fold}, f, indent=1)
    rank = sorted(range(len(imp)), key=lambda j: imp[j], reverse=True)
    rows = []
    for j in rank:
        rows.append({"feature": f"f{j}", "importance": imp[j]})
    common.write_rows(f"{out}/importance.csv", rows)
    common.write_rows(f"{out}/resources.csv", resources)
    print(f"results in {out}/")


if __name__ == "__main__":
    main()
