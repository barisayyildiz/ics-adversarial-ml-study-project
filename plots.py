"""Plots and tables of Tasks 1 and 3 (precision / recall) and Task 2: a) feature importance, b) Venn diagrams of the
prediction errors, c) runtime and memory of feature generation, training and testing.

usage: python toolbox.py -s s4-plots [--year 2017] [--k 8] [--M 5]
"""
import argparse
import csv
import json
import os

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

import common
import sheet3_task2_classify as s3c
from wadi_types import Errors, Experiment, Groups

EXP = "results/s4_experiments"
FEATURES = "results/s4_features"
OUT = "results/s4_plots"
SETTINGS = {"none": "Task 1: real data",
            "train": "Task 3 a-c: over-sampled training data",
            "test": "Task 3 d-f: synthetic normal test data"}
PHASES = ("features", "train", "test")


def read_csv(path: str) -> list[dict[str, str]]:
    with open(path) as f:
        return list(csv.DictReader(f))


def experiments(root: str) -> list[Experiment]:
    """Every experiment folder -> [{setting, scenario, source, clf, path}]."""
    found: list[Experiment] = []
    for setting in SETTINGS:
        if not os.path.isdir(f"{root}/{setting}"):
            continue
        for name in sorted(os.listdir(f"{root}/{setting}")):
            path = f"{root}/{setting}/{name}"
            if not os.path.exists(f"{path}/metrics.json"):
                continue
            # scenario<s>_<source>_<clf>, the source can contain "_"
            source, clf = name[len("scenario1_"):].rsplit("_", 1)
            found.append({"setting": setting, "scenario": int(name[len("scenario")]), "source": source,
                          "clf": clf, "path": path})
    return found


def groups(exps: list[Experiment], keys: list[str]) -> Groups:
    """Experiments grouped by the values of keys -> {(values): [experiments]}."""
    out: Groups = {}
    for e in exps:
        key = []
        for k in keys:
            key.append(e[k])
        out.setdefault(tuple(key), []).append(e)
    return out


# =================================================== Tasks 1 and 3: precision / recall

def plot_scores(exps: list[Experiment], out: str):
    rows = []
    for e in exps:
        with open(f"{e['path']}/metrics.json") as f:
            m = json.load(f)
        e["metrics"] = m
        rows.append({"setting": e["setting"], "scenario": e["scenario"], "features": e["source"], "clf": e["clf"],
                     "precision": m["all"]["precision"], "recall": m["all"]["recall"], "f1": m["all"]["f1"],
                     "tp": m["all"]["tp"], "fp": m["all"]["fp"], "fn": m["all"]["fn"], "tn": m["all"]["tn"]})
        print(f"{e['setting']:5s} scenario {e['scenario']}  {e['source']:16s} {e['clf']:8s} {s3c.line(m['all'])}")
    common.write_rows(f"{out}/scores.csv", rows)

    for setting, by_setting in groups(exps, ["setting"]).items():
        scen = groups(by_setting, ["scenario"])
        fig, axes = plt.subplots(1, len(scen), figsize=(6 * len(scen), 4.5), squeeze=False)
        for ax, ((s,), es) in zip(axes[0], sorted(scen.items())):
            labels, prec, rec, prec_err, rec_err = [], [], [], [], []
            for e in es:
                labels.append(f"{e['source']}\n{e['clf']}")
                prec.append(e["metrics"]["all"]["precision"])
                rec.append(e["metrics"]["all"]["recall"])
                # spread over the folds
                p_folds, r_folds = [], []
                for m in e["metrics"]["folds"]:
                    p_folds.append(m["precision"])
                    r_folds.append(m["recall"])
                prec_err.append(std(p_folds))
                rec_err.append(std(r_folds))
            x = np.arange(len(labels))
            ax.bar(x - 0.2, prec, 0.4, yerr=prec_err, capsize=3, label="precision")
            ax.bar(x + 0.2, rec, 0.4, yerr=rec_err, capsize=3, label="recall")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
            ax.set_ylim(0, 1.05)
            ax.set_title(f"scenario {s}")
            ax.legend(fontsize=8)
        fig.suptitle(f"{SETTINGS[setting[0]]} (all folds, bars = std over folds)")
        save(fig, f"{out}/scores_{setting[0]}.png")


def std(values: list[float]) -> float:
    mean = sum(values) / len(values)
    var = 0.0
    for v in values:
        var += (v - mean) ** 2
    return (var / len(values)) ** 0.5


# =================================================== Task 2 a: feature importance

def plot_importance(exps: list[Experiment], out: str):
    """One figure per scenario and feature set, one panel per classifier, most important feature first."""
    for (s, source), es in groups(exps, ["scenario", "source"]).items():
        fig, axes = plt.subplots(1, len(es), figsize=(5 * len(es), 3.5), squeeze=False)
        for ax, e in zip(axes[0], es):
            rows = read_csv(f"{e['path']}/importance.csv")
            names, values = [], []
            for r in rows:
                names.append(r["feature"])
                values.append(float(r["importance"]))
            ax.bar(range(len(values)), values)
            ax.set_xticks(range(len(values)))
            ax.set_xticklabels(names, rotation=90, fontsize=7)
            ax.set_title(e["clf"])
            ax.set_ylabel("F1 drop (permutation)")
        fig.suptitle(f"feature importance, scenario {s}, {source}")
        save(fig, f"{out}/importance_scenario{s}_{source}.png")


# =================================================== Task 2 b: Venn diagrams

def errors(path: str) -> Errors:
    """Test windows a classifier got wrong -> {(fold, source, first_row)}."""
    wrong: Errors = set()
    for r in read_csv(f"{path}/predictions.csv"):
        if r["label"] != r["prediction"]:
            wrong.add((r["fold"], r["source"], r["first_row"]))
    return wrong


def venn(ax, sets: list[Errors], names: list[str]):
    """Venn diagram of 2 or 3 sets: circles + the number of elements of every region."""
    if len(sets) == 2:
        centres = [(-0.5, 0.0), (0.5, 0.0)]
        # region: (in set 0, in set 1) -> text position
        regions = {(1, 0): (-0.9, 0.0), (0, 1): (0.9, 0.0), (1, 1): (0.0, 0.0)}
    else:
        centres = [(-0.5, 0.35), (0.5, 0.35), (0.0, -0.5)]
        regions = {(1, 0, 0): (-0.95, 0.6), (0, 1, 0): (0.95, 0.6), (0, 0, 1): (0.0, -1.05),
                   (1, 1, 0): (0.0, 0.75), (1, 0, 1): (-0.6, -0.35), (0, 1, 1): (0.6, -0.35), (1, 1, 1): (0.0, 0.05)}
    colours = ["tab:blue", "tab:orange", "tab:green"]
    for i, (cx, cy) in enumerate(centres):
        ax.add_patch(Circle((cx, cy), 1.0, alpha=0.3, color=colours[i]))
        y = cy + 1.15                                   # name above the circle, below for the bottom one
        if cy < 0:
            y = cy - 1.3
        ax.text(cx * 1.6, y, f"{names[i]} ({len(sets[i])})", ha="center", fontsize=9)
    every: Errors = set()
    for s in sets:
        every |= s
    for member, (x, y) in regions.items():
        n = 0
        for e in every:
            inside = []
            for s in sets:
                inside.append(int(e in s))
            if tuple(inside) == member:
                n += 1
        ax.text(x, y, str(n), ha="center", va="center", fontsize=10)
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_venn(exps: list[Experiment], out: str):
    """Task 1 items: every scenario and feature set (and the statistical methods of d and e)."""
    for (setting, s, source), es in groups(exps, ["setting", "scenario", "source"]).items():
        if setting != "none" and source != "raw":
            continue
        if len(es) not in (2, 3):
            continue
        sets: list[Errors] = []
        names: list[str] = []
        for e in es:
            sets.append(errors(e["path"]))
            names.append(e["clf"])
        fig, ax = plt.subplots(figsize=(5.5, 5))
        venn(ax, sets, names)
        ax.set_title(f"prediction errors, scenario {s}, {source}, {SETTINGS[setting]}", fontsize=9)
        save(fig, f"{out}/venn_{setting}_scenario{s}_{source}.png")


# =================================================== Task 2 c: runtime and memory

def plot_resources(exps: list[Experiment], root_features: str, out: str):
    """Collects all measurements of Task 1 in one CSV and plots the mean per phase."""
    rows = []
    for e in exps:
        if e["setting"] != "none" and e["source"] != "raw":
            continue
        if e["source"] != "raw":
            # the features of a fold are shared by all classifiers of that scenario
            path = f"{root_features}/scenario{e['scenario']}/resources.csv"
            for r in read_csv(path):
                if r["source"] == e["source"]:
                    rows.append({"setting": e["setting"], "scenario": e["scenario"], "features": e["source"],
                                 "clf": e["clf"], "fold": r["fold"], "phase": r["phase"],
                                 "seconds": float(r["seconds"]), "mb": float(r["mb"])})
        for r in read_csv(f"{e['path']}/resources.csv"):
            rows.append({"setting": e["setting"], "scenario": e["scenario"], "features": e["source"],
                         "clf": e["clf"], "fold": r["fold"], "phase": r["phase"],
                         "seconds": float(r["seconds"]), "mb": float(r["mb"])})
    if not rows:
        return
    common.write_rows(f"{out}/resources.csv", rows)

    # mean over the folds per experiment and phase
    mean = {}
    for r in rows:
        key = (r["setting"], r["scenario"], r["features"], r["clf"])
        mean.setdefault(key, {})
        for unit in ("seconds", "mb"):
            mean[key].setdefault((r["phase"], unit), []).append(r[unit])
    keys = sorted(mean)
    labels = []
    for setting, s, source, clf in keys:
        labels.append(f"s{s} {source} {clf}" + (" (e)" if setting == "train" else ""))

    for unit, title in (("seconds", "runtime per fold [s]"), ("mb", "peak memory per fold [MB]")):
        fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(keys)), 5))
        x = np.arange(len(keys))
        for p, phase in enumerate(PHASES):
            values = []
            for key in keys:
                v = mean[key].get((phase, unit), [0.0])
                values.append(sum(v) / len(v))
            ax.bar(x + (p - 1) * 0.27, values, 0.27, label=phase)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=70, ha="right", fontsize=7)
        if unit == "seconds":
            ax.set_yscale("log")
        ax.set_ylabel(title)
        ax.legend()
        ax.set_title(f"Task 2 c: {title}, mean over the folds")
        save(fig, f"{out}/resources_{unit}.png")


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"wrote {path}")


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2017, choices=(2017, 2019))
    ap.add_argument("--k", type=int, default=8, help="number of folds (as used for the experiments)")
    ap.add_argument("--M", type=int, default=5, help="readings per window (as used for the experiments)")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    name = f"{a.year}_M{a.M}_k{a.k}"
    exps = experiments(f"{EXP}/{name}")
    if not exps:
        raise SystemExit(f"no experiments in {EXP}/{name}, run s4-classify / s4-detection first")
    out = f"{OUT}/{name}"
    os.makedirs(out, exist_ok=True)

    plot_scores(exps, out)
    ml_task1 = []
    for e in exps:
        if e["setting"] == "none" and e["source"] != "raw":
            ml_task1.append(e)
    plot_importance(ml_task1, out)
    plot_venn(exps, out)
    plot_resources(exps, f"{FEATURES}/{name}", out)
    print(f"results in {out}/")


if __name__ == "__main__":
    main()
