"""WADI toolbox, sheets 1 to 4.

usage: python toolbox.py -s <mode> [parameters]
       python toolbox.py -s <mode> -h
"""
import importlib
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# mode: (description, module with parser() and main(argv), or a sheet 1 script ending in .py)
MODES = {
    "s1-statistics": ("sheet 1 task 1: K-S statistic, system states", "sheet1/T1.py"),
    "s1-similarity": ("sheet 1 task 2: Spearman distance", "sheet1/T2.py"),
    "s1-oversampling": ("sheet 1 task 3: k-NN over-sampling", "sheet1/T3.py"),
    "s2-statistics": ("sheet 2 task 1: statistics", "sheet2_task1"),
    "s2-detection": ("sheet 2 task 2: CUSUM / EWMA", "sheet2_task2"),
    "s2-vae": ("sheet 2 task 3: VAE", "sheet2_task3"),
    "s3-pca": ("sheet 3 task 1: PCA", "sheet3_task1"),
    "s3-features": ("sheet 3 task 2: VAE features", "sheet3_task2_features"),
    "s3-classify": ("sheet 3 task 2: classifiers", "sheet3_task2_classify"),
    "s4-features": ("sheet 4 tasks 1/3: PCA + VAE features per fold", "features"),
    "s4-classify": ("sheet 4 tasks 1 a-c, 3: classifiers", "classify"),
    "s4-detection": ("sheet 4 task 1 d/e: CUSUM / EWMA", "detection"),
    "s4-plots": ("sheet 4 task 2 + plots of tasks 1/3", "plots"),
}


def usage():
    print(__doc__)
    print("modes:")
    for mode, (text, _) in MODES.items():
        print(f"  {mode:16s} {text}")
    for mode, (text, target) in MODES.items():
        print(f"\n-s {mode}: {text}")
        if target.endswith(".py"):
            print("  no parameters")
            continue
        ap = importlib.import_module(target).parser()
        ap.prog = f"toolbox.py -s {mode}"
        print(ap.format_help())


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        usage()
        return
    if argv[0] != "-s" or len(argv) < 2 or argv[1] not in MODES:
        print(f"usage: python toolbox.py -s <mode> [parameters], modes: {', '.join(MODES)}")
        sys.exit(2)
    mode, rest = argv[1], argv[2:]
    target = MODES[mode][1]
    os.chdir(HERE)
    if target.endswith(".py"):
        if rest:
            print(f"{mode} has no parameters, ignoring them")
        runpy.run_path(target, run_name="__main__")
        return
    module = importlib.import_module(target)
    module.main(rest)


if __name__ == "__main__":
    main()
