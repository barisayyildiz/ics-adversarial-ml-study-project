#!/usr/bin/env bash
# All experiments of sheet 4 for one year, then the plots.
#
# usage: ./run_all.sh [year]          (default 2017, logs in logs/)

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

YEAR="${1:-2017}"
PY="${PYTHON:-python}"
FEATURES="pca_beta0.895 vae_dense_relu"
mkdir -p logs

# features of every scenario and fold (Tasks 1, 3) + their runtime / memory (Task 2 c)
$PY toolbox.py -s s4-features --year "$YEAR" > "logs/features_$YEAR.log" 2>&1

# Task 1 a-c (none), Task 3 a-c (train), Task 3 d-f (test)
for synthetic in none train test; do
    for features in $FEATURES; do
        for clf in ocsvm elliptic lof; do
            echo "scenario 1  $synthetic  $features  $clf"
            $PY toolbox.py -s s4-classify --year "$YEAR" --scenario 1 --clf $clf --features $features --synthetic $synthetic
        done
        for scenario in 2 3; do
            for clf in svm rf knn; do
                echo "scenario $scenario  $synthetic  $features  $clf"
                $PY toolbox.py -s s4-classify --year "$YEAR" --scenario $scenario --clf $clf --features $features --synthetic $synthetic
            done
        done
    done
done > "logs/classify_$YEAR.log" 2>&1

# Task 1 d (none) and e (train)
for synthetic in none train; do
    for method in cusum ewma; do
        $PY toolbox.py -s s4-detection --year "$YEAR" --method $method --synthetic $synthetic
    done
done > "logs/detection_$YEAR.log" 2>&1

# plots of Tasks 1 and 3, Task 2 a-c
$PY toolbox.py -s s4-plots --year "$YEAR" | tee "logs/plots_$YEAR.log"
