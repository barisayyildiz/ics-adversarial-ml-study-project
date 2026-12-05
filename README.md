# Study Project – Part IV: Comparison of Detection Methods (WADI)

## Setup

```
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
./decompress.sh
./run_all.sh 2017          # every experiment + plots, logs in logs/
```

## Toolbox – `python toolbox.py -h | -s <mode> [parameters]`

Modes of sheets 1–3 as before (`s1-*`, `s2-*`, `s3-*`), new:

| mode | content | file |
|---|---|---|
| `s4-features` | tasks 1/3: PCA + VAE features per scenario and fold, task 2 c (feature generation) | `features.py` |
| `s4-classify` | tasks 1 a–c, 3 a–f: classifiers, task 2 a (importance), 2 c (train/test) | `classify.py` |
| `s4-detection` | task 1 d/e: CUSUM / EWMA | `detection.py` |
| `s4-plots` | plots of tasks 1/3, task 2 a–c | `plots.py` |

## Folds (`common.split_val`)

Folds of sheet 3 (k = 8, windows of M = 5 readings). Iteration f: test = fold f, validation = fold f+1, train = the other 6 folds.
Hyper-parameters are chosen by the F1 on the validation fold, the final model is fitted on the train folds.

| scenario | attack types in training | validation attacks | classifiers |
|---|---|---|---|
| 1 | none | all types (only for the parameter search) | `ocsvm`, `elliptic`, `lof`, `cusum`, `ewma` |
| 2 | half | the training types | `svm`, `rf`, `knn` |
| 3 | one | the training type | `svm`, `rf`, `knn` |

## Features – `-s s4-features [--beta 0.895] [--vae dense_relu] [--epochs 50]`

PCA (sheet 3, covariance + Jacobi on all rows of the training windows of the fold, window = mean of its projected rows)
and VAE (sheet 3, encoder mean, recon decoder in scenario 1, classify in 2 and 3), both fitted on the real training windows.
Per fold: `fold<f>_{train,val,test,train_syn,test_syn}.csv` in `results/s4_features/<year>_M5_k8/scenario<s>/<source>/`.

* `train_syn`: one over-sampled window per training window (sheet 1 over-sampler, k = 5 Manhattan neighbours of the
  same attack type, sensors interpolated, actuators copied), replaces the real training data.
* `test_syn`: the normal test windows replaced by over-sampled ones (k = 5 neighbours among the normal test windows).

## Experiments – `-s s4-classify --scenario s --clf c --features f --synthetic none|train|test`, `-s s4-detection --method cusum|ewma --synthetic none|train`

| `--synthetic` | sheet item |
|---|---|
| `none` | task 1 a–c (classify), d (detection) |
| `train` | task 3 a–c (classify), task 1 e (detection) |
| `test` | task 3 d–f (classify) |

CUSUM / EWMA: rows of the windows one after another, parameters per sensor and τ as in sheet 2 on the normal
validation windows; a test window is an attack when one of its rows is above τ.

Output `results/s4_experiments/<year>_M5_k8/<synthetic>/scenario<s>_<features>_<clf>/`: `predictions.csv` (every
fold and test window), `metrics.json` (chosen parameters, precision / recall per fold and overall),
`importance.csv` (permutation importance: F1 drop on the test fold, mean over the folds), `resources.csv`.

## Plots – `-s s4-plots`

`results/s4_plots/<year>_M5_k8/`: `scores_*.png` + `scores.csv` (precision / recall), `importance_*.png` (task 2 a),
`venn_*.png` (task 2 b, errors of the classifiers per scenario and feature set), `resources_*.png` + `resources.csv`
(task 2 c, runtime and peak memory growth of the process per phase, Linux `/proc/self`).
