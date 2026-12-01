# Study Project – Part III: Feature Generation & Detection Methods (WADI)

## Setup

```
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
./decompress.sh
```

### Helpers

```
cat > ~/.nanorc << 'EOF'
set tabsize 4
set tabstospaces
bind M-m comment main
EOF

python -m pydoc -b

setxkbmap tr
gsettings set org.gnome.desktop.input-sources sources "[('xkb', 'tr'), ('xkb', 'de')]"
```

## Toolbox – `python toolbox.py -h | -s <mode> [parameters]`

| mode | content | file |
|---|---|---|
| `s1-statistics` | sheet 1, task 1 | `sheet1/T1.py` |
| `s1-similarity` | sheet 1, task 2 | `sheet1/T2.py` |
| `s1-oversampling` | sheet 1, task 3 | `sheet1/T3.py` |
| `s2-statistics` | sheet 2, task 1 | `sheet2_task1.py` |
| `s2-detection` | sheet 2, task 2 | `sheet2_task2.py` |
| `s2-vae` | sheet 2, task 3 | `sheet2_task3.py` |
| `s3-pca` | sheet 3, task 1 | `task1.py` |
| `s3-features` | sheet 3, task 2 b | `task2_features.py` |
| `s3-classify` | sheet 3, task 2 c/d | `task2_classify.py` |

Results are written to `results/`: [sheet 3 results](https://www.b-tu.de/owncloud/s/jm3LH2K9EFR8W9F).

## Folds (`common.py`)

* Normal and attack file are merged and min-max normalised together.
* A sample is a window of `--M` (5) readings, windows don't overlap. Attack type = one attack block (14 per year).
* Folds are contiguous in time. Every attack block is cut into k chunks, so no window is in two folds,
  and every attack type has the same number of windows per fold.
* Iteration f: test = fold f of the normal data and of all attack types; train = the other folds.

| scenario | attack types in training | classifiers |
|---|---|---|
| 1 | none | `ocsvm`, `elliptic`, `lof` |
| 2 | half (f, …, f+6 mod 14) | `svm`, `rf`, `knn` |
| 3 | one (f mod 14) | `svm`, `rf`, `knn` |

## Task 1 – `-s s3-pca [--year 2017] [--beta 0.998 0.895 0.879] [--components K]`

Plain Python covariance, Jacobi eigen decomposition and projection; train = normal file, test = attack file.
Output `results/s3_pca/<year>/`. The covariance is cached in `data/cache/cov_<year>.pkl`.

## Task 2 b – `-s s3-features [--models dense_relu lstm_tanh] [--epochs 50] [--k 8]`

Sheet 2 VAE per scenario and fold (recon decoder in scenario 1, classify in 2 and 3), features = encoder mean.
Output `results/s3_features/<year>_M<M>_k<k>/scenario<s>/vae_<model>/fold<f>_{train,test}.csv`.

## Task 2 c/d – `-s s3-classify --scenario 1|2|3 --clf <clf> --features <source>`

Prints `ATTACK` / `no attack` per test window and the metrics per fold.
Output `results/s3_classify/<year>_M<M>_k<k>/scenario<s>_<source>_<clf>/`.
