"""Tasks 1/3: PCA and VAE features of every scenario and fold, Task 2 c: their runtime and memory.

Per fold: train / val / test windows (common.split_val), train_syn = over-sampled training windows,
test_syn = test windows with the normal ones replaced by over-sampled ones (sheet 1 over-sampler, k=5).
PCA and VAE are fitted on the real training windows of the fold.

usage: python toolbox.py -s s4-features [--year 2017] [--scenario 1 2 3] [--k 8] [--beta 0.895] [--vae dense_relu]
"""
import argparse
import os

import common
from wadi_types import PcaFit, Sample, Windows
import sheet3_task1 as pca
import sheet3_task2_features as s3f

OUT = "results/s4_features"


def fit_pca(windows: Windows, samples: list[Sample], cols: list[str], beta: float) -> PcaFit:
    """PCA of sheet 3 on all rows of the windows -> (mean, eigenvectors, K)."""
    mean, cov = pca.covariance(common.windows_table(windows, samples, cols))
    values, vectors = pca.jacobi_eigen(cov)
    K = pca.n_components(values, beta)
    return mean, vectors, K


def pca_features(windows: Windows, samples: list[Sample], cols: list[str], fitted: PcaFit) -> list[list[float]]:
    """Every row projected on the first K eigenvectors, then the mean over the M rows of the window."""
    mean, vectors, K = fitted
    rows = pca.project(common.windows_table(windows, samples, cols), mean, vectors, K)
    feats = []
    for i, s in enumerate(samples):
        M = len(windows[s])
        x = [0.0] * K
        for row in rows[i * M:(i + 1) * M]:
            for j in range(K):
                x[j] += row[j] / M
        feats.append(x)
    return feats


def vae_features(windows: Windows, samples: list[Sample], model) -> list[list[float]]:
    """Encoder mean of the VAE (sheet 3)."""
    x, _ = s3f.to_tensors(windows, samples)
    return s3f.encode(model, x)


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2017, choices=(2017, 2019))
    ap.add_argument("--scenario", type=int, nargs="+", default=[1, 2, 3], choices=(1, 2, 3))
    ap.add_argument("--k", type=int, default=8, help="number of folds of the cross-validation")
    ap.add_argument("--M", type=int, default=5, help="readings per window (sample)")
    ap.add_argument("--normal-windows", type=int, default=4000, help="normal windows used (spread over all normal data)")
    ap.add_argument("--oversample-k", type=int, default=5, help="neighbours of the over-sampler")
    ap.add_argument("--beta", type=float, default=0.895, help="PCA: K = smallest dimension with explained variance > beta")
    ap.add_argument("--vae", default="dense_relu", help="VAE as layer_activation, e.g. dense_relu, lstm_tanh")
    ap.add_argument("--features", type=int, default=8, help="VAE: number of features after encoding")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--hidden", type=int, default=256, help="VAE: width of the first hidden layer")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    d, normal_folds, attack_folds, windows = common.load_folds(a.year, a.M, a.k, a.normal_windows)
    cols = d["cols"]
    sources = (f"pca_beta{a.beta}", f"vae_{a.vae}")

    for scenario in a.scenario:
        resources = []
        for fold in range(a.k):
            train, val, test = common.split_val(normal_folds, attack_folds, scenario, fold)
            print(f"\n== scenario {scenario}  fold {fold + 1}/{a.k}  train {len(train)}  val {len(val)}  test {len(test)}")

            # Task 3: over-sampled training windows and test windows with synthetic normal ones
            syn_train = common.oversample_windows(windows, train, cols, a.oversample_k, seed=fold)
            test_normal, test_attack = [], []
            for s in test:
                if s[2] == -1:
                    test_normal.append(s)
                else:
                    test_attack.append(s)
            syn_test = common.oversample_windows(windows, test_normal, cols, a.oversample_k, seed=fold)
            for s in test_attack:
                syn_test[s] = windows[s]
            sets = {"train": (windows, train), "val": (windows, val), "test": (windows, test),
                    "train_syn": (syn_train, list(syn_train)), "test_syn": (syn_test, list(syn_test))}

            for source in sources:
                print(f"-- {source}")
                start = common.measure_start()
                if source.startswith("pca"):
                    fitted = fit_pca(windows, train, cols, a.beta)
                    print(f"   K = {fitted[2]}")
                else:
                    x, y = s3f.to_tensors(windows, train)
                    model = s3f.train_vae(a.vae, x, y, s3f.DECODER[scenario], a)

                feats = {}
                for role, (w, samples) in sets.items():
                    if role == "train_syn":
                        # the measurement covers the real pipeline only: fit + train, val, test
                        resources.append({"scenario": scenario, "fold": fold + 1, "source": source,
                                          "phase": "features", **common.measure_stop(start)})
                    if source.startswith("pca"):
                        feats[role] = pca_features(w, samples, cols, fitted)
                    else:
                        feats[role] = vae_features(w, samples, model)

                out = common.features_dir(OUT, a.year, a.M, a.k, scenario, source)
                os.makedirs(out, exist_ok=True)
                for role, (w, samples) in sets.items():
                    common.write_features(f"{out}/fold{fold + 1}_{role}.csv", d, samples, feats[role])

        path = os.path.join(OUT, f"{a.year}_M{a.M}_k{a.k}", f"scenario{scenario}", "resources.csv")
        common.write_rows(path, resources)
        print(f"runtime / memory in {path}")
    print(f"\nresults in {OUT}/{a.year}_M{a.M}_k{a.k}/")


if __name__ == "__main__":
    main()
