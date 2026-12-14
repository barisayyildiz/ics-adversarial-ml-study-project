"""The data structures passed between the scripts of sheets 3 and 4 (documentation only).

Nothing here changes how the code runs: a TypedDict is a plain dict, an alias is the type itself.
Read top to bottom, it follows the pipeline:
    load_year -> Year -> make_folds -> Folds -> split_val -> Split -> windows / windows_table
    -> features.py (FeatureFile) -> classify.py / detection.py (Counts, FoldResult, Metrics)
    -> plots.py (Experiment, Groups, Errors).
"""
from array import array
from typing import NotRequired, TypedDict

# ---------------------------------------------------------------- raw data (common.load_year)

Column = str                      # WADI column name, e.g. "1_AIT_001_PV"
Table = dict[Column, array]       # {column: one value per row}, all columns have the same length


class Year(TypedDict):
    """common.load_year(year): both WADI files of one year, cached in data/cache/dict_<year>.pkl."""
    cols: list[Column]            # columns in both files with at least one value
    normal: Table                 # normal file (no attacks)
    normal_ts: array              # time stamp of every row of normal, seconds since 1970 (-1 = unreadable)
    attack: Table                 # attack file (attacks and normal parts)
    attack_ts: array              # time stamp of every row of attack
    attack_y: array               # label of every row of attack: 1 = attack, 0 = normal


# ---------------------------------------------------------------- windows and folds (sheet 3)

Source = str                      # "normal" / "attack" = WADI file, "synthetic" = over-sampled window
AttackType = int                  # -1 = normal, otherwise index of the attack block (0 .. 13)

Sample = tuple[Source, int, AttackType]
"""One window of M rows: (source, first, attack_type).
real:      first = first row of the window in Year[source]
synthetic: first = running number of the over-sampled window (no row, no time stamp)"""

Window = list[list[float]]        # M rows x len(cols) normalised readings (0..1): window[row][col]
Windows = dict[Sample, Window]    # common.load_folds -> windows; common.oversample_windows -> synthetic ones

NormalFolds = list[list[Sample]]          # normal_folds[fold] = normal samples of that fold
AttackFolds = list[list[list[Sample]]]    # attack_folds[type][fold] = samples of that attack type and fold

Split = tuple[list[Sample], list[Sample], list[Sample]]
"""common.split_val(...) -> (train, val, test): test = fold f, val = fold f+1, train = the other folds,
attack types filtered by the scenario."""


# ---------------------------------------------------------------- feature files (features.py)

class FeatureInfo(TypedDict):
    """One row of common.read_features(path)[0]: where the window comes from (all values are strings)."""
    window: str                   # index of the window in the file
    source: str                   # Source
    first_row: str                # first row, counted from 1
    time: str                     # time stamp of the first row, "-" for synthetic windows
    attack_type: str              # AttackType


FeatureFile = tuple[list[FeatureInfo], list[list[float]], list[int]]
"""common.read_features(path) -> (info, x, y): x[i] = feature vector (K for PCA, 8 for the VAE), y[i] = 0/1.
Files: results/s4_features/<year>_M5_k8/scenario<s>/<features>/fold<f>_{train,val,test,train_syn,test_syn}.csv"""


PcaFit = tuple[list[float], list[list[float]], int]
"""features.fit_pca -> (mean, vectors, K): mean of every column, vectors[i] = eigenvector i
(largest eigenvalue first), K = number of components kept for beta."""

Params = dict[str, object]        # classify.search: one combination of the grid, e.g. {"nu": 0.01, "gamma": "scale"}


# ---------------------------------------------------------------- CUSUM / EWMA (sheet2_task2.learn)

class ColumnModel(TypedDict):
    """One detector per column, learned on the training rows."""
    col: Column
    method: str                   # "cusum" / "ewma"
    grid: float                   # chosen grid value: b (CUSUM) or alpha (EWMA)
    param: float                  # value used in the statistic: mean + b * std of the changes, or alpha
    theta: float                  # threshold of this column: (1 + margin) * largest statistic on training
    val_fa: int                   # false alerts on the normal validation rows


# ---------------------------------------------------------------- results (classify.py, detection.py)

class Counts(TypedDict):
    """sheet3_task2_classify.counts(y, pred)."""
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float


class FoldResult(Counts):
    """One entry of Metrics["folds"]."""
    fold: int                     # 1 .. k
    params: NotRequired[Params]   # classify.py: chosen hyper-parameters
    val_f1: NotRequired[float]    # classify.py: F1 of params on the validation fold
    tau: NotRequired[float]       # detection.py: threshold of the fused score


class Metrics(TypedDict):
    """metrics.json in results/s4_experiments/<year>_M5_k8/<synthetic>/scenario<s>_<features>_<clf>/."""
    scenario: int
    clf: str                      # classifier or "cusum" / "ewma"
    features: str                 # "pca_beta0.895", "vae_dense_relu" or "raw"
    synthetic: str                # "none" / "train" / "test"
    all: Counts                   # over all folds together
    folds: list[FoldResult]


class Resource(TypedDict):
    """One row of resources.csv (common.measure_stop)."""
    fold: int
    phase: str                    # "features" / "train" / "test"
    seconds: float
    mb: float                     # peak memory above the start


class Experiment(TypedDict):
    """plots.experiments(root): one folder <setting>/scenario<s>_<source>_<clf>/ of results/s4_experiments."""
    setting: str                  # "none" (Task 1) / "train" (Task 1 e, 3 a-c) / "test" (Task 3 d-f)
    scenario: int                 # 1 / 2 / 3
    source: str                   # "pca_beta0.895", "vae_dense_relu" or "raw" (same as Metrics["features"])
    clf: str                      # classifier or "cusum" / "ewma"
    path: str                     # the experiment folder
    metrics: NotRequired[Metrics] # metrics.json, added by plots.plot_scores


Groups = dict[tuple, list[Experiment]]
"""plots.groups(exps, keys) -> {(values of keys): experiments with these values},
e.g. keys ["scenario", "source"] -> {(1, "pca_beta0.895"): [ocsvm, elliptic, lof], ...}"""

Errors = set[tuple[str, str, str]]
"""plots.errors(path): test windows with prediction != label -> {(fold, source, first_row)} (strings of the CSV)."""
