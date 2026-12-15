# Study Project – Part IV: Comparison of Detection Methods (WADI)

Results (`results/`) and logs (`logs/`) of the 2017 and 2019 runs: https://www.b-tu.de/owncloud/s/jr8s5MFL7C8P6sC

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


## Summary and Comparison of Detection Methods after executing the experiments

### **Task 1 and Task 3 Detection Across Scenarios, Features and Models** 

### **Comparison Across Scenarios (1-3) using WADI 2017**

Mean = unweighted mean over the rows of `results/s4_plots/2017_M5_k8/scores.csv` (precision / recall over all 8 folds
per experiment). Scenario 1 of `none` and `train` includes cusum / ewma; `test` has no statistical methods, so its
Scenario 1 mean covers only the one-class models (mean F1 of the one-class models alone: none 0.199, train 0.199, test 0.209).

| Setting | Scenario | Mean Precision | Mean Recall | Mean F1 | Best F1 (Model & Features) | Core Error Pattern |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Task 1a,1d | **1**  | 0.220 | 0.339 | 0.230 | 0.444 (raw \+ cusum) | High false positives ; moderate recall |
| Task 1b | **2** | 0.753 | 0.473 | **0.580** | **0.618** (vae\_dense\_relu \+ rf) | Strong precision/F1 balance; recall near \~0.42–0.50 |
| Task 1c | **3** | **0.785** | 0.060 | 0.111 | 0.130 (pca\_beta0.895 \+ knn) | Very high precision, near-zero recall  |
| Task 3a–c, 1e | **1** | 0.215 | 0.350 | 0.223 | 0.368 (raw \+ cusum) | Slight recall gain on several models, but high fp persists |
| Task 3a–c | **2** | 0.736 | 0.469 | 0.573 | 0.615 (vae\_dense\_relu \+ knn) | Very close to none in f1 |
| Task 3a–c | **3** | 0.764 | 0.056 | 0.104 | 0.122 (pca\_beta0.895 \+ svm) | Severe false negatives on unseen attacks |
| Task 3d–f | **1** | 0.169 | 0.326 | 0.209 | 0.303 (pca\_beta0.895 \+ elliptic) | Fewer fp on the PCA models, recall unchanged (attack windows are not replaced) |
| Task 3d–f | **2** | 0.784 | 0.473 | **0.589** | **0.632** (vae\_dense\_relu \+ knn) | Slightly fewer false positives than none |
| Task 3d–f | **3** | 0.779 | 0.060 | 0.111 | 0.131 (pca\_beta0.895 \+ knn) | Recall is identical to none; precision stays high |

* **Scenario 1 (No attacks in training):** Training only on normal windows forces models to infer deviations without seeing attack signatures, resulting in many false alarms on unseen normal variations and mean F1 of **0.231**

* **Scenario 2 (Half attack types in training):** Including half of the attack types in training boosts mean F1 to **0.580** by sharply cutting false positives  
    
* **Scenario 3 (1 attack type in training):** Training on only one attack type per fold causes severe generalization failure on the remaining unseen attack types: recall drops to **0.036–0.071** across all classifiers and settings, while precision stays high (**0.52–0.91**) because models rarely predict an attack unless it resembles the single training attack


### **Comparison of Feature Extraction Models (PCA vs VAE)**

PCA: 

* In Scenario 1, PCA gives the best ML one-class F1 scores (elliptic **0.261**, ocsvm **0.226**) compared to VAE (elliptic **0.192**, ocsvm **0.208**), largely because elliptic and ocsvm make fewer false positives on PCA (elliptic 222 vs. 333, ocsvm 262 vs. 644 on VAE)  
* However, lof on PCA suffers a large false-positive surge (fp \= 895, f1 \= 0.140, **1,035** total errors in the Venn diagram)  
* In Scenario 2, PCA trails VAE in f1 **0.536–0.564** vs. **0.596–0.618**.


VAE: 

* It is **clearly superior in Scenario 2** across every setting and classifier, reducing false positives substantially  
* In Scenario 1, VAE one-class models generate more false positives than PCA  
* In Scenario 3, VAE and PCA yield similarly low recall and F1 


### **Comparison of Classification Models and Statistical Methods**
#### **Scenario 1 Classify Models and Statistical Methods** (ocsvm, elliptic, lof, cusum, ewma)

* cusum **(Statistical):** Best in Scenario 1 \- High precision and moderate recall, yielding the top Scenario 1 F1 (**0.444**)   
* ewma **(Statistical):** Higher recall than cusum, but heavy false positives pull precision down and F1 down   
* elliptic **(Class ML):** Best ML F1 in Scenario 1 on PCA balancing moderate precision and recall  
* ocsvm **(Class ML):** Strongest recall among Scenario 1 ML models on VAE but high false-positive counts limit F1  
* lof **(Class ML):** Lowest overall F1 in Scenario 1, driven by severe false positives 

#### **Scenarios 2 & 3 Classify Models** (svm, rf, knn)

* **svm**: Competitive on PCA (best PCA F1 with synthetic training, 0.560), but the lowest VAE F1 in Scenario 2 in all three settings (0.578–0.606) because it makes the most false positives on VAE  
* **knn**: Highest recall in Scenario 2 on PCA (0.500) and the top Scenario 2 F1 with synthetic training / testing data (0.615 / 0.632 on VAE), though with more false positives than rf or svm on PCA  
* **rf**: Highest precision across Scenarios 2 and 3 on PCA (0.740 / 0.909, 10 of 11 predicted attacks correct in Scenario 3) and the top Scenario 2 F1 on real data (0.618 on VAE, also the highest VAE recall 0.496), but the lowest recall on PCA (0.420 in Scenario 2, 0.045 in Scenario 3)


### **Impact of Synthetic Training and Testing Data**

* **Over-Sampled Synthetic Training Data Preserves Performance Without Major Gains:**  
  * Replacing training windows with over-sampled windows produces nearly identical mean F1 (0.230 → 0.223, 0.580 → 0.573, 0.111 → 0.104 for Scenarios 1–3); no ML classifier loses more than ~0.02 F1.  
  * On Scenario 1 using Statistical Methods, synthetic training boosts ewma recall and F1 (0.199 → 0.224), while reducing cusum recall, precision and F1 (0.444 → 0.368), the largest drop of all experiments.  
  * For Scenario 1 one-class ML models on PCA, synthetic training increases the recall of lof and ocsvm at the expense of more false positives (lof 895 → 1187), leaving F1 slightly lower; elliptic loses a little recall but makes fewer false positives.  
  * Practical takeaway: Over-sampled training windows are an almost loss-free surrogate for the real ones for the ML classifiers, though they add over-sampling overhead (raw feature phase 0.15 s → 4.3 s per fold) and hurt cusum.  
      
* **Synthetic Normal Test Data Slightly Reduces False Positives and Validates Realism:**  
  * Evaluating models trained on real data against synthetic normal test windows yields slightly higher mean F1 (Scenario 1 one-class 0.199 → 0.209, Scenario 2 0.580 → 0.589, Scenario 3 unchanged 0.111), driven by modest false-positive reductions, mostly on the Scenario 1 PCA models (elliptic 222 → 151) and Scenario 2 VAE models (knn 20 → 12, rf 24 → 17).  
  * Recall is identical to the real test set in every experiment, because only the normal test windows are replaced.  
  * The synthetic normal windows are not flagged more often than the real ones; they are interpolated between real normal neighbours and therefore slightly easier to classify as normal.  
    

### **Task 2: Explainability, Error Overlap, and Computational Cost**

### **Feature Importance Patterns (Task 2a)**

* **Scenario 1:**  
  On PCA, importance drops sharply from the top components (f1, f0, f4, f3 for elliptic; f0, f8, f4 for lof; f4, f5, f8 for ocsvm). For elliptic and lof the low-variance components carry little importance, while ocsvm also uses f13 and f14. 

  On VAE (f0..f7), importance is more evenly distributed across the 8 latent dimensions—especially for ocsvm and lof —showing that nonlinear VAE encoding spreads anomaly signals across multiple latent coordinates.

* **Scenario 2:**   
  On PCA, f8, f1, f7, and f14 stand out strongly for rf and svm. 

  On VAE, svm shows large F1 drops on every latent dimension (0.21–0.29, top f0, f2, f3, f6), knn relies most on f0, f5 and f4 with small drops, and rf relies almost only on f6 (0.052, the others ≤ 0.015).

* **Scenario 3:**   
  Permutation F1 drops are small because baseline F1 is already low due to unseen attack types. 

  On VAE rf, F1 drops are near zero across f0..f7 because rf catches very few true positives in Scenario 3\.



### **Analysis of the Venn Diagrams across Scenarios and Models (Task 2b)**

#### **Scenario 1**

* **PCA Features:**   
  lof makes the most errors (1035), compared to ocsvm (424) and elliptic (379); only 109 windows are misclassified by all three. Because PCA projects onto linear variance directions without attack labels, local density estimation (lof) in PCA space produces substantially more misclassifications than boundary/covariance models (ocsvm, elliptic).

* **VAE Features:**   
  Total errors shift across models. Nonlinear VAE latent space alters neighborhood densities and decision boundaries relative to PCA, reducing lof's isolated error spike (650) while increasing ocsvm (767) and elliptic (498) errors.

* **Raw Features Statistical Methods:**   
  On real training data, cusum makes far fewer errors than ewma (180 vs. 789). On over-sampled training data (196 vs. 750), error counts stay in the same regime—showing cusum is considerably less error-prone than ewma under Scenario 1\.

#### 

#### **Scenario 2** 

* **PCA Features:**   
  Overall error counts are much lower and tightly clustered across the three classifiers—knn (173), rf (163), and svm (166); 134 of the 216 misclassified windows are shared by all three. Having half the attack types in training substantially reduces errors compared to Scenario 1, and most remaining mistakes occur on the same hard/unseen windows across models.

* **VAE Features:**   
  Errors drop further for all three models (knn 135, rf 137, svm 149). In Scenario 2, VAE features yield fewer total errors than PCA across every classifier.

#### 

#### **Scenario 3** 

* **PCA Features:**   
  Error totals rise across knn (215), rf (215), and svm (213); 208 of 223 misclassified windows are shared. Training on only a single attack type per fold makes generalization to the remaining unseen attack types the dominant bottleneck, causing nearly identical error sets across all three ML classifiers.

* **VAE Features:**   
  Total errors remain virtually unchanged for knn (213), rf (213), and svm (220); 212 of 221 misclassified windows are shared. Nearly every mistake in Scenario 3 is common across models, indicating that unseen attack types in Scenario 3 pose a shared generalization challenge rather than a model-specific quirk.

### **Computational Resources: Runtime & Memory (Task 2c)**

* **Runtime (seconds):**  
  * **features phase:**   
    Dominates total runtime—PCA/VAE feature generation takes ~9–11 s per fold, raw table creation ~0.15 s (4.3 s with over-sampling).

  * **train phase:**   
    Reflects hyperparameter grid search and model/threshold fitting: 0.07–3.9 s per fold, slowest for rf and elliptic, fastest for knn.

  * **test phase:**   
    Below 0.1 s per fold, two to three orders of magnitude faster than feature generation.

* **Memory Growth (mb):**  
  * **train phase:**   
    Shows the largest peak RSS increases for ocsvm and svm on PCA (32 MB and 23 MB per fold) due to kernel/solver allocations; on VAE ocsvm stays the largest (13 MB).

  * **features phase:**   
    Higher mean memory for VAE feature extraction in Scenario 1 (17.5 MB) and the over-sampled raw runs (18.2 MB) than for the real raw runs (~0 MB).

  * **test phase:**   
    Negligible additional peak memory during inference.

## WADI 2019 compared to WADI 2017

Same pipeline (`./run_all.sh 2019`), results in `results/s4_plots/2019_M5_k8/`. Mean F1 as in the table above
(Scenario 1 of `test` only covers the one-class models).

| Setting | Scenario | Mean F1 2017 | Mean F1 2019 | Best F1 2019 (Model & Features) |
| :---- | :---- | :---- | :---- | :---- |
| none | 1 | 0.230 | 0.226 | 0.493 (raw \+ cusum) |
| none | 2 | 0.580 | 0.499 | 0.522 (vae\_dense\_relu \+ rf) |
| none | 3 | 0.111 | 0.111 | 0.124 (pca\_beta0.895 \+ svm) |
| train | 1 | 0.223 | 0.212 | 0.438 (raw \+ cusum) |
| train | 2 | 0.573 | 0.491 | 0.522 (vae\_dense\_relu \+ rf) |
| train | 3 | 0.104 | 0.108 | 0.117 (pca\_beta0.895 \+ svm) |
| test | 1 | 0.209 | 0.155 | 0.221 (pca\_beta0.895 \+ elliptic) |
| test | 2 | 0.589 | 0.504 | 0.529 (vae\_dense\_relu \+ rf) |
| test | 3 | 0.111 | 0.111 | 0.124 (pca\_beta0.895 \+ svm) |

* **Statistical methods do better on 2019:** cusum stays the best Scenario 1 method (F1 0.444 → 0.493), and ewma
  improves the most (0.199 → 0.444) because it makes far fewer false positives (663 → 162).
* **One-class ML models do worse on 2019:** Scenario 1 F1 drops to 0.11–0.18 (2017: 0.14–0.26), with VAE the weakest
  (~0.12). The mean over Scenario 1 hardly changes only because cusum and ewma compensate.
* **Scenario 2 loses ~0.08 F1:** recall is similar (0.42–0.46), but there are about twice as many false positives
  (PCA 70–89, VAE 53–80 vs. 33–61 and 20–35 in 2017). VAE is still better than PCA, and rf is the best model in all three settings.
* **Scenario 3 is unchanged:** recall stays around 0.06 with high precision, so generalization to unseen attack types
  is the bottleneck in both years.
* **Synthetic data:** over-sampled training data again costs little F1 overall, but on the Scenario 1 PCA models it
  raises the false positives of elliptic (306 → 649) and ocsvm (580 → 728). Synthetic normal test windows again
  lower the false positives (Scenario 1 one-class mean F1 0.145 → 0.155), with recall unchanged.
