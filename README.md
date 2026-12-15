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


## Summary and Comparison of Detection Methods after executing the experiments

### **Task 1 and Task 3 Detection Across Scenarios, Features and Models** 

### **Comparison Across Scenarios (1-3) using WADI 2017**

| Setting | Scenario | Mean Precision | Mean Recall | Mean F1 | Best F1 (Model & Features) | Core Error Pattern |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Task 1a,1d | **1**  | 0.222 | 0.339 | 0.231 | 0.444 (raw \+ cusum) | High false positives ; moderate recall |
| Task 1b | **2** | 0.760 | 0.464 | **0.574** | **0.619** (vae\_dense\_relu \+ svm) | Strong precision/F1 balance; recall near \~0.40–0.50 |
| Task 1c | **3** | **0.805** | 0.059 | 0.109 | 0.130 (pca\_beta0.895 \+ knn) | Very high precision, near-zero recall  |
| Task 3a–c, 1e | **1** | 0.210 | 0.367 | 0.223 | 0.368 (raw \+ cusum) | Slight recall gain on several models, but high fp persists |
| Task 3a–c | **2** | 0.773 | 0.455 | 0.570 | 0.613 (vae\_dense\_relu \+ svm) | Very close to none in f1 |
| Task 3a–c | **3** | 0.797 | 0.054 | 0.100 | 0.122 (pca\_beta0.895 \+ svm) | Severe false negatives on unseen attacks |
| Task 3d–f | **1** | 0.171 | 0.326 | 0.210 | 0.309 (pca\_beta0.895 \+ elliptic) | Slightly lowers fp on some PCA/VAE models, but recall is unchanged |
| Task 3d–f | **2** | 0.795 | 0.464 | **0.583** | **0.629** (vae\_dense\_relu \+ svm) | Slightly fewer false positives than none |
| Task 3d–f | **3** | 0.798 | 0.059 | 0.109 | 0.131 (pca\_beta0.895 \+ knn) | Recall is identical to none; precision stays high |

* **Scenario 1 (No attacks in training):** Training only on normal windows forces models to infer deviations without seeing attack signatures, resulting in many false alarms on unseen normal variations and mean F1 of **0.231**

* **Scenario 2 (Half attack types in training):** Including half of the attack types in training boosts mean F1 to **0.574** by sharply cutting false positives  
    
* **Scenario 3 (1 attack type in training):** Training on only one attack type per fold causes severe generalization failure on the remaining unseen attack types: recall drops to **0.036–0.071** across all classifiers, while precision stays high (**0.538–1.000**) because models rarely predict an attack unless it resembles the single training attack


### **Comparison of Feature Extraction Models (PCA vs VAE)**

PCA: 

* In Scenario 1, PCA gives the best ML one-class F1 scores (elliptic **0.271**, ocsvm **0.226**) compared to VAE (elliptic **0.196**, ocsvm **0.220**), largely because elliptic makes fewer false positives on PCA (191 vs. 422 on VAE)  
* However, lof on PCA suffers a large false-positive surge (fp \= 895, f1 \= 0.140, **1,035** total errors in the Venn diagram)  
* In Scenario 2, PCA trails VAE in f1 **0.516–0.564** vs. **0.591–0.619**.


VAE: 

* It is **clearly superior in Scenario 2** across every setting and classifier, reducing false positives substantially  
* In Scenario 1, VAE one-class models generate more false positives than PCA  
* In Scenario 3, VAE and PCA yield similarly low recall and F1 


### **Comparison of Classification Models and Statistical Methods**
#### **Scenario 1 Classify Models and Statistical Methods** (**ocsvm**,** elliptic**,** lof**,** cusum**,** ewma**)

* cusum **(Statistical):** Best in Scenario 1 \- High precision and moderate recall, yielding the top Scenario 1 F1 (**0.444**)   
* ewma **(Statistical):** Higher recall than cusum, but heavy false positives pull precision down and F1 down   
* elliptic **(Class ML):** Best ML F1 in Scenario 1 on PCA balancing moderate precision and recall  
* ocsvm **(Class ML):** Strongest recall among Scenario 1 ML models on VAE but high false-positive counts limit F1  
* lof **(Class ML):** Lowest overall F1 in Scenario 1, driven by severe false positives 

#### **Scenarios 2 & 3 Classify Models** (**svm**,** rf**,** knn**)

* svm**:** Top F1 in Scenario 2 across all three settings when paired with VAE and competitive on PCA  
* knn**:** Highest recall in Scenario 2 on PCA and strong F1 on VAE though with more false positives than rf or svm on PCA  
* rf**:** High precision across Scenarios 2 and 3—reaching **1.000** precision on PCA in Scenario 3 and strong Scenario 2 VAE F1, with slightly lower recall than knn and svm


### **Impact of Synthetic Training and Testing Data**

* **Over-Sampled Synthetic Training Data Preserves Performance Without Major Gains:**  
  * Replacing training windows with over-sampled windows produces nearly identical mean F1 across the benchmark.  
  * On Scenario 1 using Statistical Methods, synthetic training boosts ewma recall and F1, while reducing cusum precision and F1.  
  * For Scenario 1 one-class ML models, synthetic training increases recall on PCA at the expense of higher false positives, leaving F1 slightly lower or unchanged.  
  * Practical takeaway: Over-sampling successfully acts as a privacy-preserving or data-augmenting surrogate for real training windows without degrading classifier accuracy, though it adds over-sampling overhead.  
      
* **Synthetic Normal Test Data Slightly Reduces False Positives and Validates Realism:**  
  * Evaluating models trained on real data against synthetic normal test windows yields slightly higher mean F1, driven by modest false-positive reductions across Scenario 1 PCA models.  
    

### **Task 2: Explainability, Error Overlap, and Computational Cost**

### **Feature Importance Patterns (Task 2a)**

* **Scenario 1:**  
  On PCA, importance drops sharply from the top components (f1, f0, f4, f3 for elliptic; f0, f8, f4 for lof; f4, f5, f8 for ocsvm) toward near-zero for higher-index components (f10..f16). 

  On VAE (f0..f7), importance is more evenly distributed across the 8 latent dimensions—especially for ocsvm and lof —showing that nonlinear VAE encoding spreads anomaly signals across multiple latent coordinates.

* **Scenario 2:**   
  On PCA, f8, f1, f7, and f14 stand out strongly for rf and svm. 

  On VAE, svm shows large F1 drops across f3, f5, f1, f2, while rf and knn rely most on f3, f5, and f1.

* **Scenario 3:**   
  Permutation F1 drops are small because baseline F1 is already low due to unseen attack types. 

  On VAE rf, F1 drops are near zero across f0..f7 because rf catches very few true positives in Scenario 3\.



### **Analysis of the Venn Diagrams across Scenarios and Models (Task 2b)**

#### **Scenario 1**

* **PCA Features:**   
  lof makes the most errors, compared to ocsvm and elliptic. Because PCA projects onto linear variance directions without attack labels, local density estimation (lof) in PCA space produces substantially more misclassifications than boundary/covariance models (ocsvm, elliptic).

* **VAE Features:**   
  Total errors shift across models. Nonlinear VAE latent space alters neighborhood densities and decision boundaries relative to PCA, reducing lof's isolated error spike while increasing ocsvm and elliptic errors.

* **Raw Features Statistical Methods:**   
  On real training data, cusum makes far fewer errors than ewma. On over-sampled training data, error counts stay in the same regime—showing cusum is considerably less error-prone than ewma under Scenario 1\.

#### 

#### **Scenario 2** 

* **PCA Features:**   
  Overall error counts are much lower and tightly clustered across the three classifiers—knn, rf, and svm. Having half the attack types in training substantially reduces errors compared to Scenario 1, and most remaining mistakes occur on the same hard/unseen windows across models.

* **VAE Features:**   
  Errors drop further for all three models. In Scenario 2, VAE features yield fewer total errors than PCA across every classifier.

#### 

#### **Scenario 3** 

* **PCA Features:**   
  Error totals rise across knn, rf, and svm. Training on only a single attack type per fold makes generalization to the remaining unseen attack types the dominant bottleneck, causing nearly identical error sets across all three ML classifiers.

* **VAE Features:**   
  Total errors remain virtually unchanged for knn, rf, and svm. Nearly every mistake in Scenario 3 is common across models, indicating that unseen attack types in Scenario 3 pose a shared generalization challenge rather than a model-specific quirk.

### **Computational Resources: Runtime & Memory (Task 2c)**

* **Runtime (seconds):**  
  * **features phase:**   
    Dominates total runtime—especially PCA/VAE window extraction compared to raw table creation.

  * **train phase:**   
    Reflects hyperparameter grid search and model/threshold fitting.

  * **test phase:**   
    Two to three orders of magnitude faster than feature generation and training.

* **Memory Growth (mb):**  
  * **train phase:**   
    Shows the largest peak RSS increases for svm and ocsvm due to kernel/solver allocations.

  * **features phase:**   
    Higher mean memory for VAE feature extraction in Scenario 1 and raw over-sampled runs than for none raw runs.

  * **test phase:**   
    Negligible additional peak memory during inference.
