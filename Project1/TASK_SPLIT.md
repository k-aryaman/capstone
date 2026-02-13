## **Person 1 — TF–IDF \+ Dimensionality Reduction \+ Binary classifiers \+ GridSearch**

**Owns the entire “traditional ML pipeline” backbone** (this is the longest-running compute section, so one owner helps).

### **Deliverables / Questions**

* **Q1–Q3**: dataset inspection \+ text cleaning \+ TF–IDF feature extraction (including lemmatization \+ stopwords \+ min\_df).

* **Q7**: TF–IDF \+ LSI (TruncatedSVD) \+ TF–IDF \+ NMF, recon MSE comparisons.

* **Q8–Q11**: binary classification on TF–IDF (LSI-reduced), including:

  * SVM hard/soft margin \+ CV for γ (Q8)

  * Logistic regression no-reg \+ CV for L1/L2 strengths (Q9)

  * Naive Bayes baseline (Q10)

  * End-to-end **Pipeline \+ GridSearch** and top-5 configs (Q11)

### **Parallelization notes**

* Person 1 can finish Q1–Q3 quickly, then launch long GridSearch jobs early while other people work on embeddings/PAWS.

### **Handoffs (so others can plug in)**

* Save these artifacts for others:

  * `train_df, test_df` with fixed split

  * `tfidf_vectorizer` (or sklearn Pipeline steps)

  * `X_train_tfidf, X_test_tfidf`, `X_train_lsi25, X_test_lsi25`, `X_train_nmf25, X_test_nmf25`

  * A helper: `evaluate_binary(model, X_test, y_test) -> metrics + confusion + ROC`

---

## **Person 2 — GLoVE doc embeddings \+ LLM encoder embeddings \+ Representation comparison \+ UMAP**

**Owns “modern embeddings” and the TF–IDF vs GLoVE vs LLM comparison.**

### **Deliverables / Questions**

* **Q4**: GLoVE paper reading questions (short writeup).

* **Q5**: build GLoVE **document embedding pipeline** (\<=300D; no TF–IDF weighting), compute OOV rate \+ train/test matrix shapes.

* **Q6**: choose Transformer encoder embedding model \+ long-doc handling strategy (truncate or chunk+aggregate) \+ report truncation/chunk stats \+ train/test shapes.

* **Q12**: fixed classifier comparison across:

  * TF–IDF+LSI (from Person 1\)

  * GLoVE doc embeddings

  * LLM encoder doc embeddings  
     Report confusion matrix \+ accuracy/precision/recall/F1 for each.

* **Q13/Q14**: UMAP visualization: GLoVE doc embeddings vs normalized random vectors; then interpret clustering.

### **Parallelization notes**

* Person 2 does not depend on Person 1 except for the fixed train/test split \+ (optionally) the chosen “fixed classifier” for Q12.

* If Person 1 hasn’t finished picking the “fixed classifier,” Person 2 can still compute embeddings \+ store matrices; classification can be run later in minutes.

### **Handoffs**

* `X_train_glove, X_test_glove` (+ OOV stats)

* `X_train_llm, X_test_llm` (+ trunc/chunk stats)

* UMAP plots \+ code

---

## **Person 3 — Multiclass section \+ PAWS benchmark \+ Bi-encoder vs Cross-encoder \+ Prompting \+ final tables**

**Owns the “second dataset \+ semantic stress test” sections, plus report integration/tables.**

### **Deliverables / Questions**

* **Q15**: multiclass (10-way leaf\_label):

  * TF–IDF required (use TF–IDF+LSI 25 or best pipeline from Person 1\)

  * Train/eval: Naive Bayes \+ SVM OvO \+ SVM OvR

  * Confusion matrix ordering \+ interpretation

  * Label merge experiment \+ class imbalance mitigation

* **Q16**: PAWS:

  * dataset sizes \+ label distribution

  * lexical overlap analysis (histograms for label 0 vs 1\)

  * **GLoVE baseline** for sentence-pair classification

* **Q17**: PAWS Transformers:

  * bi-encoder baseline (no finetune) \+ validation tuning

  * cross-encoder fine-tuning (1–2 epochs) \+ report metrics

  * compare accuracy/F1 \+ confusion matrix \+ rough inference time per 1000

* **Q18**: prompt-based PAWS inference on 200-example balanced subset:

  * zero-shot prompt, few-shot prompt

  * compare vs best trained model (from Q17)

### **Parallelization notes**

* Fully parallel to Person 2; only lightly depends on Person 1 for TF–IDF features for Q15 (but Person 3 can begin PAWS immediately).

* Q17/Q18 are GPU-friendly; can run on Colab while others run GridSearch locally.

### **Handoffs**

* PAWS subset indices (so results are reproducible)

* Final comparison table for GLoVE vs bi-encoder vs cross-encoder \+ inference time

---

## **Coordination plan (to keep it truly parallel)**

**Shared repo structure (simple, prevents merge pain):**

* `data_split.py` (one canonical train/test split function)

* `utils_eval.py` (shared metrics/plots)

* `tfidf_pipeline/` (Person 1\)

* `embeddings_pipeline/` (Person 2\)

* `paws_pipeline/` \+ `multiclass/` (Person 3\)

* `report_assets/` (figures/tables exported as PNG/CSV)

**Two “interface contracts” everyone agrees on:**

1. Everyone uses the exact same `(train_df, test_df)` split produced once.

2. Everyone outputs model-ready matrices as `X_train_*`, `X_test_*` and labels `y_train_root`, `y_test_root` (and for multiclass `y_train_leaf`, `y_test_leaf`).

