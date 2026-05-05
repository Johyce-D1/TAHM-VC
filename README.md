# Trajectory-Aware Hybrid Model (TAHM)
### Sequential Founder Career Path Prediction for Venture Capital Success

> **NeurIPS 2026 Submission** — A deep learning approach to predicting startup success by modeling founder career trajectories as temporal sequences.

---

## Overview

Traditional VC prediction models treat founder profiles as static feature vectors, ignoring the **temporal order** of career experiences. **TAHM** addresses this by modeling a founder's career as a sequence of events using a **Bidirectional LSTM with Self-Attention**.

**Key results:**

| Model | Precision@Top5% |
|---|---|
| LightGBM Baseline | 0.091 |
| **TAHM (Ours)** | **0.142** |

TAHM achieves a **+56% improvement** over the LightGBM baseline on the VCBench public dataset.

---

## Architecture

```
Career Sequence [role_1, role_2, ..., role_T]
        │
        ▼
  Feature Engineering
  (Seniority, Duration, Prestige, Promotions, Seniority Gain)
        │
        ▼
  2-Layer BiLSTM (hidden=64, bidirectional)
        │
        ▼
  Self-Attention Layer
  (learns which career "pivots" matter most)
        │
        ▼
  MLP Classifier → P(success)
```

---

## 📤 Fichiers à déposer sur GitHub

Ces fichiers constituent la soumission officielle :

| Fichier | Description |
|---|---|
| `prepare_data.py` | Étape 1 — Parse le JSON VCBench → `experiences.csv` + `labels.csv` |
| `baseline_lightgbm.py` | Étape 2 — Entraîne et évalue le baseline LightGBM |
| `tahm_pipeline_v2.py` | Étape 3 — Entraîne TAHM (BiLSTM + Self-Attention, 5-fold CV) |
| `predict_private.py` | Étape 4 — Génère les prédictions sur le jeu privé |
| `report.tex` | Article NeurIPS 2026 (source LaTeX) |
| `references.bib` | Bibliographie |
| `requirements.txt` | Dépendances Python |
| `README.md` | Ce fichier |
| `attention_heatmap.png` | Visualisation : poids d'attention par rôle de carrière |
| `cv_distribution.png` | Visualisation : distribution des folds de cross-validation |
| `feature_importance.png` | Visualisation : importances LightGBM |
| `model_comparison.png` | Visualisation : TAHM vs Baseline |

---

## 💾 Données (Dossier `data/`)

Ces fichiers sont volumineux ou contiennent des données sensibles. Le dossier `data/` entier est exclu via `.gitignore` :

| Fichier | Raison |
|---|---|
| `data/vcbench_final_public.csv` | ~6.8 MB — dataset d'entraînement |
| `data/vcbench_final_private.csv` | ~6.7 MB — dataset de test privé |
| `data/experiences.csv` | ~2.4 MB — généré par `prepare_data.py` |
| `data/labels.csv` | ~180 KB — généré par `prepare_data.py` |
| `data/private_predictions.csv` | ~350 KB — généré par `predict_private.py` |

> ⚠️ Pour reproduire les résultats, télécharge les données VCBench depuis la [source officielle](https://arxiv.org/abs/2509.14448), place-les dans le dossier `data/`, puis exécute les scripts dans l'ordre.

---

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/tahm-vc.git
cd tahm-vc
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Place the VCBench files in the project root:
- `vcbench_final_public.csv`
- `vcbench_final_private.csv`

---

## Usage

Run the pipeline **in order**:

### Step 1 — Prepare data
Parses the raw VCBench JSON into a sequential experience format:
```bash
python prepare_data.py
```
**Output:** `experiences.csv`, `labels.csv`

---

### Step 2 — Train the LightGBM baseline
```bash
python baseline_lightgbm.py
```
**Output:** `feature_importance.png`, console metrics

---

### Step 3 — Train TAHM (main model)
Runs 5-fold stratified cross-validation with the BiLSTM + Self-Attention model:
```bash
python tahm_pipeline_v2.py
```
**Output:** Fold-by-fold and mean `Precision@Top5%`

---

### Step 4 — Generate private predictions
Trains on 100% of public data and predicts on the private test set:
```bash
python predict_private.py
```
**Output:** `private_predictions.csv`

---

## Feature Engineering

For each job in a founder's career, we extract 5 features:

| Feature | Description |
|---|---|
| **Seniority** | Mapped score 1 (Intern) → 9 (CEO/CTO) |
| **Duration** | Tenure in years |
| **Prestige** | Binary flag for FAANG/top-tier company |
| **Cumulative Promotions** | # of seniority increases up to this role |
| **Seniority Gain** | Net seniority increase since career start |

Sequences are zero-padded or truncated to a max length of **8 roles**.

---

## Model Details

- **Architecture:** 2-layer BiLSTM (hidden=64) + Self-Attention + MLP
- **Training:** AdamW optimizer, `BCEWithLogitsLoss` with class-imbalance weighting
- **Validation:** Stratified 5-fold cross-validation
- **Metric:** `Precision@Top5%` — simulates a VC firm ranking top candidates

---

## Results

<img src="model_comparison.png" width="500"/>

The attention mechanism learns to upweight **leadership roles** at high-growth companies, providing interpretable evidence for predictions.

<img src="attention_heatmap.png" width="500"/>

---

## Paper

The full paper is available in [`report.tex`](report.tex) (NeurIPS 2026 format).

**Abstract excerpt:**
> We propose TAHM, a sequential deep learning architecture that captures the temporal nuances of founder career paths using a Bidirectional LSTM with Self-Attention. TAHM achieves a Precision@Top5% of **0.142** vs. **0.091** for LightGBM, demonstrating the value of sequential modeling in VC success prediction.

---

## References

- [VCBench](https://arxiv.org/abs/2509.14448) — Chen et al., 2025
- [YCBench](https://arxiv.org/abs/2604.02378) — Benhenda, 2026
- [Look-Ahead-Bench](https://arxiv.org/abs/2601.13770) — Benhenda, 2026

---

## License

This project is submitted as a term paper and is intended for academic use.
