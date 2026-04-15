# 🎬 AI-Based Movie Success Prediction

---

## 📌 Project Overview

This project uses **Machine Learning** to predict whether a movie will be a **Hit or a Flop** before it releases.  
It trains and compares three classification algorithms on a curated dataset of **144 real movies** from 2010–2024.

---

## 🤖 Algorithms Used

| Algorithm | Type | Description |
|-----------|------|-------------|
| Logistic Regression | Linear | Baseline linear classifier with feature scaling |
| Decision Tree | Tree-based | Interpretable rule-based splits |
| **Random Forest** ⭐ | Ensemble | Best performer — 100 decision trees combined |

---

## 📊 Dataset

- **File:** `dataset/movies.csv`
- **Size:** 144 movies (2010–2024)
- **Features:**

| Feature | Description |
|---------|-------------|
| `genre` | Movie genre (Action, Comedy, Romance, Masala, …) |
| `budget_million` | Production budget in ₹ Crores |
| `release_month` | Month of theatrical release |
| `sequel` | Is it a sequel? (auto-detected from title) |
| `director_rating` | Director reputation score (1–10) |
| `cast_popularity` | Lead cast star power score (1–10) |
| `based_on_book` | Adapted from a book/IP? |
| `success` | **Target** — 1 = Hit, 0 = Flop |

---

## 🗂️ Project Structure

```
movie_success_prediction/
│
├── main.py              ← 🚀 START HERE — main menu launcher
├── eda.py               ← Exploratory Data Analysis + 6 charts
├── simple_train.py      ← Train & compare models, save best
├── simple_predict.py    ← Interactive movie predictor
│
├── dataset/
│   └── movies.csv       ← 144-movie dataset
│
├── simple_model/        ← Saved model artifacts (after training)
├── eda_charts/          ← EDA charts (after running eda.py)
├── train_charts/        ← Training charts (after training)
│
└── requirements.txt
```

---

## 🚀 How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Launch the project
```bash
python main.py
```

Then choose from the menu:
```
1. EDA     → Explore the dataset + generate charts
2. Train   → Train & compare models
3. Predict → Predict a movie's success interactively
```

### Or run individual modules:
```bash
python eda.py            # Exploratory Data Analysis
python simple_train.py   # Train the model
python simple_predict.py # Make predictions
```

---

## 📈 Results

After training on the 144-movie dataset:

- **Random Forest Test Accuracy:** ~82–88%
- **5-Fold Cross-Validation:** ~80–86%
- **AUC-ROC:** ~0.85+

### Charts Generated

| Chart | Description |
|-------|-------------|
| `eda_charts/01_hit_vs_flop.png` | Pie chart of hit vs flop distribution |
| `eda_charts/02_genre_hit_rate.png` | Hit rate per genre |
| `eda_charts/03_budget_distribution.png` | Budget histogram: hits vs flops |
| `eda_charts/04_monthly_hit_rate.png` | Hit rate by release month |
| `eda_charts/05_feature_correlation.png` | Pearson correlation with success |
| `eda_charts/06_director_vs_cast.png` | Director rating vs cast popularity scatter |
| `train_charts/01_model_accuracy.png` | Model comparison bar chart |
| `train_charts/02_confusion_matrix.png` | Random Forest confusion matrix |
| `train_charts/03_feature_importance.png` | Feature importance scores |

---

## 🔑 Key Insights from EDA

- **Director reputation** and **cast popularity** are the strongest predictors of success.
- **Summer (May–Jul)** and **Holiday (Nov–Dec)** releases have higher hit rates.
- **Sequels** and franchise films often have built-in hype.
- Higher budgets do not guarantee success — strong story, music, and cast matter more.

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **scikit-learn** — ML models
- **pandas / numpy** — data processing
- **matplotlib** — visualizations
- **joblib** — model persistence
