"""
=================================================================
  AI-Based Movie Success Prediction — MODEL TRAINING
  Author  : Your Name

  Trains & compares 3 classifiers:
    • Logistic Regression
    • Decision Tree
    • Random Forest  ← saved as final model

  Run: python simple_train.py
=================================================================
"""

import pandas as pd
import numpy as np
from sklearn.ensemble          import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree              import DecisionTreeClassifier
from sklearn.linear_model      import LogisticRegression
from sklearn.preprocessing     import LabelEncoder, StandardScaler
from sklearn.model_selection   import train_test_split, cross_val_score
from sklearn.metrics           import (accuracy_score, classification_report,
                                       confusion_matrix, roc_auc_score)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib, os, warnings
warnings.filterwarnings("ignore")

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "movies.csv")
MODEL_DIR = os.path.join(BASE_DIR, "simple_model")
CHART_DIR = os.path.join(BASE_DIR, "train_charts")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

BG_COL, FG_COL, GRID_COL = "#0D1117", "#E6EDF3", "#21262D"
ACCENT = ["#4CAF50", "#2196F3", "#FF9800", "#F44336"]

plt.rcParams.update({
    "figure.facecolor": BG_COL, "axes.facecolor": BG_COL,
    "axes.edgecolor"  : GRID_COL, "axes.labelcolor": FG_COL,
    "xtick.color": FG_COL, "ytick.color": FG_COL,
    "text.color": FG_COL, "grid.color": GRID_COL,
})

FEATURES = ["genre","release_month","sequel","director_rating",
            "cast_popularity","based_on_book","budget_million"]
TARGET   = "success"
SEP      = "=" * 62

# ── load & preprocess ────────────────────────────────────────────
def load_data():
    df = pd.read_csv(DATA_PATH)
    le = LabelEncoder()
    df["genre"] = le.fit_transform(df["genre"])
    X = df[FEATURES]
    y = df[TARGET]
    return X, y, le

# ── model comparison ─────────────────────────────────────────────
def compare_models(X_train, X_test, y_train, y_test, X_scaled_train, X_scaled_test):
    models = {
        "Logistic Regression" : LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree"       : DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest"       : RandomForestClassifier(n_estimators=100, random_state=42,
                                                        max_depth=8, min_samples_leaf=2),
    }

    print(f"\n{'MODEL':25} {'Acc%':>6} {'AUC':>6} {'CV-Acc%':>8}")
    print("-" * 52)
    results = {}
    for name, clf in models.items():
        Xtr = X_scaled_train if name == "Logistic Regression" else X_train
        Xte = X_scaled_test  if name == "Logistic Regression" else X_test
        clf.fit(Xtr, y_train)
        y_pred = clf.predict(Xte)
        acc    = accuracy_score(y_test, y_pred) * 100
        auc    = roc_auc_score(y_test, clf.predict_proba(Xte)[:, 1])
        cv     = cross_val_score(clf, Xtr, y_train, cv=5,
                                 scoring="accuracy").mean() * 100
        results[name] = dict(clf=clf, acc=acc, auc=auc, cv=cv,
                             y_pred=y_pred)
        print(f"  {name:<23} {acc:>5.1f}%  {auc:>5.3f}  {cv:>6.1f}%")

    print("-" * 52)
    best_name = max(results, key=lambda k: results[k]["cv"])
    print(f"  ⭐  Best Model (by CV):  {best_name}")
    return results, best_name, models

# ── charts ───────────────────────────────────────────────────────
def save_charts(results, rf_model, X_test, y_test):
    # 1) Accuracy comparison bar
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(results.keys())
    accs  = [results[n]["acc"] for n in names]
    bars  = ax.bar(names, accs, color=ACCENT[:3], edgecolor=BG_COL)
    for bar, v in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.5, f"{v:.1f}%",
                ha="center", fontsize=11, color=FG_COL)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy %", fontsize=11)
    ax.set_title("Model Accuracy Comparison", fontsize=13, fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    p1 = os.path.join(CHART_DIR, "01_model_accuracy.png")
    plt.savefig(p1, dpi=120, bbox_inches="tight"); plt.close()

    # 2) Confusion matrix (Random Forest)
    cm  = confusion_matrix(y_test, results["Random Forest"]["y_pred"])
    fig, ax = plt.subplots(figsize=(5, 4))
    im  = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Flop","Hit"]); ax.set_yticklabels(["Flop","Hit"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Random Forest", fontsize=12, fontweight="bold")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    fontsize=16, color="white" if cm[i,j] > cm.max()/2 else BG_COL)
    plt.tight_layout()
    p2 = os.path.join(CHART_DIR, "02_confusion_matrix.png")
    plt.savefig(p2, dpi=120, bbox_inches="tight"); plt.close()

    # 3) Feature importance (Random Forest)
    importances = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    colors  = ["#4CAF50" if v == importances.max() else "#2196F3" for v in importances]
    ax.barh(importances.index, importances.values, color=colors, edgecolor=BG_COL)
    ax.set_title("Feature Importance — Random Forest", fontsize=12, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    p3 = os.path.join(CHART_DIR, "03_feature_importance.png")
    plt.savefig(p3, dpi=120, bbox_inches="tight"); plt.close()

    return p1, p2, p3

# ── main ─────────────────────────────────────────────────────────
def train():
    print(SEP)
    print("  AI MOVIE SUCCESS PREDICTOR — MODEL TRAINING")
    print(SEP)

    print("\n⏳  Loading dataset …")
    X, y, le = load_data()
    print(f"    Dataset : {len(X)} samples | {X.shape[1]} features")
    print(f"    Class   : {y.sum()} hits, {(y==0).sum()} flops")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    Xs_tr  = scaler.fit_transform(X_train)
    Xs_te  = scaler.transform(X_test)

    print("\n⏳  Comparing classifiers …\n")
    results, best_name, models = compare_models(
        X_train, X_test, y_train, y_test, Xs_tr, Xs_te)

    rf = results["Random Forest"]["clf"]

    # Detailed report for Random Forest
    y_pred_rf = results["Random Forest"]["y_pred"]
    print(f"\n{'─'*62}")
    print("  CLASSIFICATION REPORT — Random Forest")
    print(f"{'─'*62}")
    print(classification_report(y_test, y_pred_rf,
                                target_names=["Flop","Hit"]))

    # Save charts
    print("⏳  Generating training charts …")
    p1, p2, p3 = save_charts(results, rf, X_test, y_test)
    print(f"    ✔  {p1}")
    print(f"    ✔  {p2}")
    print(f"    ✔  {p3}")

    # Persist artifacts
    print("\n⏳  Saving model artifacts …")
    joblib.dump(rf,       os.path.join(MODEL_DIR, "simple_model.pkl"))
    joblib.dump(le,       os.path.join(MODEL_DIR, "simple_genre_encoder.pkl"))
    joblib.dump(FEATURES, os.path.join(MODEL_DIR, "simple_features.pkl"))
    joblib.dump(scaler,   os.path.join(MODEL_DIR, "simple_scaler.pkl"))
    print(f"    ✔  Model + encoder saved to  simple_model/")

    acc_rf = results["Random Forest"]["acc"]
    auc_rf = results["Random Forest"]["auc"]
    cv_rf  = results["Random Forest"]["cv"]
    print(f"\n{SEP}")
    print(f"  ✅  TRAINING COMPLETE")
    print(f"      Test Accuracy   : {acc_rf:.1f}%")
    print(f"      AUC-ROC         : {auc_rf:.3f}")
    print(f"      5-Fold CV Acc   : {cv_rf:.1f}%")
    print(f"\n  ➤   Run  python simple_predict.py  to make predictions")
    print(SEP)

if __name__ == "__main__":
    train()
