"""
=================================================================
  AI-Based Movie Success Prediction — EXPLORATORY DATA ANALYSIS
  Author  : Your Name
  Run     : python eda.py
=================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — saves PNGs
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "movies.csv")
OUT_DIR   = os.path.join(BASE_DIR, "eda_charts")
os.makedirs(OUT_DIR, exist_ok=True)

# ── colour palette ──────────────────────────────────────────────
HIT_COL  = "#4CAF50"
FLOP_COL = "#F44336"
BG_COL   = "#0D1117"
FG_COL   = "#E6EDF3"
GRID_COL = "#21262D"

plt.rcParams.update({
    "figure.facecolor": BG_COL,
    "axes.facecolor"  : BG_COL,
    "axes.edgecolor"  : GRID_COL,
    "axes.labelcolor" : FG_COL,
    "xtick.color"     : FG_COL,
    "ytick.color"     : FG_COL,
    "text.color"      : FG_COL,
    "grid.color"      : GRID_COL,
    "font.family"     : "DejaVu Sans",
})

MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]

# ── helpers ─────────────────────────────────────────────────────
def bar_chart(ax, labels, values, colors, title, xlabel="", ylabel=""):
    bars = ax.bar(labels, values, color=colors, edgecolor=BG_COL, linewidth=0.8)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                f"{val:.1f}", ha="center", va="bottom", fontsize=9, color=FG_COL)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top","right"]].set_visible(False)

# ── main ────────────────────────────────────────────────────────
def main():
    df = pd.read_csv(DATA_PATH)

    SEP  = "=" * 60
    sep2 = "-" * 60

    print(SEP)
    print("  EXPLORATORY DATA ANALYSIS — Movie Success Prediction")
    print(SEP)

    # ── 1. Dataset overview ─────────────────────────────────────
    print(f"\n{'📊':>2}  Dataset Shape : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\n{'📋':>2}  Columns       : {', '.join(df.columns.tolist())}")

    print(f"\n{sep2}")
    print("  FIRST 5 ROWS")
    print(sep2)
    print(df.head().to_string(index=False))

    # ── 2. Class distribution ───────────────────────────────────
    counts = df["success"].value_counts()
    hits  = counts.get(1, 0)
    flops = counts.get(0, 0)
    total = hits + flops

    print(f"\n{sep2}")
    print("  CLASS DISTRIBUTION")
    print(sep2)
    print(f"  ✅  Hit Movies  : {hits:>4}  ({hits/total*100:.1f}%)")
    print(f"  ❌  Flop Movies : {flops:>4}  ({flops/total*100:.1f}%)")

    # ── 3. Statistics ───────────────────────────────────────────
    print(f"\n{sep2}")
    print("  FEATURE STATISTICS")
    print(sep2)
    print(df.describe().round(2).to_string())

    # ── 4. Genre analysis ───────────────────────────────────────
    genre_stats = (
        df.groupby("genre")["success"]
          .agg(["count","sum"])
          .rename(columns={"count":"total","sum":"hits"})
    )
    genre_stats["flops"]    = genre_stats["total"] - genre_stats["hits"]
    genre_stats["hit_rate"] = (genre_stats["hits"] / genre_stats["total"] * 100).round(1)
    genre_stats             = genre_stats.sort_values("hit_rate", ascending=False)

    print(f"\n{sep2}")
    print("  GENRE BREAKDOWN  (sorted by hit-rate)")
    print(sep2)
    print(genre_stats.to_string())

    # ── 5. Budget analysis ──────────────────────────────────────
    avg_budget = df.groupby("success")["budget_million"].mean().round(2)
    print(f"\n{sep2}")
    print("  BUDGET  (Avg $M)")
    print(sep2)
    print(f"  Flop avg: ₹{avg_budget.get(0, 0):.1f} Cr")
    print(f"  Hit avg : ₹{avg_budget.get(1, 0):.1f} Cr")

    # ── 6. Month analysis ───────────────────────────────────────
    month_hits = df[df.success==1]["release_month"].value_counts().sort_index()
    month_all  = df["release_month"].value_counts().sort_index()
    hit_rate_m = (month_hits / month_all * 100).fillna(0)

    print(f"\n{sep2}")
    print("  RELEASE MONTH — HIT RATE (%)")
    print(sep2)
    for m, r in hit_rate_m.items():
        bar = "█" * int(r / 5)
        print(f"  {MONTH_NAMES[m-1]:>3}  {r:5.1f}%  {bar}")

    # ── 7. Correlations ─────────────────────────────────────────
    numeric_cols = ["budget_million","runtime_min","director_rating",
                    "cast_popularity","marketing_budget_million","release_month",
                    "sequel","based_on_book","success"]
    corr = df[numeric_cols].corr()["success"].drop("success").sort_values(ascending=False)

    print(f"\n{sep2}")
    print("  CORRELATION WITH SUCCESS")
    print(sep2)
    for feat, val in corr.items():
        bar = "▮" * int(abs(val) * 20)
        sign = "+" if val >= 0 else "-"
        print(f"  {feat:<30} {sign}{abs(val):.3f}  {bar}")

    print(f"\n{sep2}")
    print("  DATA QUALITY")
    print(sep2)
    missing = df.isnull().sum().sum()
    print(f"  Missing values: {missing}  {'✅ Clean dataset!' if missing == 0 else '⚠️ Check required'}")

    # ═══════════════════════════════════════════════════════════
    #                       CHARTS
    # ═══════════════════════════════════════════════════════════
    print(f"\n{sep2}")
    print("  GENERATING CHARTS …")

    # — Chart 1: Hit vs Flop pie ────────────────────────────────
    fig, ax = plt.subplots(figsize=(5, 5))
    wedges, texts, autotexts = ax.pie(
        [hits, flops],
        labels=["Hit", "Flop"],
        colors=[HIT_COL, FLOP_COL],
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops=dict(edgecolor=BG_COL, linewidth=2),
    )
    for t in texts + autotexts:
        t.set_color(FG_COL)
        t.set_fontsize(13)
    ax.set_title("Hit vs Flop Distribution", fontsize=15, fontweight="bold", pad=14)
    p = os.path.join(OUT_DIR, "01_hit_vs_flop.png")
    plt.savefig(p, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✔  {p}")

    # — Chart 2: Genre hit-rate bar ─────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    colors  = [HIT_COL if r >= 50 else FLOP_COL for r in genre_stats["hit_rate"]]
    bar_chart(ax, genre_stats.index, genre_stats["hit_rate"], colors,
              "Hit Rate (%) by Genre", "Genre", "Hit Rate (%)")
    ax.axhline(50, color="white", linestyle="--", alpha=0.4, linewidth=1)
    plt.tight_layout()
    p = os.path.join(OUT_DIR, "02_genre_hit_rate.png")
    plt.savefig(p, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✔  {p}")

    # — Chart 3: Budget distribution (hit vs flop) ─────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df[df.success==1]["budget_million"], bins=15, color=HIT_COL,
            alpha=0.7, label="Hit", edgecolor=BG_COL)
    ax.hist(df[df.success==0]["budget_million"], bins=15, color=FLOP_COL,
            alpha=0.7, label="Flop", edgecolor=BG_COL)
    ax.set_title("Budget Distribution: Hit vs Flop", fontsize=13, fontweight="bold")
    ax.set_xlabel("Budget (₹ Crores)", fontsize=11)
    ax.set_ylabel("Number of Movies", fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    p = os.path.join(OUT_DIR, "03_budget_distribution.png")
    plt.savefig(p, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✔  {p}")

    # — Chart 4: Monthly release hit-rate ──────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    months  = sorted(hit_rate_m.index)
    rates   = [hit_rate_m[m] for m in months]
    colors2 = [HIT_COL if r >= 50 else FLOP_COL for r in rates]
    bar_chart(ax, [MONTH_NAMES[m-1] for m in months], rates, colors2,
              "Monthly Release — Hit Rate (%)", "Month", "Hit Rate (%)")
    ax.axhline(50, color="white", linestyle="--", alpha=0.4, linewidth=1)
    plt.tight_layout()
    p = os.path.join(OUT_DIR, "04_monthly_hit_rate.png")
    plt.savefig(p, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✔  {p}")

    # — Chart 5: Feature correlation bar ───────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    colors3 = [HIT_COL if v >= 0 else FLOP_COL for v in corr.values]
    bars    = ax.barh(corr.index, corr.values, color=colors3, edgecolor=BG_COL)
    ax.axvline(0, color="white", linewidth=0.8)
    ax.set_title("Feature Correlation with Success", fontsize=13, fontweight="bold")
    ax.set_xlabel("Pearson Correlation", fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top","right"]].set_visible(False)
    pos_patch = mpatches.Patch(color=HIT_COL, label="Positive → more likely hit")
    neg_patch = mpatches.Patch(color=FLOP_COL, label="Negative → less likely hit")
    ax.legend(handles=[pos_patch, neg_patch], fontsize=9)
    plt.tight_layout()
    p = os.path.join(OUT_DIR, "05_feature_correlation.png")
    plt.savefig(p, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✔  {p}")

    # — Chart 6: Director rating vs success scatter ────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    hits_df  = df[df.success==1]
    flops_df = df[df.success==0]
    ax.scatter(flops_df["director_rating"], flops_df["cast_popularity"],
               c=FLOP_COL, alpha=0.7, s=60, label="Flop", edgecolors="none")
    ax.scatter(hits_df["director_rating"],  hits_df["cast_popularity"],
               c=HIT_COL,  alpha=0.7, s=60, label="Hit",  edgecolors="none")
    ax.set_title("Director Rating vs Cast Popularity", fontsize=13, fontweight="bold")
    ax.set_xlabel("Director Reputation (1-10)", fontsize=11)
    ax.set_ylabel("Cast Popularity (1-10)", fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.2)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    p = os.path.join(OUT_DIR, "06_director_vs_cast.png")
    plt.savefig(p, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✔  {p}")

    print(f"\n{SEP}")
    print(f"  EDA COMPLETE — {len(os.listdir(OUT_DIR))} charts saved → eda_charts/")
    print(SEP)


if __name__ == "__main__":
    main()
