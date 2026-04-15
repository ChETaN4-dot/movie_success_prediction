"""
=================================================================
  AI-Based Movie Success Prediction — INTERACTIVE PREDICTOR
  Author  : Your Name

  Run: python simple_predict.py
=================================================================
"""

import joblib, os, re, sys
import pandas as pd

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "simple_model")

MODEL_PATH = os.path.join(MODEL_DIR, "simple_model.pkl")
ENC_PATH   = os.path.join(MODEL_DIR, "simple_genre_encoder.pkl")
FEAT_PATH  = os.path.join(MODEL_DIR, "simple_features.pkl")

MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]

TIPS = {
    "summer"  : "☀️  Summer blockbuster season (May–Jul) — historically strong!",
    "holiday" : "🎄  Holiday season release (Nov–Dec) — great for family films.",
    "sequel"  : "🎬  Sequels from established franchises tend to perform well.",
    "book"    : "📚  Beloved source material brings in a built-in fanbase.",
    "budget"  : "💰  Higher budgets (₹150+ Cr) usually signal more marketing muscle.",
}

SEP  = "=" * 56
SEP2 = "-" * 56


def is_sequel_by_name(title: str) -> int:
    patterns = [
        r'\b(II|III|IV|V|VI|VII|VIII|IX|X)\b',
        r'\d+$',
        r'\b(Part|Chapter|Volume|Vol|Return|Again|Reloaded|Revolution|Forever|Beyond)\b',
        r':',
    ]
    return 1 if any(re.search(p, title, re.I) for p in patterns) else 0


def star_bar(value: float, scale: float = 10.0, width: int = 20) -> str:
    filled = int(round(value / scale * width))
    return "█" * filled + "░" * (width - filled)


def confidence_label(prob: float) -> str:
    if prob >= 0.80: return "🔥 VERY HIGH"
    if prob >= 0.65: return "✅ HIGH"
    if prob >= 0.50: return "🟡 MODERATE"
    if prob >= 0.35: return "🟠 LOW"
    return "🔴 VERY LOW"


def key_factors(genre_enc, month, sequel, d_rat, c_pop, is_ip, budget,
                importances, feat_names) -> list[str]:
    """Return top contributing insights as human-readable strings."""
    insights = []
    if d_rat >= 8.0:
        insights.append("🎯 Strong director reputation boosts success chances.")
    if c_pop >= 8.5:
        insights.append("⭐ High-profile cast drives audience interest.")
    if month in [5, 6, 7]:
        insights.append(TIPS["summer"])
    elif month in [11, 12]:
        insights.append(TIPS["holiday"])
    if sequel:
        insights.append(TIPS["sequel"])
    if is_ip:
        insights.append(TIPS["book"])
    if budget >= 150:
        insights.append(TIPS["budget"])
    return insights


def predict():
    if not os.path.exists(MODEL_PATH):
        print("\n❌  Model not found.")
        print("    Please run first:  python simple_train.py\n")
        return

    model      = joblib.load(MODEL_PATH)
    le         = joblib.load(ENC_PATH)
    feat_names = joblib.load(FEAT_PATH)
    importances = model.feature_importances_
    valid_genres = sorted(le.classes_)

    print(f"\n{SEP}")
    print("  🎬  AI MOVIE SUCCESS PREDICTOR")
    print("      Powered by Random Forest  |  144-movie dataset")
    print(SEP)
    print("  Type 'q' at any prompt to quit.\n")

    session = 0

    while True:
        session += 1
        print(f"{SEP2}")
        print(f"  PREDICTION #{session}")
        print(SEP2)

        # ── Title ───────────────────────────────────────────────
        title = input("  1. Movie Title          : ").strip()
        if title.lower() in ("q", "quit", ""):
            break

        # ── Genre ───────────────────────────────────────────────
        print(f"\n     Available Genres: {', '.join(valid_genres)}")
        genre_raw = input("  2. Genre                : ").strip().title()
        genre = valid_genres[0]
        for g in valid_genres:
            if g.lower() in genre_raw.lower():
                genre = g; break
        print(f"     → Using: {genre}")

        # ── Month ───────────────────────────────────────────────
        m_str = input("  3. Release Month (1–12) : ").strip()
        try:
            month = max(1, min(12, int(m_str)))
        except ValueError:
            month = 6
        print(f"     → {MONTH_NAMES[month-1]}")

        # ── Budget ──────────────────────────────────────────────
        b_str = input("  4. Budget (₹ Crores, e.g. 120): ").strip()
        try:
            budget = float(b_str)
            if budget <= 0: budget = 80.0
        except ValueError:
            budget = 80.0

        # ── Based on IP ─────────────────────────────────────────
        ip_str = input("  5. Based on Book/IP? (y/n): ").strip().lower()
        is_ip  = 1 if ip_str == "y" else 0

        # ── Director & Cast ─────────────────────────────────────
        print("\n     Rate 1–10 (press Enter for default = 7.0):")
        try:
            d_rat = float(input("  6. Director Reputation  : ") or 7.0)
            c_pop = float(input("  7. Cast / Star Power    : ") or 7.0)
            d_rat = max(1.0, min(10.0, d_rat))
            c_pop = max(1.0, min(10.0, c_pop))
        except ValueError:
            d_rat = c_pop = 7.0

        # ── Sequel detection ────────────────────────────────────
        sequel = is_sequel_by_name(title)

        # ── Build feature vector ────────────────────────────────
        genre_enc = le.transform([genre])[0]
        row = {
            "genre"           : genre_enc,
            "release_month"   : month,
            "sequel"          : sequel,
            "director_rating" : d_rat,
            "cast_popularity" : c_pop,
            "based_on_book"   : is_ip,
            "budget_million"  : budget,
        }
        X = pd.DataFrame([[row[f] for f in feat_names]], columns=feat_names)

        prob    = model.predict_proba(X)[0][1]
        verdict = "🟢  HIT" if prob >= 0.50 else "🔴  FLOP"
        conf    = confidence_label(prob)

        # ── Results ─────────────────────────────────────────────
        print(f"\n{SEP}")
        print(f"  PREDICTION RESULT — {title}")
        print(SEP)
        print(f"  Verdict          :  {verdict}")
        print(f"  Success Probability : {prob:.1%}  {star_bar(prob, 1.0)}")
        print(f"  Confidence Level :  {conf}")
        print()
        print(f"  ── Inputs Summary ──────────────────────────────")
        print(f"  Genre            : {genre}")
        print(f"  Release Month    : {MONTH_NAMES[month-1]}")
        print(f"  Budget           : ₹{budget:.0f} Cr")
        print(f"  Sequel           : {'Yes (auto-detected)' if sequel else 'No'}")
        print(f"  Based on IP/Book : {'Yes' if is_ip else 'No'}")
        print(f"  Director Rating  : {d_rat:.1f}/10  {star_bar(d_rat)}")
        print(f"  Cast Popularity  : {c_pop:.1f}/10  {star_bar(c_pop)}")

        insights = key_factors(genre_enc, month, sequel, d_rat, c_pop,
                               is_ip, budget, importances, feat_names)
        if insights:
            print(f"\n  ── Key Insights ────────────────────────────────")
            for tip in insights:
                print(f"  {tip}")

        print(SEP)
        again = input("\n  Predict another movie? (y/n): ").strip().lower()
        if again != "y":
            break

    print(f"\n{SEP}")
    print(f"  Thanks for using the AI Movie Predictor!  🎬")
    print(f"  Total predictions this session: {session}")
    print(SEP + "\n")


if __name__ == "__main__":
    predict()
