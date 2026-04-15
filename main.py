"""
=================================================================
  AI-Based Movie Success Prediction
  Author  : Your Name
  ─────────────────────────────────────────────────────────────
  MAIN LAUNCHER — run this file to access all project modules.

  Usage:  python main.py
=================================================================
"""

import os, sys, subprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BANNER = r"""
 __  __            _        _    ___                      _       
|  \/  | _____   _(_) ___  / \  |_ _|  _ __  _ __ ___  __| |
| |\/| |/ _ \ \ / / |/ _ \/ _ \  | |  | '_ \| '__/ _ \/ _` |
| |  | | (_) \ V /| |  __/ ___ \ | |  | |_) | | |  __/ (_| |
|_|  |_|\___/ \_/ |_|\___/_/   \_\___| | .__/|_|  \___|\__,_|
                                        |_|
      🎬  AI-Based Movie Success Predictor (Indian Context)
"""

SEP = "=" * 60

MENU = """
  ┌──────────────────────────────────────────────────┐
  │              MAIN MENU                           │
  ├──────────────────────────────────────────────────┤
  │  1.  Run EDA   — Explore the dataset & charts   │
  │  2.  Train     — Train & compare ML models      │
  │  3.  Predict   — Predict a new movie's success  │
  │  4.  Exit                                        │
  └──────────────────────────────────────────────────┘
"""

def run_script(name: str):
    path = os.path.join(BASE_DIR, name)
    print(f"\n{'─'*60}")
    print(f"  ▶  Running  {name} …")
    print(f"{'─'*60}\n")
    result = subprocess.run([sys.executable, path])
    if result.returncode != 0:
        print(f"\n  ⚠️   {name} exited with code {result.returncode}.")
    input("\n  Press Enter to return to menu …")

def main():
    while True:
        os.system("cls" if os.name == "nt" else "clear")
        print(BANNER)
        print(SEP)
        print(MENU)
        choice = input("  Enter choice (1-4): ").strip()

        if choice == "1":
            run_script("eda.py")
        elif choice == "2":
            run_script("simple_train.py")
        elif choice == "3":
            # Check model exists first
            model_path = os.path.join(BASE_DIR, "simple_model", "simple_model.pkl")
            if not os.path.exists(model_path):
                print("\n  ⚠️   Model not found! Please run option 2 (Train) first.")
                input("  Press Enter to continue …")
            else:
                run_script("simple_predict.py")
        elif choice in ("4", "q", "exit"):
            print(f"\n{SEP}")
            print("  Goodbye! 👋")
            print(f"{SEP}\n")
            sys.exit(0)
        else:
            input("  Invalid choice. Press Enter to try again …")

if __name__ == "__main__":
    main()
