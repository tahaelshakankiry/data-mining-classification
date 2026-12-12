
# =====================================================
# MAIN.PY
# Complete Network Intrusion Detection System
# =====================================================

from pathlib import Path
import sys
import subprocess

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent
SRC_DIR = PROJECT_DIR / "src"

# Allow Python to import files from src
sys.path.insert(0, str(SRC_DIR))


def main():

    print("=" * 60)
    print("NETWORK INTRUSION DETECTION SYSTEM")
    print("=" * 60)

    # -----------------------------------------------
    # STEP 1: Import modules
    # -----------------------------------------------

    print("\n[1/5] Loading project modules...")

    from decision_tree import train_decision_tree

    print("Modules loaded successfully!")

    # -----------------------------------------------
    # STEP 2: Train and evaluate Decision Tree
    # -----------------------------------------------

    print("\n[2/5] Cleaning, preprocessing and training...")

    model = train_decision_tree()

    if model is None:
        raise RuntimeError("Model training failed.")

    print("\nDecision Tree trained successfully!")

    # -----------------------------------------------
    # STEP 3: Verify saved model
    # -----------------------------------------------

    print("\n[3/5] Checking saved model...")

    model_path = (
        PROJECT_DIR /
        "models" /
        "decision_tree_pipeline.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            "Trained model was not saved."
        )

    print("Model saved successfully!")

    # -----------------------------------------------
    # STEP 4: Open GUI
    # -----------------------------------------------

    print("\n[4/5] Starting graphical interface...")

    gui_path = SRC_DIR / "gui.py"

    print("\n[5/5] Launching application...")

    subprocess.run(
        [sys.executable, str(gui_path)],
        cwd=PROJECT_DIR,
        check=True
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\n" + "=" * 60)
        print("APPLICATION ERROR")
        print("=" * 60)

        print(error)

        input("\nPress Enter to exit...")
