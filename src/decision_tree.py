

# ====================================================
# decision_tree.py
# Train one Decision Tree model and save it for the GUI
# ====================================================

from pathlib import Path
import joblib

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)

from preprocessing import (
    load_datasets,
    split_features_target,
    create_preprocessor
)

PROJECT_DIR = Path(__file__).resolve().parent.parent

def train_decision_tree():

    # Load and clean the datasets
    train_df, test_df = load_datasets()

    # Separate features and target
    X_train, y_train, X_test, y_test = split_features_target(
    train_df,
    test_df
    )
    # Create preprocessing pipeline
    preprocessor = create_preprocessor(
        X_train,
        scale_numeric=False
    )

    # Build ONE Decision Tree model
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            random_state=42,
            class_weight=None
        ))
    ])

    # Train
    print("\nTraining Decision Tree...")
    model.fit(X_train, y_train)

    # Evaluate
    predictions = model.predict(X_test)

    print("\nMODEL EVALUATION")
    print("------------------------------")
    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Macro F1:", f1_score(
        y_test, predictions, average="macro"
    ))
    print("Weighted F1:", f1_score(
        y_test, predictions, average="weighted"
    ))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Save the complete pipeline, including preprocessing
    project_dir = Path(__file__).resolve().parent.parent
    model_dir = project_dir / "models"
    model_dir.mkdir(exist_ok=True)

    model_path = model_dir / "decision_tree_pipeline.joblib"

    joblib.dump(model, model_path)

    print("\nModel saved successfully:")
    print(model_path)

    return model



if __name__ == "__main__":
    train_decision_tree()
