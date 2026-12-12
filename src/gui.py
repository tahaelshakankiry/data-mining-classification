
# ==========================================================
# gui.py
# Network Intrusion Detection System
# Algorithm: Decision Tree Classifier
# ==========================================================

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from pathlib import Path
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ==========================================================
# 1. LOAD TRAINED MODEL
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_DIR / "models" / "decision_tree_pipeline.joblib"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Model not found. Run main.py first."
    )

model = joblib.load(MODEL_PATH)

preprocessor = model.named_steps["preprocessor"]

# Original input feature names expected by the pipeline
FEATURES = list(preprocessor.feature_names_in_)


# ==========================================================
# 2. GET NUMERICAL AND CATEGORICAL FEATURES
# ==========================================================

numeric_features = []
categorical_features = []

for name, transformer, columns in preprocessor.transformers_:

    if name == "num":
        numeric_features = list(columns)

    elif name == "cat":
        categorical_features = list(columns)


# Get categories learned by OneHotEncoder
encoder = (
    preprocessor
    .named_transformers_["cat"]
    .named_steps["encoder"]
)

categorical_options = {
    column: list(categories)
    for column, categories in zip(
        categorical_features,
        encoder.categories_
    )
}


# ==========================================================
# 3. GLOBAL VARIABLES
# ==========================================================

loaded_data = None
prediction_results = None
evaluation_results = None

manual_entries = {}


# ==========================================================
# 4. HELPER FUNCTIONS
# ==========================================================

def clear_table(table):

    for item in table.get_children():
        table.delete(item)


def get_model_input(df):

    missing = [
        column for column in FEATURES
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing required features:\n"
            + ", ".join(missing)
        )

    # Select features in exactly the training order
    return df[FEATURES].copy()


def create_table(parent, columns):

    frame = ttk.Frame(parent)

    table = ttk.Treeview(
        frame,
        columns=columns,
        show="headings",
        height=12
    )

    scrollbar_y = ttk.Scrollbar(
        frame,
        orient="vertical",
        command=table.yview
    )

    scrollbar_x = ttk.Scrollbar(
        frame,
        orient="horizontal",
        command=table.xview
    )

    table.configure(
        yscrollcommand=scrollbar_y.set,
        xscrollcommand=scrollbar_x.set
    )

    for column in columns:
        table.heading(column, text=column)
        table.column(column, width=160, anchor="center")

    scrollbar_y.pack(side="right", fill="y")
    scrollbar_x.pack(side="bottom", fill="x")

    table.pack(fill="both", expand=True)

    frame.pack(fill="both", expand=True)

    return table


# ==========================================================
# 5. MANUAL PREDICTION
# ==========================================================

def create_manual_tab(parent):

    global manual_entries

    # Scrollable feature form
    canvas = tk.Canvas(parent, highlightthickness=0)

    scrollbar = ttk.Scrollbar(
        parent,
        orient="vertical",
        command=canvas.yview
    )

    form_frame = ttk.Frame(canvas, padding=15)

    form_frame.bind(
        "<Configure>",
        lambda event: canvas.configure(
            scrollregion=canvas.bbox("all")
        )
    )

    canvas.create_window(
        (0, 0),
        window=form_frame,
        anchor="nw"
    )

    canvas.configure(yscrollcommand=scrollbar.set)

    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    ttk.Label(
        form_frame,
        text="Enter Network Traffic Features",
        font=("Arial", 17, "bold")
    ).grid(
        row=0, column=0, columnspan=3,
        pady=15, sticky="w"
    )

    ttk.Label(
        form_frame,
        text="Complete all 42 features to classify a new network record.",
        foreground="gray"
    ).grid(
        row=1, column=0, columnspan=3,
        pady=5, sticky="w"
    )

    manual_entries = {}

    for index, feature in enumerate(FEATURES):

        row = 2 + index // 3
        column = index % 3

        cell = ttk.Frame(form_frame, padding=8)

        cell.grid(
            row=row,
            column=column,
            sticky="nsew"
        )

        ttk.Label(
            cell,
            text=feature,
            font=("Arial", 9, "bold")
        ).pack(anchor="w")

        if feature in categorical_features:

            widget = ttk.Combobox(
                cell,
                width=23,
                state="readonly",
                values=[
                    str(value)
                    for value in categorical_options[feature]
                ]
            )

            if len(widget["values"]) > 0:
                widget.current(0)

        else:

            widget = ttk.Entry(
                cell,
                width=26
            )

            widget.insert(0, "0")

        widget.pack(fill="x", pady=4)

        manual_entries[feature] = widget

    predict_button = ttk.Button(
        form_frame,
        text="Predict Attack Category",
        command=manual_prediction
    )

    predict_button.grid(
        row=2 + (len(FEATURES) + 2) // 3,
        column=0,
        columnspan=3,
        pady=20
    )

    global manual_result_label

    manual_result_label = ttk.Label(
        form_frame,
        text="Prediction will appear here.",
        font=("Arial", 15, "bold")
    )

    manual_result_label.grid(
        row=3 + (len(FEATURES) + 2) // 3,
        column=0,
        columnspan=3,
        pady=15
    )


def manual_prediction():

    try:

        record = {}

        for feature, widget in manual_entries.items():

            value = widget.get().strip()

            if value == "":
                raise ValueError(
                    f"Please enter a value for {feature}."
                )

            if feature in numeric_features:
                record[feature] = float(value)

            else:
                record[feature] = value

        input_df = pd.DataFrame(
            [record],
            columns=FEATURES
        )

        prediction = model.predict(input_df)[0]

        manual_result_label.config(
            text=f"Predicted Category: {prediction}",
            foreground=(
                "green" if prediction == "Normal"
                else "red"
            )
        )

    except ValueError as error:

        messagebox.showerror(
            "Invalid Input",
            str(error)
        )

    except Exception as error:

        messagebox.showerror(
            "Prediction Error",
            str(error)
        )


# ==========================================================
# 6. CSV PREDICTION
# ==========================================================

def create_prediction_tab(parent):

    global prediction_table
    global prediction_status

    button_frame = ttk.Frame(parent, padding=10)
    button_frame.pack(fill="x")

    ttk.Button(
        button_frame,
        text="Load New CSV",
        command=load_csv
    ).pack(side="left", padx=5)

    ttk.Button(
        button_frame,
        text="Predict Records",
        command=predict_csv
    ).pack(side="left", padx=5)

    ttk.Button(
        button_frame,
        text="Export Predictions",
        command=export_predictions
    ).pack(side="left", padx=5)

    prediction_status = ttk.Label(
        parent,
        text="Load a CSV containing network traffic features.",
        padding=10
    )

    prediction_status.pack(anchor="w")

    prediction_table = create_table(
        parent,
        ["Actual Attack", "Predicted Attack"]
    )


def load_csv():

    global loaded_data, prediction_results

    file_path = filedialog.askopenfilename(
        title="Select Network Traffic CSV",
        filetypes=[("CSV files", "*.csv")]
    )

    if not file_path:
        return

    try:

        loaded_data = pd.read_csv(file_path)

        # Validate required columns
        get_model_input(loaded_data)

        prediction_results = None

        clear_table(prediction_table)

        prediction_status.config(
            text=f"Loaded {len(loaded_data)} records."
        )

        messagebox.showinfo(
            "Success",
            "CSV loaded successfully!"
        )

    except Exception as error:

        loaded_data = None

        messagebox.showerror(
            "File Error",
            str(error)
        )


def predict_csv():

    global prediction_results

    if loaded_data is None:

        messagebox.showwarning(
            "Warning",
            "Load a CSV file first."
        )

        return

    try:

        X = get_model_input(loaded_data)

        predictions = model.predict(X)

        prediction_results = loaded_data.copy()

        prediction_results["Predicted_Attack"] = predictions

        # Display actual and predicted if labels exist
        columns = ["Predicted_Attack"]

        if "attack_cat" in prediction_results.columns:
            columns.insert(0, "attack_cat")

        prediction_table.configure(columns=columns)

        for column in columns:
            prediction_table.heading(
                column, text=column
            )
            prediction_table.column(
                column, width=200, anchor="center"
            )

        clear_table(prediction_table)

        for _, row in prediction_results.head(500).iterrows():

            prediction_table.insert(
                "",
                "end",
                values=[row[column] for column in columns]
            )

        prediction_status.config(
            text=f"Predictions completed: {len(predictions)} records."
        )

        messagebox.showinfo(
            "Prediction Complete",
            f"Successfully predicted {len(predictions)} records."
        )

    except Exception as error:

        messagebox.showerror(
            "Prediction Error",
            str(error)
        )


def export_predictions():

    if prediction_results is None:

        messagebox.showwarning(
            "Warning",
            "Run predictions first."
        )

        return

    file_path = filedialog.asksaveasfilename(
        defaultextension=".csv",
        initialfile="attack_predictions.csv",
        filetypes=[("CSV files", "*.csv")]
    )

    if file_path:

        prediction_results.to_csv(
            file_path,
            index=False
        )

        messagebox.showinfo(
            "Export Complete",
            "Predictions exported successfully!"
        )


# ==========================================================
# 7. MODEL EVALUATION
# ==========================================================

def create_evaluation_tab(parent):

    global evaluation_status
    global metrics_frame
    global chart_frame
    global evaluation_table

    controls = ttk.Frame(parent, padding=10)
    controls.pack(fill="x")

    ttk.Button(
        controls,
        text="Load Labeled Test CSV",
        command=evaluate_model
    ).pack(side="left", padx=5)

    evaluation_status = ttk.Label(
        parent,
        text="Load a labeled dataset to evaluate the model.",
        padding=10
    )

    evaluation_status.pack(anchor="w")

    metrics_frame = ttk.Frame(parent, padding=10)
    metrics_frame.pack(fill="x")

    chart_frame = ttk.Frame(parent, padding=10)
    chart_frame.pack(fill="both", expand=True)

    evaluation_table = create_table(
        parent,
        ["Attack Category", "Precision", "Recall", "F1-Score", "Support"]
    )


def evaluate_model():

    global evaluation_results

    file_path = filedialog.askopenfilename(
        title="Select Labeled Testing Dataset",
        filetypes=[("CSV files", "*.csv")]
    )

    if not file_path:
        return

    try:

        df = pd.read_csv(file_path)

        if "attack_cat" not in df.columns:
            raise ValueError(
                "This dataset has no actual attack_cat column. "
                "Use a labeled testing dataset."
            )

        X = get_model_input(df)

        y_actual = df["attack_cat"]

        y_predicted = model.predict(X)

        evaluation_results = pd.DataFrame({
            "Actual": y_actual,
            "Predicted": y_predicted
        })

        # Calculate metrics
        accuracy = accuracy_score(y_actual, y_predicted)

        macro_f1 = f1_score(
            y_actual, y_predicted,
            average="macro",
            zero_division=0
        )

        precision = precision_score(
            y_actual, y_predicted,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_actual, y_predicted,
            average="weighted",
            zero_division=0
        )

        evaluation_status.config(
            text=f"Evaluation completed on {len(df)} records."
        )

        # Display metrics
        for widget in metrics_frame.winfo_children():
            widget.destroy()

        metric_values = [
            ("Accuracy", accuracy),
            ("Macro F1", macro_f1),
            ("Weighted Precision", precision),
            ("Weighted Recall", recall)
        ]

        for index, (name, value) in enumerate(metric_values):

            card = ttk.LabelFrame(
                metrics_frame,
                text=name,
                padding=12
            )

            card.grid(
                row=0,
                column=index,
                padx=5,
                sticky="nsew"
            )

            ttk.Label(
                card,
                text=f"{value:.4f}",
                font=("Arial", 14, "bold")
            ).pack()

            metrics_frame.columnconfigure(
                index, weight=1
            )

        # Display classification report
        report = classification_report(
            y_actual,
            y_predicted,
            output_dict=True,
            zero_division=0
        )

        for item in evaluation_table.get_children():
            evaluation_table.delete(item)

        for category, values in report.items():

            if not isinstance(values, dict):
                continue

            if "f1-score" not in values:
                continue

            evaluation_table.insert(
                "",
                "end",
                values=(
                    category,
                    f"{values['precision']:.3f}",
                    f"{values['recall']:.3f}",
                    f"{values['f1-score']:.3f}",
                    int(values["support"])
                )
            )

        # Draw charts
        draw_evaluation_charts(
            y_actual,
            y_predicted
        )

        messagebox.showinfo(
            "Evaluation Complete",
            "Evaluation metrics and charts generated!"
        )

    except Exception as error:

        messagebox.showerror(
            "Evaluation Error",
            str(error)
        )


# ==========================================================
# 8. VISUALIZE ACTUAL VS PREDICTED
# ==========================================================

def draw_evaluation_charts(y_actual, y_predicted):

    for widget in chart_frame.winfo_children():
        widget.destroy()

    categories = sorted(
        set(y_actual) | set(y_predicted)
    )

    # Create two charts
    figure = Figure(
        figsize=(12, 5),
        dpi=100
    )

    # -----------------------------------------------
    # Chart 1: Confusion Matrix
    # -----------------------------------------------

    ax1 = figure.add_subplot(121)

    matrix = confusion_matrix(
        y_actual,
        y_predicted,
        labels=categories
    )

    image = ax1.imshow(
        matrix,
        interpolation="nearest",
        cmap="Blues"
    )

    figure.colorbar(
        image,
        ax=ax1,
        fraction=0.046,
        pad=0.04
    )

    ax1.set_title("Confusion Matrix")
    ax1.set_xlabel("Predicted Category")
    ax1.set_ylabel("Actual Category")

    ax1.set_xticks(range(len(categories)))
    ax1.set_yticks(range(len(categories)))

    ax1.set_xticklabels(
        categories,
        rotation=90,
        fontsize=7
    )

    ax1.set_yticklabels(
        categories,
        fontsize=7
    )

    # -----------------------------------------------
    # Chart 2: Actual vs Predicted Counts
    # -----------------------------------------------

    ax2 = figure.add_subplot(122)

    actual_counts = (
        y_actual.value_counts()
        .reindex(categories, fill_value=0)
    )

    predicted_counts = (
        pd.Series(y_predicted)
        .value_counts()
        .reindex(categories, fill_value=0)
    )

    x = range(len(categories))
    width = 0.4

    ax2.bar(
        [i - width / 2 for i in x],
        actual_counts.values,
        width,
        label="Actual"
    )

    ax2.bar(
        [i + width / 2 for i in x],
        predicted_counts.values,
        width,
        label="Predicted"
    )

    ax2.set_title("Actual vs Predicted Counts")
    ax2.set_ylabel("Number of Records")
    ax2.set_xticks(list(x))

    ax2.set_xticklabels(
        categories,
        rotation=90,
        fontsize=7
    )

    ax2.legend()

    figure.tight_layout()

    chart = FigureCanvasTkAgg(
        figure,
        master=chart_frame
    )

    chart.draw()

    chart.get_tk_widget().pack(
        fill="both",
        expand=True
    )


# ==========================================================
# 9. MAIN WINDOW
# ==========================================================

root = tk.Tk()

root.title(
    "Network Intrusion Detection System"
)

root.geometry("1250x850")

root.configure(bg="#f0f2f5")


# Application title
title = ttk.Label(
    root,
    text="Network Intrusion Detection System",
    font=("Arial", 22, "bold")
)

title.pack(pady=15)


subtitle = ttk.Label(
    root,
    text="UNSW-NB15 | Decision Tree Classifier"
)

subtitle.pack(pady=5)


# Create notebook tabs
notebook = ttk.Notebook(root)

notebook.pack(
    fill="both",
    expand=True,
    padx=15,
    pady=15
)


# Tab 1: Manual Prediction
manual_tab = ttk.Frame(notebook)

notebook.add(
    manual_tab,
    text="Manual Prediction"
)

create_manual_tab(manual_tab)


# Tab 2: CSV Prediction
prediction_tab = ttk.Frame(notebook)

notebook.add(
    prediction_tab,
    text="CSV Prediction"
)

create_prediction_tab(prediction_tab)


# Tab 3: Evaluation
evaluation_tab = ttk.Frame(notebook)

notebook.add(
    evaluation_tab,
    text="Model Evaluation"
)

create_evaluation_tab(evaluation_tab)


# Start application
root.mainloop()
