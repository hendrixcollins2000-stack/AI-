import pandas as pd
from pathlib import Path

# Reading the CSV file
folder = Path(__file__).resolve().parent
csv_files = list(folder.glob("*.csv"))

if not csv_files:
    print("CSV file not found. Put it in the same folder as this Python file.")
    raise SystemExit

car_files = [f for f in csv_files if "car" in f.name.lower()]
csv_path = car_files[0] if car_files else csv_files[0]

print("Reading file:", csv_path.name)

# Dataset column names
columns = [
    "buying", "maint", "doors",
    "persons", "lug_boot", "safety", "class"
]

# Read CSV
data = pd.read_csv(csv_path)

# If CSV has no headers, add them
if not set(columns).issubset(data.columns):
    data = pd.read_csv(csv_path, header=None)
    data.columns = columns

# Clean data
for c in columns:
    data[c] = data[c].astype(str).str.strip()

data = data.dropna().reset_index(drop=True)

print("Dataset loaded successfully!")
print("Total records:", len(data))


# ALGORITHM 1: EXPLICIT RULE-BASED AI
def algorithm1(row):

    if row["persons"] == "2" or row["safety"] == "low":
        return "unacc"

    if (
        row["safety"] == "high"
        and row["persons"] == "more"
        and row["buying"] == "low"
        and row["maint"] == "low"
        and row["lug_boot"] == "big"
    ):
        return "vgood"

    if (
        row["safety"] == "high"
        and row["persons"] == "more"
        and row["buying"] in ["low", "med"]
        and row["maint"] in ["low", "med"]
    ):
        return "good"

    if (
        row["safety"] == "high"
        and row["persons"] in ["4", "more"]
        and row["buying"] == "low"
    ):
        return "acc"

    if row["buying"] == "vhigh" or row["maint"] == "vhigh":
        return "unacc"

    return "acc"


# ALGORITHM 2: WEIGHTED RULE-BASED AI
def algorithm2(row):

    score = 0

    score += {"low": 0, "med": 2, "high": 4}[row["safety"]]

    score += {"2": 0, "4": 2, "more": 4}[row["persons"]]

    price_points = {
        "vhigh": 0,
        "high": 1,
        "med": 2,
        "low": 3
    }

    score += price_points[row["buying"]]
    score += price_points[row["maint"]]

    score += {
        "small": 0,
        "med": 1,
        "big": 2
    }[row["lug_boot"]]

    if row["safety"] == "low" or row["persons"] == "2":
        return "unacc"

    if score >= 14 and row["safety"] == "high":
        return "vgood"

    if score >= 11 and row["safety"] == "high":
        return "good"

    if score >= 8:
        return "acc"

    return "unacc"


# RUN BOTH ALGORITHMS
data["prediction_1"] = data.apply(algorithm1, axis=1)
data["prediction_2"] = data.apply(algorithm2, axis=1)


# CALCULATE METRICS
def calculate_metrics(actual, predicted):

    labels = ["unacc", "acc", "good", "vgood"]

    accuracy = (actual == predicted).mean()

    precision_values = []
    recall_values = []
    f1_values = []

    for label in labels:

        tp = ((actual == label) & (predicted == label)).sum()

        fp = ((actual != label) & (predicted == label)).sum()

        fn = ((actual == label) & (predicted != label)).sum()

        precision = tp / (tp + fp) if tp + fp > 0 else 0

        recall = tp / (tp + fn) if tp + fn > 0 else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0
        )

        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

    return {
        "Accuracy": accuracy,
        "Macro Precision": sum(precision_values) / 4,
        "Macro Recall": sum(recall_values) / 4,
        "Macro F1": sum(f1_values) / 4
    }


# COMPARE RESULTS
metrics1 = calculate_metrics(
    data["class"],
    data["prediction_1"]
)

metrics2 = calculate_metrics(
    data["class"],
    data["prediction_2"]
)

results = pd.DataFrame(
    [metrics1, metrics2],
    index=[
        "Algorithm 1 - Explicit Rules",
        "Algorithm 2 - Weighted Rules"
    ]
)

print("\n===== METRIC COMPARISON (%) =====")

print((results * 100).round(2))


# CONFUSION TABLE 1
print("\n===== ALGORITHM 1 CONFUSION TABLE =====")

print(pd.crosstab(
    data["class"],
    data["prediction_1"],
    rownames=["Actual"],
    colnames=["Predicted"]
))


# CONFUSION TABLE 2
print("\n===== ALGORITHM 2 CONFUSION TABLE =====")

print(pd.crosstab(
    data["class"],
    data["prediction_2"],
    rownames=["Actual"],
    colnames=["Predicted"]
))


# SAVE RESULTS
data.to_csv(
    folder / "car_predictions.csv",
    index=False
)

results.to_csv(
    folder / "car_metrics.csv"
)

print("\nExperiment completed successfully!")
print("Predictions saved to car_predictions.csv")
print("Metrics saved to car_metrics.csv")