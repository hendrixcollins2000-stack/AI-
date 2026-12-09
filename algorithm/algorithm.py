import pandas as pd

# Reading the .csv file
data = pd.read_csv("car_evaluation_sample.csv")

def algorithm1(row):
    if row["persons"] == "2" or row["safety"] == "low":
        return "unacc"
    if (row["safety"] == "high" and row["persons"] == "more"
        and row["buying"] == "low" and row["maint"] == "low"
        and row["lug_boot"] == "big"):
        return "vgood"
    if (row["safety"] == "high" and row["persons"] == "more"
        and row["buying"] in ["low", "med"]
        and row["maint"] in ["low", "med"]):
        return "good"
    if row["safety"] == "high" and row["persons"] in ["4", "more"] and row["buying"] == "low":
        return "acc"
    if row["buying"] == "vhigh" or row["maint"] == "vhigh":
        return "unacc"
    return "acc"

def algorithm2(row):
    score = 0
    score += {"low": 0, "med": 2, "high": 4}[row["safety"]]
    score += {"2": 0, "4": 2, "more": 4}[row["persons"]]
    score += {"vhigh": 0, "high": 1, "med": 2, "low": 3}[row["buying"]]
    score += {"vhigh": 0, "high": 1, "med": 2, "low": 3}[row["maint"]]
    score += {"small": 0, "med": 1, "big": 2}[row["lug_boot"]]
    if row["persons"] == "2" or row["safety"] == "low":
        return "unacc"
    if score >= 14 and row["safety"] == "high":
        return "vgood"
    if score >= 11 and row["safety"] == "high":
        return "good"
    if score >= 8:
        return "acc"
    return "unacc"

data["prediction_1"] = data.apply(algorithm1, axis=1)
data["prediction_2"] = data.apply(algorithm2, axis=1)

def get_metrics(actual, predicted):
    labels = ["unacc", "acc", "good", "vgood"]
    accuracy = sum(actual == predicted) / len(actual)
    precisions, recalls, f1s = [], [], []
    for label in labels:
        tp = sum((actual == label) & (predicted == label))
        fp = sum((actual != label) & (predicted == label))
        fn = sum((actual == label) & (predicted != label))
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    return {
        "Accuracy": accuracy,
        "Macro precision": sum(precisions) / len(labels),
        "Macro recall": sum(recalls) / len(labels),
        "Macro F1": sum(f1s) / len(labels)
    }

print("Algorithm 1:", get_metrics(data["class"], data["prediction_1"]))
print("Algorithm 2:", get_metrics(data["class"], data["prediction_2"]))

# Confusion table using pandas only
print("\nAlgorithm 1 confusion table:")
print(pd.crosstab(data["class"], data["prediction_1"], rownames=["Actual"], colnames=["Predicted"]))
print("\nAlgorithm 2 confusion table:")
print(pd.crosstab(data["class"], data["prediction_2"], rownames=["Actual"], colnames=["Predicted"]))
