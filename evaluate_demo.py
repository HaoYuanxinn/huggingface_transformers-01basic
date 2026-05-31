import numpy as np
import evaluate

accuracy = evaluate.load("accuracy")
precision = evaluate.load("precision")
recall = evaluate.load("recall")
f1 = evaluate.load("f1")

logits = np.array([
    [-2.1, 3.5],
    [4.2, -1.8],
    [0.3, 1.2],
    [3.0, -0.5],
    [-0.8, 2.4],
    [2.2, -1.1]
])

labels = np.array([1, 0, 0, 0, 1, 1])

predictions = np.argmax(logits, axis=-1)

accuracy_result = accuracy.compute(
    predictions=predictions,
    references=labels
)

precision_result = precision.compute(
    predictions=predictions,
    references=labels,
    zero_division=0
)

recall_result = recall.compute(
    predictions=predictions,
    references=labels,
    zero_division=0
)

f1_result = f1.compute(
    predictions=predictions,
    references=labels,
)

metrics = {
    "accuracy": accuracy_result["accuracy"],
    "precision": precision_result["precision"],
    "recall": recall_result["recall"],
    "f1": f1_result["f1"]
}

print("logits:")
print(logits)

print("\npredictions:")
print(predictions)

print("\nlabels:")
print(labels)

print("\nmetrics:")
print(metrics)