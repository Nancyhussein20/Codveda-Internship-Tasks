"""
Classification Task
-------------------
Trains and evaluates Logistic Regression, Random Forest, and SVM 
on the Iris dataset. Saves confusion matrices and ROC curve as images.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc
)
from sklearn.preprocessing import StandardScaler, label_binarize

# Load dataset
iris_df = pd.read_csv(r"C:\Users\Acer\Downloads\iris.csv")
features = iris_df.drop(columns=['species']).values
labels = iris_df['species'].values

# Train-test split
features_train, features_test, labels_train, labels_test = train_test_split(
    features, labels, test_size=0.2, random_state=42, stratify=labels
)

# Feature scaling
scaler = StandardScaler()
features_train_scaled = scaler.fit_transform(features_train)
features_test_scaled = scaler.transform(features_test)

# Train models
logistic_model = LogisticRegression(max_iter=1000).fit(features_train_scaled, labels_train)
forest_model = RandomForestClassifier(n_estimators=100, random_state=42).fit(features_train_scaled, labels_train)
svm_model = SVC(probability=True, random_state=42).fit(features_train_scaled, labels_train)

pred_logistic = logistic_model.predict(features_test_scaled)
pred_forest = forest_model.predict(features_test_scaled)
pred_svm = svm_model.predict(features_test_scaled)

# Evaluation
def evaluate_model(true_labels, predicted_labels, model_name):
    print(f"\n--- {model_name} ---")
    print(classification_report(true_labels, predicted_labels))
    matrix = confusion_matrix(true_labels, predicted_labels)
    print("Confusion Matrix:\n", matrix)
    return {
        "Accuracy": accuracy_score(true_labels, predicted_labels),
        "Precision": precision_score(true_labels, predicted_labels, average='macro'),
        "Recall": recall_score(true_labels, predicted_labels, average='macro'),
        "F1-score": f1_score(true_labels, predicted_labels, average='macro')
    }, matrix

results = {}
results["Logistic Regression"], matrix_logistic = evaluate_model(labels_test, pred_logistic, "Logistic Regression")
results["Random Forest"], matrix_forest = evaluate_model(labels_test, pred_forest, "Random Forest")
results["SVM"], matrix_svm = evaluate_model(labels_test, pred_svm, "SVM")

print("\nModel Comparison:\n", pd.DataFrame(results).T)

# Confusion matrices
def plot_confusion_matrix(matrix, class_names, model_name, filename):
    plt.figure(figsize=(5,5))
    plt.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    thresh = matrix.max() / 2
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            plt.text(j, i, format(matrix[i, j], "d"),
                     ha="center", va="center",
                     color="white" if matrix[i, j] > thresh else "black")

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

unique_classes = list(set(labels))
plot_confusion_matrix(matrix_logistic, unique_classes, "Logistic Regression", "confusion_logistic.png")
plot_confusion_matrix(matrix_forest, unique_classes, "Random Forest", "confusion_forest.png")
plot_confusion_matrix(matrix_svm, unique_classes, "SVM", "confusion_svm.png")

# ROC curve (Logistic Regression)
labels_test_bin = label_binarize(labels_test, classes=unique_classes)
logistic_scores = logistic_model.predict_proba(features_test_scaled)

fpr, tpr, roc_auc = {}, {}, {}
for i in range(labels_test_bin.shape[1]):
    fpr[i], tpr[i], _ = roc_curve(labels_test_bin[:, i], logistic_scores[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

plt.figure(figsize=(7,6))
for i in range(labels_test_bin.shape[1]):
    plt.plot(fpr[i], tpr[i], label=f"{unique_classes[i]} (AUC={roc_auc[i]:.2f})")
plt.plot([0,1], [0,1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression")
plt.legend()
plt.savefig("roc_curve.png", dpi=300, bbox_inches="tight")
plt.close()
