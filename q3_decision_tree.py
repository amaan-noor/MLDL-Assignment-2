import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay


def main():
    data = load_breast_cancer(as_frame=True)
    x = data.data
    y = data.target

    print("Breast Cancer Dataset Exploration")
    print(f"Dataset shape: {x.shape}")
    print(f"Number of features: {len(data.feature_names)}")
    print(f"Target classes: {[str(name) for name in data.target_names]}")
    class_counts = pd.Series(y).map(dict(enumerate(data.target_names))).value_counts()
    print(f"Class distribution:\n{class_counts}")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
    clf.fit(x_train, y_train)

    y_pred = clf.predict(x_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=data.target_names)

    print("\nDecision Tree Evaluation:")
    print(f"Accuracy: {acc:.4f}")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"\nClassification Report:\n{report}")

    new_sample = pd.DataFrame([x.mean().values], columns=x.columns)
    predicted_label = clf.predict(new_sample)[0]
    predicted_proba = clf.predict_proba(new_sample)[0]
    predicted_class_name = data.target_names[predicted_label]

    print("New Sample Classification (using mean feature values):")
    print(f"Predicted Class Index : {predicted_label}")
    print(f"Predicted Class Name  : {predicted_class_name}")
    probs_dict = {str(name): round(float(prob), 4) for name, prob in zip(data.target_names, predicted_proba)}
    print(f"Class Probabilities   : {probs_dict}")

    fig, axes = plt.subplots(1, 2, figsize=(18, 7), gridspec_kw={"width_ratios": [2.2, 1]})

    plot_tree(
        clf,
        feature_names=list(data.feature_names),
        class_names=list(data.target_names),
        filled=True,
        rounded=True,
        fontsize=8,
        ax=axes[0]
    )
    axes[0].set_title("Decision Tree Classifier (Breast Cancer)")

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=data.target_names)
    disp.plot(ax=axes[1], cmap="Blues", colorbar=False)
    axes[1].set_title(f"Confusion Matrix (Accuracy = {acc:.2%})")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
