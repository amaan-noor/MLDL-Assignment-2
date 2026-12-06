import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score


def main():
    faces = fetch_olivetti_faces(shuffle=True, random_state=42)
    images = faces.images
    x = faces.data
    y = faces.target

    print("Olivetti Faces Dataset")
    print(f"Image tensor shape : {images.shape}")
    print(f"Flattened data shape: {x.shape}")
    print(f"Number of classes  : {len(np.unique(y))}")

    x_train, x_test, y_train, y_test, img_train, img_test = train_test_split(
        x, y, images, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    nb_classifier = GaussianNB()
    nb_classifier.fit(x_train_scaled, y_train)

    y_pred = nb_classifier.predict(x_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nNaive Bayes Classification Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("\nSample Test Predictions (first 10):")
    for i in range(10):
        print(f"Sample {i + 1:2d} -> Actual: {y_test[i]:2d}, Predicted: {y_pred[i]:2d}")

    fig, axes = plt.subplots(2, 5, figsize=(13, 6))
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(img_test[i], cmap="gray")
        color = "green" if y_pred[i] == y_test[i] else "red"
        ax.set_title(f"Actual: {y_test[i]}\nPred: {y_pred[i]}", color=color, fontsize=10)
        ax.axis("off")

    plt.suptitle(f"Olivetti Faces - Naive Bayes Predictions (Accuracy = {accuracy * 100:.2f}%)", fontsize=13)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
