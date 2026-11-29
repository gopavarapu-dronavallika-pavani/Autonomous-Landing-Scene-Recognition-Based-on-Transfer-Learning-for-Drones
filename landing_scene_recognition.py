"""
Autonomous Landing Scene Recognition Based on Transfer Learning for Drones
---------------------------------------------------------------------------
Python implementation prepared from the code and workflow shown in the
project report (LandingPrediction.ipynb).

Expected project structure:
    project/
        landing_scene_recognition.py
        LandingDataset/
            Building/
            Field/
            Lawn/
            Mountain/
            Road/
            Vehicles/
            WaterArea/
            Wilderness/
        testImages/
            1.jpg

Important:
- The report's dataset folder contains EIGHT class names (not seven).
- This implementation follows the report's ResNeXt-50 + ADAM approach and
  Random Forest feature-classification extension.
- The report's printed 97.864% result is a reported result, not a guarantee
  that a fresh run will reproduce it.
- The report describes threshold-based novelty detection, but the visible
  prediction code does not specify a threshold value or full threshold rule;
  this script therefore does not invent one.
"""

import os
import pickle
import argparse

import cv2
import numpy as np
import matplotlib.pyplot as plt

from keras.utils import to_categorical
from keras.layers import (
    Conv2D, MaxPooling2D, Dense, Flatten
)
from keras.models import Sequential, Model, load_model
from keras.callbacks import ModelCheckpoint
from keras_applications.resnext import ResNeXt50
import keras

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


DATASET_DIR = "LandingDataset"
MODEL_DIR = "model"
IMAGE_SIZE = (32, 32)
TEST_SIZE = 0.20
RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 30

# These names follow the class folders listed in the project report.
CLASS_NAMES = [
    "Building", "Field", "Lawn", "Mountain",
    "Road", "Vehicles", "WaterArea", "Wilderness"
]


def prepare_directories():
    os.makedirs(MODEL_DIR, exist_ok=True)


def load_dataset(dataset_dir=DATASET_DIR):
    """Read images from class-named folders and resize them to 32x32."""
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(
            "Dataset folder not found: '{}'. Create it and add one "
            "subfolder per landing-scene class.".format(dataset_dir)
        )

    images, labels = [], []
    class_names = sorted(
        name for name in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, name))
    )

    if not class_names:
        raise ValueError("No class subfolders found inside " + dataset_dir)

    print("Landing scene class labels:", class_names)

    for class_index, class_name in enumerate(class_names):
        class_dir = os.path.join(dataset_dir, class_name)
        for filename in sorted(os.listdir(class_dir)):
            if filename.lower() == "thumbs.db":
                continue
            file_path = os.path.join(class_dir, filename)
            image = cv2.imread(file_path)
            if image is None:
                print("Skipping unreadable file:", file_path)
                continue
            image = cv2.resize(image, IMAGE_SIZE)
            images.append(image)
            labels.append(class_index)

    if not images:
        raise ValueError("No readable images found in " + dataset_dir)

    X = np.asarray(images, dtype=np.float32) / 255.0
    y = np.asarray(labels, dtype=np.int64)

    print("Dataset loading completed")
    print("Total images found:", len(X))
    return X, y, class_names


def build_resnext_model(input_shape, number_of_classes):
    """Build the ResNeXt-50 transfer-learning model described in the report."""
    base_model = ResNeXt50(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        backend=keras.backend,
        layers=keras.layers,
        models=keras.models,
        utils=keras.utils
    )

    for layer in base_model.layers:
        layer.trainable = False

    model = Sequential(name="ResNeXt50_Landing_Classifier")
    model.add(base_model)
    model.add(Conv2D(32, (1, 1), activation="relu"))
    model.add(MaxPooling2D(pool_size=(1, 1)))
    model.add(Conv2D(32, (1, 1), activation="relu"))
    model.add(MaxPooling2D(pool_size=(1, 1)))
    model.add(Flatten())
    model.add(Dense(256, activation="relu"))
    model.add(Dense(number_of_classes, activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def show_metrics(y_true, y_pred, class_names):
    print("\nClassification report:")
    print(classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    ))
    print("Accuracy : {:.2f}%".format(accuracy_score(y_true, y_pred) * 100))
    print("Precision: {:.2f}%".format(
        precision_score(y_true, y_pred, average="macro", zero_division=0) * 100
    ))
    print("Recall   : {:.2f}%".format(
        recall_score(y_true, y_pred, average="macro", zero_division=0) * 100
    ))
    print("F1 score : {:.2f}%".format(
        f1_score(y_true, y_pred, average="macro", zero_division=0) * 100
    ))

    matrix = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    plt.imshow(matrix, interpolation="nearest")
    plt.title("ResNeXt-50 Confusion Matrix")
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(range(len(class_names)), class_names)
    plt.colorbar()
    plt.tight_layout()
    plt.show()


def train_model():
    prepare_directories()
    X, y, class_names = load_dataset()

    # Shuffle and split into 80% training and 20% testing, as in the report.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=y
    )
    y_train_cat = to_categorical(y_train, num_classes=len(class_names))
    y_test_cat = to_categorical(y_test, num_classes=len(class_names))

    print("Training images (80%):", len(X_train))
    print("Testing images (20%):", len(X_test))

    cnn_path = os.path.join(MODEL_DIR, "resnext_weights.h5")
    history_path = os.path.join(MODEL_DIR, "resnext_history.pkl")

    cnn_model = build_resnext_model(
        (X_train.shape[1], X_train.shape[2], X_train.shape[3]),
        len(class_names)
    )

    checkpoint = ModelCheckpoint(
        cnn_path, monitor="val_accuracy", save_best_only=True,
        verbose=1
    )
    history = cnn_model.fit(
        X_train, y_train_cat,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_test, y_test_cat),
        callbacks=[checkpoint],
        verbose=1
    )

    with open(history_path, "wb") as file:
        pickle.dump(history.history, file)

    # Evaluate the saved best CNN model.
    cnn_model = load_model(cnn_path)
    probabilities = cnn_model.predict(X_test, verbose=0)
    cnn_predictions = np.argmax(probabilities, axis=1)
    print("\nResNeXt-50 with ADAM results:")
    show_metrics(y_test, cnn_predictions, class_names)

    # Random Forest extension: use CNN penultimate-layer features.
    feature_model = Model(
        inputs=cnn_model.input,
        outputs=cnn_model.layers[-2].output
    )
    train_features = feature_model.predict(X_train, verbose=0)
    test_features = feature_model.predict(X_test, verbose=0)

    random_forest = RandomForestClassifier(
        n_estimators=100, random_state=RANDOM_STATE
    )
    random_forest.fit(train_features, y_train)
    rf_predictions = random_forest.predict(test_features)

    print("\nResNeXt-50 + Random Forest extension results:")
    show_metrics(y_test, rf_predictions, class_names)

    feature_model.save(os.path.join(MODEL_DIR, "resnext_feature_model.h5"))
    with open(os.path.join(MODEL_DIR, "random_forest.pkl"), "wb") as file:
        pickle.dump(random_forest, file)
    with open(os.path.join(MODEL_DIR, "class_names.pkl"), "wb") as file:
        pickle.dump(class_names, file)

    print("\nTraining completed. Model files saved in:", MODEL_DIR)


def predict_landing(image_path):
    """Predict the landing-scene class for one image using saved model files."""
    feature_path = os.path.join(MODEL_DIR, "resnext_feature_model.h5")
    forest_path = os.path.join(MODEL_DIR, "random_forest.pkl")
    labels_path = os.path.join(MODEL_DIR, "class_names.pkl")

    for path in (feature_path, forest_path, labels_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                "Required model file is missing: {}. Run training first.".format(path)
            )

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError("Could not read input image: " + image_path)

    resized = cv2.resize(image, IMAGE_SIZE).astype(np.float32) / 255.0
    batch = np.expand_dims(resized, axis=0)

    feature_model = load_model(feature_path)
    with open(forest_path, "rb") as file:
        random_forest = pickle.load(file)
    with open(labels_path, "rb") as file:
        class_names = pickle.load(file)

    features = feature_model.predict(batch, verbose=0)
    predicted_index = int(random_forest.predict(features)[0])
    predicted_label = class_names[predicted_index]

    display_image = cv2.resize(image, (600, 400))
    cv2.putText(
        display_image,
        "Landing Predicted As: " + predicted_label,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 0, 0), 2
    )
    cv2.imshow("Landing Scene Prediction", display_image)
    print("Predicted landing scene:", predicted_label)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Drone autonomous landing scene recognition"
    )
    parser.add_argument(
        "--predict", help="Path to a test image. If omitted, train the model."
    )
    args = parser.parse_args()

    if args.predict:
        predict_landing(args.predict)
    else:
        train_model()


if __name__ == "__main__":
    main()
