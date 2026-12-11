
import matplotlib.pyplot as plt
import tempfile
import os

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import subprocess
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


# Configuration MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("ml_project")


def prepare_data(data_path="Churn_Modelling.csv"):

    encoder = LabelEncoder()

    data = pd.read_csv(data_path)

    data = data.drop(["Surname", "Geography"], axis=1)

    data["Gender"] = encoder.fit_transform(data["Gender"])

    data = data.dropna()

    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    joblib.dump(scaler, "scaler.joblib")

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train, n_estimators=100):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=1,
    )

    with mlflow.start_run(
        run_name=f"random-forest-{n_estimators}"
    ) as run:

        model.fit(x_train, y_train)

        mlflow.log_params({
            "model": "RandomForestClassifier",
            "n_estimators": n_estimators,
            "random_state": 1,
            "test_size": 0.2,
            "training_samples": len(x_train),
        })

        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                text=True,
            ).strip()
        except subprocess.CalledProcessError:
            commit = "unknown"

        mlflow.set_tags({
            "author": "Abdelhamid",
            "model_type": "RandomForest",
            "git_commit": commit,
        })

        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=x_train[:5],
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        run_id = run.info.run_id

    return model, run_id

def evaluate_model(model, x_test, y_test, run_id=None):
    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")

    if run_id is not None:
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metric("accuracy", accuracy)

            # Création de la matrice de confusion
            cm = confusion_matrix(y_test, y_pred)

            display = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=["Non résilié", "Résilié"],
            )

            display.plot(cmap="Blues")
            plt.title("Matrice de confusion - Random Forest")

            # Sauvegarde temporaire de l'image
            with tempfile.TemporaryDirectory() as temp_dir:
                image_path = os.path.join(
                    temp_dir, "confusion_matrix.png"
                )

                plt.savefig(image_path, bbox_inches="tight")
                mlflow.log_artifact(image_path)

            plt.close()

    return accuracy


def save_model(model, model_path="model.joblib"):

    joblib.dump(model, model_path)

    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):

    model = joblib.load(model_path)

    print(f"Model loaded from {model_path}")

    return model


def predict(x):

    model = load_model()
    scaler = joblib.load("scaler.joblib")

    x_scaled = scaler.transform(x)

    predictions = model.predict(x_scaled)

    return predictions
