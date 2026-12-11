import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder

import joblib


def prepare_data(data_path="Churn_Modelling.csv"):

    # Création de l'encodeur
    encoder = LabelEncoder()

    # Chargement du dataset
    data = pd.read_csv(data_path)

    # Suppression des colonnes inutiles
    data = data.drop(["Surname", "Geography"], axis=1)

    # Transformation de Gender en valeurs numériques
    data["Gender"] = encoder.fit_transform(data["Gender"])

    # Suppression des lignes avec des valeurs manquantes
    data = data.dropna()

    # Séparation des caractéristiques X et de la cible y
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]

    # Séparation des données : 80 % entraînement, 20 % test
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    # Normalisation
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # Sauvegarde du scaler
    joblib.dump(scaler, "scaler.joblib")

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):
    # Création du modèle Random Forest
    model = RandomForestClassifier(n_estimators=100, random_state=1)

    # Entraînement du modèle
    model.fit(x_train, y_train)

    # Retourner le modèle entraîné
    return model


def evaluate_model(model, x_test, y_test):

    # Faire des prédictions sur les données de test
    y_pred = model.predict(x_test)

    # Comparer les prédictions avec les vraies réponses
    accuracy = accuracy_score(y_test, y_pred)

    # Afficher le résultat
    print(f"Accuracy: {accuracy}")

    # Retourner la précision
    return accuracy


def save_model(model, model_path="model.joblib"):

    # Sauvegarder le modèle
    joblib.dump(model, model_path)

    # Confirmer la sauvegarde
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):

    # Charger le modèle depuis le fichier
    model = joblib.load(model_path)

    # Afficher un message de confirmation
    print(f"Model loaded from {model_path}")

    # Retourner le modèle chargé
    return model


def predict(x):
    model = load_model()
    scaler = joblib.load("scaler.joblib")

    x_scaled = scaler.transform(x)

    predictions = model.predict(x_scaled)

    return predictions
