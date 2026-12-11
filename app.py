import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model


# 1. Création de l'application FastAPI
app = FastAPI(title="Churn Prediction API")


# 2. Chargement du modèle et du scaler une seule fois
model = load_model()
scaler = joblib.load("scaler.joblib")


# 3. Définition des données attendues
class ClientData(BaseModel):
    CreditScore: int
    Gender: int
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


# 4. Route pour vérifier que l'API fonctionne
@app.get("/health")
def health():
    return {"status": "API is running"}


# 5. Route de prédiction
@app.post("/predict")
def predict(data: ClientData):

    try:
        # Transformer les données reçues en DataFrame
        client = pd.DataFrame([data.model_dump()])

        # Normaliser avec le scaler utilisé pendant l'entraînement
        client_scaled = scaler.transform(client)

        # Effectuer la prédiction
        prediction = model.predict(client_scaled)

        # Retourner un entier Python dans le JSON
        return {"prediction": int(prediction[0])}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
