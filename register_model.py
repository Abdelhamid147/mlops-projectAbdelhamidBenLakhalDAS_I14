import mlflow
from mlflow import MlflowClient

# Connexion au serveur MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()

# Nom commun du modèle dans le Registry
model_name = "ChurnRandomForest"

# Run du meilleur modèle : 100 arbres
best_run_id = "da54fffe3ba84442949668a70fb88a3e"

# Run du deuxième modèle : 200 arbres
second_run_id = "8a0c1fb0aa894ff39abf7b26fce42b57"

# Enregistrer le meilleur modèle
best_model_uri = f"runs:/{best_run_id}/model"

best_version = mlflow.register_model(
    model_uri=best_model_uri,
    name=model_name
)

# Lui attribuer l'alias champion
client.set_registered_model_alias(
    model_name,
    "champion",
    best_version.version
)

# Enregistrer le deuxième modèle
second_model_uri = f"runs:/{second_run_id}/model"

second_version = mlflow.register_model(
    model_uri=second_model_uri,
    name=model_name
)

# Lui attribuer l'alias challenger
client.set_registered_model_alias(
    model_name,
    "challenger",
    second_version.version
)

print("Modèles enregistrés avec succès !")
print("Champion : version", best_version.version)
print("Challenger : version", second_version.version)
