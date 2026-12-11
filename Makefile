.PHONY: mlflow mlflow-stop

# Démarrer le serveur MLflow
mlflow:
	nohup mlflow server \
		--backend-store-uri sqlite:///mlflow.db \
		--host 0.0.0.0 \
		--port 5000 > mlflow.log 2>&1 &

# Arrêter le serveur MLflow
mlflow-stop:
	pkill -f "mlflow server" || true
