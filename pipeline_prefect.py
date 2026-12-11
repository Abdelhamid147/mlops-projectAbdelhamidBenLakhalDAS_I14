from prefect import task, flow
import subprocess
import os
import sys
from model_pipeline import predict
from model_pipeline import prepare_data
from model_pipeline import train_model
from model_pipeline import save_model
from model_pipeline import load_model
from model_pipeline import evaluate_model
import argparse


@task
def install_dependencies():
    subprocess.run(["pip", "install", "-r", "requirements.txt"], check=True)


@task
def clean_files_task():
    files_to_delete = [
        "model.joblib",
        "scaler.joblib",
    ]

    for file in files_to_delete:
        if os.path.exists(file):
            os.remove(file)
            print(f"{file} deleted")
        else:
            print(f"{file} does not exist")


@task
def format_code_task():
    subprocess.run(
        [
            "black",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )


@task
def check_code_quality_task():
    subprocess.run(
        [
            "flake8",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )


@task
def check_code_security_task():
    subprocess.run(
        [
            "bandit",
            "-ll",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )


@task
def run_tests_task():
    subprocess.run(["pytest"], check=True)


@task
def prepare_data_task():
    return prepare_data()


@task
def train_model_task(x_train, y_train, n_estimators=100):
    return train_model(x_train, y_train, n_estimators)


@task
def save_model_task(model):
    save_model(model)


@task
def load_model_task():
    return load_model()


@task
def evaluate_model_task(model, x_test, y_test, run_id=None):
    return evaluate_model(model, x_test, y_test, run_id)


@task
def predict_task(x):
    return predict(x)

@task
def start_api_task():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ],
        check=True,
    )

@flow(name="api")
def api_flow():
    start_api_task()

@flow(name="all")
def all_flow():
    install_dependencies()

    code_flow()

    x_train, x_test, y_train, y_test = prepare_data_task()

    model, run_id = train_model_task(x_train, y_train)

    save_model_task(model)
    evaluate_model_task(model, x_test, y_test,run_id)

@flow(name="train")
def train_flow():
    x_train, x_test, y_train, y_test = prepare_data_task()

    model, run_id = train_model_task(x_train, y_train)

    save_model_task(model)

    evaluate_model_task(model, x_test, y_test, run_id)

@flow(name="compare-models")
def compare_models_flow():

    x_train, x_test, y_train, y_test = prepare_data_task()

    for n_estimators in [50, 100, 200]:

        print(f"\nTraining Random Forest with {n_estimators} trees")

        model, run_id = train_model_task(
            x_train,
            y_train,
            n_estimators,
        )

        evaluate_model_task(
            model,
            x_test,
            y_test,
            run_id,
        )

@flow(name="install")
def install_flow():
    install_dependencies()

@flow(name="clean")
def clean_flow():
    clean_files_task()


@flow(name="evaluate")
def evaluate_flow():
    model = load_model_task()

    x_train, x_test, y_train, y_test = prepare_data_task()

    evaluate_model_task(model, x_test, y_test)


@flow(name="predict")
def predict_flow():
    x_train, x_test, y_train, y_test = prepare_data_task()

    predictions = predict_task(x_test)

    print("Predictions:", predictions)


@flow(name="code")
def code_flow():
    format_code_task()
    check_code_quality_task()
    check_code_security_task()
    run_tests_task()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--flow", type=str, required=True, help="Nom du flow à exécuter"
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow == "train":
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "code":
        code_flow()

    elif args.flow == "install":
        install_flow()

    elif args.flow == "clean":
        clean_flow()

    elif args.flow == "predict":
        predict_flow()
    
    elif args.flow == "api":
        api_flow()
 
    elif args.flow == "compare":
        compare_models_flow()

    else:
        print("Flow inconnu")
