
import numpy as np
import pandas as pd
import pytest
import joblib

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


# -------------------------
# Tests de prepare_data()
# -------------------------

def test_prepare_data_normal(tmp_path, monkeypatch):
    data = pd.DataFrame({
        "RowNumber": range(1, 11),
        "CustomerId": range(100, 110),
        "Surname": ["A"] * 10,
        "Geography": ["France"] * 10,
        "Gender": ["Male", "Female"] * 5,
        "CreditScore": range(600, 610),
        "Age": range(30, 40),
        "Tenure": range(1, 11),
        "Balance": [1000.0] * 10,
        "NumOfProducts": [1] * 10,
        "HasCrCard": [1] * 10,
        "IsActiveMember": [1] * 10,
        "EstimatedSalary": [20000.0] * 10,
        "Exited": [0, 1] * 5,
    })

    csv_path = tmp_path / "test.csv"
    data.to_csv(csv_path, index=False)

    monkeypatch.chdir(tmp_path)

    x_train, x_test, y_train, y_test = prepare_data(str(csv_path))

    assert len(x_train) == 8
    assert len(x_test) == 2
    assert len(y_train) == 8
    assert len(y_test) == 2
    assert (tmp_path / "scaler.joblib").exists()


def test_prepare_data_file_not_found():
    with pytest.raises(FileNotFoundError):
        prepare_data("fichier_inexistant.csv")


# -------------------------
# Tests de train_model()
# -------------------------

def test_train_model_normal():
    x_train = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    y_train = np.array([0, 0, 1, 1])

    model = train_model(x_train, y_train)

    predictions = model.predict(x_train)

    assert len(predictions) == len(y_train)


def test_train_model_empty_data():
    x_train = np.empty((0, 2))
    y_train = np.array([])

    with pytest.raises(ValueError):
        train_model(x_train, y_train)


# -------------------------
# Tests de evaluate_model()
# -------------------------

def test_evaluate_model_normal():
    x_train = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    y_train = np.array([0, 0, 1, 1])

    model = train_model(x_train, y_train)

    accuracy = evaluate_model(model, x_train, y_train)

    assert 0 <= accuracy <= 1


def test_evaluate_model_incompatible_data():
    x_train = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    y_train = np.array([0, 0, 1, 1])

    model = train_model(x_train, y_train)

    with pytest.raises(ValueError):
        evaluate_model(model, x_train, np.array([0, 1]))


# -------------------------
# Tests de save_model()
# -------------------------

def test_save_model_normal(tmp_path):
    x_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_train = np.array([0, 0, 1, 1])

    model = train_model(x_train, y_train)
    model_path = tmp_path / "test_model.joblib"

    save_model(model, str(model_path))

    assert model_path.exists()


def test_save_model_invalid_path():
    x_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_train = np.array([0, 0, 1, 1])

    model = train_model(x_train, y_train)

    with pytest.raises((OSError, FileNotFoundError)):
        save_model(model, "/dossier_inexistant/test_model.joblib")


# -------------------------
# Tests de load_model()
# -------------------------

def test_load_model_normal(tmp_path):
    x_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_train = np.array([0, 0, 1, 1])

    model = train_model(x_train, y_train)
    model_path = tmp_path / "test_model.joblib"

    joblib.dump(model, model_path)

    loaded_model = load_model(str(model_path))

    assert loaded_model is not None
    assert type(loaded_model) == type(model)


def test_load_model_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_model("fichier_inexistant.joblib")
