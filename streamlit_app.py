import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Prédiction de churn", page_icon="📊", layout="centered"
)

st.title("Prédiction du départ d'un client")
st.write("Remplissez les informations du client pour obtenir une prédiction.")
with st.form("client_form"):

    st.subheader("Informations du client")

    credit_score = st.number_input(
        "Credit Score", min_value=300, max_value=850, value=650
    )

    gender = st.selectbox("Gender", options=["Female", "Male"])

    age = st.number_input("Age", min_value=18, max_value=100, value=35)

    tenure = st.number_input("Tenure", min_value=0, max_value=10, value=5)

    balance = st.number_input("Balance", min_value=0.0, value=50000.0)

    num_products = st.number_input(
        "Number of Products", min_value=1, max_value=4, value=2
    )

    has_card = st.selectbox("Has Credit Card", options=[0, 1])

    active_member = st.selectbox("Is Active Member", options=[0, 1])

    salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)

    submitted = st.form_submit_button("Prédire")
if submitted:

    # Transformer les choix Gender en valeurs numériques
    gender_value = 0 if gender == "Female" else 1

    # Préparer les données à envoyer à FastAPI
    client_data = {
        "CreditScore": credit_score,
        "Gender": gender_value,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": has_card,
        "IsActiveMember": active_member,
        "EstimatedSalary": salary,
    }

    try:
        with st.spinner("Calcul de la prédiction..."):

            response = requests.post(
                f"{API_URL}/predict", json=client_data, timeout=5
            )

        response.raise_for_status()

        result = response.json()["prediction"]

        if result == 1:
            st.error("Ce client risque de quitter la banque.")
        else:
            st.success("Ce client ne risque pas de quitter la banque.")

    except requests.exceptions.ConnectionError:
        st.error(
            "Impossible de contacter l'API. Vérifiez qu'elle est démarrée."
        )

    except requests.exceptions.Timeout:
        st.error("L'API met trop de temps à répondre.")

    except requests.exceptions.HTTPError as e:
        st.error(f"Erreur de l'API : {e}")

    except (KeyError, ValueError):
        st.error("La réponse reçue de l'API est invalide.")
st.sidebar.title("État de l'API")

try:
    health_response = requests.get(f"{API_URL}/health", timeout=3)

    health_response.raise_for_status()

    st.sidebar.success("API connectée")

except requests.exceptions.RequestException:
    st.sidebar.error("API déconnectée")
