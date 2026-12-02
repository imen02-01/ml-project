from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd

MODEL_PATH = "classifier.joblib"

app = FastAPI(title="Churn Prediction API")

# Chargement du modèle une seule fois, au démarrage
model = joblib.load(MODEL_PATH)
print("Model loaded from", MODEL_PATH)


@app.post("/predict")
def predict(features: dict):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.
    Args: features (dict): dictionnaire des caractéristiques du client.
    Returns: dict: la prédiction et sa signification.
    """
    try:
        df = pd.DataFrame([features])
        prediction = int(model.predict(df)[0])

        if prediction == 1:
            message = "Le client risque de QUITTER la banque (churn)."
        else:
            message = "Le client va probablement RESTER à la banque."

        return {
            "prediction": prediction,
            "message": message,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {e}")
