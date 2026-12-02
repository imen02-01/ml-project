from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd

from model_pipeline import prepare_data, train_model, evaluate_model, save_model

MODEL_PATH = "classifier.joblib"
DATA_PATH = "Churn_Modelling.csv"

app = FastAPI(title="Churn Prediction API")

# Chargement du modèle une seule fois, au démarrage
model = joblib.load(MODEL_PATH)
print("Model loaded from", MODEL_PATH)


class RetrainParams(BaseModel):
    """Hyperparamètres du Random Forest reçus en JSON."""

    n_estimators: int = Field(100, ge=1, le=1000, description="Nombre d'arbres")
    max_depth: int | None = Field(None, ge=1, le=100, description="Profondeur max")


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


@app.post("/retrain")
def retrain(params: RetrainParams):
    """
    Réentraîne le modèle avec de nouveaux hyperparamètres.
    Args: params (RetrainParams): n_estimators et max_depth.
    Returns: dict: message, hyperparamètres utilisés et accuracy.
    """
    global model
    try:
        # 1. Préparer les données
        x_train, x_test, y_train, y_test = prepare_data(DATA_PATH)

        # 2. Entraîner avec les nouveaux hyperparamètres
        new_model = train_model(
            x_train,
            y_train,
            n_estimators=params.n_estimators,
            max_depth=params.max_depth,
        )

        # 3. Évaluer le nouveau modèle
        accuracy, _ = evaluate_model(new_model, x_test, y_test)

        # 4. Sauvegarder sur le disque puis remplacer le modèle en mémoire
        save_model(new_model, MODEL_PATH)
        model = new_model

        return {
            "message": "Modèle réentraîné et rechargé avec succès.",
            "hyperparametres": params.model_dump(),
            "accuracy": round(float(accuracy), 4),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de réentraînement : {e}")
