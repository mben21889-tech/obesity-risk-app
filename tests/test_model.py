import os
import joblib
import pandas as pd

def test_model_files_exist():
    """Vérifie que tous les fichiers du modèle ont bien été générés et sauvegardés."""
    assert os.path.exists('app/best_model.pkl'), "Erreur : Le fichier best_model.pkl est introuvable."
    assert os.path.exists('app/label_encoder.pkl'), "Erreur : Le fichier label_encoder.pkl est introuvable."
    assert os.path.exists('app/feature_columns.pkl'), "Erreur : Le fichier feature_columns.pkl est introuvable."

def test_model_prediction():
    """Vérifie que le modèle est capable de faire une prédiction sans planter sur de fausses données."""
    # 1. Chargement
    model = joblib.load('app/best_model.pkl')
    feature_cols = joblib.load('app/feature_columns.pkl')
    
    # 2. Création d'un "faux patient" (Dummy data)
    dummy_data = pd.DataFrame({
        'Age': [25],
        'Height': [1.75],
        'Weight': [70.0],
        'FAF': [2],
        'Gender_Male': [1],
        'family_history_with_overweight_yes': [0]
    })
    
    # Ajout des colonnes manquantes avec des 0
    for col in feature_cols:
        if col not in dummy_data.columns:
            dummy_data[col] = 0
            
    dummy_data = dummy_data[feature_cols] # Forcer le bon ordre
    
    # 3. Test de la prédiction
    prediction = model.predict(dummy_data)
    
    # 4. Vérifications
    assert prediction is not None, "Le modèle n'a rien renvoyé."
    assert len(prediction) == 1, "Le modèle aurait dû renvoyer exactement 1 prédiction."