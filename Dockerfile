# 1. Utiliser une version légère de Python (image de base)
FROM python:3.10-slim

# 2. Définir le dossier de travail à l'intérieur du conteneur
WORKDIR /app

# 3. Installer les dépendances système nécessaires pour LightGBM/XGBoost
RUN apt-get update && apt-get install -y \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 4. Copier d'abord le fichier des dépendances pour optimiser le cache Docker
COPY requirements.txt .

# 5. Installer les bibliothèques Python
RUN pip install --no-cache-dir -r requirements.txt

# 6. Copier tout le reste de ton code projet dans le conteneur
COPY . .

# 7. Exposer le port par défaut utilisé par Streamlit
EXPOSE 8501

# 8. Commande pour lancer l'application au démarrage du conteneur
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]