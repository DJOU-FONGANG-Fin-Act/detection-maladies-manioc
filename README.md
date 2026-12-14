# Détection des maladies du manioc

Application web développée avec Streamlit dans le cadre d'un projet académique de détection des maladies du manioc à partir de photographies de feuilles.

## Fonctionnalités

- Importer une photographie d'une feuille de manioc ou prendre une photo avec l'appareil.
- Estimer la classe la plus probable à l'aide d'un modèle EfficientNetB0 fine-tuné.
- Afficher le niveau de confiance, les probabilités par classe et des informations générales sur les maladies.

> **Important :** cette application est un outil d'aide à l'identification. Elle ne constitue pas un diagnostic agronomique et ne remplace pas l'avis d'un technicien agricole.

## Lancer l'application en local

Python 3.12 est recommandé.

1. Créer et activer un environnement virtuel.
2. Installer les dépendances :

   ```bash
   pip install -r requirements.txt
   ```

3. Lancer l'application :

   ```bash
   streamlit run app.py
   ```

## Déploiement sur Streamlit Community Cloud

- Déposer le contenu de ce dossier dans un dépôt GitHub.
- Dans Streamlit Community Cloud, créer une application en sélectionnant ce dépôt et la branche principale.
- Indiquer `app.py` comme fichier principal.
- Déployer l'application.

Le modèle est situé dans `models/effnetb0_finetune.keras`. Conserver ce fichier ainsi que `models/config_classes.json`, `maladies.json` et `predictor.py` dans le dépôt.

## Dépendances principales

- Streamlit
- TensorFlow / Keras
- NumPy
- Pillow
- OpenCV (version headless pour l'hébergement)

## Limites

Le chargement de TensorFlow et du modèle nécessite une quantité notable de mémoire. Si le déploiement échoue par manque de mémoire ou pendant l'installation des dépendances, il faudra envisager un hébergement offrant davantage de ressources ou optimiser le modèle.
