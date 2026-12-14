"""
predictor.py : charge le modèle et prédit la maladie à partir d'une image.
Reproduit la préparation des images utilisée à l'entraînement :
réduction (Pillow) -> JPEG qualité 92 -> décodage TensorFlow -> étirement 300x300.
"""
import io
import json
import cv2
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image, ImageOps

DOSSIER = Path(__file__).parent / "models"
TAILLE = (300, 300)       # taille attendue par le modèle
COTE_REDUCTION = 320      # petit côté utilisé pour créer le dataset d'entraînement
QUALITE_JPEG = 92         # qualité utilisée pour créer le dataset
SEUIL_FIABLE = 0.7        # niveaux de confiance choisis sur la validation
SEUIL_CONFIRMER = 0.5
SEUIL_FLOU = 200          # en dessous : photo gravement floue (à confirmer par calibrer_flou.py)


def charger_modele():
    """Charge le modèle et la liste des classes (à appeler une seule fois)."""
    modele = keras.models.load_model(DOSSIER / "effnetb0_finetune.keras")
    classes = json.load(open(DOSSIER / "config_classes.json"))["classes"]
    return modele, classes


def preparer_image(source, deja_prepare=False):
    """
    Image (chemin ou fichier) -> tableau 300x300x3, valeurs 0 à 255.
    deja_prepare=True : l'image est déjà une copie du dataset (réduite, JPEG),
    on la décode directement. Utilisé seulement pour les tests.
    """
    if deja_prepare:
        octets = Path(source).read_bytes()
    else:
        im = Image.open(source)
        im = ImageOps.exif_transpose(im).convert("RGB")   # corrige l'orientation du téléphone
        w, h = im.size
        echelle = COTE_REDUCTION / min(w, h)
        if echelle < 1:                                   # réduction, jamais d'agrandissement
            im = im.resize((round(w * echelle), round(h * echelle)), Image.LANCZOS)
        tampon = io.BytesIO()
        im.save(tampon, "JPEG", quality=QUALITE_JPEG)     # même enregistrement que le dataset
        octets = tampon.getvalue()

    img = tf.io.decode_image(octets, channels=3, expand_animations=False)
    return tf.image.resize(img, TAILLE).numpy()           # étirement bilinéaire, comme Keras

def mesurer_nettete(x):
    """x : tableau 300x300x3 (0 à 255) -> variance du Laplacien (plus c'est bas, plus c'est flou)."""
    gris = cv2.cvtColor(x.astype("uint8"), cv2.COLOR_RGB2GRAY)
    gris = cv2.resize(gris, (256, 256))
    return float(cv2.Laplacian(gris, cv2.CV_64F).var())


def niveau_confiance(confiance):
    if confiance >= SEUIL_FIABLE:
        return "fiable"
    if confiance >= SEUIL_CONFIRMER:
        return "a_confirmer"
    return "incertain"


def predire(modele, classes, source, deja_prepare=False):
    """Prédit avec le TTA (4 retournements). Retourne un dictionnaire."""
    x = preparer_image(source, deja_prepare)[None, ...]
    nettete = mesurer_nettete(x[0])
    lot = np.concatenate([
        x,                       # image originale
        x[:, :, ::-1, :],        # retournée horizontalement
        x[:, ::-1, :, :],        # retournée verticalement
        x[:, ::-1, ::-1, :],     # retournée dans les deux sens
    ], axis=0)
    proba = modele(lot, training=False).numpy().mean(axis=0)

    i = int(proba.argmax())
    return {
        "classe": classes[i],
        "confiance": float(proba[i]),
        "niveau": niveau_confiance(float(proba[i])),
        "nettete": nettete,
        "probabilites": {c: float(p) for c, p in zip(classes, proba)},
    }