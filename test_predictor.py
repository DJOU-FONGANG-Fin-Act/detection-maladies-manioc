from pathlib import Path
import numpy as np
import pandas as pd
from predictor import charger_modele, predire

RACINE = Path(__file__).parent.parent / "Bases"
DEST = RACINE / "Colab_dataset"

modele, classes = charger_modele()
proba_ref = np.load(RACINE / "models" / "proba_val_b0_tta.npy")

# Même ordre que le jeu de validation : dossiers de classes triés, puis fichiers triés
fichiers = [f for c in classes for f in sorted((DEST / "val" / c).glob("*.jpg"))]
assert len(fichiers) == len(proba_ref) == 1016

manifest = pd.read_csv(DEST / "manifest.csv")
original = dict(zip(manifest["fichier"], manifest["chemin_original"]))

indices = list(range(0, 1016, 43))        # 24 images réparties sur toute la validation


def comparer(titre, chemin_de):
    ecarts, memes = [], 0
    for i in indices:
        res = predire(modele, classes, chemin_de(fichiers[i]), deja_prepare=titre.startswith("A"))
        p = np.array([res["probabilites"][c] for c in classes])
        ecarts.append(np.abs(p - proba_ref[i]).max())
        memes += int(classes[proba_ref[i].argmax()] == res["classe"])
    print(f"{titre}")
    print(f"   Même classe prédite : {memes} sur {len(ecarts)}")
    print(f"   Écart maximal sur les probabilités : {max(ecarts):.5f}")


# A : copies réduites du dataset, décodées directement
comparer("A. Copies du dataset (décodage direct)", lambda f: f)

# B : photos ORIGINALES (grandes), passant par tout le prétraitement de l'application
comparer("B. Photos originales (pipeline complet)",
         lambda f: original[f.relative_to(DEST).as_posix()])