from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from predictor import charger_modele, predire

RACINE = Path(__file__).parent.parent
DOSSIER = Path(__file__).parent / "hors_sujet"
SORTIE = RACINE / "Graphiques" / "application"
SORTIE.mkdir(parents=True, exist_ok=True)

images = sorted(p for p in DOSSIER.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
print(f"{len(images)} images hors sujet trouvées")
if len(images) < 20:
    print("Attention : moins de 20 images, les pourcentages seront peu fiables.")

modele, classes = charger_modele()
lignes = []
for p in images:
    try:
        r = predire(modele, classes, p)
    except Exception as e:
        print("Ignorée :", p.name, "(", type(e).__name__, ")")
        continue
    lignes.append({"image": p.name, "classe_predite": r["classe"],
                   "confiance": round(r["confiance"], 3), "niveau": r["niveau"]})

df = pd.DataFrame(lignes)
df.to_csv(SORTIE / "hors_sujet_detail.csv", index=False)
print(df.to_string(index=False))

# Part d'images qui afficheraient une maladie (niveau fiable ou à confirmer)
repart = df["niveau"].value_counts()
print("\nRépartition des niveaux :", repart.to_dict())
affiche = (df["niveau"] != "incertain").mean()
fiable = (df["niveau"] == "fiable").mean()
print(f"Images qui afficheraient une maladie : {affiche:.0%}  (dont 'fiable' : {fiable:.0%})")

# Comparaison avec les images de test (feuilles de manioc)
conf_test = np.load(RACINE / "Bases" / "models" / "proba_test_b0_tta.npy").max(axis=1)
print(f"Rappel, images de test : 'incertain' = {(conf_test < 0.5).mean():.0%}, "
      f"'fiable' = {(conf_test >= 0.7).mean():.0%}")

fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.hist(conf_test, bins=20, range=(0.15, 1), alpha=0.6, density=True,
        label="Feuilles de manioc (test)", color="#4c8c4a")
ax.hist(df["confiance"], bins=20, range=(0.15, 1), alpha=0.6, density=True,
        label=f"Hors sujet (n={len(df)})", color="#d98c3f")
ax.axvline(0.5, color="gray", ls="--")
ax.axvline(0.7, color="gray", ls="--")
ax.set_xlabel("Confiance du modèle")
ax.set_ylabel("Densité")
ax.set_title("Confiance sur les feuilles de manioc et sur les images hors sujet")
ax.legend()
fig.savefig(SORTIE / "hors_sujet_confiance.png", dpi=300, bbox_inches="tight", facecolor="white")
print("Graphique enregistré dans", SORTIE)