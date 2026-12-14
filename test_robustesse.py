import io
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

from predictor import charger_modele, predire

RACINE = Path(__file__).parent.parent
DEST = RACINE / "Bases" / "Colab_dataset"
SORTIE = RACINE / "Graphiques" / "application"
SORTIE.mkdir(parents=True, exist_ok=True)

modele, classes = charger_modele()

# 10 images de test par classe
manifest = pd.read_csv(DEST / "manifest.csv")
test = manifest[manifest["ensemble"] == "test"]
echantillon = pd.concat([
    g.sample(10, random_state=0) for _, g in test.groupby("classe_finale")
])


def jpeg_fort(im):
    tampon = io.BytesIO()
    im.save(tampon, "JPEG", quality=15)
    return Image.open(io.BytesIO(tampon.getvalue()))


degradations = {
    "originale": lambda im: im,
    "floue": lambda im: im.filter(ImageFilter.GaussianBlur(4)),
    "sombre": lambda im: ImageEnhance.Brightness(im).enhance(0.4),
    "surexposee": lambda im: ImageEnhance.Brightness(im).enhance(1.8),
    "tres petite": lambda im: im.resize((max(1, im.width // 3), max(1, im.height // 3))),
    "compression forte": jpeg_fort,
    "tournee de 90°": lambda im: im.rotate(90, expand=True),
}

lignes = []
for _, r in echantillon.iterrows():
    with Image.open(DEST / r["fichier"]) as im:
        im = im.convert("RGB")
        for nom, f in degradations.items():
            tampon = io.BytesIO()
            f(im).convert("RGB").save(tampon, "PNG")
            tampon.seek(0)
            res = predire(modele, classes, tampon)
            lignes.append({"fichier": r["fichier"], "vraie": r["classe_finale"],
                           "degradation": nom, "predite": res["classe"],
                           "confiance": res["confiance"], "niveau": res["niveau"]})

df = pd.DataFrame(lignes)
df.to_csv(SORTIE / "robustesse_detail.csv", index=False)

base = df[df["degradation"] == "originale"].set_index("fichier")["predite"]
df["meme_que_originale"] = df["predite"] == df["fichier"].map(base)
df["juste"] = df["predite"] == df["vraie"]

resume = df.groupby("degradation", sort=False).agg(
    precision=("juste", "mean"),
    meme_classe_que_originale=("meme_que_originale", "mean"),
    confiance_moyenne=("confiance", "mean"),
    part_incertaine=("niveau", lambda s: (s == "incertain").mean()),
).round(3)
print(resume.to_string())
resume.to_csv(SORTIE / "robustesse_resume.csv")

fig, ax = plt.subplots(figsize=(8.5, 4.5))
ax.bar(resume.index, resume["precision"], color="#4c8c4a")
ax.set_ylim(0, 1)
ax.set_ylabel("Précision (60 images de test)")
ax.set_title("Robustesse de l'application aux dégradations de l'image")
plt.xticks(rotation=25, ha="right")
fig.savefig(SORTIE / "robustesse_precision.png", dpi=300, bbox_inches="tight", facecolor="white")
print("Graphique enregistré dans", SORTIE)