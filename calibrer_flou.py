from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from predictor import preparer_image, mesurer_nettete

DEST = Path(__file__).parent.parent / "Bases" / "Colab_dataset"
manifest = pd.read_csv(DEST / "manifest.csv")
val = manifest[manifest["ensemble"] == "val"]
echantillon = pd.concat([g.sample(20, random_state=1) for _, g in val.groupby("classe_finale")])

nettes, legers, forts = [], [], []
for f in echantillon["fichier"]:
    x = preparer_image(DEST / f, deja_prepare=True)
    nettes.append(mesurer_nettete(x))
    legers.append(mesurer_nettete(cv2.GaussianBlur(x, (0, 0), 1.5)))   # flou léger
    forts.append(mesurer_nettete(cv2.GaussianBlur(x, (0, 0), 4)))      # flou extrême

nettes, legers, forts = map(np.array, (nettes, legers, forts))
print(f"Nettes  : min {nettes.min():.0f}, 5e centile {np.percentile(nettes, 5):.0f}, médiane {np.median(nettes):.0f}")
print(f"Flou léger (sigma 1,5) : médiane {np.median(legers):.0f}, 90e centile {np.percentile(legers, 90):.0f}")
print(f"Flou fort  (sigma 4)   : médiane {np.median(forts):.0f}, max {forts.max():.0f}")
for s in [100, 150, 200, 300, 400]:
    print(f"Seuil {s:>4} : nettes signalées à tort {np.mean(nettes < s):5.0%} | "
          f"flou léger détecté {np.mean(legers < s):5.0%} | flou fort détecté {np.mean(forts < s):5.0%}")