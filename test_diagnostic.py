from pathlib import Path
import numpy as np
import tensorflow as tf
from predictor import charger_modele, preparer_image, niveau_confiance

RACINE = Path(__file__).parent.parent / "Bases"
VAL = RACINE / "Colab_dataset" / "val"

modele, classes = charger_modele()
proba_ref = np.load(RACINE / "models" / "proba_val_b0_tta.npy")
fichiers = [f for c in classes for f in sorted((VAL / c).glob("*.jpg"))]


def preparer_tf(chemin):
    """Lecture avec TensorFlow, comme pendant l'entraînement."""
    img = tf.io.decode_image(tf.io.read_file(str(chemin)), channels=3,
                             expand_animations=False)
    return tf.image.resize(img, (300, 300)).numpy()


def proba_tta(x):
    """Même assemblage TTA que predictor.py, à partir d'un tableau."""
    x = x[None, ...]
    lot = np.concatenate([x, x[:, :, ::-1, :], x[:, ::-1, :, :],
                          x[:, ::-1, ::-1, :]], axis=0)
    return modele(lot, training=False).numpy().mean(axis=0)


pix, ecart_pil, ecart_tf, changements = [], [], [], 0
for i in range(0, 1016, 43):
    a = preparer_image(fichiers[i])        # lecture Pillow (application)
    b = preparer_tf(fichiers[i])           # lecture TensorFlow (entraînement)
    pix.append(np.abs(a - b).max())
    pa, pb = proba_tta(a), proba_tta(b)
    ecart_pil.append(np.abs(pa - proba_ref[i]).max())
    ecart_tf.append(np.abs(pb - proba_ref[i]).max())
    changements += niveau_confiance(float(proba_ref[i].max())) != niveau_confiance(float(pa.max()))

print(f"Différence maximale de pixel entre les deux lectures : {max(pix):.1f}  (sur 255)")
print(f"Écart de probabilité, lecture Pillow       : max {max(ecart_pil):.5f}")
print(f"Écart de probabilité, lecture TensorFlow   : max {max(ecart_tf):.5f}")
print(f"Images dont le niveau de confiance change avec Pillow : {changements} sur {len(pix)}")