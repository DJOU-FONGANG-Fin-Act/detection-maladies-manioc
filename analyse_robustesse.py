from pathlib import Path
import pandas as pd

SORTIE = Path(__file__).parent.parent / "Graphiques" / "application"
df = pd.read_csv(SORTIE / "robustesse_detail.csv")
df["juste"] = df["predite"] == df["vraie"]

ordre = ["originale", "floue", "sombre", "surexposee", "tres petite",
         "compression forte", "tournee de 90°"]
n = df.pivot_table(index="degradation", columns="niveau", values="juste",
                   aggfunc="size", fill_value=0).reindex(ordre)
p = df.pivot_table(index="degradation", columns="niveau", values="juste",
                   aggfunc="mean").round(2).reindex(ordre)
print("Nombre d'images par niveau :\n", n.to_string())
print("\nPrécision par niveau :\n", p.to_string())