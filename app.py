"""app.py : interface Streamlit. Lancer avec : streamlit run app.py"""
import json
from pathlib import Path

import streamlit as st
from PIL import UnidentifiedImageError

from predictor import SEUIL_FLOU, charger_modele, predire

st.set_page_config(page_title="Maladies du manioc", page_icon="🌿")

FICHES = json.load(open(Path(__file__).parent / "maladies.json", encoding="utf-8"))
NOMS = {cle: fiche["nom"] for cle, fiche in FICHES.items()}
NIVEAUX = {
    "fiable": ("#1F7A4D", "RÉSULTAT FIABLE"),
    "a_confirmer": ("#C27A1A", "À CONFIRMER"),
    "incertain": ("#A63D2A", "IMAGE INCERTAINE"),
}

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.2rem; max-width: 900px;}
.hero {background: linear-gradient(135deg, #1F4D3A 0%, #2E6B50 100%); padding: 26px 30px;
       border-radius: 16px; border-bottom: 5px solid #B8862B; margin-bottom: 18px;}
.hero h1 {color: #fff; font-size: 1.9rem; margin: 0 0 6px 0; padding: 0;}
.hero p {color: #E8DDC4; margin: 0; font-size: 1rem;}
.card {background: #fff; border-radius: 14px; padding: 18px 20px;
       box-shadow: 0 2px 10px rgba(31,77,58,.12); border-left: 6px solid var(--c);}
.badge {display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: .75rem;
        font-weight: 700; letter-spacing: .05em; color: #fff; background: var(--c);}
.nom {font-size: 1.4rem; font-weight: 700; color: #1F4D3A; margin: 8px 0 2px 0;}
.conf {font-size: 2.4rem; font-weight: 800; color: var(--c); line-height: 1.1;}
.sous {color: #6b6b6b; font-size: .85rem;}
.bar-row {display: flex; align-items: center; margin: 6px 0; font-size: .88rem;}
.bar-label {width: 46%;}
.bar-track {flex: 1; background: #EFE7D2; border-radius: 8px; height: 12px; overflow: hidden;}
.bar-fill {height: 100%; border-radius: 8px;}
.bar-val {width: 52px; text-align: right; color: #555;}
.note {background: #F8F3E7; border-left: 4px solid #B8862B; padding: 10px 14px;
       border-radius: 8px; font-size: .9rem; color: #444;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Chargement du modèle…")
def modele_en_memoire():
    return charger_modele()


# ---------- Menu latéral ----------
with st.sidebar:
    st.markdown("### 📷 Pour une bonne photo")
    st.markdown("- une seule feuille, de près\n- bonne lumière, image nette\n"
                "- le modèle ne connaît **que** les feuilles de manioc")
    st.markdown("### 🎯 Lire la confiance")
    st.markdown("- **≥ 70 %** : résultat fiable\n- **50 à 70 %** : à confirmer\n"
                "- **< 50 %** : image incertaine")
    st.markdown("### ℹ️ À propos")
    st.caption("EfficientNetB0 fine-tuné. Précision d'environ 80 % sur le jeu de test de ce "
               "projet, très variable selon la maladie. Outil de démonstration issu d'un "
               "projet académique (ENSPY).")

# ---------- En-tête ----------
st.markdown(
    """<div class="hero"><h1>🌿 Détection des maladies du manioc</h1>
    <p>Photographie une feuille : le modèle estime la maladie la plus probable.
    Aide à l'identification, <b>ce n'est pas un diagnostic</b>.</p></div>""",
    unsafe_allow_html=True)

onglet_envoi, onglet_photo = st.tabs(["📁 Envoyer une photo", "📷 Prendre une photo"])
with onglet_envoi:
    f_envoi = st.file_uploader("Photo de la feuille", type=["jpg", "jpeg", "png"])
with onglet_photo:
    f_photo = st.camera_input("Photographie une feuille de manioc")
fichier = f_envoi or f_photo

if fichier is None:
    st.markdown('<div class="note">⬆️ Envoie la photo d\'<b>une seule feuille</b> de manioc, '
                'ou prends-la avec l\'appareil photo.</div>', unsafe_allow_html=True)
    st.stop()

modele, classes = modele_en_memoire()
try:
    with st.spinner("Analyse en cours…"):
        res = predire(modele, classes, fichier)
except (UnidentifiedImageError, OSError):
    st.error("Ce fichier n'est pas une image lisible. Essaie une autre photo.")
    st.stop()

classe, conf, niveau = res["classe"], res["confiance"], res["niveau"]
couleur, etiquette = NIVEAUX[niveau]

col_photo, col_res = st.columns([1, 1.15], gap="large")

with col_photo:
    st.image(fichier, use_container_width=True)
    if res["nettete"] < SEUIL_FLOU:
        st.warning("📷 Photo très floue : reprends-la plus nette, le résultat serait moins fiable.")

with col_res:
    titre = "Image trop incertaine" if niveau == "incertain" else NOMS.get(classe, classe)
    st.markdown(
        f"""<div class="card" style="--c:{couleur}"><span class="badge">{etiquette}</span>
        <div class="nom">{titre}</div><div class="conf">{conf:.0%}</div>
        <div class="sous">confiance du modèle</div></div>""",
        unsafe_allow_html=True)
    if niveau == "fiable":
        st.caption("Estimation du modèle, à vérifier : un résultat fiable peut rester faux.")
    elif niveau == "a_confirmer":
        st.write("Le modèle hésite. Reprends une photo et demande l'avis d'un technicien "
                 "agricole avant toute décision.")
    else:
        st.write("Aucune maladie n'est affichée. Reprends une photo plus nette, d'une seule "
                 "feuille de manioc.")

st.markdown("#### Probabilités par classe")
lignes = ""
for c, p in sorted(res["probabilites"].items(), key=lambda kv: -kv[1]):
    teinte = "#1F4D3A" if c == classe else "#C9B98A"
    lignes += (f'<div class="bar-row"><div class="bar-label">{NOMS.get(c, c)}</div>'
               f'<div class="bar-track"><div class="bar-fill" style="width:{p * 100:.1f}%;'
               f'background:{teinte}"></div></div><div class="bar-val">{p:.0%}</div></div>')
st.markdown(lignes, unsafe_allow_html=True)

if niveau != "incertain" and classe in FICHES:
    fiche = FICHES[classe]
    with st.expander(f"📖 À propos : {fiche['nom']}", expanded=(niveau == "fiable")):
        st.caption(fiche["type"])
        st.write(fiche["description"])
        st.markdown("**Symptômes habituels**")
        st.markdown("\n".join(f"- {s}" for s in fiche["symptomes"]))
        st.markdown("**Pratiques de gestion recommandées**")
        st.markdown("\n".join(f"- {g}" for g in fiche["gestion"]))
        st.caption("Sources : " + " ; ".join(fiche["sources"]) + ". Conseils généraux : "
                   "demande l'avis d'un technicien agricole de ta région.")

st.divider()
st.caption("Outil de démonstration issu d'un projet académique. Il peut se tromper, notamment "
           "sur les maladies rares ou les photos très différentes de ses données "
           "d'entraînement. Il ne remplace pas un expert agricole.")