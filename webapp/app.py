"""Application web - Module 1 : detection de pneumonie sur radiographie thoracique.

Lancement : streamlit run app.py
Fichiers attendus dans le meme dossier : pneumonia_model.py, pneumonia_best.pt, model_config.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from matplotlib import colormaps
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

st.set_page_config(page_title="Radiographie thoracique - Pneumonie", layout="wide")

WEIGHTS = HERE / "pneumonia_best.pt"
CONFIG = HERE / "model_config.json"

# Palette de couleurs utilisee partout (interface et graphiques)
NAVY = "#12263A"
TEAL = "#0F766E"
RED = "#C2410C"
GREEN = "#15803D"
GREY = "#64748B"

# ---------------------------------------------------------------------------
# Mise en forme : feuille de style appliquee a toute l'application
# ---------------------------------------------------------------------------
CSS = """
<style>
.block-container {padding-top: 3.6rem; max-width: 1200px;}
html, body, [class*="css"] {font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;}

/* Bandeau de titre en haut de chaque page */
.hero {background: linear-gradient(120deg, #12263A 0%, #0F766E 100%); color: #FFFFFF;
       padding: 28px 32px; border-radius: 16px; margin-bottom: 22px;}
.hero h1 {color: #FFFFFF; font-size: 1.9rem; margin: 0 0 6px 0; padding: 0; font-weight: 700;}
.hero p {color: #D5E8E6; margin: 0; font-size: 1rem;}

/* Cartes blanches */
.card {background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 20px 22px;
       box-shadow: 0 1px 3px rgba(18, 38, 58, 0.06); height: 100%;}
.card h3 {margin: 0 0 8px 0; font-size: 1.1rem; color: #12263A;}
.card p {margin: 0; color: #475569; line-height: 1.55;}
.tag {display: inline-block; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase;
      color: #0F766E; background: #E6F4F2; padding: 3px 10px; border-radius: 999px; margin-bottom: 10px;}

/* Resultat de la prediction */
.verdict {border-radius: 14px; padding: 18px 22px; margin: 6px 0 14px 0;}
.verdict.pos {background: #FFF1E8; border: 1px solid #F4C3A5;}
.verdict.neg {background: #E9F7EE; border: 1px solid #B5E0C4;}
.verdict .label {font-size: 0.8rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #64748B;}
.verdict .value {font-size: 1.9rem; font-weight: 800; line-height: 1.2;}
.verdict.pos .value {color: #C2410C;}
.verdict.neg .value {color: #15803D;}
.verdict .detail {color: #475569; margin-top: 4px;}

/* Jauge de probabilite avec repere du seuil */
.gauge {position: relative; height: 14px; border-radius: 999px; background: #E2E8F0; margin: 26px 0 8px 0;}
.gauge .fill {height: 100%; border-radius: 999px; background: linear-gradient(90deg, #15803D, #EAB308, #C2410C);}
.gauge .mask {position: absolute; top: 0; right: 0; height: 100%; background: #E2E8F0; border-radius: 0 999px 999px 0;}
.gauge .mark {position: absolute; top: -6px; width: 3px; height: 26px; background: #12263A; border-radius: 2px;}
.gauge .mark span {position: absolute; top: -20px; left: -28px; width: 60px; text-align: center; font-size: 0.72rem; color: #12263A;}
.gauge-scale {display: flex; justify-content: space-between; font-size: 0.75rem; color: #64748B;}

/* Petites tuiles de chiffres */
.stat {background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px; padding: 12px 14px;}
.stat .k {font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em; color: #64748B;}
.stat .v {font-size: 1.35rem; font-weight: 700; color: #12263A;}

/* Chiffres cles du module 2 */
[data-testid="stMetricValue"] {font-size: 1.5rem; white-space: nowrap;}

/* Barre laterale */
section[data-testid="stSidebar"] {background: #12263A;}
section[data-testid="stSidebar"] * {color: #E8EEF4;}
section[data-testid="stSidebar"] [data-baseweb="checkbox"] span {color: #E8EEF4;}
.side-title {font-size: 1.05rem; font-weight: 700; margin-bottom: 2px;}
.side-sub {font-size: 0.8rem; color: #9FB3C8; margin-bottom: 14px;}
</style>
"""


def hero(title, subtitle):
    """Bandeau de titre."""
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def stat(label, value):
    """Petite tuile avec un libelle et une valeur."""
    return f'<div class="stat"><div class="k">{label}</div><div class="v">{value}</div></div>'


def gauge(p, threshold):
    """Jauge horizontale : la zone coloree va jusqu'a la probabilite, le trait fonce marque le seuil de decision."""
    p = min(max(p, 0.0), 1.0)
    t = min(max(threshold, 0.0), 1.0)
    return (
        '<div class="gauge">'
        '<div class="fill"></div>'
        f'<div class="mask" style="width:{(1 - p) * 100:.1f}%"></div>'
        f'<div class="mark" style="left:{t * 100:.1f}%"><span>seuil {t:.2f}</span></div>'
        "</div>"
        '<div class="gauge-scale"><span>0 %</span><span>50 %</span><span>100 %</span></div>'
    )


@st.cache_resource(show_spinner="Chargement du modele...")
def get_model():
    import pneumonia_model as pm
    model, cfg = pm.load_for_inference(WEIGHTS, CONFIG, device="cpu")
    return pm, model, cfg


def overlay(gray_u8, cam, alpha=0.4):
    """Superpose la carte Grad-CAM (valeurs entre 0 et 1) a l'image en niveaux de gris."""
    heat = (colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    base = np.stack([gray_u8] * 3, axis=-1).astype(np.float32)
    out = (1 - alpha) * base + alpha * heat.astype(np.float32)
    return out.clip(0, 255).astype(np.uint8)


def style_axes(ax):
    """Graphique epure : pas de cadre haut et droite, grille discrete."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=9)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_accueil():
    hero("Projet Deep Learning - M2 Data Science",
         "Deux modules : classification de radiographies et prevision d'un cours de bourse.")
    st.write(
        "Cette application regroupe deux modules. Le module 1 classe des radiographies "
        "thoraciques en NORMAL ou PNEUMONIA. Le module 2 prevoit le cours de l'action "
        "Samsung sur 20 jours ouvres avec Neural Prophet."
    )
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            '<div class="card"><span class="tag">Module 1</span><h3>Radiographies thoraciques</h3>'
            "<p>Classe une radiographie en NORMAL ou PNEUMONIA, avec la probabilite et la carte Grad-CAM "
            "qui montre les zones regardees par le modele.</p></div>", unsafe_allow_html=True)
    with c2:
        st.markdown(
            '<div class="card"><span class="tag">Module 2</span><h3>Cours de l\'action Samsung</h3>'
            "<p>Prevision sur 20 jours ouvres avec Neural Prophet, accompagnee d'un intervalle "
            "d'incertitude et d'un test sur les derniers jours connus.</p></div>", unsafe_allow_html=True)
    st.write("")
    st.warning("Il ne remplace pas l'avis d'un medecin et ne doit pas servir au diagnostic.")


def page_module1():
    hero("Module 1 - Detection de pneumonie",
         "Televerse une radiographie thoracique : le modele donne sa probabilite et montre ce qu'il regarde.")
    if not (WEIGHTS.exists() and CONFIG.exists() and (HERE / "pneumonia_model.py").exists()):
        st.error(
            "Fichiers du modele introuvables. Copie pneumonia_best.pt, model_config.json et "
            "pneumonia_model.py (produits par le notebook) a cote de app.py."
        )
        return
    pm, model, cfg = get_model()

    with st.sidebar:
        st.markdown('<div class="side-title">Reglages</div><div class="side-sub">Seuil de decision et affichage</div>',
                    unsafe_allow_html=True)
        use_clinical = st.checkbox("Utiliser le seuil clinique", value=True,
                                   help="Seuil choisi sur la validation pour garantir un rappel eleve.")
        custom = st.slider("Seuil manuel", 0.01, 0.99, 0.50, 0.01, disabled=use_clinical)
        show_cam = st.checkbox("Afficher Grad-CAM", value=True)
    threshold = float(cfg["threshold"]) if use_clinical else float(custom)

    file = st.file_uploader("Televerse une radiographie (jpg, jpeg, png)", type=["jpg", "jpeg", "png"])
    if file is None:
        st.info("Aucune image pour le moment.")
    else:
        try:
            img = Image.open(file)
            img.load()
        except Exception:
            st.error("Image illisible. Essaie un autre fichier jpg ou png.")
            return
        cfg_run = {**cfg, "threshold": threshold}
        with st.spinner("Analyse en cours..."):
            res = pm.predict_pil(model, cfg_run, img, with_cam=show_cam)
        p = res["prob_pneumonia"]

        left, right = st.columns([3, 2], gap="large")
        with left:
            c1, c2 = st.columns(2)
            with c1:
                st.image(res["image_gray"], caption="Image envoyee au modele", use_container_width=True)
            with c2:
                if show_cam and res["cam"] is not None:
                    st.image(overlay(res["image_gray"], res["cam"]),
                             caption="Grad-CAM : zones qui poussent vers la classe pneumonie", use_container_width=True)
        with right:
            pos = res["label"] == "PNEUMONIA"
            if pos:
                detail = f"Probabilite {p:.1%}, seuil {threshold:.3f}"
            else:
                detail = f"Probabilite de pneumonie {p:.1%}, seuil {threshold:.3f}"
            st.markdown(
                f'<div class="verdict {"pos" if pos else "neg"}"><div class="label">Resultat</div>'
                f'<div class="value">{res["label"]}</div><div class="detail">{detail}</div></div>',
                unsafe_allow_html=True)
            st.markdown(f"**Probabilite de pneumonie : {p:.1%}**")
            st.markdown(gauge(p, threshold), unsafe_allow_html=True)
            st.caption("Une carte concentree sur les poumons est rassurante ; une carte sur les bords ou du texte "
                       "signale un possible raccourci appris par le modele.")

    with st.expander("A propos du modele"):
        params_m = cfg.get("params", 0) / 1e6
        tiles = [("Architecture", cfg["arch"]), ("Taille d'image", f"{cfg['img_size']} * {cfg['img_size']}"),
                 ("Parametres", f"{params_m:.2f} M"), ("Seuil clinique", f"{cfg['threshold']:.3f}")]
        cols = st.columns(len(tiles))
        for col, (k, v) in zip(cols, tiles):
            col.markdown(stat(k, v), unsafe_allow_html=True)
        st.write("")
        st.write(f"Architecture : {cfg['arch']}, image {cfg['img_size']} * {cfg['img_size']} pixels, "
                 f"{params_m:.2f} millions de parametres.")
        st.write(f"Seuil clinique : {cfg['threshold']:.3f} (rappel vise sur la validation : {cfg.get('target_recall', 0):.0%}).")
        for key, title in [("val_metrics", "Validation"), ("test_metrics_clinical_threshold", "Test, seuil clinique"),
                           ("test_metrics_threshold_0_5", "Test, seuil 0.5")]:
            if key in cfg:
                st.write(title)
                st.dataframe({k: [round(float(v), 4)] for k, v in cfg[key].items()}, hide_index=True)
        st.caption(cfg.get("disclaimer", ""))


def page_module2():
    import pandas as pd
    import matplotlib.pyplot as plt
    hero("Module 2 - Prevision du cours Samsung sur 20 jours",
         "Prevision par Neural Prophet sur les 20 prochains jours ouvres, avec intervalle d'incertitude.")
    files = ["samsung_history.csv", "samsung_forecast.csv", "samsung_backtest.csv", "samsung_metrics.json"]
    if not all((HERE / f).exists() for f in files):
        st.error("Fichiers introuvables. Copie " + ", ".join(files) + " (produits par le notebook Samsung_NeuralProphet) a cote de app.py.")
        return
    hist = pd.read_csv(HERE / "samsung_history.csv", parse_dates=["ds"])
    fc = pd.read_csv(HERE / "samsung_forecast.csv", parse_dates=["ds"])
    bt = pd.read_csv(HERE / "samsung_backtest.csv", parse_dates=["ds"])
    info = json.loads((HERE / "samsung_metrics.json").read_text())
    if info.get("quick_run"):
        st.warning("Ces fichiers viennent d'un test rapide : les resultats n'ont aucune valeur.")

    # Trois tuiles de chiffres cles
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1.container(border=True):
        st.metric("Dernier cours connu", f"{info['dernier_cours']:,.0f}", help=info["derniere_date_connue"])
    with c2.container(border=True):
        st.metric("Prevision a 20 jours", f"{fc.yhat.iloc[-1]:,.0f}", f"{fc.yhat.iloc[-1] / info['dernier_cours'] - 1:+.1%}")
    with c3.container(border=True):
        st.metric("Intervalle 90 % a 20 jours", f"{fc.lo.iloc[-1]:,.0f} a {fc.hi.iloc[-1]:,.0f}")

    n_hist = st.slider("Jours d'historique affiches", 30, min(len(hist), 500), 120, 10)
    fig, ax = plt.subplots(figsize=(10, 4))
    h = hist.iloc[-n_hist:]
    ax.plot(h.ds, h.y, label="historique", color=NAVY, lw=1.6)
    ax.plot(fc.ds, fc.yhat, label="prevision", color=RED, lw=2)
    ax.fill_between(fc.ds, fc.lo, fc.hi, alpha=0.18, color=RED, label="intervalle 90 %")
    ax.set_ylabel("cours (wons)")
    ax.legend(frameon=False)
    style_axes(ax)
    st.pyplot(fig)

    st.dataframe(fc.assign(ds=fc.ds.dt.date).round(0), hide_index=True)
    st.download_button("Telecharger la prevision (CSV)", fc.to_csv(index=False), "samsung_forecast.csv", "text/csv")

    with st.expander("Fiabilite : test sur les 20 derniers jours connus"):
        fig2, ax2 = plt.subplots(figsize=(10, 3.6))
        ax2.plot(bt.ds, bt.reel, label="reel", color=NAVY, lw=1.8)
        ax2.plot(bt.ds, bt.prevision, label="Neural Prophet", color=RED, lw=2)
        ax2.plot(bt.ds, bt.naif, "--", label="modele naif", color=GREY)
        ax2.fill_between(bt.ds, bt.lo, bt.hi, alpha=0.15, color=RED)
        ax2.legend(frameon=False)
        style_axes(ax2)
        st.pyplot(fig2)
        t, n = info["test"], info["test_naif"]
        st.write(f"Erreur moyenne (MAE) : {t['mae']:,.0f} wons pour Neural Prophet contre {n['mae']:,.0f} pour le modele naif "
                 f"(rapport {t['rapport_au_naif']:.2f}, inferieur a 1 = meilleur que le naif).")
        st.write(f"Configuration retenue : {info['configuration']}. Couverture de l'intervalle sur le test : "
                 f"{info['couverture_intervalle_test']:.0%}.")
    st.caption("Les cours boursiers sont tres difficiles a predire : le modele naif est souvent aussi bon. " + info.get("avertissement", ""))


PAGES = {"Accueil": page_accueil, "Module 1 - Pneumonie": page_module1, "Module 2 - Samsung": page_module2}

st.markdown(CSS, unsafe_allow_html=True)
with st.sidebar:
    st.markdown('<div class="side-title">Deep Learning M2 DS</div><div class="side-sub">Application web</div>',
                unsafe_allow_html=True)
    choice = st.radio("Navigation", list(PAGES))
PAGES[choice]()
