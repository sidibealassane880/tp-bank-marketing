"""Application Streamlit du TP Bank Marketing.

Lancement :
    streamlit run app.py

Pages : Accueil, Données, Visualisation, Apprentissage, Évaluation, Prédiction.
Le code métier (nettoyage, graphiques, pipelines) est dans ``src/ml_core.py``.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ml_core import (
    BankDataset,
    CLEAN_CSV,
    COLOR_MAP,
    DataVisualizer,
    EDUCATION_FR,
    FEATURES,
    JOB_FR,
    MARITAL_FR,
    MODEL_SPECS,
    RAW_CSV,
    YESNO_FR,
    build_model,
    clean_dataframe,
    load_saved_models,
)

# ---------------------------------------------------------------------------
# Configuration générale
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Bank Marketing – Machine Learning",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "🏠 Accueil",
    "📊 Données",
    "📈 Visualisation",
    "🤖 Apprentissage",
    "✅ Évaluation",
    "🔮 Prédiction",
]


# ---------------------------------------------------------------------------
# Ressources mises en cache
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_dataset() -> BankDataset:
    """Charge et nettoie le jeu de données une seule fois par serveur."""
    source = RAW_CSV if RAW_CSV.exists() else CLEAN_CSV
    dataset = BankDataset()
    dataset.df = pd.read_csv(source, sep=";")
    dataset.clean()
    return dataset


@st.cache_resource(show_spinner=False)
def get_models() -> dict:
    """Charge les modèles sérialisés dans models/ (dict partagé et mutable)."""
    return load_saved_models()


def ensure_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Prépare la partition train/test une seule fois par session."""
    if "split" not in st.session_state:
        dataset = get_dataset()
        st.session_state["split"] = dataset.prepare()
    return st.session_state["split"]


def model_label(key: str) -> str:
    for nom, spec in MODEL_SPECS.items():
        if spec["key"] == key:
            return nom
    return key


def current_models() -> dict:
    return get_models()


# ---------------------------------------------------------------------------
# Page 1 : Accueil
# ---------------------------------------------------------------------------
def page_accueil() -> None:
    dataset = get_dataset()
    df = dataset.df
    modeles = current_models()

    st.title("Bank Marketing – Machine Learning")
    st.header("Machine Learning Dashboard")
    st.write(
        "Bienvenue dans l'application d'analyse et de prédiction des souscriptions "
        "bancaires. Utilisez le menu latéral pour explorer les données, visualiser "
        "les tendances, entraîner les modèles et simuler un nouveau client."
    )

    taux = (df["y"] == "yes").mean() * 100
    meilleur = max(
        (m.metrics.get("f1", 0.0) for m in modeles.values()), default=None
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Clients", f"{len(df):,}".replace(",", " "))
    col2.metric("Variables retenues", len(FEATURES) + 1)  # 7 explicatives + la cible
    col3.metric("Taux de souscription", f"{taux:.1f} %")
    col4.metric(
        "Meilleur F1 (test)",
        f"{meilleur:.3f}" if meilleur is not None else "–",
    )

    st.divider()
    gauche, droite = st.columns([3, 2])
    with gauche:
        st.subheader("Le problème métier")
        st.markdown(
            """
La banque veut cibler les clients susceptibles de souscrire à un **dépôt à terme**
afin de réduire le coût des campagnes téléphoniques. La cible `y` vaut `yes` si le
client a souscrit, `no` sinon.

L'application couvre tout le pipeline :

1. **Nettoyage** des données brutes (doublons, valeurs vides, typage) ;
2. **Exploration** et **visualisation** interactives ;
3. **Entraînement** de trois classifieurs avec hyperparamètre réglable ;
4. **Évaluation** sur un jeu de test commun (accuracy, précision, rappel, F1) ;
5. **Prédiction** pour un nouveau client, avec probabilité estimée.
            """
        )
    with droite:
        st.subheader("Les 8 variables du TP")
        variables = pd.DataFrame(
            [
                ("age", "Âge du client", "Numérique"),
                ("job", "Profession", "Catégorielle"),
                ("marital", "Situation matrimoniale", "Catégorielle"),
                ("education", "Niveau d'études", "Catégorielle"),
                ("balance", "Solde bancaire moyen", "Numérique"),
                ("housing", "Crédit immobilier", "Catégorielle"),
                ("loan", "Prêt personnel", "Catégorielle"),
                ("y", "Souscription (cible)", "Cible"),
            ],
            columns=["Variable", "Description", "Type"],
        )
        st.dataframe(variables, hide_index=True)

    st.info(
        "Les modèles entraînés sont sauvegardés dans `models/` au format joblib. "
        "Ils sont rechargés automatiquement au démarrage de l'application."
    )


# ---------------------------------------------------------------------------
# Page 2 : Données
# ---------------------------------------------------------------------------
def page_donnees() -> None:
    dataset = get_dataset()
    df = dataset.df
    audit = dataset.audit

    st.title("📊 Exploration des données")
    st.write(
        "Chargement du fichier `data/bank-full.csv` (séparateur `;`), nettoyage "
        "automatique puis exploration interactive."
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Lignes brutes", f"{audit.get('lignes_brutes', len(df)):,}".replace(",", " "))
    c2.metric("Doublons supprimés", audit.get("doublons_supprimes", 0))
    c3.metric("Valeurs manquantes", audit.get("valeurs_manquantes_apres", 0))
    c4.metric("Colonnes", df.shape[1])
    c5.metric("Clients après nettoyage", f"{len(df):,}".replace(",", " "))

    with st.expander("Détail du nettoyage appliqué", expanded=False):
        st.json(audit)

    st.subheader("Dix premières observations")
    st.dataframe(df.head(10), hide_index=True)

    st.subheader("Dimensions et statistiques descriptives")
    st.write(f"Le jeu contient **{df.shape[0]:,} lignes** et **{df.shape[1]} colonnes**.".replace(",", " "))
    st.dataframe(df.describe(include="all").T)

    st.subheader("Valeurs manquantes par colonne")
    manquants = dataset.missing()
    st.dataframe(manquants, hide_index=True)
    if manquants["valeurs_manquantes"].sum() == 0:
        st.success("Aucune valeur manquante dans le jeu nettoyé.")
    else:
        st.warning("Des valeurs manquantes subsistent : elles seront imputées par le pipeline.")

    st.subheader("Filtrer les clients par âge")
    age_min, age_max = int(df["age"].min()), int(df["age"].max())
    bornes = st.slider(
        "Tranche d'âge",
        min_value=age_min,
        max_value=age_max,
        value=(age_min, age_max),
        step=1,
    )
    filtre = df[df["age"].between(*bornes)]
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Clients filtrés", f"{len(filtre):,}".replace(",", " "))
    col_b.metric(
        "Taux de souscription",
        f"{(filtre['y'] == 'yes').mean() * 100:.1f} %" if len(filtre) else "–",
    )
    col_c.metric("Âge moyen", f"{filtre['age'].mean():.1f} ans" if len(filtre) else "–")
    st.dataframe(filtre.head(10), hide_index=True)
    st.download_button(
        "Télécharger la sélection (CSV)",
        filtre.to_csv(sep=";", index=False).encode("utf-8"),
        file_name="selection_clients.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Charger un autre fichier CSV")
    uploaded = st.file_uploader(
        "Fichier au format Bank Marketing (séparateur « ; »)",
        type=["csv"],
        help="Le fichier est nettoyé avec les mêmes règles, sans modifier les données du projet.",
    )
    if uploaded is not None:
        try:
            brut = pd.read_csv(uploaded, sep=";")
            propre, audit_upload = clean_dataframe(brut, source=uploaded.name)
            st.success(
                f"{len(propre):,} lignes propres, "
                f"{audit_upload['doublons_supprimes']} doublon(s) supprimé(s).".replace(",", " ")
            )
            st.dataframe(propre.head(10), hide_index=True)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Impossible de lire ce fichier : {exc}")


# ---------------------------------------------------------------------------
# Page 3 : Visualisation
# ---------------------------------------------------------------------------
def page_visualisation() -> None:
    dataset = get_dataset()
    df = dataset.df
    viz = DataVisualizer()

    st.title("📈 Visualisation des données")
    st.write("Quatre graphiques interactifs pour comprendre la cible et les profils clients.")

    taux = (df["y"] == "yes").mean() * 100
    majoritaire = "Non" if taux < 50 else "Oui"
    st.caption(
        f"Classe majoritaire : **{majoritaire}** — {taux:.1f} % de souscriptions "
        f"({int((df['y'] == 'yes').sum()):,} clients sur {len(df):,}).".replace(",", " ")
    )

    gauche, droite = st.columns(2)
    with gauche:
        st.plotly_chart(viz.pie(df))
        st.info(
            "Le jeu est déséquilibré : la classe « Non » domine largement. "
            "Un modèle qui prédit toujours « Non » aurait donc une accuracy élevée "
            "mais un rappel nul."
        )
    with droite:
        st.plotly_chart(viz.histogram(df, "age", nbins=40))
        st.info(
            "La majorité des clients a entre 25 et 45 ans. Les souscripteurs sont "
            "un peu plus âgés en moyenne que les non-souscripteurs."
        )

    gauche, droite = st.columns(2)
    with gauche:
        fig_bar, stats = viz.bar_subscription_rate(df, min_clients=100)
        st.plotly_chart(fig_bar)
        top = stats.head(3)
        st.info(
            "Professions aux taux les plus élevés : "
            + ", ".join(f"{r.profession} ({r.taux_pct:.1f} %)" for r in top.itertuples())
            + ". Les professions à faible effectif sont exclues du graphique."
        )
    with droite:
        st.plotly_chart(viz.boxplot_balance(df))
        med = df.groupby("y")["balance"].median()
        st.info(
            f"Solde médian : {med.get('no', 0):.0f} € pour les non-souscripteurs "
            f"contre {med.get('yes', 0):.0f} € pour les souscripteurs. "
            "Les distributions se recouvrent fortement."
        )

    st.caption(
        "La variable `duration` (durée du dernier appel) est volontairement exclue : "
        "elle n'est connue qu'après l'appel et créerait une fuite d'information."
    )


# ---------------------------------------------------------------------------
# Page 4 : Apprentissage
# ---------------------------------------------------------------------------
def page_apprentissage() -> None:
    st.title("🤖 Apprentissage des modèles")
    st.write(
        "Choisissez un algorithme, réglez son hyperparamètre puis lancez "
        "l'entraînement. Le pipeline encode les variables catégorielles et "
        "normalise les variables numériques ; il est ajusté sur le train uniquement."
    )

    dataset = get_dataset()
    X_train, X_test, y_train, y_test = ensure_split()
    split = dataset.split

    c1, c2, c3 = st.columns(3)
    c1.metric("Lignes d'entraînement", f"{split['n_train']:,}".replace(",", " "))
    c2.metric("Lignes de test", f"{split['n_test']:,}".replace(",", " "))
    c3.metric("Taux de « yes » (train)", f"{split['taux_yes_train_pct']:.1f} %")

    with st.form("formulaire_apprentissage"):
        nom = st.selectbox("Algorithme", list(MODEL_SPECS))
        spec = MODEL_SPECS[nom]
        if spec["entier"]:
            valeur = st.slider(
                spec["libelle"],
                min_value=int(spec["min"]),
                max_value=int(spec["max"]),
                value=int(spec["defaut"]),
                step=int(spec["step"]),
            )
        else:
            valeur = st.slider(
                spec["libelle"],
                min_value=float(spec["min"]),
                max_value=float(spec["max"]),
                value=float(spec["defaut"]),
                step=float(spec["step"]),
            )
        valider = st.form_submit_button("Valider la configuration", type="primary")

    if valider:
        modele = build_model(nom, valeur)
        try:
            with st.spinner(f"Entraînement de {nom}…"):
                modele.train(X_train, y_train)
                metriques = modele.evaluate(X_test, y_test)
                chemin = modele.save()
            current_models()[modele.key] = modele
            st.success(
                f"Entraînement terminé : {nom} sauvegardé dans `{chemin.name}` "
                f"(accuracy {metriques['accuracy']:.3f}, F1 {metriques['f1']:.3f})."
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"L'entraînement a échoué : {exc}")

    st.divider()
    st.subheader("Modèles disponibles dans la session")
    modeles = current_models()
    if not modeles:
        st.warning("Aucun modèle chargé. Lancez un entraînement ou exécutez `scripts/train_models.py`.")
        return

    lignes = []
    for key, modele in modeles.items():
        params = modele.parametres()
        lignes.append(
            {
                "Modèle": modele.name,
                "Hyperparamètre": ", ".join(f"{k} = {v}" for k, v in params.items()) or "–",
                "Accuracy": modele.metrics.get("accuracy"),
                "F1": modele.metrics.get("f1"),
                "Entraîné le": (modele.trained_at or "–")[:19].replace("T", " "),
                "Fichier": f"models/{key}.joblib",
            }
        )
    st.dataframe(pd.DataFrame(lignes), hide_index=True)
    st.caption(
        "Chaque entraînement remplace le fichier joblib du modèle et ses métriques "
        "dans la session ; les métriques de référence restent dans `models/metrics.json`."
    )


# ---------------------------------------------------------------------------
# Page 5 : Évaluation
# ---------------------------------------------------------------------------
def page_evaluation() -> None:
    st.title("✅ Évaluation des modèles")
    st.write(
        "Les trois modèles sont comparés sur la même partition de test "
        "(20 % des données, `random_state=42`, stratification)."
    )

    modeles = current_models()
    if not modeles:
        st.warning("Aucun modèle disponible. Entraînez les modèles ou lancez le script d'entraînement.")
        return

    _, X_test, _, y_test = ensure_split()

    lignes = []
    predictions: dict[str, pd.Series] = {}
    for key, modele in modeles.items():
        y_pred = modele.predict(X_test)
        predictions[key] = y_pred
        if not modele.metrics:
            modele.evaluate(X_test, y_test)
        lignes.append(
            {
                "Modèle": modele.name,
                "Accuracy": modele.metrics["accuracy"],
                "Precision": modele.metrics["precision"],
                "Recall": modele.metrics["recall"],
                "F1-score": modele.metrics["f1"],
            }
        )

    tableau = pd.DataFrame(lignes).set_index("Modèle")
    st.subheader("Tableau de synthèse")
    st.dataframe(
        tableau.style.format("{:.4f}").highlight_max(axis=0, color="#c6e9c6"),
        width="stretch",
    )

    meilleur_acc = tableau["Accuracy"].idxmax()
    meilleur_f1 = tableau["F1-score"].idxmax()
    st.markdown(
        f"- Meilleure **accuracy** : **{meilleur_acc}** ({tableau.loc[meilleur_acc, 'Accuracy']:.4f})\n"
        f"- Meilleur **F1-score** : **{meilleur_f1}** ({tableau.loc[meilleur_f1, 'F1-score']:.4f})\n"
        f"- Le jeu de test contient {len(y_test):,} clients dont "
        f"{int(y_test.sum()):,} souscripteurs ({y_test.mean() * 100:.1f} %).".replace(",", " ")
    )

    st.subheader("Comparaison graphique")
    comparaison = tableau.reset_index().melt(
        id_vars="Modèle", var_name="Métrique", value_name="Score"
    )
    fig = px.bar(
        comparaison,
        x="Modèle",
        y="Score",
        color="Métrique",
        barmode="group",
        title="Comparaison des performances sur le jeu de test",
        template="plotly_white",
        text_auto=".3f",
    )
    fig.update_layout(yaxis_range=[0, 1], legend_title="Métrique")
    st.plotly_chart(fig)

    st.subheader("Matrice de confusion")
    choix = st.selectbox(
        "Modèle à examiner",
        options=list(predictions),
        format_func=model_label,
    )
    modele = modeles[choix]
    matrice = pd.DataFrame(
        modele.matrice_confusion,
        index=["Réel : non", "Réel : oui"],
        columns=["Prédit : non", "Prédit : oui"],
    )
    fig_cm = px.imshow(
        matrice,
        text_auto=True,
        color_continuous_scale="Blues",
        title=f"Matrice de confusion – {modele.name}",
        aspect="auto",
    )
    st.plotly_chart(fig_cm)

    vn, fp = matrice.iloc[0, 0], matrice.iloc[0, 1]
    fn, vp = matrice.iloc[1, 0], matrice.iloc[1, 1]
    st.markdown(
        f"- Vrais négatifs : **{vn}**, faux positifs : **{fp}**\n"
        f"- Faux négatifs : **{fn}**, vrais positifs : **{vp}**\n"
        f"- Sur {fn + vp} souscripteurs réels, le modèle en détecte {vp} "
        f"({vp / max(fn + vp, 1) * 100:.1f} %)."
    )

    st.info(
        "L'accuracy seule est insuffisante avec 11,7 % de positifs : un modèle qui "
        "prédit toujours « non » atteint ~88 % d'accuracy mais ne détecte aucun "
        "souscripteur. Le F1-score et le rappel mesurent réellement l'utilité métier."
    )


# ---------------------------------------------------------------------------
# Page 6 : Prédiction
# ---------------------------------------------------------------------------
PROFILS_DEMO = [
    {
        "nom": "Jeune actif",
        "age": 28,
        "job": "technician",
        "marital": "single",
        "education": "tertiary",
        "balance": 800,
        "housing": "yes",
        "loan": "no",
    },
    {
        "nom": "Cadre 45 ans",
        "age": 45,
        "job": "management",
        "marital": "married",
        "education": "tertiary",
        "balance": 6500,
        "housing": "no",
        "loan": "no",
    },
    {
        "nom": "Retraité",
        "age": 67,
        "job": "retired",
        "marital": "married",
        "education": "primary",
        "balance": 23000,
        "housing": "no",
        "loan": "no",
    },
]


def _predire(modele, profil: dict) -> tuple[int, float]:
    ligne = pd.DataFrame([{col: profil[col] for col in FEATURES}])
    classe = int(modele.predict(ligne)[0])
    proba = float(modele.predict_proba(ligne)[0])
    return classe, proba


def page_prediction() -> None:
    st.title("🔮 Prédiction d'un nouveau client")
    st.write(
        "Renseignez le profil du client : le modèle sélectionné estime la classe "
        "et la probabilité de souscription à un dépôt à terme."
    )

    modeles = current_models()
    if not modeles:
        st.warning("Aucun modèle disponible. Entraînez d'abord un modèle dans la page Apprentissage.")
        return

    dataset = get_dataset()
    df = dataset.df

    choix = st.selectbox(
        "Modèle de prédiction",
        options=list(modeles),
        index=list(modeles).index("random_forest") if "random_forest" in modeles else 0,
        format_func=model_label,
    )
    modele = modeles[choix]
    params = modele.parametres()
    st.caption(
        "Modèle : **" + modele.name + "**"
        + (" — " + ", ".join(f"{k} = {v}" for k, v in params.items()) if params else "")
    )

    with st.form("formulaire_prediction"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Âge", min_value=18, max_value=95, value=35, step=1)
            job = st.selectbox(
                "Profession",
                options=sorted(df["job"].dropna().unique()),
                index=sorted(df["job"].dropna().unique()).index("technician"),
                format_func=lambda v: JOB_FR.get(v, v),
            )
        with col2:
            marital = st.selectbox(
                "Situation matrimoniale",
                options=sorted(df["marital"].dropna().unique()),
                index=sorted(df["marital"].dropna().unique()).index("married"),
                format_func=lambda v: MARITAL_FR.get(v, v),
            )
            education = st.selectbox(
                "Niveau d'études",
                options=sorted(df["education"].dropna().unique()),
                index=sorted(df["education"].dropna().unique()).index("tertiary"),
                format_func=lambda v: EDUCATION_FR.get(v, v),
            )
        with col3:
            balance = st.number_input(
                "Solde bancaire (€)", min_value=-10000, max_value=110000, value=2500, step=100
            )
            housing = st.selectbox(
                "Crédit immobilier",
                options=["no", "yes"],
                format_func=lambda v: YESNO_FR.get(v, v),
            )
            loan = st.selectbox(
                "Prêt personnel",
                options=["no", "yes"],
                format_func=lambda v: YESNO_FR.get(v, v),
            )
        envoyer = st.form_submit_button("Prédire la souscription", type="primary")

    if envoyer:
        profil = {
            "age": age,
            "job": job,
            "marital": marital,
            "education": education,
            "balance": balance,
            "housing": housing,
            "loan": loan,
        }
        classe, proba = _predire(modele, profil)
        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Classe prédite", "Souscription" if classe == 1 else "Pas de souscription")
        c2.metric("Probabilité de souscription", f"{proba * 100:.1f} %")
        c3.metric("Modèle", modele.name)
        st.progress(min(max(proba, 0.0), 1.0))
        if classe == 1:
            st.success("Ce client est susceptible de souscrire : il peut être priorisé par la campagne.")
        else:
            st.warning("Ce client est peu susceptible de souscrire selon le modèle.")
        st.caption(
            "Rappel : la prédiction est une estimation statistique, à confronter "
            "au jugement métier et à un seuil de décision adapté au coût des appels."
        )

    st.divider()
    with st.expander("Tester trois profils de démonstration", expanded=False):
        resultats = []
        for profil in PROFILS_DEMO:
            classe, proba = _predire(modele, profil)
            resultats.append(
                {
                    "Profil": profil["nom"],
                    "Âge": profil["age"],
                    "Profession": JOB_FR.get(profil["job"], profil["job"]),
                    "Solde (€)": profil["balance"],
                    "Classe prédite": "Souscription" if classe == 1 else "Pas de souscription",
                    "Probabilité": f"{proba * 100:.1f} %",
                }
            )
        st.dataframe(pd.DataFrame(resultats), hide_index=True)
        st.caption("Ces trois profils sont également utilisés dans le rapport.")


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
def main() -> None:
    st.sidebar.title("🏦 Bank Marketing")
    st.sidebar.caption("TP Streamlit & Machine Learning")
    page = st.sidebar.radio("Menu principal", PAGES)
    st.sidebar.divider()
    modeles = current_models()
    st.sidebar.write(f"**Modèles chargés :** {len(modeles)} / {len(MODEL_SPECS)}")
    for key in modeles:
        st.sidebar.write(f"• {model_label(key)}")
    st.sidebar.divider()
    st.sidebar.caption(
        "Réalisé par : **Alassane Moussa SIDIBE**\n\n"
        "Données : UCI Bank Marketing (45 211 clients)"
    )

    if page == PAGES[0]:
        page_accueil()
    elif page == PAGES[1]:
        page_donnees()
    elif page == PAGES[2]:
        page_visualisation()
    elif page == PAGES[3]:
        page_apprentissage()
    elif page == PAGES[4]:
        page_evaluation()
    else:
        page_prediction()


if __name__ == "__main__":
    main()
