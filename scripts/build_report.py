"""Génère le rapport du TP (rapport.md et rapport.docx) à partir des résultats réels.

Usage :
    python scripts/build_report.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml_core import METRICS_JSON, RAW_CSV, BankDataset  # noqa: E402

SCREENSHOTS = ROOT / "docs" / "screenshots"
NOM_ETUDIANT = "Alassane Moussa SIDIBE"


def milliers(valeur: float | int) -> str:
    """Formate un entier avec des espaces comme séparateurs de milliers."""
    return f"{int(valeur):,}".replace(",", " ")


def charger_resultats() -> tuple[dict, dict, pd.DataFrame]:
    if not METRICS_JSON.exists():
        raise SystemExit(
            "models/metrics.json est absent. Lancez d'abord : python scripts/train_models.py"
        )
    resultats = json.loads(METRICS_JSON.read_text(encoding="utf-8"))

    dataset = BankDataset(raw_path=RAW_CSV)
    dataset.load()
    dataset.clean()
    df = dataset.df
    return resultats, resultats["donnees"], df


def statistiques(df: pd.DataFrame) -> dict:
    taux = (df["y"] == "yes").mean() * 100
    return {
        "clients": len(df),
        "taux_yes": taux,
        "taux_no": 100 - taux,
        "nb_yes": int((df["y"] == "yes").sum()),
        "nb_no": int((df["y"] == "no").sum()),
    }


def taux_par_profession(df: pd.DataFrame, min_clients: int = 100) -> pd.DataFrame:
    d = df.copy()
    d["_oui"] = (d["y"] == "yes").astype(int)
    stats = (
        d.groupby("job", as_index=False)
        .agg(clients=("_oui", "size"), taux=("_oui", "mean"))
        .query("clients >= @min_clients")
        .sort_values("taux", ascending=False)
    )
    stats["taux_pct"] = (stats["taux"] * 100).round(2)
    return stats


def soldes(df: pd.DataFrame) -> pd.DataFrame:
    stats = df.groupby("y")["balance"].agg(["median", "mean", "count"]).round(1)
    return stats


def figure_suivante(compteur: list[int], titre: str) -> str:
    compteur[0] += 1
    return f"Figure {compteur[0]} – {titre}"


def build_markdown(resultats: dict, audit: dict, df: pd.DataFrame) -> str:
    st = statistiques(df)
    profs = taux_par_profession(df)
    sold = soldes(df)
    modeles = resultats["modeles"]
    split = resultats["split"]
    versions = resultats["versions"]

    lignes_metriques = "\n".join(
        f"| {m['nom']} | {m['metriques']['accuracy']:.4f} | {m['metriques']['precision']:.4f} "
        f"| {m['metriques']['recall']:.4f} | {m['metriques']['f1']:.4f} "
        f"| {m['validation_croisee']['f1_moyenne']:.4f} |"
        for m in modeles.values()
    )

    top_profs = "\n".join(
        f"| {r.job} | {r.clients} | {r.taux_pct:.2f} % |"
        for r in profs.head(6).itertuples()
    )

    lignes_soldes = "\n".join(
        f"| {i} | {r['median']:.0f} € | {r['mean']:.0f} € | {int(r['count'])} |"
        for i, r in sold.iterrows()
    )

    reference_f1 = max(modeles.values(), key=lambda m: m["metriques"]["f1"])
    reference_acc = max(modeles.values(), key=lambda m: m["metriques"]["accuracy"])
    rf = modeles["random_forest"]
    vn, fp = rf["matrice_confusion"][0]
    fn, vp = rf["matrice_confusion"][1]

    md = f"""# Rapport TP – Streamlit et Machine Learning
## Analyse et prédiction des souscriptions bancaires (Bank Marketing)

**Étudiant :** {NOM_ETUDIANT}  
**Parcours :** Ingénierie de données / Intelligence artificielle (IA)  
**Enseignant :** Dr Solemane COULIBALY  
**Date :** {datetime.now().strftime('%d/%m/%Y')}

---

## 1. Contexte et objectifs

Une banque souhaite cibler les clients susceptibles de souscrire à un dépôt à terme
pour réduire le coût de ses campagnes. Le jeu *Bank Marketing* contient
{milliers(st['clients'])} clients et 17 variables. L'objectif est de construire une application
Streamlit qui nettoie et explore les données, entraîne trois classifieurs, les évalue
et prédit la souscription d'un nouveau client.

## 2. Données et nettoyage

Le fichier `bank-full.csv` (séparateur `;`) a été copié dans `data/`. Le nettoyage
réalisé par `BankDataset.clean()` applique les opérations suivantes : normalisation
des noms de colonnes, suppression des espaces, remplacement des chaînes vides,
**suppression des doublons exacts**, contrôle de la cible (`yes`/`no`) et conversion
des variables numériques.

| Indicateur | Valeur |
|---|---|
| Lignes brutes | {milliers(audit['lignes_brutes'])} |
| Colonnes | {audit['colonnes_brutes']} |
| Doublons supprimés | {audit['doublons_supprimes']} |
| Valeurs manquantes après nettoyage | {audit['valeurs_manquantes_apres']} |
| Lignes conservées | {milliers(audit['lignes_propres'])} |
| Taux de souscription | {st['taux_yes']:.2f} % |

Le jeu ne contenait donc aucun doublon ni valeur manquante, mais le pipeline de
nettoyage reste générique et traite ces cas. La catégorie `unknown` est conservée
comme modalité explicite : elle représente une information réellement inconnue.
Les sept variables explicatives retenues sont `age`, `job`, `marital`, `education`,
`balance`, `housing` et `loan` ; la cible est `y`.

## 3. Exploration et visualisation (Q1 à Q6)

![Distribution des souscriptions]({(SCREENSHOTS / '03_visualisation.png').relative_to(ROOT).as_posix()})

**Q1. Combien de clients ?** Le jeu contient **{milliers(st['clients'])} clients**.

**Q2. Variables numériques et catégorielles ?** Les variables numériques sont
`age` et `balance` (le fichier complet contient aussi `day`, `duration`, `campaign`,
`pdays`, `previous`). Les variables catégorielles retenues sont `job`, `marital`,
`education`, `housing`, `loan` (et `default`, `contact`, `month`, `poutcome` dans le
fichier complet). La cible `y` est binaire.

**Q3. Pourcentage de souscription ?** **{st['taux_yes']:.2f} %**
({milliers(st['nb_yes'])} clients « yes » sur {milliers(st['clients'])}).

**Q4. Classe majoritaire ?** La classe **« no »** domine avec **{st['taux_no']:.2f} %**
des clients ({milliers(st['nb_no'])}). Le jeu est donc fortement déséquilibré.

**Q5. Professions aux taux les plus élevés ?** En ne gardant que les professions
représentées par au moins 100 clients :

| Profession | Clients | Taux de souscription |
|---|---|---|
{top_profs}

Les **étudiants** et les **retraités** présentent les taux les plus élevés, devant
les cadres ; les ouvriers et les employés de maison sont en dessous de la moyenne.

**Q6. Différence de solde selon la souscription ?** Oui, mais elle reste modérée :

| Souscription | Solde médian | Solde moyen | Clients |
|---|---|---|---|
{lignes_soldes}

Les souscripteurs ont un solde médian plus élevé ({sold.loc['yes', 'median']:.0f} € contre
{sold.loc['no', 'median']:.0f} €), mais les distributions se recouvrent largement,
ce qui limite le pouvoir prédictif du solde seul.

## 4. Prétraitement et protocole (Q7)

Le prétraitement est un `ColumnTransformer` :

- variables numériques (`age`, `balance`) : imputation médiane puis `StandardScaler` ;
- variables catégorielles : imputation par le mode puis `OneHotEncoder(handle_unknown="ignore")` ;
- le tout est placé dans un `Pipeline` avec le classifieur.

La séparation utilise `train_test_split(test_size=0.2, random_state=42, stratify=y)` :
**{milliers(split['n_train'])} lignes d'entraînement** et **{milliers(split['n_test'])} lignes de test**,
avec {split['taux_yes_train_pct']:.2f} % de « yes » dans chaque partie.

**Q7. Pourquoi séparer entraînement et test ?** Pour mesurer la capacité de
généralisation sur des clients jamais vus et détecter le sur-apprentissage. Si l'on
évaluait le modèle sur les données d'entraînement, le score serait optimiste. Le
prétraitement est ajusté **uniquement sur le train** (encodage, normalisation,
imputation) afin d'éviter toute fuite d'information (*data leakage*) vers le test.

## 5. Modèles et résultats (Q8 à Q11)

| Modèle | Accuracy | Precision | Recall | F1-score | F1 (validation croisée 5 plis) |
|---|---|---|---|---|---|
{lignes_metriques}

![Comparaison des modèles]({(SCREENSHOTS / '05_evaluation.png').relative_to(ROOT).as_posix()})

**Q8. Meilleure accuracy ?** **{reference_acc['nom']}** avec
{reference_acc['metriques']['accuracy']:.4f}. Attention : cette accuracy est proche
de celle d'un modèle qui prédirait toujours « no » ({st['taux_no']:.2f} %).

**Q9. Meilleur F1-score ?** **{reference_f1['nom']}** avec
{reference_f1['metriques']['f1']:.4f} et un rappel de
{reference_f1['metriques']['recall']:.4f}. La validation croisée confirme ce
classement (F1 moyen {rf['validation_croisee']['f1_moyenne']:.4f} pour la forêt).

**Q10. Pourquoi l'accuracy seule est-elle insuffisante ?** Parce que seulement
{st['taux_yes']:.1f} % des clients souscrivent. Un modèle qui répond toujours « non »
obtient environ {st['taux_no']:.1f} % d'accuracy sans jamais identifier un
souscripteur. Sur la forêt aléatoire, la matrice de confusion est
[[{vn}, {fp}], [{fn}, {vp}]] : {vp} vrais positifs contre {fn} faux négatifs, soit
{vp / max(fn + vp, 1) * 100:.1f} % des souscripteurs détectés. La précision, le
rappel, le F1 et la matrice de confusion décrivent mieux l'utilité métier.

**Q11. Quel modèle retenir ?** La **forêt aléatoire** : c'est le seul modèle qui
détecte une part significative des souscripteurs (F1 {rf['metriques']['f1']:.3f},
rappel {rf['metriques']['recall']:.3f}) tout en gardant une accuracy correcte.
La régression logistique et l'arbre peu profond, avec le seuil par défaut de 0,5,
prédisent presque exclusivement « non » : leur accuracy est trompeuse. Pour aller
plus loin, on pourrait pondérer les classes (`class_weight="balanced"`), abaisser
le seuil de décision, ou réaliser une recherche d'hyperparamètres par validation
croisée. Le choix final dépend du coût relatif d'un appel inutile (faux positif)
et d'un client manqué (faux négatif).

## 6. Application Streamlit et POO

L'application `app.py` propose six pages : **Accueil**, **Données**, **Visualisation**,
**Apprentissage**, **Évaluation**, **Prédiction**. La navigation utilise
`st.sidebar.radio()` et des conditions `if/elif/else`. Les modèles entraînés sont
conservés dans `st.session_state` et sauvegardés dans `models/` au format joblib,
puis rechargés automatiquement au démarrage.

Le code est restructuré en classes (bonus POO) :

- `BankDataset` : `load()`, `clean()`, `describe()`, `missing()`, `prepare()` ;
- `DataVisualizer` : `pie()`, `histogram()`, `bar_subscription_rate()`, `boxplot_balance()` ;
- `BankModel` : `train()`, `predict()`, `predict_proba()`, `evaluate()`, `save()`, `load()`.

![Page d'accueil]({(SCREENSHOTS / '01_accueil.png').relative_to(ROOT).as_posix()})

![Page de prédiction]({(SCREENSHOTS / '07_prediction_resultat.png').relative_to(ROOT).as_posix()})

## 7. Limites et conclusion

Le modèle est volontairement restreint à sept variables pour respecter l'énoncé.
La variable `duration` est exclue car elle n'est connue qu'après l'appel et
introduirait une fuite d'information. Le jeu est fortement déséquilibré, ce qui
explique les faibles rappels des modèles linéaires et de l'arbre. Les performances
restent perfectibles (recherche d'hyperparamètres, pondération des classes, seuil
adapté au coût métier).

L'application remplit les objectifs : nettoyage traçable, exploration interactive,
visualisations, entraînement configurable, comparaison rigoureuse sur une partition
commune, prédiction avec probabilité et sauvegarde des modèles. La forêt aléatoire
constitue la meilleure base de départ pour une campagne ciblée.

## 8. Reproductibilité

| Élément | Version |
|---|---|
| Python | {versions['python']} |
| pandas | {versions['pandas']} |
| scikit-learn | {versions['scikit-learn']} |
| Plotly | {versions['plotly']} |
| Plateforme | {versions['plateforme']} |

Commandes :

```bash
python scripts/prepare_data.py
python scripts/train_models.py
streamlit run app.py
```
"""
    return md


def build_docx(markdown_text: str, resultats: dict, audit: dict, df: pd.DataFrame) -> None:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt

    document = Document()

    def ajouter_image(nom: str, legende: str, largeur: float = 5.5) -> None:
        chemin = SCREENSHOTS / nom
        if chemin.exists():
            document.add_picture(str(chemin), width=Inches(largeur))
            paragraphe = document.add_paragraph(legende)
            paragraphe.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraphe.runs[0].italic = True

    # Styles de base
    styles = document.styles
    styles["Normal"].font.name = "Calibri"
    styles["Normal"].font.size = Pt(10.5)

    titre = document.add_heading("Rapport TP – Streamlit et Machine Learning", level=0)
    titre.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sous = document.add_paragraph("Analyse et prédiction des souscriptions bancaires – Bank Marketing")
    sous.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sous.runs[0].bold = True

    infos = document.add_paragraph()
    infos.alignment = WD_ALIGN_PARAGRAPH.CENTER
    infos.add_run(
        f"Étudiant : {NOM_ETUDIANT}\nParcours : Ingénierie de données / IA\n"
        f"Enseignant : Dr Solemane COULIBALY\n{datetime.now().strftime('%d/%m/%Y')}"
    ).italic = True

    st = statistiques(df)
    profs = taux_par_profession(df)
    sold = soldes(df)
    modeles = resultats["modeles"]
    split = resultats["split"]
    versions = resultats["versions"]

    document.add_heading("1. Contexte et objectifs", level=1)
    document.add_paragraph(
        f"Une banque souhaite cibler les clients susceptibles de souscrire à un dépôt à terme. "
        f"Le jeu Bank Marketing contient {milliers(st['clients'])} clients et 17 variables. "
        "L'objectif est de développer une application Streamlit qui nettoie et explore les données, "
        "entraîne trois classifieurs, les évalue et prédit la souscription d'un nouveau client."
    )

    document.add_heading("2. Données et nettoyage", level=1)
    document.add_paragraph(
        "Le fichier bank-full.csv (séparateur « ; ») est copié dans data/. Le nettoyage réalisé par "
        "BankDataset.clean() normalise les colonnes, supprime les espaces, remplace les chaînes vides, "
        "supprime les doublons exacts, contrôle la cible yes/no et convertit les variables numériques."
    )
    table = document.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "Indicateur"
    table.rows[0].cells[1].text = "Valeur"
    for libelle, valeur in [
        ("Lignes brutes", f"{audit['lignes_brutes']:,}".replace(",", " ")),
        ("Colonnes", str(audit["colonnes_brutes"])),
        ("Doublons supprimés", str(audit["doublons_supprimes"])),
        ("Valeurs manquantes après nettoyage", str(audit["valeurs_manquantes_apres"])),
        ("Lignes conservées", f"{audit['lignes_propres']:,}".replace(",", " ")),
        ("Taux de souscription", f"{st['taux_yes']:.2f} %"),
    ]:
        cellules = table.add_row().cells
        cellules[0].text = libelle
        cellules[1].text = valeur

    document.add_paragraph(
        "Le jeu ne contenait aucun doublon ni valeur manquante, mais le pipeline reste générique. "
        "La modalité unknown est conservée comme information explicite. Les sept variables "
        "explicatives retenues sont age, job, marital, education, balance, housing et loan."
    )

    document.add_heading("3. Exploration et visualisation (Q1 à Q6)", level=1)
    for texte in [
        f"Q1. Le jeu contient {milliers(st['clients'])} clients.",
        "Q2. Variables numériques : age et balance (ainsi que day, duration, campaign, pdays, "
        "previous dans le fichier complet). Variables catégorielles retenues : job, marital, "
        "education, housing, loan (et default, contact, month, poutcome dans le fichier complet).",
        f"Q3. Le taux de souscription est de {st['taux_yes']:.2f} % ({milliers(st['nb_yes'])} clients).",
        f"Q4. La classe majoritaire est « no » avec {st['taux_no']:.2f} % des clients : le jeu est déséquilibré.",
        "Q5. Les étudiants et les retraités ont les taux de souscription les plus élevés, "
        "devant les cadres ; les ouvriers et employés de maison sont en dessous de la moyenne.",
        f"Q6. Le solde médian des souscripteurs ({sold.loc['yes', 'median']:.0f} €) est supérieur "
        f"à celui des non-souscripteurs ({sold.loc['no', 'median']:.0f} €), mais les distributions "
        "se recouvrent largement.",
    ]:
        document.add_paragraph(texte, style="List Bullet")

    tableau_profs = document.add_table(rows=1, cols=3)
    tableau_profs.style = "Table Grid"
    entetes = ["Profession", "Clients", "Taux de souscription"]
    for i, e in enumerate(entetes):
        tableau_profs.rows[0].cells[i].text = e
    for r in profs.head(5).itertuples():
        cellules = tableau_profs.add_row().cells
        cellules[0].text = str(r.job)
        cellules[1].text = str(r.clients)
        cellules[2].text = f"{r.taux_pct:.2f} %"

    ajouter_image(
        "03_visualisation.png",
        "Figure 1 – Distribution de la cible, de l'âge, des taux par profession et des soldes.",
    )

    document.add_heading("4. Prétraitement et protocole (Q7)", level=1)
    document.add_paragraph(
        "Le prétraitement est un ColumnTransformer : imputation médiane et StandardScaler pour "
        "les variables numériques ; imputation par le mode et OneHotEncoder(handle_unknown=\"ignore\") "
        "pour les variables catégorielles. Le tout est placé dans un Pipeline avec le classifieur."
    )
    document.add_paragraph(
        f"La séparation utilise train_test_split(test_size=0.2, random_state=42, stratify=y) : "
        f"{milliers(split['n_train'])} lignes d'entraînement et {milliers(split['n_test'])} lignes de test."
    )
    document.add_paragraph(
        "Q7. Séparer entraînement et test permet de mesurer la généralisation sur des clients "
        "jamais vus et de détecter le sur-apprentissage. Le prétraitement est ajusté uniquement "
        "sur le train pour éviter toute fuite d'information vers le test."
    )

    document.add_heading("5. Modèles et résultats (Q8 à Q11)", level=1)
    tableau_metriques = document.add_table(rows=1, cols=5)
    tableau_metriques.style = "Table Grid"
    for i, e in enumerate(["Modèle", "Accuracy", "Precision", "Recall", "F1-score"]):
        tableau_metriques.rows[0].cells[i].text = e
    for m in modeles.values():
        cellules = tableau_metriques.add_row().cells
        cellules[0].text = m["nom"]
        for i, cle in enumerate(["accuracy", "precision", "recall", "f1"], start=1):
            cellules[i].text = f"{m['metriques'][cle]:.4f}"

    ajouter_image(
        "05_evaluation.png",
        "Figure 2 – Comparaison des métriques et matrice de confusion sur le jeu de test.",
    )

    reference_f1 = max(modeles.values(), key=lambda m: m["metriques"]["f1"])
    reference_acc = max(modeles.values(), key=lambda m: m["metriques"]["accuracy"])
    rf = modeles["random_forest"]
    vn, fp = rf["matrice_confusion"][0]
    fn, vp = rf["matrice_confusion"][1]

    document.add_paragraph(
        f"Q8. La meilleure accuracy est obtenue par {reference_acc['nom']} "
        f"({reference_acc['metriques']['accuracy']:.4f}), proche du baseline « toujours non » "
        f"({st['taux_no']:.1f} %)."
    )
    document.add_paragraph(
        f"Q9. Le meilleur F1-score est obtenu par {reference_f1['nom']} "
        f"({reference_f1['metriques']['f1']:.4f}), avec un rappel de "
        f"{reference_f1['metriques']['recall']:.4f}. La validation croisée à 5 plis confirme "
        f"ce classement (F1 moyen {rf['validation_croisee']['f1_moyenne']:.4f})."
    )
    document.add_paragraph(
        f"Q10. L'accuracy seule est insuffisante car seulement {st['taux_yes']:.1f} % des clients "
        "souscrivent. Un modèle qui répond toujours « non » obtient environ "
        f"{st['taux_no']:.1f} % d'accuracy sans détecter un seul souscripteur. Pour la forêt "
        f"aléatoire, la matrice de confusion [[{vn}, {fp}], [{fn}, {vp}]] montre {vp} vrais "
        f"positifs contre {fn} faux négatifs, soit {vp / max(fn + vp, 1) * 100:.1f} % des "
        "souscripteurs détectés. Le F1, le rappel et la matrice de confusion sont donc "
        "indispensables."
    )
    document.add_paragraph(
        f"Q11. La forêt aléatoire est retenue : c'est le seul modèle qui détecte une part "
        f"significative des souscripteurs (F1 {rf['metriques']['f1']:.3f}, rappel "
        f"{rf['metriques']['recall']:.3f}) avec une accuracy correcte. La régression logistique "
        "et l'arbre peu profond, au seuil 0,5, prédisent presque uniquement « non ». Des pistes "
        "d'amélioration : pondération des classes, seuil adapté au coût métier, recherche "
        "d'hyperparamètres par validation croisée."
    )

    document.add_heading("6. Application Streamlit et POO", level=1)
    document.add_paragraph(
        "L'application app.py comporte six pages : Accueil, Données, Visualisation, Apprentissage, "
        "Évaluation et Prédiction. La navigation utilise st.sidebar.radio() et des conditions "
        "if/elif/else. Les modèles sont conservés dans st.session_state et sauvegardés dans "
        "models/ au format joblib, puis rechargés au démarrage."
    )
    document.add_paragraph("Le code est restructuré autour des classes suivantes (bonus POO) :")
    for texte in [
        "BankDataset : load(), clean(), describe(), missing(), prepare() ;",
        "DataVisualizer : pie(), histogram(), bar_subscription_rate(), boxplot_balance() ;",
        "BankModel : train(), predict(), predict_proba(), evaluate(), save(), load().",
    ]:
        document.add_paragraph(texte, style="List Bullet")

    ajouter_image(
        "01_accueil.png",
        "Figure 3 – Page d'accueil de l'application Streamlit.",
    )
    ajouter_image(
        "07_prediction_resultat.png",
        "Figure 4 – Prédiction d'un nouveau client avec la forêt aléatoire.",
    )

    document.add_heading("7. Limites et conclusion", level=1)
    document.add_paragraph(
        "Le modèle est volontairement restreint à sept variables. La variable duration est exclue "
        "car elle n'est connue qu'après l'appel et introduirait une fuite d'information. Le jeu "
        "étant fortement déséquilibré, les rappels des modèles linéaires et de l'arbre sont faibles. "
        "Les performances peuvent être améliorées par une recherche d'hyperparamètres, une "
        "pondération des classes et un seuil de décision adapté au coût des appels."
    )
    document.add_paragraph(
        "L'application remplit les objectifs du TP : nettoyage traçable, exploration interactive, "
        "visualisations, entraînement configurable, comparaison sur une partition commune, "
        "prédiction avec probabilité et sauvegarde des modèles. La forêt aléatoire constitue la "
        "meilleure base de départ pour une campagne ciblée."
    )

    document.add_heading("8. Reproductibilité", level=1)
    document.add_paragraph(
        f"Python {versions['python']}, pandas {versions['pandas']}, scikit-learn "
        f"{versions['scikit-learn']}, Plotly {versions['plotly']}."
    )
    document.add_paragraph(
        "Commandes : python scripts/prepare_data.py ; python scripts/train_models.py ; "
        "streamlit run app.py"
    )

    document.save(ROOT / "rapport.docx")


def main() -> None:
    resultats, audit, df = charger_resultats()
    md = build_markdown(resultats, audit, df)
    (ROOT / "rapport.md").write_text(md, encoding="utf-8")
    build_docx(md, resultats, audit, df)
    print("rapport.md et rapport.docx générés.")


if __name__ == "__main__":
    main()
