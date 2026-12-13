# TP Bank Marketing – Streamlit et Machine Learning

Application web interactive d'analyse et de prédiction des souscriptions bancaires
(jeu UCI *Bank Marketing*, fichier `bank-full.csv`, 45 211 clients).

**Réalisé par :** Alassane Moussa SIDIBE
**Parcours :** Ingénierie de données / Intelligence artificielle (IA)

---

## 1. Aperçu

L'application permet de :

- nettoyer et explorer le jeu de données (doublons, valeurs manquantes, typage) ;
- visualiser la cible, l'âge, les taux de souscription par profession et les soldes ;
- entraîner trois classifieurs avec hyperparamètre réglable ;
- comparer leurs performances sur un jeu de test commun ;
- prédire la souscription d'un nouveau client avec une probabilité ;
- sauvegarder chaque modèle entraîné dans `models/*.joblib`.

## 2. Structure du projet

```
tp_ml/
├── app.py                     # application Streamlit (6 pages)
├── src/
│   ├── __init__.py
│   └── ml_core.py             # POO : BankDataset, DataVisualizer, BankModel
├── scripts/
│   ├── prepare_data.py        # nettoyage -> data/bank_clean.csv
│   ├── train_models.py        # entraînement + métriques + sauvegarde
│   ├── build_report.py        # génère rapport.md et rapport.docx
│   └── capture_screenshots.py # captures d'écran (Playwright)
├── data/
│   ├── bank-full.csv          # données brutes (séparateur « ; »)
│   ├── bank_clean.csv         # données nettoyées
│   └── audit_nettoyage.json   # traçabilité du nettoyage
├── models/
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   └── metrics.json           # métriques de référence + versions
├── docs/screenshots/          # captures d'écran utilisées dans le rapport
├── requirements.txt
├── README.md
├── REPONSES_TP.md             # réponses détaillées Q1 à Q11
├── rapport.md
├── rapport.docx
└── rapport.pdf
```

## 3. Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Python 3.10+ recommandé (testé avec Python 3.13).

## 4. Données et nettoyage

Le fichier fourni (`bank-full_094603.csv`) est copié en `data/bank-full.csv`.
Le séparateur est le point-virgule.

Nettoyage appliqué par `BankDataset.clean()` (et par `scripts/prepare_data.py`) :

1. normalisation des noms de colonnes et suppression des espaces parasites ;
2. remplacement des chaînes vides par des valeurs manquantes ;
3. **suppression des doublons exacts** ;
4. contrôle de la cible (`yes`/`no` uniquement) ;
5. conversion des variables numériques (`age`, `balance`, …).

Résultat sur ce jeu :

| Indicateur | Valeur |
|---|---|
| Lignes brutes | 45 211 |
| Doublons supprimés | 0 |
| Valeurs manquantes | 0 |
| Lignes conservées | 45 211 |
| Taux de souscription | 11,70 % |

Le détail est écrit dans `data/audit_nettoyage.json` et affiché dans la page **Données**.

## 5. Lancer l'application

```bash
streamlit run app.py
```

Puis ouvrir http://localhost:8501.

### Pages

| Page | Contenu |
|---|---|
| Accueil | titre, sous-titre, message de bienvenue, 4 indicateurs |
| Données | `head(10)`, dimensions, `describe()`, valeurs manquantes, filtre d'âge, import CSV |
| Visualisation | 4 graphiques Plotly (pie, histogram, bar, box) |
| Apprentissage | choix du modèle, hyperparamètre, bouton, `st.spinner`, sauvegarde joblib |
| Évaluation | tableau des métriques, comparaison graphique, matrices de confusion |
| Prédiction | formulaire complet, classe + probabilité, 3 profils de démonstration |

## 6. Modèles et résultats

Protocole : `train_test_split(test_size=0.2, random_state=42, stratify=y)`,
prétraitement (`OneHotEncoder(handle_unknown="ignore")` + `StandardScaler`)
ajusté **uniquement sur le train**, puis comparé sur le même jeu de test.

Les métriques de référence sont dans `models/metrics.json` et dans le rapport.
Sur ce jeu, la forêt aléatoire obtient le meilleur F1-score ; la régression
logistique et l'arbre peu profond prédisent presque toujours « non » (accuracy
élevée mais rappel quasi nul), ce qui illustre l'insuffisance de l'accuracy
seule sur des données déséquilibrées (11,7 % de positifs).

## 7. Sauvegarde des modèles

Chaque entraînement (script ou application) sérialise le pipeline complet
(prétraitement + classifieur) avec `joblib` :

- `models/logistic_regression.joblib`
- `models/decision_tree.joblib`
- `models/random_forest.joblib`

Au démarrage, `app.py` recharge automatiquement ces fichiers. Réentraîner un
modèle depuis la page **Apprentissage** remplace son fichier `.joblib`.
Les métriques de référence, elles, sont conservées dans `models/metrics.json`.

Régénérer tous les modèles :

```bash
python scripts/train_models.py
```

## 8. Réponses aux questions du TP

Le détail complet est disponible dans **[`REPONSES_TP.md`](REPONSES_TP.md)**.

**Q1. Combien de clients ?** 45 211 clients, 17 variables (dont la cible `y`).

**Q2. Variables numériques et catégorielles ?** Numériques retenues : `age`, `balance`
(le fichier complet ajoute `day`, `duration`, `campaign`, `pdays`, `previous`).
Catégorielles retenues : `job`, `marital`, `education`, `housing`, `loan`
(le fichier complet ajoute `default`, `contact`, `month`, `poutcome`). Cible binaire `y`.

**Q3. Pourcentage de souscription ?** **11,70 %** (5 289 « yes » sur 45 211).

**Q4. Classe majoritaire ?** **« no »** avec **88,30 %** (39 922 clients) : jeu déséquilibré.

**Q5. Professions aux taux les plus élevés ?** Étudiants (**28,68 %**) et retraités
(**22,79 %**), devant les demandeurs d'emploi (15,50 %) et les cadres (13,76 %).
Les plus faibles : ouvriers (7,27 %) et entrepreneurs (8,27 %).

**Q6. Différence de solde ?** Oui, mais modérée : solde médian **733 €** pour les
souscripteurs contre **417 €** pour les non-souscripteurs (moyennes 1 804 € contre
1 304 €). Les distributions se recouvrent largement.

**Q7. Pourquoi séparer train et test ?** Pour mesurer la généralisation sur des clients
jamais vus, détecter le sur-apprentissage et éviter la fuite d'information : le
prétraitement est ajusté uniquement sur le train.

**Q8. Meilleure accuracy ?** Arbre de décision (**0,8831**), devant la régression
logistique (0,8829) et la forêt aléatoire (0,8760) — mais le baseline « toujours no »
atteint déjà 88,30 %.

**Q9. Meilleur F1-score ?** Forêt aléatoire (**0,3307**, precision 0,4489,
recall 0,2618), confirmée par la validation croisée (F1 moyen 0,2990).

**Q10. Pourquoi l'accuracy seule est insuffisante ?** Le jeu est déséquilibré
(11,70 % de positifs) : prédire toujours « no » donne ~88 % d'accuracy sans détecter
un seul souscripteur. La forêt ne détecte que 277 souscripteurs sur 1 058 (26,2 %).
Il faut utiliser précision, rappel, F1 et matrice de confusion.

**Q11. Modèle retenu ?** La **forêt aléatoire** : seul modèle avec un rappel
significatif et le meilleur F1, tout en gardant une accuracy correcte (87,6 %).
Pistes : `class_weight="balanced"`, seuil de décision ajusté, `GridSearchCV`, SMOTE.

## 9. Bonus – Programmation orientée objet

Le code est restructuré autour de trois classes (`src/ml_core.py`) :

- `BankDataset` : `load()`, `clean()`, `describe()`, `missing()`, `prepare()` ;
- `DataVisualizer` : `pie()`, `histogram()`, `bar_subscription_rate()`, `boxplot_balance()` ;
- `BankModel` : `train()`, `predict()`, `predict_proba()`, `evaluate()`, `save()`, `load()`.

L'encapsulation est assurée par des attributs d'instance et des méthodes
publiques ; les scripts et l'application réutilisent ces classes.

## 10. Reproductibilité

```bash
python scripts/prepare_data.py    # nettoie et écrit data/bank_clean.csv
python scripts/train_models.py    # entraîne, évalue, sauvegarde les 3 modèles
python scripts/build_report.py    # régénère rapport.md et rapport.docx
streamlit run app.py              # lance l'application
```

Les graines aléatoires sont fixées (`random_state=42`), la partition est
stratifiée et les versions des bibliothèques sont enregistrées dans
`models/metrics.json`.

## 11. Livrables

- code source (`app.py`, `src/`, `scripts/`) ;
- jeu de données (`data/bank-full.csv`, `data/bank_clean.csv`) ;
- `requirements.txt` et `README.md` ;
- réponses aux questions : `REPONSES_TP.md` ;
- rapport de 3 à 5 pages (`rapport.docx`, `rapport.pdf`, `rapport.md`) avec
  réponses, captures d'écran et interprétation ;
- modèles sauvegardés (`models/*.joblib`, `models/metrics.json`).

Archive à rendre : `TP_BankMarketing_Alassane_Moussa_SIDIBE.zip`.
