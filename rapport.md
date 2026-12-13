# Rapport TP – Streamlit et Machine Learning
## Analyse et prédiction des souscriptions bancaires (Bank Marketing)

**Étudiant :** Alassane Moussa SIDIBE  
**Parcours :** Ingénierie de données / Intelligence artificielle (IA)  
**Enseignant :** Dr Solemane COULIBALY  
**Date :** 13/12/2026

---

## 1. Contexte et objectifs

Une banque souhaite cibler les clients susceptibles de souscrire à un dépôt à terme
pour réduire le coût de ses campagnes. Le jeu *Bank Marketing* contient
45 211 clients et 17 variables. L'objectif est de construire une application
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
| Lignes brutes | 45 211 |
| Colonnes | 17 |
| Doublons supprimés | 0 |
| Valeurs manquantes après nettoyage | 0 |
| Lignes conservées | 45 211 |
| Taux de souscription | 11.70 % |

Le jeu ne contenait donc aucun doublon ni valeur manquante, mais le pipeline de
nettoyage reste générique et traite ces cas. La catégorie `unknown` est conservée
comme modalité explicite : elle représente une information réellement inconnue.
Les sept variables explicatives retenues sont `age`, `job`, `marital`, `education`,
`balance`, `housing` et `loan` ; la cible est `y`.

## 3. Exploration et visualisation (Q1 à Q6)

![Distribution des souscriptions](docs/screenshots/03_visualisation.png)

**Q1. Combien de clients ?** Le jeu contient **45 211 clients**.

**Q2. Variables numériques et catégorielles ?** Les variables numériques sont
`age` et `balance` (le fichier complet contient aussi `day`, `duration`, `campaign`,
`pdays`, `previous`). Les variables catégorielles retenues sont `job`, `marital`,
`education`, `housing`, `loan` (et `default`, `contact`, `month`, `poutcome` dans le
fichier complet). La cible `y` est binaire.

**Q3. Pourcentage de souscription ?** **11.70 %**
(5 289 clients « yes » sur 45 211).

**Q4. Classe majoritaire ?** La classe **« no »** domine avec **88.30 %**
des clients (39 922). Le jeu est donc fortement déséquilibré.

**Q5. Professions aux taux les plus élevés ?** En ne gardant que les professions
représentées par au moins 100 clients :

| Profession | Clients | Taux de souscription |
|---|---|---|
| student | 938 | 28.68 % |
| retired | 2264 | 22.79 % |
| unemployed | 1303 | 15.50 % |
| management | 9458 | 13.76 % |
| admin. | 5171 | 12.20 % |
| self-employed | 1579 | 11.84 % |

Les **étudiants** et les **retraités** présentent les taux les plus élevés, devant
les cadres ; les ouvriers et les employés de maison sont en dessous de la moyenne.

**Q6. Différence de solde selon la souscription ?** Oui, mais elle reste modérée :

| Souscription | Solde médian | Solde moyen | Clients |
|---|---|---|---|
| no | 417 € | 1304 € | 39922 |
| yes | 733 € | 1804 € | 5289 |

Les souscripteurs ont un solde médian plus élevé (733 € contre
417 €), mais les distributions se recouvrent largement,
ce qui limite le pouvoir prédictif du solde seul.

## 4. Prétraitement et protocole (Q7)

Le prétraitement est un `ColumnTransformer` :

- variables numériques (`age`, `balance`) : imputation médiane puis `StandardScaler` ;
- variables catégorielles : imputation par le mode puis `OneHotEncoder(handle_unknown="ignore")` ;
- le tout est placé dans un `Pipeline` avec le classifieur.

La séparation utilise `train_test_split(test_size=0.2, random_state=42, stratify=y)` :
**36 168 lignes d'entraînement** et **9 043 lignes de test**,
avec 11.70 % de « yes » dans chaque partie.

**Q7. Pourquoi séparer entraînement et test ?** Pour mesurer la capacité de
généralisation sur des clients jamais vus et détecter le sur-apprentissage. Si l'on
évaluait le modèle sur les données d'entraînement, le score serait optimiste. Le
prétraitement est ajusté **uniquement sur le train** (encodage, normalisation,
imputation) afin d'éviter toute fuite d'information (*data leakage*) vers le test.

## 5. Modèles et résultats (Q8 à Q11)

| Modèle | Accuracy | Precision | Recall | F1-score | F1 (validation croisée 5 plis) |
|---|---|---|---|---|---|
| Régression logistique | 0.8829 | 0.0000 | 0.0000 | 0.0000 | 0.0009 |
| Arbre de décision | 0.8831 | 1.0000 | 0.0009 | 0.0019 | 0.0151 |
| Forêt aléatoire | 0.8760 | 0.4489 | 0.2618 | 0.3307 | 0.2990 |

![Comparaison des modèles](docs/screenshots/05_evaluation.png)

**Q8. Meilleure accuracy ?** **Arbre de décision** avec
0.8831. Attention : cette accuracy est proche
de celle d'un modèle qui prédirait toujours « no » (88.30 %).

**Q9. Meilleur F1-score ?** **Forêt aléatoire** avec
0.3307 et un rappel de
0.2618. La validation croisée confirme ce
classement (F1 moyen 0.2990 pour la forêt).

**Q10. Pourquoi l'accuracy seule est-elle insuffisante ?** Parce que seulement
11.7 % des clients souscrivent. Un modèle qui répond toujours « non »
obtient environ 88.3 % d'accuracy sans jamais identifier un
souscripteur. Sur la forêt aléatoire, la matrice de confusion est
[[7645, 340], [781, 277]] : 277 vrais positifs contre 781 faux négatifs, soit
26.2 % des souscripteurs détectés. La précision, le
rappel, le F1 et la matrice de confusion décrivent mieux l'utilité métier.

**Q11. Quel modèle retenir ?** La **forêt aléatoire** : c'est le seul modèle qui
détecte une part significative des souscripteurs (F1 0.331,
rappel 0.262) tout en gardant une accuracy correcte.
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

![Page d'accueil](docs/screenshots/01_accueil.png)

![Page de prédiction](docs/screenshots/07_prediction_resultat.png)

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
| Python | 3.13.5 |
| pandas | 2.3.1 |
| scikit-learn | 1.7.0 |
| Plotly | 7.2.0 |
| Plateforme | Windows-11-10.0.22000-SP0 |

Commandes :

```bash
python scripts/prepare_data.py
python scripts/train_models.py
streamlit run app.py
```
