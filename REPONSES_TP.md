# Réponses aux questions du TP – Bank Marketing

**Étudiant :** Alassane Moussa SIDIBE
**Parcours :** Ingénierie de données / Intelligence artificielle (IA)
**Jeu de données :** UCI Bank Marketing, `bank-full.csv` (45 211 clients, 17 variables)
**Variables retenues :** `age`, `job`, `marital`, `education`, `balance`, `housing`, `loan` — cible `y`

---

## Résultats de référence

Protocole : `train_test_split(test_size=0.2, random_state=42, stratify=y)` —
**36 168** lignes d'entraînement et **9 043** lignes de test, avec 11,70 % de « yes »
dans chaque partie. Le prétraitement (`OneHotEncoder(handle_unknown="ignore")`,
`StandardScaler`, imputations) est ajusté **uniquement sur le train**.

| Modèle | Accuracy | Precision | Recall | F1-score | F1 validation croisée (5 plis) |
|---|---|---|---|---|---|
| Régression logistique (`C = 1.0`) | 0,8829 | 0,0000 | 0,0000 | 0,0000 | 0,0009 |
| Arbre de décision (`max_depth = 5`) | **0,8831** | 1,0000 | 0,0009 | 0,0019 | 0,0151 |
| Forêt aléatoire (`n_estimators = 100`) | 0,8760 | 0,4489 | **0,2618** | **0,3307** | **0,2990** |

---

## Q1. Combien de clients sont présents dans le jeu de données ?

Le jeu contient **45 211 clients** (45 211 lignes) et **17 variables**, dont la cible `y`.
Après nettoyage (suppression des doublons, contrôle des valeurs manquantes et de la cible),
les **45 211 lignes sont conservées** : aucun doublon et aucune valeur manquante n'ont été trouvés.

## Q2. Quelles sont les variables numériques et catégorielles ?

- **Variables numériques retenues :** `age` (âge) et `balance` (solde bancaire moyen).
  Le fichier complet contient également `day`, `duration`, `campaign`, `pdays` et `previous`.
- **Variables catégorielles retenues :** `job` (profession), `marital` (situation matrimoniale),
  `education` (niveau d'études), `housing` (crédit immobilier) et `loan` (prêt personnel).
  Le fichier complet contient aussi `default`, `contact`, `month` et `poutcome`.
- **Variable cible :** `y`, binaire (`yes` / `no`), encodée en `1` / `0` pour l'apprentissage.

## Q3. Quel est le pourcentage de clients ayant souscrit ?

**11,70 %** des clients ont souscrit, soit **5 289 clients « yes »** sur 45 211
(39 922 clients « no »).

## Q4. Quelle est la classe majoritaire ?

La classe **« no »** est majoritaire avec **88,30 %** des clients (39 922 sur 45 211).
Le jeu est donc **fortement déséquilibré** : c'est le point clé de l'interprétation des métriques.

## Q5. Quelles professions présentent les taux de souscription les plus élevés ?

| Profession | Clients | Taux de souscription |
|---|---:|---:|
| **student** | 938 | **28,68 %** |
| **retired** | 2 264 | **22,79 %** |
| unemployed | 1 303 | 15,50 % |
| management | 9 458 | 13,76 % |
| admin. | 5 171 | 12,20 % |
| self-employed | 1 579 | 11,84 % |
| unknown | 288 | 11,81 % |
| technician | 7 597 | 11,06 % |
| services | 4 154 | 8,88 % |
| housemaid | 1 240 | 8,79 % |
| entrepreneur | 1 487 | 8,27 % |
| blue-collar | 9 732 | 7,27 % |

Les **étudiants (28,68 %)** et les **retraités (22,79 %)** ont les taux les plus élevés,
devant les demandeurs d'emploi et les cadres. À l'inverse, les **ouvriers (blue-collar, 7,27 %)**
et les **entrepreneurs (8,27 %)** souscrivent le moins.

## Q6. Existe-t-il une différence entre les soldes bancaires des souscripteurs et des non-souscripteurs ?

Oui, mais la différence reste **modérée** et les distributions se recouvrent largement :

| Souscription | Solde médian | Solde moyen | 1er quartile | 3e quartile |
|---|---:|---:|---:|---:|
| no | 417 € | 1 304 € | 58 € | 1 345 € |
| **yes** | **733 €** | **1 804 €** | **210 €** | **2 159 €** |

Les souscripteurs ont un solde médian plus élevé (**733 € contre 417 €**) et un solde moyen
plus élevé (1 804 € contre 1 304 €). Cependant, les quartiles se chevauchent et de nombreux
non-souscripteurs ont un solde supérieur à celui de souscripteurs : le solde seul ne suffit
pas à prédire la souscription, mais c'est une variable informative.

## Q7. Pourquoi faut-il séparer les données d'entraînement et les données de test ?

- Pour **mesurer la capacité de généralisation** du modèle sur des clients qu'il n'a jamais vus.
- Pour **détecter le sur-apprentissage (overfitting)** : un modèle peut être excellent sur ses
  données d'entraînement mais mauvais sur de nouvelles données.
- Pour obtenir une **évaluation honnête et non biaisée** des performances.
- Le prétraitement doit être ajusté **uniquement sur le train** (encodage, normalisation,
  imputation), sinon les informations du test fuient dans l'apprentissage
  (*data leakage*) et les scores deviennent artificiellement optimistes.

## Q8. Quel modèle possède la meilleure accuracy ?

L'**arbre de décision** obtient la meilleure accuracy sur le test : **0,8831**,
juste devant la régression logistique (**0,8829**) et la forêt aléatoire (**0,8760**).

⚠️ Cette accuracy est trompeuse : un modèle qui prédirait **toujours « no »** obtiendrait
déjà **88,30 %** d'accuracy. L'arbre ne détecte qu'**un seul** souscripteur sur 1 058.

## Q9. Quel modèle possède le meilleur F1-score ?

La **forêt aléatoire** obtient le meilleur F1-score : **0,3307**
(precision 0,4489, recall 0,2618). La validation croisée à 5 plis confirme ce classement
avec un F1 moyen de **0,2990** (± 0,0184), contre 0,0151 pour l'arbre et 0,0009 pour la
régression logistique.

## Q10. Pourquoi l'accuracy seule est-elle insuffisante ici ?

Parce que le jeu est **fortement déséquilibré** : seulement 11,70 % de « yes » contre
88,30 % de « no ». Un modèle qui répond systématiquement « no » atteint ~88 % d'accuracy
**sans jamais identifier un client souscripteur**. L'accuracy récompense donc la classe
majoritaire et masque les erreurs qui coûtent cher à la banque (clients potentiels manqués).

Sur la forêt aléatoire, la matrice de confusion est :

| | Prédit « no » | Prédit « yes » |
|---|---:|---:|
| **Réel « no »** | 7 645 | 340 |
| **Réel « yes »** | 781 | 277 |

La forêt détecte **277 souscripteurs sur 1 058 (26,2 %)** ; la régression logistique en
détecte **0** et l'arbre **1**. Il faut donc regarder la **précision**, le **rappel**, le
**F1-score** et la **matrice de confusion**, et adapter le seuil de décision au coût métier
(un appel inutile vs un client manqué).

## Q11. Quel modèle retenez-vous ? Justifier votre réponse.

Je retiens la **forêt aléatoire**, car :

1. c'est le **seul modèle qui détecte une part significative des souscripteurs**
   (rappel 26,2 %, soit 277 vrais positifs) ;
2. elle obtient le **meilleur F1-score (0,3307)**, confirmé par la validation croisée (0,2990) ;
3. elle conserve une **accuracy correcte (87,6 %)**, proche de celle des autres modèles ;
4. la régression logistique et l'arbre, avec le seuil par défaut de 0,5, prédisent presque
   exclusivement « no » : leur accuracy élevée est trompeuse.

**Pistes d'amélioration :** pondérer les classes (`class_weight="balanced"`), abaisser le
seuil de décision, rechercher les hyperparamètres par validation croisée (`GridSearchCV`),
ou utiliser des techniques de rééchantillonnage (SMOTE). Le choix final dépend du coût
relatif d'un faux positif et d'un faux négatif pour la banque.

---

## Remarque méthodologique

La variable `duration` (durée du dernier appel) est volontairement exclue : elle n'est connue
qu'**après** l'appel téléphonique et introduirait une fuite d'information. Les trois modèles
sont comparés sur **la même partition** de test, et les versions des bibliothèques sont
enregistrées dans `models/metrics.json` pour garantir la reproductibilité.
