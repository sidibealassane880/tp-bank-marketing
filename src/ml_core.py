"""Cœur métier du TP Bank Marketing.

Contient les classes demandées dans l'exercice bonus :
- ``BankDataset``    : chargement, nettoyage, exploration et préparation des données ;
- ``DataVisualizer`` : construction des graphiques Plotly ;
- ``BankModel``      : pipeline de prétraitement + modèle, entraînement, évaluation,
  sauvegarde et rechargement.

Le module ne dépend pas de Streamlit : il est utilisable depuis les scripts
d'entraînement, depuis l'application et depuis les tests.
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Chemins et constantes
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RAW_CSV = DATA_DIR / "bank-full.csv"
CLEAN_CSV = DATA_DIR / "bank_clean.csv"
AUDIT_JSON = DATA_DIR / "audit_nettoyage.json"
METRICS_JSON = MODELS_DIR / "metrics.json"

TARGET = "y"
FEATURES = ["age", "job", "marital", "education", "balance", "housing", "loan"]
NUMERIC_FEATURES = ["age", "balance"]
CATEGORICAL_FEATURES = ["job", "marital", "education", "housing", "loan"]

#: Libellés français pour l'affichage (les valeurs brutes restent en anglais).
JOB_FR = {
    "admin.": "Employé administratif",
    "blue-collar": "Ouvrier",
    "entrepreneur": "Entrepreneur",
    "housemaid": "Employé de maison",
    "management": "Cadre",
    "retired": "Retraité",
    "self-employed": "Indépendant",
    "services": "Services",
    "student": "Étudiant",
    "technician": "Technicien",
    "unemployed": "Sans emploi",
    "unknown": "Inconnu",
}
MARITAL_FR = {
    "divorced": "Divorcé(e)",
    "married": "Marié(e)",
    "single": "Célibataire",
    "unknown": "Inconnu",
}
EDUCATION_FR = {
    "primary": "Primaire",
    "secondary": "Secondaire",
    "tertiary": "Supérieur",
    "unknown": "Inconnu",
}
YESNO_FR = {"no": "Non", "yes": "Oui"}

COLOR_MAP = {"yes": "#2E86AB", "no": "#E4572E"}
PLOTLY_TEMPLATE = "plotly_white"


# ---------------------------------------------------------------------------
# Nettoyage commun (fonction pure, réutilisée par l'app et les scripts)
# ---------------------------------------------------------------------------
def clean_dataframe(df: pd.DataFrame, source: str = "mémoire") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Nettoie un DataFrame brut et renvoie ``(df_propre, audit)``.

    Étapes : normalisation des noms de colonnes, suppression des espaces,
    remplacement des chaînes vides, suppression des doublons exacts,
    contrôle de la cible, conversion des colonnes numériques.
    """
    audit: dict[str, Any] = {
        "source": source,
        "lignes_brutes": int(len(df)),
        "colonnes_brutes": int(df.shape[1]),
    }

    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype("string").str.strip()

    df = df.replace({"": pd.NA, "NA": pd.NA, "N/A": pd.NA})
    audit["valeurs_manquantes_avant"] = int(df.isna().sum().sum())

    audit["doublons_supprimes"] = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    if TARGET in df.columns:
        df[TARGET] = df[TARGET].astype("string").str.strip().str.lower()
        invalides = ~df[TARGET].isin(["yes", "no"])
        audit["cibles_invalides_supprimees"] = int(invalides.sum())
        df = df[~invalides].reset_index(drop=True)
        audit["taux_souscription_pct"] = round(
            float((df[TARGET] == "yes").mean() * 100), 2
        )

    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    audit["lignes_propres"] = int(len(df))
    audit["valeurs_manquantes_apres"] = int(df.isna().sum().sum())
    audit["colonnes_propres"] = int(df.shape[1])
    return df, audit


# ---------------------------------------------------------------------------
# 1. Jeu de données
# ---------------------------------------------------------------------------
class BankDataset:
    """Chargement, nettoyage, description et préparation du jeu Bank Marketing."""

    def __init__(
        self,
        path: str | Path = CLEAN_CSV,
        raw_path: str | Path = RAW_CSV,
        sep: str = ";",
    ) -> None:
        self.path = Path(path)
        self.raw_path = Path(raw_path)
        self.sep = sep
        self.df: pd.DataFrame | None = None
        self.audit: dict[str, Any] = {}
        self.split: dict[str, Any] = {}

    # -- chargement ---------------------------------------------------------
    def load(self) -> pd.DataFrame:
        """Charge le CSV propre s'il existe, sinon le fichier brut."""
        source = self.path if self.path.exists() else self.raw_path
        if not source.exists():
            raise FileNotFoundError(
                f"Aucun fichier de données trouvé : {source}. "
                "Placez bank-full.csv dans le dossier data/."
            )
        df = pd.read_csv(source, sep=self.sep)
        self.df = df
        return df

    def clean(self) -> pd.DataFrame:
        """Nettoie le fichier brut et mémorise l'audit de nettoyage."""
        if self.df is None:
            self.load()
        assert self.df is not None
        self.df, self.audit = clean_dataframe(self.df, source=str(self.raw_path.name))
        return self.df

    def save_clean(self, destination: str | Path = CLEAN_CSV) -> Path:
        """Enregistre le jeu nettoyé (séparateur ``;``) pour la reproductibilité."""
        if self.df is None:
            raise RuntimeError("Appelez load() ou clean() avant save_clean().")
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(destination, sep=self.sep, index=False)
        if self.audit:
            AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
            AUDIT_JSON.write_text(
                json.dumps(self.audit, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return destination

    # -- exploration --------------------------------------------------------
    def describe(self) -> pd.DataFrame:
        if self.df is None:
            self.load()
        assert self.df is not None
        return self.df.describe(include="all").T

    def missing(self) -> pd.DataFrame:
        if self.df is None:
            self.load()
        assert self.df is not None
        manquants = self.df.isna().sum()
        return pd.DataFrame(
            {
                "colonne": manquants.index,
                "valeurs_manquantes": manquants.values,
                "pourcentage": (manquants.values / max(len(self.df), 1) * 100).round(2),
            }
        )

    def numeric_columns(self) -> list[str]:
        if self.df is None:
            self.load()
        assert self.df is not None
        return self.df.select_dtypes(include="number").columns.tolist()

    def categorical_columns(self) -> list[str]:
        if self.df is None:
            self.load()
        assert self.df is not None
        return self.df.select_dtypes(exclude="number").columns.tolist()

    # -- préparation --------------------------------------------------------
    def prepare(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        stratify: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Retourne ``X_train, X_test, y_train, y_test`` (cible encodée 0/1)."""
        if self.df is None:
            self.load()
        assert self.df is not None

        manquantes = [c for c in FEATURES + [TARGET] if c not in self.df.columns]
        if manquantes:
            raise ValueError(f"Colonnes absentes du jeu de données : {manquantes}")

        X = self.df[FEATURES].copy()
        y = self.df[TARGET].map({"no": 0, "yes": 1})
        if y.isna().any():
            raise ValueError("La cible contient des valeurs autres que yes/no.")

        y = y.astype(int)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y if stratify else None,
        )
        self.split = {
            "test_size": test_size,
            "random_state": random_state,
            "stratify": stratify,
            "n_total": int(len(X)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "taux_yes_train_pct": round(float(y_train.mean() * 100), 2),
            "taux_yes_test_pct": round(float(y_test.mean() * 100), 2),
        }
        return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 2. Visualisations Plotly
# ---------------------------------------------------------------------------
class DataVisualizer:
    """Construit les quatre graphiques demandés par l'énoncé."""

    TEMPLATE = PLOTLY_TEMPLATE

    def _with_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        if TARGET in d.columns:
            d["souscription"] = d[TARGET].map(YESNO_FR).fillna(d[TARGET].astype(str))
        if "job" in d.columns:
            d["profession"] = d["job"].map(JOB_FR).fillna(d["job"])
        return d

    def pie(self, df: pd.DataFrame) -> go.Figure:
        """Distribution des souscriptions (oui / non)."""
        d = self._with_labels(df)
        counts = d["souscription"].value_counts().rename_axis("Souscription").reset_index(name="Clients")
        fig = px.pie(
            counts,
            names="Souscription",
            values="Clients",
            title="Distribution des souscriptions",
            color="Souscription",
            color_discrete_map={"Oui": COLOR_MAP["yes"], "Non": COLOR_MAP["no"]},
            hole=0.45,
            template=self.TEMPLATE,
        )
        fig.update_traces(textinfo="percent+label")
        return fig

    def histogram(self, df: pd.DataFrame, column: str = "age", nbins: int = 30) -> go.Figure:
        """Distribution d'une variable numérique (âge par défaut)."""
        d = self._with_labels(df)
        fig = px.histogram(
            d,
            x=column,
            nbins=nbins,
            color="souscription" if "souscription" in d.columns else None,
            title=f"Distribution de {'l’âge' if column == 'age' else column} des clients",
            labels={column: "Âge" if column == "age" else column, "souscription": "Souscription"},
            color_discrete_map={"Oui": COLOR_MAP["yes"], "Non": COLOR_MAP["no"]},
            template=self.TEMPLATE,
            barmode="overlay",
        )
        fig.update_traces(opacity=0.75)
        return fig

    def bar_subscription_rate(
        self,
        df: pd.DataFrame,
        min_clients: int = 100,
    ) -> tuple[go.Figure, pd.DataFrame]:
        """Taux de souscription par profession (trié, professions assez représentées)."""
        d = self._with_labels(df)
        d["_oui"] = (d[TARGET] == "yes").astype(int)
        stats = (
            d.groupby("profession", as_index=False)
            .agg(clients=("_oui", "size"), taux=("_oui", "mean"))
        )
        stats["taux_pct"] = (stats["taux"] * 100).round(2)
        stats = stats[stats["clients"] >= min_clients].sort_values("taux_pct", ascending=False)
        fig = px.bar(
            stats,
            x="taux_pct",
            y="profession",
            orientation="h",
            text="taux_pct",
            hover_data={"clients": True, "taux_pct": ":.2f"},
            title="Taux de souscription par profession (%)",
            labels={"taux_pct": "Taux de souscription (%)", "profession": "Profession"},
            template=self.TEMPLATE,
            color="taux_pct",
            color_continuous_scale="Teal",
        )
        fig.update_traces(texttemplate="%{text:.1f} %", textposition="outside")
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
        return fig, stats

    def boxplot_balance(self, df: pd.DataFrame) -> go.Figure:
        """Distribution du solde selon la souscription."""
        d = self._with_labels(df)
        fig = px.box(
            d,
            x="souscription",
            y="balance",
            color="souscription",
            points=False,
            title="Solde bancaire selon la souscription",
            labels={"souscription": "Souscription", "balance": "Solde bancaire (€)"},
            color_discrete_map={"Oui": COLOR_MAP["yes"], "Non": COLOR_MAP["no"]},
            template=self.TEMPLATE,
        )
        fig.update_layout(showlegend=False)
        return fig


# ---------------------------------------------------------------------------
# 3. Modèles
# ---------------------------------------------------------------------------
class BankModel:
    """Pipeline scikit-learn (prétraitement + classifieur) + métriques associées."""

    def __init__(self, name: str, key: str, estimator: Any) -> None:
        self.name = name
        self.key = key
        self.estimator = estimator
        self.pipeline: Pipeline | None = None
        self.metrics: dict[str, Any] = {}
        self.matrice_confusion: list[list[int]] | None = None
        self.trained_at: str | None = None

    # -- construction -------------------------------------------------------
    def _preprocessor(self) -> ColumnTransformer:
        numeric = Pipeline(
            [
                ("imputation", SimpleImputer(strategy="median")),
                ("normalisation", StandardScaler()),
            ]
        )
        categorical = Pipeline(
            [
                ("imputation", SimpleImputer(strategy="most_frequent")),
                ("encodage", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        return ColumnTransformer(
            [
                ("numériques", numeric, NUMERIC_FEATURES),
                ("catégorielles", categorical, CATEGORICAL_FEATURES),
            ],
            remainder="drop",
        )

    # -- entraînement -------------------------------------------------------
    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> "BankModel":
        self.pipeline = Pipeline(
            [("pretraitement", self._preprocessor()), ("modele", self.estimator)]
        )
        self.pipeline.fit(X_train, y_train)
        self.trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return self

    # -- inférence ----------------------------------------------------------
    def _check_fitted(self) -> Pipeline:
        if self.pipeline is None:
            raise RuntimeError("Le modèle n'est pas entraîné.")
        return self.pipeline

    def predict(self, X: pd.DataFrame):
        return self._check_fitted().predict(X)

    def predict_proba(self, X: pd.DataFrame):
        return self._check_fitted().predict_proba(X)[:, 1]

    # -- évaluation ---------------------------------------------------------
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
        y_pred = self.predict(X_test)
        self.metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(
                float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4
            ),
            "recall": round(
                float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4
            ),
            "f1": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        }
        self.matrice_confusion = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
        return self.metrics

    def parametres(self) -> dict[str, Any]:
        """Hyperparamètres suivis pour le tableau de bord."""
        params = self.estimator.get_params()
        utiles = {
            "LogisticRegression": ["C"],
            "DecisionTreeClassifier": ["max_depth"],
            "RandomForestClassifier": ["n_estimators"],
        }
        return {k: params[k] for k in utiles.get(type(self.estimator).__name__, []) if k in params}

    # -- persistance --------------------------------------------------------
    def save(self, directory: str | Path = MODELS_DIR) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        chemin = directory / f"{self.key}.joblib"
        joblib.dump(self, chemin)
        return chemin

    @classmethod
    def load(cls, path: str | Path) -> "BankModel":
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Le fichier {path} ne contient pas un BankModel.")
        return obj


# ---------------------------------------------------------------------------
# Fabriques de modèles (hyperparamètre demandé par l'énoncé)
# ---------------------------------------------------------------------------
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "Régression logistique": {
        "key": "logistic_regression",
        "parametre": "C",
        "libelle": "C (inverse de la régularisation)",
        "min": 0.01,
        "max": 10.0,
        "step": 0.01,
        "defaut": 1.0,
        "entier": False,
        "fabrique": lambda valeur: LogisticRegression(
            C=float(valeur), max_iter=2000, random_state=42
        ),
    },
    "Arbre de décision": {
        "key": "decision_tree",
        "parametre": "max_depth",
        "libelle": "Profondeur maximale",
        "min": 1,
        "max": 30,
        "step": 1,
        "defaut": 5,
        "entier": True,
        "fabrique": lambda valeur: DecisionTreeClassifier(
            max_depth=int(valeur), random_state=42
        ),
    },
    "Forêt aléatoire": {
        "key": "random_forest",
        "parametre": "n_estimators",
        "libelle": "Nombre d'arbres",
        "min": 10,
        "max": 300,
        "step": 10,
        "defaut": 100,
        "entier": True,
        "fabrique": lambda valeur: RandomForestClassifier(
            n_estimators=int(valeur), random_state=42, n_jobs=-1
        ),
    },
}


def build_model(nom: str, valeur: float | int | None = None) -> BankModel:
    """Construit un ``BankModel`` non entraîné à partir de son nom affiché."""
    if nom not in MODEL_SPECS:
        raise KeyError(f"Modèle inconnu : {nom}")
    spec = MODEL_SPECS[nom]
    valeur = spec["defaut"] if valeur is None else valeur
    estimator = spec["fabrique"](valeur)
    return BankModel(name=nom, key=spec["key"], estimator=estimator)


def load_saved_models(directory: str | Path = MODELS_DIR) -> dict[str, BankModel]:
    """Charge tous les modèles sérialisés présents dans ``models/``."""
    directory = Path(directory)
    modeles: dict[str, BankModel] = {}
    for spec in MODEL_SPECS.values():
        chemin = directory / f"{spec['key']}.joblib"
        if chemin.exists():
            try:
                modeles[spec["key"]] = BankModel.load(chemin)
            except Exception as exc:  # fichier corrompu ou version incompatible
                print(f"Impossible de charger {chemin} : {exc}")
    return modeles


def versions() -> dict[str, str]:
    """Versions utiles pour le rapport et la reproductibilité."""
    import sys

    return {
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "plotly": __import__("plotly").__version__,
        "plateforme": platform.platform(),
    }
