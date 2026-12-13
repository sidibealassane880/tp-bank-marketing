"""Entraîne, évalue et sauvegarde les trois modèles du TP.

Usage :
    python scripts/train_models.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import cross_val_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml_core import (  # noqa: E402
    BankDataset,
    METRICS_JSON,
    MODEL_SPECS,
    MODELS_DIR,
    RAW_CSV,
    build_model,
    versions,
)


def main() -> None:
    dataset = BankDataset(raw_path=RAW_CSV)
    dataset.load()
    dataset.clean()
    X_train, X_test, y_train, y_test = dataset.prepare()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    resultats: dict[str, dict] = {}

    print(f"Entraînement : {len(X_train)} lignes, test : {len(X_test)} lignes")
    print(f"Taux de souscription (train) : {y_train.mean() * 100:.2f} %\n")

    for nom, spec in MODEL_SPECS.items():
        modele = build_model(nom)
        debut = time.perf_counter()
        modele.train(X_train, y_train)
        duree = time.perf_counter() - debut
        metriques = modele.evaluate(X_test, y_test)
        chemin = modele.save()

        # Validation croisée sur l'ensemble d'entraînement uniquement.
        scores = cross_val_score(
            modele.pipeline,
            X_train,
            y_train,
            cv=5,
            scoring="f1",
            n_jobs=-1,
        )

        resultats[spec["key"]] = {
            "nom": nom,
            "parametre": modele.parametres(),
            "metriques": metriques,
            "matrice_confusion": modele.matrice_confusion,
            "validation_croisee": {
                "plis": 5,
                "f1_moyenne": round(float(scores.mean()), 4),
                "f1_ecart_type": round(float(scores.std()), 4),
                "scores": [round(float(s), 4) for s in scores],
            },
            "duree_entrainement_s": round(duree, 2),
            "fichier": str(chemin.relative_to(ROOT)),
            "entraine_le": modele.trained_at,
        }
        print(
            f"{nom:<24} accuracy={metriques['accuracy']:.4f}  "
            f"precision={metriques['precision']:.4f}  recall={metriques['recall']:.4f}  "
            f"f1={metriques['f1']:.4f}  ({duree:.2f} s)"
        )

    payload = {
        "genere_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": versions(),
        "donnees": dataset.audit,
        "split": dataset.split,
        "modeles": resultats,
    }
    METRICS_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    tableau = pd.DataFrame(
        [
            {"modèle": r["nom"], **r["metriques"], "f1_cv": r["validation_croisee"]["f1_moyenne"]}
            for r in resultats.values()
        ]
    ).set_index("modèle")
    print("\n" + tableau.round(4).to_string())
    print(f"\nMétriques écrites dans {METRICS_JSON}")
    print(f"Modèles sauvegardés dans {MODELS_DIR}")


if __name__ == "__main__":
    main()
