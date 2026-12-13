"""Nettoie le fichier brut Bank Marketing et produit data/bank_clean.csv.

Usage :
    python scripts/prepare_data.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml_core import BankDataset, CLEAN_CSV, DATA_DIR, RAW_CSV  # noqa: E402

SOURCE_ORIGINALE = ROOT / "bank-full_094603.csv"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # On garde une copie du fichier fourni sous le nom attendu par l'énoncé.
    if not RAW_CSV.exists():
        if SOURCE_ORIGINALE.exists():
            shutil.copy2(SOURCE_ORIGINALE, RAW_CSV)
            print(f"Copie de {SOURCE_ORIGINALE.name} vers {RAW_CSV}")
        else:
            raise FileNotFoundError(
                "Placez bank-full.csv (ou bank-full_094603.csv) dans le dossier du projet."
            )

    dataset = BankDataset(path=CLEAN_CSV, raw_path=RAW_CSV)
    dataset.load()
    dataset.clean()
    destination = dataset.save_clean()

    print(f"Jeu nettoyé écrit dans : {destination}")
    print(json.dumps(dataset.audit, ensure_ascii=False, indent=2))
    print(f"Colonnes numériques   : {dataset.numeric_columns()}")
    print(f"Colonnes catégorielles: {dataset.categorical_columns()}")


if __name__ == "__main__":
    main()
