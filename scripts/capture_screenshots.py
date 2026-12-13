"""Capture les écrans de l'application avec Chrome (Playwright).

Prérequis : `pip install playwright` et l'application lancée sur le port 8501.
Usage : python scripts/capture_screenshots.py
"""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SORTIE = ROOT / "docs" / "screenshots"
URL = "http://localhost:8501"

PAGES = [
    ("🏠 Accueil", "Machine Learning Dashboard", "01_accueil"),
    ("📊 Données", "Exploration des données", "02_donnees"),
    ("📈 Visualisation", "Visualisation des données", "03_visualisation"),
    ("🤖 Apprentissage", "Apprentissage des modèles", "04_apprentissage"),
    ("✅ Évaluation", "Évaluation des modèles", "05_evaluation"),
    ("🔮 Prédiction", "Prédiction d'un nouveau client", "06_prediction"),
]


def main() -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        navigateur = p.chromium.launch(channel="msedge", headless=True)
        page = navigateur.new_page(viewport={"width": 1440, "height": 1050})
        page.goto(URL, wait_until="domcontentloaded")
        page.get_by_role("heading", name="Machine Learning Dashboard").wait_for(timeout=90000)
        page.wait_for_timeout(2000)
        page.screenshot(path=str(SORTIE / "01_accueil.png"))
        print("01_accueil.png")

        for libelle, titre, fichier in PAGES[1:]:
            page.get_by_text(libelle, exact=True).click()
            page.get_by_role("heading", name=titre).wait_for(timeout=90000)
            page.wait_for_timeout(8000)
            page.screenshot(path=str(SORTIE / f"{fichier}.png"))
            print(f"{fichier}.png")

        # Résultat de prédiction avec le profil par défaut.
        page.get_by_role("button", name="Prédire la souscription").click()
        page.get_by_text("Probabilité de souscription").wait_for(timeout=60000)
        page.wait_for_timeout(2000)
        page.screenshot(path=str(SORTIE / "07_prediction_resultat.png"))
        print("07_prediction_resultat.png")

        navigateur.close()
    print(f"Captures enregistrées dans {SORTIE}")


if __name__ == "__main__":
    main()
