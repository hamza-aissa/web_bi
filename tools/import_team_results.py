"""Copy the team's figures into the Django static folder.

The figures come from the saved outputs of each teammate's notebook (no notebook is re-run)
and, for Axe 6, from the PNG files in outputs_axe6/. Run it again after a teammate re-runs
their notebook:

    .venv/Scripts/python.exe tools/import_team_results.py
"""
import base64
import json
import shutil
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
REPO = WEB.parent
OUT = WEB / "bi" / "static" / "bi" / "team"

# (output name, notebook cell index, image number inside the cell)
NOTEBOOKS = {
    "axe1": (REPO / "road_safety_axe1.ipynb", [
        ("luminosite", 24, 0),
        ("vitesse", 25, 0),
        ("usagers", 33, 0),
        ("temporel", 35, 0),
        ("comparaison_modeles", 114, 0),
        ("cart_arbre", 93, 0),
        ("kmeans_clusters", 126, 0),
        ("kmeans_profils", 130, 0),
        ("kmeans_centres", 131, 0),
        ("dbscan", 143, 0),
        ("dendrogramme", 155, 0),
        ("cah_profils", 161, 0),
    ]),
    "axe2": (REPO / "Projet AI" / "Projet AI" / "zones_risque_modeles_separes (6).ipynb", [
        ("carte_niveaux_risque", 70, 0),
        ("concentration", 69, 0),
        ("points_noirs", 114, 0),
        ("profils_kmeans", 54, 0),
        ("comparaison_scoring", 102, 0),
        ("comparaison_regression", 136, 0),
    ]),
    "axe4": (REPO / "AI Project" / "AI Project" / "road_safety_axe4_complet3emee.ipynb", [
        ("vitesse", 27, 0),
        ("luminosite", 21, 0),
        ("groupes_kmeans", 57, 0),
        ("regles_apriori", 96, 0),
        ("odds_ratios", 102, 0),
        ("paliers_vitesse", 106, 0),
        ("comparaison_modeles", 130, 0),
    ]),
    "axe7": (REPO / "Axe7 Ala" / "Axe7 Ala" / "Axe7_Usagers_Vulnerables_Road_safety_v10 (2).ipynb", [
        ("coude", 43, 0),
        ("profils_kmeans", 47, 0),
        ("trois_methodes", 62, 0),
        ("regles_apriori", 86, 0),
        ("equilibre_vs_non", 129, 0),
    ]),
}

AXE6_DIR = REPO / "Machine learning Project" / "Machine learning Project" / "outputs_axe6"
AXE6_FILES = ["02_signature_clusters.png", "03_gravite_par_cluster.png", "06_choix_seuil.png",
              "08_importance_variables.png", "10_comparaison_modeles.png", "11_courbes_roc.png"]


def notebook_images(path, wanted):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    for name, cell, number in wanted:
        images = [o["data"]["image/png"] for o in cells[cell].get("outputs", []) if "image/png" in o.get("data", {})]
        if number >= len(images):
            sys.exit(f"{path.name}: cell {cell} has no image #{number}")
        data = images[number]
        yield name, base64.b64decode("".join(data) if isinstance(data, list) else data)


def main():
    for axis, (notebook, wanted) in NOTEBOOKS.items():
        target = OUT / axis
        target.mkdir(parents=True, exist_ok=True)
        for name, png in notebook_images(notebook, wanted):
            (target / f"{name}.png").write_bytes(png)
            print(f"{axis}/{name}.png  {len(png) // 1024} KB")
    target = OUT / "axe6"
    target.mkdir(parents=True, exist_ok=True)
    for name in AXE6_FILES:
        shutil.copy2(AXE6_DIR / name, target / name)
        print(f"axe6/{name}")

    model = AXE6_DIR / "modele_gravite.joblib"
    dest = WEB / "ml" / "team" / "axe6_modele_gravite.joblib"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model, dest)
    print(f"model -> {dest.relative_to(WEB)}")


if __name__ == "__main__":
    main()
