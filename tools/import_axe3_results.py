"""Extract Axis 3 figures from saved notebook outputs without running training."""
import argparse
import base64
import json
import hashlib
from html.parser import HTMLParser
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
FIGURES = {
    "tendance": (39, 0), "heures": (46, 0), "acp": (74, 0),
    "kmeans": (81, 0), "cah": (84, 0), "gmm": (87, 0),
    "dbscan_distances": (90, 0), "dbscan": (90, 1), "clusters": (93, 0),
    "classification": (122, 0), "regression": (147, 0),
    "demande": (151, 0), "prevision_test": (157, 0),
    "demande_confusion": (161, 0), "prevision_24h": (163, 0),
    "ressources": (165, 0),
}

TABLES = {
    "pca": (72, 0), "clusters": (93, 0), "apriori": (98, 1),
    "classification_validation": (122, 0), "classification_test": (122, 1),
    "regression_validation": (147, 0), "regression_test": (147, 1),
    "forecast_validation": (155, 0), "forecast_test": (157, 0),
    "risk_validation": (159, 0), "risk_test": (161, 0),
    "forecast_24h": (163, 0), "shifts": (165, 0),
}


class SavedTable(HTMLParser):
    """Read body rows only, preserving the notebook's displayed precision."""
    def __init__(self):
        super().__init__()
        self.rows = []
        self.in_body = False
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tbody":
            self.in_body = True
        elif self.in_body and tag == "tr":
            self.row = []
        elif self.in_body and tag in ("td", "th"):
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if self.in_body and tag in ("td", "th") and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif self.in_body and tag == "tr":
            self.rows.append(self.row)
        elif tag == "tbody":
            self.in_body = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    notebook = json.loads(args.notebook.read_text(encoding="utf-8"))
    tables = {}
    for name, (cell, index) in TABLES.items():
        outputs = [o["data"]["text/html"] for o in notebook["cells"][cell].get("outputs", [])
                   if "text/html" in o.get("data", {})]
        parser = SavedTable()
        data = outputs[index]
        parser.feed("".join(data) if isinstance(data, list) else data)
        if not parser.rows or any("..." in row or "…" in row for row in parser.rows):
            raise ValueError(f"Missing or truncated saved table: {name}")
        tables[name] = parser.rows
    figures = {}
    for name, (cell, index) in FIGURES.items():
        outputs = [o["data"]["image/png"] for o in notebook["cells"][cell].get("outputs", [])
                   if "image/png" in o.get("data", {})]
        data = outputs[index]
        figures[name] = base64.b64decode("".join(data) if isinstance(data, list) else data)
    target = WEB / "bi" / "static" / "bi" / "team" / "axe3"
    target.mkdir(parents=True, exist_ok=True)
    for name, data in figures.items():
        (target / f"{name}.png").write_bytes(data)
    data_dir = WEB / "bi" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "axe3_results.json").write_text(json.dumps({
        "source": args.notebook.name,
        "sha256": hashlib.sha256(args.notebook.read_bytes()).hexdigest(),
        "tables": tables,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Imported {len(figures)} saved figures into {target}")


if __name__ == "__main__":
    main()
