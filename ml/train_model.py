"""Train the Axe 1 severity model used by the Django prediction page.

    python ml/train_model.py ml/data/mart_ml_collision.csv

Input: an export of dbo.mart_ml_collision (one row per collision), e.g.
    bcp "SELECT * FROM dbo.mart_ml_collision" queryout ml/data/mart_ml_collision.csv -c -t, -r 0x0a -S localhost -T -d project_road_safety
    (add a header line with the column names, or export from SSMS "Save results as" with headers)

Output (ml/artifacts/):
    model.json     XGBoost booster
    metadata.json  features, form choices, defaults, metrics and the alert threshold

Target: grave = 1 for Fatal or Serious collisions. Leakage columns (number of casualties, casualty-type counts,
police attendance, location, date keys) are not used, as in the notebook road_safety_axe1.ipynb.
The model is trained without class re-weighting so its output is a calibrated probability; the alert threshold is
the highest one that still flags at least 80 % of fatal collisions in the test set (operational objective).
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts"
RECALL_FATAL_TARGET = 0.80

# (column, French label, group)
FEATURES = [
    ("speed_limit", "Limitation de vitesse (mph)", "Route"),
    ("urban_rural_code", "Zone urbaine / rurale", "Route"),
    ("road_type_code", "Type de route", "Route"),
    ("junction_detail_code", "Type d'intersection", "Route"),
    ("first_road_class_code", "Classe de route", "Route"),
    ("light_conditions_code", "Luminosité", "Moment & météo"),
    ("weather_conditions_code", "Météo", "Moment & météo"),
    ("road_surface_conditions_code", "État de la chaussée", "Moment & météo"),
    ("est_nuit", "Nuit (22 h - 5 h)", "Moment & météo"),
    ("est_heure_pointe", "Heure de pointe", "Moment & météo"),
    ("est_weekend", "Week-end", "Moment & météo"),
    ("mois", "Mois", "Moment & météo"),
    ("jour_semaine", "Jour de la semaine", "Moment & météo"),
    ("heure_key", "Heure", "Moment & météo"),
    ("number_of_vehicles", "Nombre de véhicules", "Véhicules"),
    ("nb_motos", "Motos impliquées", "Véhicules"),
    ("nb_velos", "Vélos impliqués", "Véhicules"),
    ("nb_poids_lourds", "Poids lourds impliqués", "Véhicules"),
    ("nb_bus", "Bus / cars impliqués", "Véhicules"),
    ("nb_voitures", "Voitures impliquées", "Véhicules"),
    ("age_vehicule_moyen", "Âge moyen des véhicules", "Véhicules"),
    ("nb_jeunes_conducteurs", "Jeunes conducteurs", "Conducteurs"),
    ("nb_conducteurs_seniors", "Conducteurs seniors (70+)", "Conducteurs"),
    ("age_conducteur_min", "Âge du plus jeune conducteur", "Conducteurs"),
    ("age_conducteur_max", "Âge du plus âgé conducteur", "Conducteurs"),
    ("nb_pietons", "Piétons impliqués", "Usagers vulnérables"),
    ("nb_enfants_victimes", "Enfants victimes", "Usagers vulnérables"),
    ("nb_seniors_victimes", "Seniors victimes (70+)", "Usagers vulnérables"),
    ("age_victime_moyen", "Âge moyen des victimes", "Usagers vulnérables"),
]

# Code lists from the DfT data guide 2025 (dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx)
CHOICES = {
    "urban_rural_code": [(1, "Urbaine"), (2, "Rurale")],
    "road_type_code": [(6, "Route à chaussée unique"), (3, "Route à chaussées séparées (2x2)"), (1, "Rond-point"),
                       (2, "Rue à sens unique"), (7, "Bretelle")],
    "junction_detail_code": [(0, "Hors intersection (> 20 m)"), (13, "Intersection en T"), (16, "Carrefour (4 branches)"),
                             (17, "Carrefour à plus de 4 branches"), (18, "Sortie de propriété privée"),
                             (19, "Autre intersection")],
    "first_road_class_code": [(1, "Autoroute"), (2, "A(M)"), (3, "Route A"), (4, "Route B"), (5, "Route C"),
                              (6, "Non classée")],
    "light_conditions_code": [(1, "Jour"), (4, "Nuit, éclairage allumé"), (5, "Nuit, éclairage éteint"),
                              (6, "Nuit, sans éclairage"), (7, "Nuit, éclairage inconnu")],
    "weather_conditions_code": [(1, "Beau temps, sans vent fort"), (2, "Pluie, sans vent fort"), (3, "Neige, sans vent fort"),
                                (4, "Beau temps, vent fort"), (5, "Pluie, vent fort"), (6, "Neige, vent fort"),
                                (7, "Brouillard"), (8, "Autre")],
    "road_surface_conditions_code": [(1, "Sèche"), (2, "Mouillée"), (3, "Neige"), (4, "Gel / verglas"),
                                     (5, "Inondée (> 3 cm)"), (6, "Huile / gazole"), (7, "Boue")],
    "jour_semaine": [(1, "Lundi"), (2, "Mardi"), (3, "Mercredi"), (4, "Jeudi"), (5, "Vendredi"), (6, "Samedi"),
                     (7, "Dimanche")],
    "mois": [(i, m) for i, m in enumerate(["Janvier", "Février", "Mars", "Avril", "Mai", "Juin", "Juillet", "Août",
                                           "Septembre", "Octobre", "Novembre", "Décembre"], start=1)],
    "speed_limit": [(v, f"{v} mph") for v in (20, 30, 40, 50, 60, 70)],
}

PARAMS = {"objective": "binary:logistic", "eval_metric": "auc", "max_depth": 5, "eta": 0.05, "subsample": 0.8,
          "colsample_bytree": 0.8, "min_child_weight": 5, "seed": 42, "nthread": -1}


def main(csv_path):
    df = pd.read_csv(csv_path, low_memory=False)
    cols = [c for c, _, _ in FEATURES]
    missing = [c for c in cols + ["grave", "severity_key"] if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns in {csv_path}: {missing}")

    X = df[cols].astype(float).to_numpy()
    y = df["grave"].astype(int).to_numpy()
    sev = df["severity_key"].astype(int).to_numpy()            # 1 Fatal, 2 Serious, 3 Slight

    # 60 % train / 20 % validation (early stopping) / 20 % test, stratified on the 3 severity levels
    X_tmp, X_te, y_tmp, y_te, s_tmp, s_te = train_test_split(X, y, sev, test_size=0.2, stratify=sev, random_state=42)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=s_tmp, random_state=42)

    dtr = xgb.DMatrix(X_tr, label=y_tr, feature_names=cols)
    dva = xgb.DMatrix(X_va, label=y_va, feature_names=cols)
    dte = xgb.DMatrix(X_te, label=y_te, feature_names=cols)
    booster = xgb.train(PARAMS, dtr, num_boost_round=2000, evals=[(dva, "valid")],
                        early_stopping_rounds=100, verbose_eval=False)
    rounds = booster.best_iteration + 1
    booster = booster[:rounds]                                # keep the best iteration only

    p = booster.predict(dte)
    auc = roc_auc_score(y_te, p)
    fatal = s_te == 1

    # highest threshold that still flags >= 80 % of fatal collisions
    grid = np.round(np.arange(0.01, 0.99, 0.005), 3)
    rec_fatal = np.array([(p[fatal] >= t).mean() for t in grid])
    ok = np.where(rec_fatal >= RECALL_FATAL_TARGET)[0]
    threshold = float(grid[ok.max()]) if len(ok) else float(grid[0])
    flag = p >= threshold
    metrics = {
        "auc": round(float(auc), 4),
        "brier": round(float(brier_score_loss(y_te, p)), 4),
        "threshold": threshold,
        "recall_fatal": round(float(flag[fatal].mean()), 4),
        "recall_grave": round(float(flag[y_te == 1].mean()), 4),
        "precision_grave": round(float(y_te[flag].mean()), 4),
        "alert_rate": round(float(flag.mean()), 4),
        "n_train": int(len(y_tr)), "n_valid": int(len(y_va)), "n_test": int(len(y_te)),
        "n_fatal_test": int(fatal.sum()), "rounds": int(rounds),
    }

    gain = booster.get_score(importance_type="total_gain")
    total = sum(gain.values()) or 1.0
    importance = sorted(((c, round(100 * gain.get(c, 0.0) / total, 2)) for c in cols), key=lambda t: -t[1])

    meta = {
        "trained_on": date.today().isoformat(),
        "source": Path(csv_path).name,
        "n_collisions": int(len(df)),
        "base_rate_grave": round(float(y.mean()), 4),
        "base_rate_fatal": round(float((sev == 1).mean()), 4),
        "features": [{"name": c, "label": lab, "group": g} for c, lab, g in FEATURES],
        "choices": {k: [[v, lab] for v, lab in opts] for k, opts in CHOICES.items()},
        "defaults": {c: float(np.median(df[c])) for c in cols},
        "metrics": metrics,
        "importance": importance,
        "params": PARAMS,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    booster.save_model(OUT / "model.json")
    (OUT / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("top features:", importance[:6])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "data" / "mart_ml_collision.csv")
