"""Retrain the teammates' models for the web site (Axes 2, 4 and 7 did not save a model file).

Each model follows the preparation, variables and settings of the teammate's notebook; Axe 7 keeps only the
variables that make sense in a form (no police force, coordinates...). Outputs, in ml/team/:
  axe2_zones.csv      every 1-km zone with its predicted probability of being "à risque" next semester
  axe4_model.joblib   Random Forest, conditions + infrastructure -> grave
  axe7_model.joblib   XGBoost pipeline, vulnerable road user -> grave or killed
  team_metrics.json   test metrics of the three models

    .venv/Scripts/python.exe ml/train_team_models.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

WEB = Path(__file__).resolve().parents[1]
REPO = WEB.parent
OUT = WEB / "ml" / "team"
SEED = 42


def metrics(y, score, threshold):
    pred = (score >= threshold).astype(int)
    return {"accuracy": accuracy_score(y, pred), "recall": recall_score(y, pred), "precision": precision_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score),
            "base_rate": float(np.mean(y)), "threshold": threshold, "n_test": int(len(y))}


def undersample(X, y, seed=SEED):
    """Keep every positive row and as many negative rows drawn at random (Axes 4 and 7)."""
    rng = np.random.RandomState(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    keep = rng.permutation(np.concatenate([pos, rng.choice(neg, size=len(pos), replace=False)]))
    return X.iloc[keep], y[keep]


# ---------------------------------------------------------------- Axe 4: conditions and infrastructure
AXE4_INDICATORS = ["obscurite", "obscurite_sans_eclairage", "pluie", "neige", "brouillard", "vent_fort",
                   "chaussee_mouillee", "chaussee_gel_neige", "danger_chaussee", "vitesse_elevee", "route_double",
                   "rond_point", "route_principale", "rural", "carrefour", "carrefour_feux", "passage_pieton"]
AXE4_FEATURES = AXE4_INDICATORS + ["speed_limit"]
AXE4_RAW = ["light_conditions", "weather_conditions", "road_surface_conditions", "carriageway_hazards", "speed_limit",
            "road_type", "first_road_class", "urban_or_rural_area", "junction_detail", "junction_control",
            "pedestrian_crossing"]


def axe4_indicators(df):
    """Same 0/1 indicators as the Axe 4 notebook (section 4), from the raw DfT codes."""
    g = lambda c: pd.to_numeric(df[c])
    out = pd.DataFrame(index=df.index)
    out["obscurite"] = g("light_conditions").isin([4, 5, 6, 7])
    out["obscurite_sans_eclairage"] = g("light_conditions").isin([5, 6])
    out["pluie"] = g("weather_conditions").isin([2, 5])
    out["neige"] = g("weather_conditions").isin([3, 6])
    out["brouillard"] = g("weather_conditions") == 7
    out["vent_fort"] = g("weather_conditions").isin([4, 5, 6])
    out["chaussee_mouillee"] = g("road_surface_conditions") == 2
    out["chaussee_gel_neige"] = g("road_surface_conditions").isin([3, 4])
    out["danger_chaussee"] = g("carriageway_hazards").isin(range(11, 22))
    out["vitesse_elevee"] = g("speed_limit") >= 50
    out["route_double"] = g("road_type") == 3
    out["rond_point"] = g("road_type") == 1
    out["route_principale"] = g("first_road_class").isin([1, 2, 3])
    out["rural"] = g("urban_or_rural_area") == 2
    out["carrefour"] = g("junction_detail").isin([13, 16, 17, 18, 19])
    out["carrefour_feux"] = g("junction_control") == 2
    out["passage_pieton"] = g("pedestrian_crossing").isin(range(11, 18))
    out = out.astype(int)
    out["speed_limit"] = g("speed_limit")
    return out[AXE4_FEATURES]


def train_axe4():
    folder = REPO / "AI Project" / "AI Project"
    col = pd.read_csv(folder / "dft-road-casualty-statistics-collision-2024.csv", low_memory=False)
    col = col[col["speed_limit"] != -1]
    X = axe4_indicators(col)
    y = col["collision_severity"].isin([1, 2]).astype(int).to_numpy()
    X_eq, y_eq = undersample(X, y)
    X_tr, X_te, y_tr, y_te = train_test_split(X_eq, y_eq, test_size=0.3, stratify=y_eq, random_state=SEED)
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=SEED).fit(X_tr, y_tr)
    m = metrics(y_te, rf.predict_proba(X_te)[:, 1], 0.5)
    m["base_rate_real"] = float(y.mean())
    joblib.dump({"modele": rf, "features": AXE4_FEATURES, "seuil": 0.5, "taux_reel": float(y.mean())},
                OUT / "axe4_model.joblib", compress=3)
    return m


# ---------------------------------------------------------------- Axe 7: vulnerable road users
MOTO = [2, 3, 4, 5, 23, 97]
AXE7_NUM = ["age_of_casualty", "speed_limit", "number_of_vehicles"]
AXE7_CAT = ["type_usager", "sex_of_casualty", "day_of_week", "first_road_class", "road_type", "junction_detail",
            "pedestrian_crossing", "light_conditions", "weather_conditions", "road_surface_conditions",
            "urban_or_rural_area", "impl_vehicle", "impl_manoeuvre"]


def vehicle_group(code):
    if code == 0:
        return "AUCUN"
    if code in (9,):
        return "VOITURE"
    if code in (8,):
        return "TAXI"
    if code in (19,):
        return "UTILITAIRE"
    if code in (20, 21, 98, 10, 11):
        return "POIDS_LOURD_BUS"
    if code in MOTO:
        return "MOTO"
    if code == 1:
        return "VELO"
    return "AUTRE"


def manoeuvre_group(code):
    if code == 0:
        return "AUCUN_AUTRE_VEHICULE"
    if code in (7, 8, 9, 10):
        return "TOURNE"
    if code in (13, 14, 15):
        return "DEPASSE"
    if code in (16, 17):
        return "VIRAGE"
    if code in (1, 2, 3):
        return "RECULE_STATIONNE"
    if code == 18:
        return "TOUT_DROIT"
    return "AUTRE"


def train_axe7():
    folder = REPO / "Axe7 Ala" / "Axe7 Ala"
    read = lambda name, cols=None: pd.read_csv(folder / f"dft-road-casualty-statistics-{name}-2024.csv",
                                               usecols=cols, dtype={"collision_index": str}, low_memory=False)
    cas = read("casualty", ["collision_index", "vehicle_reference", "casualty_reference", "casualty_class",
                            "sex_of_casualty", "age_of_casualty", "casualty_severity", "casualty_type"])
    veh = read("vehicle", ["collision_index", "vehicle_reference", "vehicle_type", "vehicle_manoeuvre", "escooter_flag"])
    col = read("collision", ["collision_index", "number_of_vehicles", "day_of_week", "first_road_class", "road_type",
                             "speed_limit", "junction_detail", "pedestrian_crossing", "light_conditions",
                             "weather_conditions", "road_surface_conditions", "urban_or_rural_area"])
    df = cas.merge(veh, on=["collision_index", "vehicle_reference"], how="left").merge(col, on="collision_index", how="left")

    # vehicle involved: for a pedestrian the vehicle that hit them, otherwise the other vehicle (notebook step 3)
    other = df[["collision_index", "casualty_reference", "vehicle_reference"]].merge(
        veh[["collision_index", "vehicle_reference", "vehicle_type", "vehicle_manoeuvre"]],
        on="collision_index", suffixes=("", "_autre"))
    other = (other[other["vehicle_reference_autre"] != other["vehicle_reference"]]
             .sort_values("vehicle_reference_autre").drop_duplicates(["collision_index", "casualty_reference"])
             .set_index(["collision_index", "casualty_reference"]))
    key = pd.MultiIndex.from_frame(df[["collision_index", "casualty_reference"]])
    pedestrian = (df["casualty_class"] == 3).to_numpy()
    impl_type = np.where(pedestrian, df["vehicle_type"], other["vehicle_type"].reindex(key).fillna(0).to_numpy())
    impl_man = np.where(pedestrian, df["vehicle_manoeuvre"], other["vehicle_manoeuvre"].reindex(key).fillna(0).to_numpy())
    df["impl_vehicle"] = [vehicle_group(int(v)) for v in impl_type]
    df["impl_manoeuvre"] = [manoeuvre_group(int(v)) for v in impl_man]

    ct = df["casualty_type"]
    scooter = (df["escooter_flag"] == 1) & df["casualty_class"].isin([1, 2])
    df["type_usager"] = np.select([scooter, ct == 0, ct == 1, ct.isin([2, 3, 23]), ct.isin([4, 5, 97])],
                                  ["TROTTINETTE", "PIETON", "CYCLISTE", "MOTO_125", "MOTO_PLUS"], default="")
    vru = df[df["type_usager"] != ""].copy()
    y = (vru["casualty_severity"] <= 2).astype(int).to_numpy()
    groups = vru["collision_index"].to_numpy()

    for c in AXE7_NUM:
        vru[c] = pd.to_numeric(vru[c]).where(lambda s: s >= 0)
    vru["number_of_vehicles"] = np.minimum(vru["number_of_vehicles"], 6)
    for c in AXE7_CAT:
        vru[c] = vru[c].astype(str)                      # "-1", "9"... stay as their own category
    X = vru[AXE7_NUM + AXE7_CAT]

    tr, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups))
    X_tr, y_tr = undersample(X.iloc[tr], y[tr])
    medians = X.iloc[tr][AXE7_NUM].median()
    pipe = Pipeline([
        ("prep", ColumnTransformer([("num", "passthrough", AXE7_NUM),
                                    ("cat", OneHotEncoder(handle_unknown="ignore"), AXE7_CAT)])),
        ("modele", XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, eval_metric="auc", n_jobs=-1, random_state=SEED)),
    ])
    pipe.fit(X_tr, y_tr)
    X_te = X.iloc[te].copy()
    m = metrics(y[te], pipe.predict_proba(X_te)[:, 1], 0.5)
    m["base_rate_real"] = float(y.mean())
    joblib.dump({"modele": pipe, "num": AXE7_NUM, "cat": AXE7_CAT, "medianes": medians.to_dict(), "seuil": 0.5,
                 "taux_reel": float(y.mean())}, OUT / "axe7_model.joblib", compress=3)
    return m


# ---------------------------------------------------------------- Axe 2: zones at risk next semester
AXE2_FEATURES = ["log_n_coll", "log_n_ksi", "n_deces", "ksi_rate", "vuln_rate", "night_rate", "urban_rate",
                 "junction_rate", "dark_rate", "wet_rate", "grande_route_rate", "moto_rate", "speed_mean", "speed_max",
                 "x", "y"]


def axe2_collisions():
    folder = REPO / "Projet AI" / "Projet AI"
    col = pd.read_csv(folder / "dft-road-casualty-statistics-collision-2024 (1).csv", dtype={"collision_index": str},
                      low_memory=False)
    cas = pd.read_csv(folder / "dft-road-casualty-statistics-casualty-2024.csv", dtype={"collision_index": str},
                      usecols=["collision_index", "casualty_severity", "casualty_type"])
    veh = pd.read_csv(folder / "dft-road-casualty-statistics-vehicle-2024.csv", dtype={"collision_index": str},
                      usecols=["collision_index", "vehicle_type"])
    col = col.dropna(subset=["location_easting_osgr", "location_northing_osgr"])
    for c in ["urban_or_rural_area", "junction_detail", "light_conditions", "road_surface_conditions",
              "first_road_class", "speed_limit"]:
        s = col[c].replace(-1, np.nan)
        col[c] = s.fillna(s.mode()[0])                   # mode imputation, as in the notebook
    col["hour"] = pd.to_datetime(col["time"], format="%H:%M").dt.hour
    col["month"] = pd.to_datetime(col["date"], format="%d/%m/%Y").dt.month
    agg = (cas.assign(fatal=cas["casualty_severity"] == 1, vuln=cas["casualty_type"].isin([0, 1] + MOTO))
           .groupby("collision_index").agg(n_fatal=("fatal", "sum"), n_vulnerable=("vuln", "sum")))
    moto = veh.assign(m=veh["vehicle_type"].isin(MOTO)).groupby("collision_index")["m"].max().rename("has_moto")
    d = col.join(agg, on="collision_index").join(moto, on="collision_index")
    d[["n_fatal", "n_vulnerable"]] = d[["n_fatal", "n_vulnerable"]].fillna(0)
    d["has_moto"] = d["has_moto"].fillna(False).astype(int)
    d["grid_1km"] = ((d["location_easting_osgr"] // 1000).astype(int).astype(str) + "_"
                     + (d["location_northing_osgr"] // 1000).astype(int).astype(str))
    return d.assign(
        ksi=(d["collision_severity"] <= 2).astype(int), poids=d["collision_severity"].map({3: 1, 2: 3, 1: 5}),
        vuln=(d["n_vulnerable"] > 0).astype(int), night=((d["hour"] <= 5) | (d["hour"] >= 22)).astype(int),
        urban=(d["urban_or_rural_area"] == 1).astype(int), junction=(d["junction_detail"] > 0).astype(int),
        dark=(d["light_conditions"] >= 4).astype(int), wet=(d["road_surface_conditions"] >= 2).astype(int),
        grande_route=(d["first_road_class"] <= 3).astype(int), semestre=np.where(d["month"] <= 6, 1, 2))


def describe_zones(part):
    z = part.groupby("grid_1km").agg(
        n_coll=("ksi", "size"), n_ksi=("ksi", "sum"), n_deces=("n_fatal", "sum"), indice=("poids", "sum"),
        ksi_rate=("ksi", "mean"), vuln_rate=("vuln", "mean"), night_rate=("night", "mean"),
        urban_rate=("urban", "mean"), junction_rate=("junction", "mean"), dark_rate=("dark", "mean"),
        wet_rate=("wet", "mean"), grande_route_rate=("grande_route", "mean"), moto_rate=("has_moto", "mean"),
        speed_mean=("speed_limit", "mean"), speed_max=("speed_limit", "max"),
        x=("location_easting_osgr", "mean"), y=("location_northing_osgr", "mean"),
        lat=("latitude", "mean"), lon=("longitude", "mean"),
        autorite=("local_authority_ons_district", lambda s: s.mode().iat[0]))
    z["log_n_coll"] = np.log1p(z["n_coll"])
    z["log_n_ksi"] = np.log1p(z["n_ksi"])
    return z


def train_axe2():
    d = axe2_collisions()
    s1 = describe_zones(d[d["semestre"] == 1])
    s2 = d[d["semestre"] == 2].groupby("grid_1km")["poids"].sum().rename("indice_S2")
    zones = s1.join(s2).fillna({"indice_S2": 0})
    cut = zones["indice_S2"].quantile(0.80)
    y = (zones["indice_S2"] >= cut).astype(int).to_numpy()
    X = zones[AXE2_FEATURES]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)

    def oversampled_fit(Xa, ya):
        rng = np.random.RandomState(SEED)
        pos, neg = np.where(ya == 1)[0], np.where(ya == 0)[0]
        idx = rng.permutation(np.concatenate([neg, pos, rng.choice(pos, size=len(neg) - len(pos), replace=True)]))
        return XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             eval_metric="logloss", random_state=SEED, n_jobs=-1).fit(Xa.iloc[idx], ya[idx])

    # threshold with the best F1 on out-of-fold predictions of the train set (notebook: choisir_seuil)
    oof = np.zeros(len(y_tr))
    for a, b in StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED).split(X_tr, y_tr):
        oof[b] = oversampled_fit(X_tr.iloc[a], y_tr[a]).predict_proba(X_tr.iloc[b])[:, 1]
    grid = np.unique(np.quantile(oof, np.linspace(0.01, 0.99, 197)))
    threshold = float(grid[np.argmax([f1_score(y_tr, oof >= t) for t in grid])])
    model = oversampled_fit(X_tr, y_tr)
    m = metrics(y_te, model.predict_proba(X_te)[:, 1], threshold)
    m["risk_cut_index_S2"] = float(cut)

    # apply to the 2nd-semester description: probability of being at risk in the next semester
    year = describe_zones(d)
    q60, q85, q95 = year["indice"].quantile([0.60, 0.85, 0.95])
    level = np.select([year["indice"] >= q95, year["indice"] >= q85, year["indice"] >= q60],
                      ["Critique", "Élevé", "Moyen"], "Faible")
    s2_desc = describe_zones(d[d["semestre"] == 2])
    out = s2_desc[["lat", "lon", "autorite", "n_coll", "n_ksi", "n_deces", "speed_mean"]].copy()
    out["proba"] = model.predict_proba(s2_desc[AXE2_FEATURES])[:, 1]
    out["a_risque"] = (out["proba"] >= threshold).astype(int)
    out = out.join(pd.Series(level, index=year.index, name="niveau_2024")).join(year["indice"].rename("indice_2024"))
    out.round({"lat": 4, "lon": 4, "proba": 4, "speed_mean": 1}).to_csv(OUT / "axe2_zones.csv", index_label="grid_1km")
    m["n_zones_scored"] = int(len(out))
    return m


def main(which):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "team_metrics.json"
    all_metrics = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for name, fn in {"axe2": train_axe2, "axe4": train_axe4, "axe7": train_axe7}.items():
        if which and name not in which:
            continue
        all_metrics[name] = {k: round(v, 4) if isinstance(v, float) else v for k, v in fn().items()}
        print(name, json.dumps(all_metrics[name], ensure_ascii=False))
    path.write_text(json.dumps(all_metrics, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
