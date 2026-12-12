"""Severity model (Axe 1): load the trained XGBoost booster and score one collision.

Artifacts come from ml/train_model.py (ml/artifacts/model.json + metadata.json).
Explanations use XGBoost's built-in SHAP contributions (pred_contribs), so no extra package is needed.
"""
import json
import math
from dataclasses import dataclass
from functools import lru_cache

from django.conf import settings

NIGHT_HOURS = {22, 23, 0, 1, 2, 3, 4, 5}             # same rules as dim_time / dim_date in the warehouse
RUSH_HOURS = {7, 8, 9, 16, 17, 18, 19}
WEEKEND_DAYS = {6, 7}                                # jour_semaine: 1 = lundi ... 7 = dimanche
DARK_LIGHT_CODES = {4, 5, 6, 7}


class ModelUnavailable(Exception):
    pass


@dataclass(frozen=True)
class Factor:
    label: str
    group: str
    value: str
    contribution: float        # in log-odds; > 0 raises the risk
    width: float               # bar width in % of the largest contribution shown


@dataclass(frozen=True)
class Prediction:
    probability: float
    alert: bool
    threshold: float
    base_rate: float
    ratio: float               # probability / national average
    raising: list
    lowering: list


@lru_cache(maxsize=1)
def metadata():
    path = settings.ML_ARTIFACTS_DIR / "metadata.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ModelUnavailable(f"metadata.json introuvable ou invalide : {path}") from exc


@lru_cache(maxsize=1)
def booster():
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise ModelUnavailable("Le paquet xgboost n'est pas installé dans l'environnement Django.") from exc
    path = settings.ML_ARTIFACTS_DIR / "model.json"
    if not path.exists():
        raise ModelUnavailable(f"Modèle introuvable : {path}. Lancez ml/train_model.py.")
    b = xgb.Booster()
    b.load_model(path)
    return b


def is_available():
    try:
        metadata()
        booster()
        return True
    except ModelUnavailable:
        return False


def feature_vector(data):
    """Form data -> one row in the model's feature order, adding the derived flags."""
    row = dict(data)
    hour, day, light = int(row["heure_key"]), int(row["jour_semaine"]), int(row["light_conditions_code"])
    row["est_nuit"] = int(hour in NIGHT_HOURS)
    row["est_heure_pointe"] = int(hour in RUSH_HOURS)
    row["est_weekend"] = int(day in WEEKEND_DAYS)
    row["est_obscurite"] = int(light in DARK_LIGHT_CODES)
    defaults = metadata()["defaults"]
    return [float(row[f["name"]]) if row.get(f["name"]) is not None else defaults[f["name"]]
            for f in metadata()["features"]]


def _display_value(name, value):
    choices = {int(v): lab for v, lab in metadata()["choices"].get(name, [])}
    if int(value) in choices and float(value).is_integer():
        return choices[int(value)]
    if name in ("est_nuit", "est_heure_pointe", "est_weekend"):
        return "oui" if value else "non"
    if name == "heure_key":
        return f"{int(value)} h"
    return f"{value:g}" if float(value).is_integer() else f"{value:.1f}"


def predict(data, top=5):
    import numpy as np
    import xgboost as xgb

    meta = metadata()
    names = [f["name"] for f in meta["features"]]
    x = np.array([feature_vector(data)], dtype=float)
    dm = xgb.DMatrix(x, feature_names=names)
    b = booster()
    p = float(b.predict(dm)[0])
    contribs = b.predict(dm, pred_contribs=True)[0][:-1]          # last column is the bias

    info = {f["name"]: f for f in meta["features"]}
    items = sorted(zip(names, x[0], contribs), key=lambda t: -abs(t[2]))
    raising = [t for t in items if t[2] > 0.005][:top]
    lowering = [t for t in items if t[2] < -0.005][:top]
    biggest = max([abs(t[2]) for t in raising + lowering] or [1.0])

    def factors(rows):
        return [Factor(info[n]["label"], info[n]["group"], _display_value(n, v), float(c),
                       round(100 * abs(c) / biggest, 1)) for n, v, c in rows]

    m = meta["metrics"]
    return Prediction(
        probability=p,
        alert=p >= m["threshold"],
        threshold=m["threshold"],
        base_rate=meta["base_rate_grave"],
        ratio=p / meta["base_rate_grave"] if meta["base_rate_grave"] else math.nan,
        raising=factors(raising),
        lowering=factors(lowering),
    )


def model_card():
    """Metrics and global importance for the 'about the model' panel."""
    meta = metadata()
    labels = {f["name"]: f["label"] for f in meta["features"]}
    top = meta["importance"][:10]
    biggest = top[0][1] if top else 1
    return {
        "meta": meta,
        "metrics": meta["metrics"],
        "importance": [{"label": labels[n], "share": s, "width": round(100 * s / biggest, 1)} for n, s in top],
    }
