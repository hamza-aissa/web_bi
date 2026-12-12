"""Axe 6 severity model (teammate's scikit-learn pipeline, saved with joblib).

The joblib file holds a dict: modele (Pipeline: imputer/scaler + one-hot + HistGradientBoostingClassifier with
class_weight="balanced"), seuil (0.45), colonnes_num, colonnes_cat, categories, medianes. Because the classes were
reweighted, the output is a severity *score* used to compare collisions, not a calibrated probability.
"""
from dataclasses import dataclass
from functools import lru_cache

from django import forms
from django.conf import settings

BASE_RATE = 0.236           # share of serious collisions in the Axe 6 test set (PR-AUC reference)


class ModelUnavailable(Exception):
    pass


@lru_cache(maxsize=1)
def bundle():
    try:
        import joblib
        b = joblib.load(settings.AXE6_MODEL_PATH)
    except Exception as e:                       # missing file, missing scikit-learn, incompatible version...
        raise ModelUnavailable(str(e)) from e
    missing = {"modele", "seuil", "colonnes_num", "colonnes_cat", "categories", "medianes"} - set(b)
    if missing:
        raise ModelUnavailable(f"keys missing from the model file: {sorted(missing)}")
    return b


def is_available():
    try:
        bundle()
        return True
    except ModelUnavailable:
        return False


# French labels of the DfT codes used by the model (the model itself receives the codes as strings)
CODE_LABELS = {
    "light_conditions": {"1": "Jour", "4": "Nuit, éclairage allumé", "5": "Nuit, éclairage éteint",
                         "6": "Nuit, sans éclairage", "7": "Nuit, éclairage inconnu", "-1": "Inconnue"},
    "weather_conditions": {"1": "Beau temps, sans vent fort", "2": "Pluie, sans vent fort", "3": "Neige, sans vent fort",
                           "4": "Beau temps, vent fort", "5": "Pluie, vent fort", "6": "Neige, vent fort",
                           "7": "Brouillard", "8": "Autre", "9": "Inconnue"},
    "road_surface_conditions": {"1": "Sèche", "2": "Mouillée", "3": "Neige", "4": "Gel / verglas",
                                "5": "Inondée (> 3 cm)", "9": "Inconnu", "-1": "Inconnu (non renseigné)"},
    "road_type": {"6": "Route à chaussée unique", "3": "Route à chaussées séparées (2x2)", "1": "Rond-point",
                  "2": "Rue à sens unique", "7": "Bretelle", "9": "Inconnu"},
    "urban_or_rural_area": {"1": "Urbaine", "2": "Rurale", "3": "Non attribuée"},
    "day_of_week": {"1": "Dimanche", "2": "Lundi", "3": "Mardi", "4": "Mercredi", "5": "Jeudi", "6": "Vendredi",
                    "7": "Samedi"},
    "first_road_class": {"1": "Autoroute", "2": "A(M)", "3": "Route A", "4": "Route B", "5": "Route C",
                         "6": "Non classée"},
    "junction_detail": {"0": "Hors intersection (> 20 m)", "13": "Intersection en T", "16": "Carrefour (4 branches)",
                        "17": "Carrefour à plus de 4 branches", "18": "Sortie de propriété privée",
                        "19": "Autre intersection", "99": "Inconnu (déclaratif)", "-1": "Inconnu (non renseigné)"},
}

FIELD_LABELS = {
    "profil": "Profil du conducteur", "sex": "Sexe du conducteur", "vehicle_group": "Type de véhicule",
    "journey_group": "Motif du trajet", "age_of_driver": "Âge du conducteur", "age_of_vehicle": "Âge du véhicule (ans)",
    "engine_capacity_cc": "Cylindrée (cm³)", "driver_imd_decile": "Niveau de vie du quartier du conducteur",
    "driver_distance_banding": "Distance au domicile", "speed_limit": "Limitation de vitesse", "hour": "Heure",
    "number_of_vehicles": "Nombre de véhicules", "light_conditions": "Luminosité", "weather_conditions": "Météo",
    "road_surface_conditions": "État de la chaussée", "road_type": "Type de route",
    "urban_or_rural_area": "Zone", "day_of_week": "Jour de la semaine", "first_road_class": "Classe de la route",
    "junction_detail": "Intersection",
}

NUMBER_CHOICES = {
    "driver_imd_decile": [(i, f"{i} – " + ("10 % les plus défavorisés" if i == 1 else
                                            "10 % les plus favorisés" if i == 10 else "décile")) for i in range(1, 11)],
    "driver_distance_banding": [(1, "Moins de 5 km"), (2, "5 à 10 km"), (3, "10 à 20 km"), (4, "20 à 100 km"),
                                (5, "Plus de 100 km")],
    "speed_limit": [(v, f"{v} mph") for v in (20, 30, 40, 50, 60, 70)],
    "hour": [(h, f"{h} h") for h in range(24)],
    "number_of_vehicles": [(n, str(n)) for n in range(1, 7)],
}
NUMBER_RANGES = {"age_of_driver": (16, 100), "age_of_vehicle": (0, 60), "engine_capacity_cc": (0, 16000)}

GROUPS = (
    ("Conducteur", ("profil", "sex", "age_of_driver", "driver_imd_decile", "driver_distance_banding", "journey_group")),
    ("Véhicule", ("vehicle_group", "age_of_vehicle", "engine_capacity_cc", "number_of_vehicles")),
    ("Route", ("road_type", "first_road_class", "speed_limit", "urban_or_rural_area", "junction_detail",
               "road_surface_conditions")),
    ("Moment et météo", ("day_of_week", "hour", "light_conditions", "weather_conditions")),
)

INITIAL = {"profil": "Jeunes urbains", "sex": "Homme", "vehicle_group": "Voiture", "journey_group": "Autre motif",
           "light_conditions": "1", "weather_conditions": "1", "road_surface_conditions": "1", "road_type": "6",
           "urban_or_rural_area": "1", "day_of_week": "4", "first_road_class": "3", "junction_detail": "13"}


def _category_choices(col, values):
    labels = CODE_LABELS.get(col, {})
    choices = [(str(v), labels.get(str(v), str(v))) for v in values if isinstance(v, str)]
    order = list(labels)
    return sorted(choices, key=lambda c: order.index(c[0]) if c[0] in order else len(order))


class DriverCollisionForm(forms.Form):
    def __init__(self, *args, **kwargs):
        b = bundle()
        kwargs.setdefault("initial", {**INITIAL, **{k: int(v) for k, v in b["medianes"].items()}})
        super().__init__(*args, **kwargs)
        for col in b["colonnes_cat"]:
            self.fields[col] = forms.ChoiceField(label=FIELD_LABELS.get(col, col),
                                                 choices=_category_choices(col, b["categories"][col]))
        for col in b["colonnes_num"]:
            label = FIELD_LABELS.get(col, col)
            if col in NUMBER_CHOICES:
                self.fields[col] = forms.TypedChoiceField(label=label, coerce=int, choices=NUMBER_CHOICES[col])
            else:
                lo, hi = NUMBER_RANGES.get(col, (0, None))
                self.fields[col] = forms.IntegerField(label=label, min_value=lo, max_value=hi, required=False,
                                                      help_text=f"Vide = médiane ({int(b['medianes'][col])})")
        self.fields["engine_capacity_cc"].help_text = "Vide = médiane ; 0 pour un vélo"

    def groups(self):
        return [(title, [self[name] for name in names if name in self.fields]) for title, names in GROUPS]


@dataclass(frozen=True)
class Score:
    score: float
    threshold: float
    grave: bool
    base_rate: float


def predict(data):
    import pandas as pd
    b = bundle()
    row = {}
    for col in b["colonnes_num"]:
        v = data.get(col)
        row[col] = float(b["medianes"][col] if v in (None, "") else v)
    for col in b["colonnes_cat"]:
        row[col] = data[col]
    columns = list(b["colonnes_num"]) + list(b["colonnes_cat"])
    score = float(b["modele"].predict_proba(pd.DataFrame([row], columns=columns))[0, 1])
    threshold = float(b["seuil"])
    return Score(score=score, threshold=threshold, grave=score >= threshold, base_rate=BASE_RATE)
