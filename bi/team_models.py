"""Prediction pages of Axes 2, 4 and 7 (models retrained by ml/train_team_models.py from the teammates' notebooks)."""
import csv
import json
import math
from dataclasses import dataclass
from functools import lru_cache

from django import forms
from django.conf import settings

from .axe6 import CODE_LABELS

TEAM_DIR = lambda: settings.TEAM_MODELS_DIR


class ModelUnavailable(Exception):
    pass


@lru_cache(maxsize=None)
def _load(name):
    path = TEAM_DIR() / name
    try:
        if name.endswith(".joblib"):
            import joblib
            return joblib.load(path)
        if name.endswith(".json"):
            return json.loads(path.read_text(encoding="utf-8"))
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except Exception as e:
        raise ModelUnavailable(f"{path}: {e}") from e


def available(*names):
    try:
        for n in names:
            _load(n)
        return True
    except ModelUnavailable:
        return False


def team_metrics(axis):
    try:
        return _load("team_metrics.json").get(axis, {})
    except ModelUnavailable:
        return {}


def _choices(field, codes):
    labels = CODE_LABELS.get(field, {})
    return [(str(c), labels.get(str(c), str(c))) for c in codes]


SPEEDS = [(str(v), f"{v} mph") for v in (20, 30, 40, 50, 60, 70)]
HAZARDS = [("0", "Aucun"), ("13", "Travaux"), ("14", "Huile / gazole"), ("15", "Boue"),
           ("17", "Objet sur la chaussée"), ("20", "Animal sur la chaussée"), ("21", "Chaussée dégradée"),
           ("11", "Feux de circulation défectueux"), ("12", "Signalisation défectueuse ou masquée")]
JUNCTION_CONTROL = [("0", "Pas d'intersection"), ("4", "Cédez-le-passage ou sans contrôle"), ("2", "Feux tricolores"),
                    ("3", "Stop"), ("1", "Agent de circulation")]
CROSSINGS = [("0", "Aucun passage à moins de 50 m"), ("13", "Passage zébré"), ("14", "Passage à feux (pelican, puffin…)"),
             ("15", "Phase piétons d'un feu"), ("17", "Refuge central"), ("16", "Passerelle ou souterrain"),
             ("11", "Patrouille scolaire"), ("12", "Autre agent autorisé")]


def _groups(form, layout):
    return [(title, [form[n] for n in names]) for title, names in layout]


# ---------------------------------------------------------------- Axe 4
AXE4_FILE = "axe4_model.joblib"
# adjusted odds ratios of the Axe 4 notebook (logistic regression with road-user controls), shown next to each condition
INDICATOR_LABELS = {
    "obscurite": "Obscurité", "obscurite_sans_eclairage": "Nuit sans éclairage", "pluie": "Pluie", "neige": "Neige",
    "brouillard": "Brouillard", "vent_fort": "Vent fort", "chaussee_mouillee": "Chaussée mouillée",
    "chaussee_gel_neige": "Chaussée gelée ou enneigée", "danger_chaussee": "Danger sur la chaussée",
    "vitesse_elevee": "Vitesse élevée (≥ 50 mph)", "route_double": "Route à 2x2 voies", "rond_point": "Rond-point",
    "route_principale": "Autoroute ou route A", "rural": "Zone rurale", "carrefour": "Carrefour",
    "carrefour_feux": "Carrefour à feux", "passage_pieton": "Passage piéton",
}
RISKY = {"obscurite", "obscurite_sans_eclairage", "vent_fort", "vitesse_elevee", "rural", "brouillard", "danger_chaussee"}


class ConditionsForm(forms.Form):
    light_conditions = forms.ChoiceField(label="Luminosité", choices=_choices("light_conditions", [1, 4, 5, 6, 7]))
    weather_conditions = forms.ChoiceField(label="Météo", choices=_choices("weather_conditions", [1, 2, 3, 4, 5, 6, 7, 8]))
    road_surface_conditions = forms.ChoiceField(label="État de la chaussée",
                                                choices=_choices("road_surface_conditions", [1, 2, 3, 4, 5]))
    carriageway_hazards = forms.ChoiceField(label="Danger sur la chaussée", choices=HAZARDS)
    speed_limit = forms.ChoiceField(label="Limitation de vitesse", choices=SPEEDS, initial="30")
    road_type = forms.ChoiceField(label="Type de route", choices=_choices("road_type", [6, 3, 1, 2, 7]))
    first_road_class = forms.ChoiceField(label="Classe de la route", choices=_choices("first_road_class", [1, 2, 3, 4, 5, 6]),
                                         initial="3")
    urban_or_rural_area = forms.ChoiceField(label="Zone", choices=_choices("urban_or_rural_area", [1, 2]))
    junction_detail = forms.ChoiceField(label="Intersection", choices=_choices("junction_detail", [0, 13, 16, 17, 18, 19]))
    junction_control = forms.ChoiceField(label="Contrôle de l'intersection", choices=JUNCTION_CONTROL)
    pedestrian_crossing = forms.ChoiceField(label="Passage piéton", choices=CROSSINGS)

    LAYOUT = (("Lumière et météo", ("light_conditions", "weather_conditions", "road_surface_conditions",
                                    "carriageway_hazards")),
              ("Route", ("speed_limit", "road_type", "first_road_class", "urban_or_rural_area")),
              ("Intersection", ("junction_detail", "junction_control", "pedestrian_crossing")))

    def clean(self):
        data = super().clean()
        if data.get("junction_detail") == "0" and data.get("junction_control") not in (None, "0"):
            self.add_error("junction_control", "Hors intersection : choisissez « Pas d'intersection ».")
        if data.get("junction_detail") not in (None, "0") and data.get("junction_control") == "0":
            self.add_error("junction_control", "Choisissez le contrôle de l'intersection.")
        return data

    def groups(self):
        return _groups(self, self.LAYOUT)


@dataclass(frozen=True)
class ConditionsScore:
    score: float
    threshold: float
    grave: bool
    active: tuple           # (label, risky?) of the conditions present


def predict_conditions(data):
    import pandas as pd
    from ml.train_team_models import axe4_indicators       # same indicator code as the training
    b = _load(AXE4_FILE)
    X = axe4_indicators(pd.DataFrame([{k: int(v) for k, v in data.items()}]))
    score = float(b["modele"].predict_proba(X[b["features"]])[0, 1])
    active = tuple((INDICATOR_LABELS[c], c in RISKY) for c in b["features"][:-1] if X.iloc[0][c] == 1)
    return ConditionsScore(score, b["seuil"], score >= b["seuil"], active)


# ---------------------------------------------------------------- Axe 7
AXE7_FILE = "axe7_model.joblib"
USER_TYPES = [("PIETON", "Piéton"), ("CYCLISTE", "Cycliste"), ("MOTO_125", "Motard (≤ 125 cm³ ou électrique)"),
              ("MOTO_PLUS", "Motard (> 125 cm³)"), ("TROTTINETTE", "Trottinette électrique")]
IMPL_VEHICLES = [("VOITURE", "Voiture"), ("AUCUN", "Aucun (accident seul)"), ("UTILITAIRE", "Utilitaire"),
                 ("POIDS_LOURD_BUS", "Poids lourd ou bus"), ("TAXI", "Taxi / VTC"), ("MOTO", "Moto"), ("VELO", "Vélo"),
                 ("AUTRE", "Autre")]
MANOEUVRES = [("TOUT_DROIT", "Va tout droit"), ("TOURNE", "Tourne ou attend de tourner"), ("DEPASSE", "Dépasse"),
              ("VIRAGE", "Dans un virage"), ("RECULE_STATIONNE", "Recule, stationné ou à l'arrêt"),
              ("AUCUN_AUTRE_VEHICULE", "Aucun autre véhicule"), ("AUTRE", "Autre manœuvre")]
DAYS = [(str(i), CODE_LABELS["day_of_week"][str(i)]) for i in (2, 3, 4, 5, 6, 7, 1)]


class VulnerableForm(forms.Form):
    type_usager = forms.ChoiceField(label="Type d'usager", choices=USER_TYPES)
    age_of_casualty = forms.IntegerField(label="Âge de la victime", min_value=0, max_value=100, required=False,
                                         help_text="Vide = âge médian")
    sex_of_casualty = forms.ChoiceField(label="Sexe", choices=[("1", "Homme"), ("2", "Femme")])
    impl_vehicle = forms.ChoiceField(label="Véhicule impliqué", choices=IMPL_VEHICLES,
                                     help_text="Piéton : le véhicule qui l'a heurté ; sinon l'autre véhicule")
    impl_manoeuvre = forms.ChoiceField(label="Manœuvre de ce véhicule", choices=MANOEUVRES)
    number_of_vehicles = forms.TypedChoiceField(label="Nombre de véhicules", coerce=int,
                                                choices=[(n, str(n)) for n in range(1, 7)], initial=2)
    speed_limit = forms.ChoiceField(label="Limitation de vitesse", choices=SPEEDS, initial="30")
    road_type = forms.ChoiceField(label="Type de route", choices=_choices("road_type", [6, 3, 1, 2, 7]))
    first_road_class = forms.ChoiceField(label="Classe de la route", choices=_choices("first_road_class", [1, 2, 3, 4, 5, 6]),
                                         initial="6")
    urban_or_rural_area = forms.ChoiceField(label="Zone", choices=_choices("urban_or_rural_area", [1, 2]))
    junction_detail = forms.ChoiceField(label="Intersection", choices=_choices("junction_detail", [0, 13, 16, 17, 18, 19]))
    pedestrian_crossing = forms.ChoiceField(label="Passage piéton", choices=CROSSINGS)
    day_of_week = forms.ChoiceField(label="Jour", choices=DAYS)
    light_conditions = forms.ChoiceField(label="Luminosité", choices=_choices("light_conditions", [1, 4, 5, 6, 7]))
    weather_conditions = forms.ChoiceField(label="Météo", choices=_choices("weather_conditions", [1, 2, 3, 4, 5, 6, 7, 8]))
    road_surface_conditions = forms.ChoiceField(label="État de la chaussée",
                                                choices=_choices("road_surface_conditions", [1, 2, 3, 4, 5]))

    LAYOUT = (("Victime", ("type_usager", "age_of_casualty", "sex_of_casualty")),
              ("Véhicule impliqué", ("impl_vehicle", "impl_manoeuvre", "number_of_vehicles")),
              ("Route", ("speed_limit", "road_type", "first_road_class", "urban_or_rural_area", "junction_detail",
                         "pedestrian_crossing")),
              ("Moment et météo", ("day_of_week", "light_conditions", "weather_conditions", "road_surface_conditions")))

    def clean(self):
        data = super().clean()
        if data.get("impl_vehicle") == "AUCUN" and data.get("impl_manoeuvre") not in (None, "AUCUN_AUTRE_VEHICULE"):
            self.add_error("impl_manoeuvre", "Sans autre véhicule, choisissez « Aucun autre véhicule ».")
        if data.get("type_usager") == "PIETON" and data.get("impl_vehicle") == "AUCUN":
            self.add_error("impl_vehicle", "Un piéton blessé a toujours été heurté par un véhicule.")
        return data

    def groups(self):
        return _groups(self, self.LAYOUT)


@dataclass(frozen=True)
class VulnerableScore:
    score: float
    threshold: float
    grave: bool
    base_rate: float


def predict_vulnerable(data):
    import pandas as pd
    b = _load(AXE7_FILE)
    row = {c: float(b["medianes"][c] if data.get(c) in (None, "") else data[c]) for c in b["num"]}
    row.update({c: str(data[c]) for c in b["cat"]})
    score = float(b["modele"].predict_proba(pd.DataFrame([row], columns=b["num"] + b["cat"]))[0, 1])
    return VulnerableScore(score, b["seuil"], score >= b["seuil"], b["taux_reel"])


# ---------------------------------------------------------------- Axe 2
AXE2_FILE = "axe2_zones.csv"
CITIES = [("51.5074,-0.1278", "Londres (centre)"), ("52.4862,-1.8904", "Birmingham"), ("53.4808,-2.2426", "Manchester"),
          ("53.8008,-1.5491", "Leeds"), ("53.4084,-2.9916", "Liverpool"), ("52.9548,-1.1581", "Nottingham"),
          ("51.4545,-2.5879", "Bristol"), ("53.3811,-1.4701", "Sheffield"), ("55.8642,-4.2518", "Glasgow"),
          ("55.9533,-3.1883", "Édimbourg"), ("51.4816,-3.1791", "Cardiff"), ("54.9783,-1.6178", "Newcastle")]


class ZoneForm(forms.Form):
    city = forms.ChoiceField(label="Ville", required=False, choices=[("", "— ou saisir des coordonnées —")] + CITIES)
    latitude = forms.FloatField(label="Latitude", required=False, min_value=49.8, max_value=60.9)
    longitude = forms.FloatField(label="Longitude", required=False, min_value=-8.7, max_value=1.8)
    radius_km = forms.TypedChoiceField(label="Rayon", coerce=int, initial=3,
                                       choices=[(1, "1 km"), (3, "3 km"), (5, "5 km"), (10, "10 km")])

    def clean(self):
        data = super().clean()
        if data.get("city"):
            lat, lon = map(float, data["city"].split(","))
            data["latitude"], data["longitude"] = lat, lon
        elif data.get("latitude") is None or data.get("longitude") is None:
            raise forms.ValidationError("Choisissez une ville ou saisissez une latitude et une longitude.")
        return data


@dataclass(frozen=True)
class Zone:
    grid: str
    lat: float
    lon: float
    distance_km: float
    autorite: str
    n_coll: int
    n_ksi: int
    n_deces: int
    proba: float
    a_risque: bool
    niveau: str

    @property
    def percent(self):
        return round(100 * self.proba)


def _zone(r, distance):
    return Zone(r["grid_1km"], float(r["lat"]), float(r["lon"]), distance, r["autorite"], int(float(r["n_coll"])),
                int(float(r["n_ksi"])), int(float(r["n_deces"])), float(r["proba"]), r["a_risque"] == "1",
                r["niveau_2024"])


def _km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))


def zones_near(lat, lon, radius_km, limit=15):
    rows = _load(AXE2_FILE)
    found = []
    for r in rows:
        if abs(float(r["lat"]) - lat) > radius_km / 100 + 0.2:          # cheap pre-filter (1° lat ≈ 111 km)
            continue
        d = _km(lat, lon, float(r["lat"]), float(r["lon"]))
        if d <= radius_km:
            found.append(_zone(r, round(d, 1)))
    found.sort(key=lambda z: -z.proba)
    return found[:limit], len(found), sum(z.a_risque for z in found)


def top_zones(limit=10):
    rows = sorted(_load(AXE2_FILE), key=lambda r: -float(r["proba"]))[:limit]
    return [_zone(r, 0.0) for r in rows]


def zone_summary():
    rows = _load(AXE2_FILE)
    return {"n": len(rows), "a_risque": sum(r["a_risque"] == "1" for r in rows)}
