from django import forms

from . import ml

GROUPS = [
    ("Route", ["speed_limit", "urban_rural_code", "road_type_code", "junction_detail_code", "first_road_class_code"]),
    ("Moment & météo", ["heure_key", "jour_semaine", "mois", "light_conditions_code", "weather_conditions_code",
                        "road_surface_conditions_code"]),
    ("Véhicules", ["number_of_vehicles", "nb_voitures", "nb_motos", "nb_velos", "nb_poids_lourds", "nb_bus",
                   "age_vehicule_moyen"]),
    ("Conducteurs", ["nb_jeunes_conducteurs", "nb_conducteurs_seniors", "age_conducteur_min", "age_conducteur_max"]),
    ("Usagers vulnérables", ["nb_pietons", "nb_enfants_victimes", "nb_seniors_victimes", "age_victime_moyen"]),
]
COUNTS = {"number_of_vehicles": (1, 30), "nb_voitures": (0, 30), "nb_motos": (0, 30), "nb_velos": (0, 30),
          "nb_poids_lourds": (0, 30), "nb_bus": (0, 30), "nb_jeunes_conducteurs": (0, 30),
          "nb_conducteurs_seniors": (0, 30), "nb_pietons": (0, 30), "nb_enfants_victimes": (0, 30),
          "nb_seniors_victimes": (0, 30)}
AGES = {"age_vehicule_moyen": (0, 90), "age_conducteur_min": (1, 99), "age_conducteur_max": (1, 99),
        "age_victime_moyen": (0, 99)}
OPTIONAL = set(AGES)
HELP = {"age_vehicule_moyen": "Vide = valeur médiane", "age_conducteur_min": "Vide = valeur médiane",
        "age_conducteur_max": "Vide = valeur médiane", "age_victime_moyen": "Vide = valeur médiane",
        "nb_jeunes_conducteurs": "Conducteurs de moins de 25 ans"}
# Typical collision used as the starting point (most frequent values in the data)
INITIAL = {"speed_limit": 30, "urban_rural_code": 1, "road_type_code": 6, "junction_detail_code": 0,
           "first_road_class_code": 3, "heure_key": 17, "jour_semaine": 5, "mois": 6, "light_conditions_code": 1,
           "weather_conditions_code": 1, "road_surface_conditions_code": 1, "number_of_vehicles": 2,
           "nb_voitures": 2, "nb_motos": 0, "nb_velos": 0, "nb_poids_lourds": 0, "nb_bus": 0,
           "nb_jeunes_conducteurs": 0, "nb_conducteurs_seniors": 0, "nb_pietons": 0, "nb_enfants_victimes": 0,
           "nb_seniors_victimes": 0}


class CollisionForm(forms.Form):
    """Circumstances of one collision; fields and labels come from the model metadata."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("initial", INITIAL)
        super().__init__(*args, **kwargs)
        meta = ml.metadata()
        labels = {f["name"]: f["label"] for f in meta["features"]}
        labels["heure_key"] = "Heure (0 - 23)"
        for _, names in GROUPS:
            for name in names:
                label = labels.get(name, name)
                if name in meta["choices"]:
                    field = forms.TypedChoiceField(label=label, coerce=int,
                                                   choices=[(v, lab) for v, lab in meta["choices"][name]])
                elif name == "heure_key":
                    field = forms.IntegerField(label=label, min_value=0, max_value=23)
                elif name in COUNTS:
                    lo, hi = COUNTS[name]
                    field = forms.IntegerField(label=label, min_value=lo, max_value=hi)
                else:
                    lo, hi = AGES[name]
                    field = forms.FloatField(label=label, min_value=lo, max_value=hi, required=name not in OPTIONAL)
                field.help_text = HELP.get(name, "")
                self.fields[name] = field

    def groups(self):
        return [(title, [self[name] for name in names]) for title, names in GROUPS]

    def clean(self):
        data = super().clean()
        n = data.get("number_of_vehicles")
        typed = ["nb_voitures", "nb_motos", "nb_velos", "nb_poids_lourds", "nb_bus"]
        if n is not None and all(data.get(k) is not None for k in typed) and sum(data[k] for k in typed) > n:
            raise forms.ValidationError("Le détail des véhicules dépasse le nombre total de véhicules.")
        drivers = [data.get("nb_jeunes_conducteurs"), data.get("nb_conducteurs_seniors")]
        if n is not None and None not in drivers and sum(drivers) > n:
            raise forms.ValidationError("Il y a plus de conducteurs jeunes ou seniors que de véhicules.")
        lo, hi = data.get("age_conducteur_min"), data.get("age_conducteur_max")
        if lo is not None and hi is not None and lo > hi:
            self.add_error("age_conducteur_max", "Doit être supérieur ou égal à l'âge du plus jeune conducteur.")
        return data
