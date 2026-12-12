from unittest import skipUnless

from django.test import SimpleTestCase
from django.urls import reverse

from . import ml
from .forms import INITIAL, CollisionForm


def post_data(**changes):
    data = {k: str(v) for k, v in INITIAL.items()}
    data.update({"age_vehicule_moyen": "", "age_conducteur_min": "", "age_conducteur_max": "", "age_victime_moyen": ""})
    data.update({k: str(v) for k, v in changes.items()})
    return data


@skipUnless(ml.is_available(), "model artifacts or xgboost missing (run ml/train_model.py)")
class SeverityModelTests(SimpleTestCase):
    def predict(self, **changes):
        form = CollisionForm(post_data(**changes))
        self.assertTrue(form.is_valid(), form.errors)
        return ml.predict(form.cleaned_data)

    def test_probability_and_explanation(self):
        r = self.predict()
        self.assertGreater(r.probability, 0)
        self.assertLess(r.probability, 1)
        self.assertEqual(r.alert, r.probability >= r.threshold)
        self.assertTrue(r.raising or r.lowering)

    def test_risky_collision_scores_higher_than_typical(self):
        typical = self.predict()
        risky = self.predict(speed_limit=60, urban_rural_code=2, heure_key=2, light_conditions_code=6,
                             number_of_vehicles=1, nb_voitures=0, nb_motos=1, nb_seniors_victimes=1,
                             age_victime_moyen=75)
        self.assertGreater(risky.probability, typical.probability)
        self.assertTrue(risky.alert)

    def test_derived_flags(self):
        form = CollisionForm(post_data(heure_key=23, jour_semaine=7))
        self.assertTrue(form.is_valid(), form.errors)
        row = dict(zip([f["name"] for f in ml.metadata()["features"]], ml.feature_vector(form.cleaned_data)))
        self.assertEqual(row["est_nuit"], 1)
        self.assertEqual(row["est_weekend"], 1)
        self.assertEqual(row["est_heure_pointe"], 0)

    def test_blank_ages_use_median(self):
        form = CollisionForm(post_data())
        form.is_valid()
        row = dict(zip([f["name"] for f in ml.metadata()["features"]], ml.feature_vector(form.cleaned_data)))
        self.assertEqual(row["age_victime_moyen"], ml.metadata()["defaults"]["age_victime_moyen"])

    def test_vehicle_breakdown_cannot_exceed_total(self):
        form = CollisionForm(post_data(number_of_vehicles=1, nb_voitures=1, nb_motos=1))
        self.assertFalse(form.is_valid())

    def test_page_get_and_post(self):
        self.assertContains(self.client.get(reverse("bi:prediction")), "Estimer le risque")
        r = self.client.post(reverse("bi:prediction"), post_data(speed_limit=60, urban_rural_code=2))
        self.assertContains(r, "de probabilité d")
        self.assertContains(r, "Ce qui fait monter le risque")
        self.assertNotRegex(r.content.decode(), r"width: \d+,\d+%")   # CSS values must not be localized
