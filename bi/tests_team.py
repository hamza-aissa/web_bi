from unittest import skipUnless

from django.conf import settings
from django.contrib.staticfiles import finders
from django.test import SimpleTestCase, override_settings
from django.urls import reverse

from . import axe6, team_models
from .axes import AXES

AXE6_URL = "https://app.powerbi.com/reportEmbed?reportId=r6&autoAuth=true&ctid=t"
AXE7_URL = "https://app.powerbi.com/reportEmbed?reportId=r7&autoAuth=true&ctid=t"


class TeamSiteTests(SimpleTestCase):
    def test_home_shows_objective_and_every_axis(self):
        r = self.client.get(reverse("bi:home"))
        self.assertContains(r, "15 %")
        for axis in AXES:
            self.assertContains(r, reverse("bi:axis", args=[axis.slug]))

    def test_every_axis_page_renders(self):
        for axis in AXES:
            with self.subTest(axis=axis.slug):
                r = self.client.get(reverse("bi:axis", args=[axis.slug]))
                self.assertEqual(r.status_code, 200)
                self.assertContains(r, axis.title.replace("'", "&#x27;"))

    def test_every_figure_exists(self):
        for axis in AXES:
            for section in axis.sections:
                for fig in section.figures:
                    with self.subTest(fig=fig.file):
                        self.assertIsNotNone(finders.find(f"bi/team/{fig.file}"), fig.file)

    def test_tables_are_rectangular(self):
        for axis in AXES:
            for section in axis.sections:
                for t in section.tables:
                    for row in t.rows:
                        self.assertEqual(len(row), len(t.headers), f"{axis.slug}: {t.caption}")

    def test_unknown_axis_404(self):
        self.assertEqual(self.client.get(reverse("bi:axis", args=["nope"])).status_code, 404)

    @override_settings(POWERBI_AXE7_URL=AXE7_URL)
    def test_axe7_report_keeps_power_bi_tabs(self):
        r = self.client.get(reverse("bi:axis_report", args=["usagers-vulnerables"]))
        self.assertContains(r, "reportId=r7")
        self.assertNotContains(r, "navContentPaneEnabled=false")
        self.assertContains(r, "https://app.powerbi.com/groups/me/reports/r7?ctid=t")

    @override_settings(POWERBI_AXE6_URL=AXE6_URL)
    def test_axe6_report_opens_requested_page(self):
        r = self.client.get(reverse("bi:axis_report_page", args=["profils-conducteurs", "p4_profils"]))
        self.assertContains(r, "pageName=p4_profils")
        self.assertContains(r, "navContentPaneEnabled=false")
        self.assertEqual(self.client.get(reverse("bi:axis_report_page",
                                                 args=["profils-conducteurs", "nope"])).status_code, 404)

    @override_settings(POWERBI_AXE7_URL="", POWERBI_AXE2_URL="")
    def test_report_404_when_not_configured(self):
        self.assertEqual(self.client.get(reverse("bi:axis_report", args=["usagers-vulnerables"])).status_code, 404)
        self.assertEqual(self.client.get(reverse("bi:axis_report", args=["zones-a-risque"])).status_code, 404)

    def test_axis1_report_link_goes_to_story(self):
        r = self.client.get(reverse("bi:axis_report", args=["gravite"]))
        self.assertEqual(r.status_code, 302)


@skipUnless(axe6.is_available(), f"Axe 6 model missing: {settings.AXE6_MODEL_PATH}")
class Axe6ModelTests(SimpleTestCase):
    def form_data(self, **changes):
        form = axe6.DriverCollisionForm()
        data = {name: form[name].value() for name in form.fields}
        data.update(changes)
        return {k: "" if v is None else str(v) for k, v in data.items()}

    def score(self, **changes):
        form = axe6.DriverCollisionForm(self.form_data(**changes))
        self.assertTrue(form.is_valid(), form.errors)
        return axe6.predict(form.cleaned_data)

    def test_score_between_0_and_1(self):
        r = self.score()
        self.assertTrue(0 < r.score < 1)
        self.assertEqual(r.grave, r.score >= r.threshold)
        self.assertEqual(r.threshold, 0.45)

    def test_motorbike_on_fast_rural_road_scores_higher(self):
        car = self.score()
        bike = self.score(vehicle_group="Moto >125cc", speed_limit="60", urban_or_rural_area="2", number_of_vehicles="1",
                          light_conditions="6", road_type="6")
        self.assertGreater(bike.score, car.score)

    def test_blank_numbers_use_median(self):
        r = self.score(age_of_driver="", age_of_vehicle="", engine_capacity_cc="")
        self.assertTrue(0 < r.score < 1)

    def test_page_get_and_post(self):
        url = reverse("bi:axis_prediction", args=["profils-conducteurs"])
        self.assertContains(self.client.get(url), "Calculer le score")
        r = self.client.post(url, self.form_data())
        self.assertContains(r, "score de gravité")
        self.assertRegex(r.content.decode(), r'class="proba">0\.\d\d<')

    def test_invalid_age_is_rejected(self):
        r = self.client.post(reverse("bi:axis_prediction", args=["profils-conducteurs"]), self.form_data(age_of_driver="5"))
        self.assertContains(r, "has-error")


class StepPagesTests(SimpleTestCase):
    def test_every_step_renders_and_links_to_prediction(self):
        for axis in AXES:
            for n, section in enumerate(axis.sections, start=1):
                with self.subTest(axis=axis.slug, step=n):
                    r = self.client.get(reverse("bi:axis_step", args=[axis.slug, n]))
                    self.assertEqual(r.status_code, 200)
                    self.assertContains(r, reverse("bi:axis_prediction", args=[axis.slug]))
            self.assertEqual(self.client.get(reverse("bi:axis_step", args=[axis.slug, 99])).status_code, 404)

    def test_menu_lists_steps_and_prediction(self):
        r = self.client.get(reverse("bi:axis", args=["conditions-infrastructure"]))
        self.assertContains(r, "Règles d&#x27;association")
        self.assertContains(r, "Prédiction (ML)")

    def test_axis1_prediction_link_goes_to_existing_page(self):
        r = self.client.get(reverse("bi:axis_prediction", args=["gravite"]))
        self.assertRedirects(r, reverse("bi:prediction"))


def _defaults(form):
    data = {}
    for name, field in form.fields.items():
        value = form[name].value()
        if value is None and getattr(field, "choices", None):
            value = field.choices[0][0]
        data[name] = "" if value is None else str(value)
    return data


@skipUnless(team_models.available(team_models.AXE4_FILE, team_models.AXE7_FILE, team_models.AXE2_FILE),
            "team models missing (run ml/train_team_models.py)")
class TeamPredictionTests(SimpleTestCase):
    def post(self, slug, form_class, **changes):
        data = {**_defaults(form_class()), **changes}
        return self.client.post(reverse("bi:axis_prediction", args=[slug]), data)

    def score(self, form_class, predict, **changes):
        form = form_class({**_defaults(form_class()), **changes})
        self.assertTrue(form.is_valid(), form.errors)
        return predict(form.cleaned_data).score

    def test_axe4_dark_fast_rural_road_scores_higher(self):
        f, p = team_models.ConditionsForm, team_models.predict_conditions
        city = self.score(f, p)
        rural = self.score(f, p, light_conditions="6", speed_limit="60", urban_or_rural_area="2")
        self.assertGreater(rural, city)

    def test_axe4_page(self):
        r = self.post("conditions-infrastructure", team_models.ConditionsForm, light_conditions="6")
        self.assertContains(r, "Nuit sans éclairage")
        self.assertRegex(r.content.decode(), r'class="proba">0\.\d\d<')

    def test_axe4_junction_consistency(self):
        r = self.post("conditions-infrastructure", team_models.ConditionsForm, junction_detail="0", junction_control="2")
        self.assertContains(r, "has-error")

    def test_axe7_motorcyclist_at_60_scores_higher_than_child_pedestrian_at_20(self):
        f, p = team_models.VulnerableForm, team_models.predict_vulnerable
        low = self.score(f, p, type_usager="PIETON", age_of_casualty="10", speed_limit="20")
        high = self.score(f, p, type_usager="MOTO_PLUS", age_of_casualty="45", speed_limit="60", urban_or_rural_area="2",
                          impl_vehicle="AUCUN", impl_manoeuvre="AUCUN_AUTRE_VEHICULE", number_of_vehicles="1")
        self.assertGreater(high, low)

    def test_axe7_page(self):
        r = self.post("usagers-vulnerables", team_models.VulnerableForm)
        self.assertRegex(r.content.decode(), r'class="proba">0\.\d\d<')

    def test_axe2_zones_around_london(self):
        r = self.client.get(reverse("bi:axis_prediction", args=["zones-a-risque"]),
                            {"city": "51.5074,-0.1278", "radius_km": "3"})
        self.assertContains(r, "prédites « à risque »")
        self.assertContains(r, "openstreetmap.org")
        zones, n, n_risk = team_models.zones_near(51.5074, -0.1278, 3)
        self.assertGreater(n_risk, 0)
        self.assertEqual(zones, sorted(zones, key=lambda z: -z.proba))

    def test_axe2_needs_a_place(self):
        r = self.client.get(reverse("bi:axis_prediction", args=["zones-a-risque"]), {"radius_km": "3"})
        self.assertContains(r, "Choisissez une ville")
