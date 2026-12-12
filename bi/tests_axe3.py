from django.test import SimpleTestCase
from django.urls import reverse

from .axe3 import RESULTS, forecast_tables
from .axes import AXE3


class Axe3ResultsTests(SimpleTestCase):
    def test_saved_forecast_keeps_all_hours_and_independent_risk_labels(self):
        rows = forecast_tables()[0].rows
        self.assertEqual(len(rows), 24)
        self.assertEqual([row[0] for row in rows],
                         [f"2026-01-01 {hour:02d}:00:00" for hour in range(24)])
        self.assertEqual(rows[13][1:], ("14.71", "High"))
        self.assertEqual(rows[17][1:], ("18.03", "Normal"))

    def test_forecast_page_is_explicitly_historical(self):
        response = self.client.get(reverse("bi:axis_prediction", args=[AXE3.slug]))
        self.assertContains(response, "1er janvier 2026")
        self.assertContains(response, "228,7")
        self.assertContains(response, "ne constituent pas une prévision actualisée")
        self.assertNotContains(response, "<form")
        self.assertContains(response, "2026-01-01 23:00:00")

    def test_results_show_test_scores_and_validation_selected_models(self):
        response = self.client.get(reverse("bi:axis_step", args=[AXE3.slug, 6]))
        self.assertContains(response, "4.158")
        self.assertContains(response, "5.903")
        classification = AXE3.sections[3].tables[1]
        self.assertEqual(classification.rows[classification.best][0], "Random Forest")
        self.assertEqual(RESULTS["tables"]["risk_test"][0][4], "0.74")

    def test_forecast_table_dimensions_and_shift_totals(self):
        for table in forecast_tables():
            for row in table.rows:
                self.assertEqual(len(row), len(table.headers))
        shifts = forecast_tables()[1].rows
        self.assertAlmostEqual(sum(float(row[3]) for row in shifts), 100, places=2)
        self.assertEqual(sum(int(row[2]) for row in shifts), 2)
