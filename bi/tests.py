from django.test import SimpleTestCase, override_settings
from django.urls import reverse

from . import powerbi

SECURE = "https://app.powerbi.com/reportEmbed?reportId=abc&autoAuth=true&ctid=xyz"


class PowerBITests(SimpleTestCase):
    def setUp(self):
        powerbi.report_pages.cache_clear()

    def test_pages_read_from_pbip(self):
        pages = powerbi.report_pages()
        self.assertEqual(len(pages), 5)
        self.assertEqual(pages[0].title, "L'enjeu")
        self.assertEqual(pages[-1].slug, "machine-learning")

    @override_settings(POWERBI_EMBED_URL=SECURE)
    def test_embed_url_opens_requested_page(self):
        page = powerbi.report_pages()[1]
        url = powerbi.embed_url(page)
        self.assertIn("reportId=abc", url)
        self.assertIn(f"pageName={page.section}", url)
        self.assertIn("navContentPaneEnabled=false", url)

    @override_settings(POWERBI_EMBED_URL=SECURE)
    def test_service_url_opens_page_in_power_bi(self):
        page = powerbi.report_pages()[4]
        self.assertEqual(powerbi.service_url(page),
                         f"https://app.powerbi.com/groups/me/reports/abc/{page.section}?ctid=xyz")

    @override_settings(POWERBI_EMBED_URL="https://evil.example.com/reportEmbed?x=1")
    def test_non_powerbi_url_is_rejected(self):
        self.assertEqual(powerbi.embed_url(), "")

    @override_settings(POWERBI_EMBED_URL="")
    def test_report_page_redirects_to_setup_when_not_configured(self):
        r = self.client.get(reverse("bi:page", args=["lenjeu"]))
        self.assertRedirects(r, reverse("bi:setup"))

    @override_settings(POWERBI_EMBED_URL=SECURE)
    def test_report_page_renders_iframe(self):
        r = self.client.get(reverse("bi:page", args=["machine-learning"]))
        self.assertContains(r, "<iframe")
        self.assertContains(r, "reportId=abc")

    @override_settings(POWERBI_EMBED_URL=SECURE)
    def test_sign_in_popup_is_not_cut_off(self):
        r = self.client.get(reverse("bi:page", args=["lenjeu"]))
        self.assertEqual(r.headers["Cross-Origin-Opener-Policy"], "same-origin-allow-popups")

    @override_settings(POWERBI_EMBED_URL=SECURE)
    def test_report_page_has_tabs_for_every_page(self):
        r = self.client.get(reverse("bi:page", args=["lenjeu"]))
        self.assertContains(r, "Route &amp; vitesse")
        self.assertContains(r, reverse("bi:page", args=["machine-learning"]))

    def test_unknown_page_404(self):
        self.assertEqual(self.client.get(reverse("bi:page", args=["nope"])).status_code, 404)
