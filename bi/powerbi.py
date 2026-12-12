"""Power BI embedding helpers.

The report is published to the Power BI Service by the user; Django only needs the embed link:
  * "Publish to web"  -> https://app.powerbi.com/view?r=...                 (public, no sign-in)
  * "Embed report > Website or portal" -> https://app.powerbi.com/reportEmbed?reportId=...&autoAuth=true&ctid=...
                                                                          (secure, viewers sign in with their account)
The page list is read from the saved PBIP (report.json) so each Django page opens the matching report page.
"""
import json
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from django.conf import settings
from django.utils.text import slugify

ALLOWED_HOSTS = ("app.powerbi.com", "app.powerbigov.us", "app.powerbi.cn")


@dataclass(frozen=True)
class ReportPage:
    number: int
    slug: str
    title: str          # "L'enjeu"
    section: str        # Power BI page name, used as ?pageName=


@lru_cache(maxsize=1)
def report_pages():
    """Pages of the saved report, in display order."""
    path = settings.POWERBI_REPORT_JSON
    try:
        with open(path, encoding="utf-8") as f:
            sections = json.load(f)["sections"]
    except (OSError, ValueError, KeyError):
        return ()
    sections = sorted(sections, key=lambda s: s.get("ordinal") or 0)
    pages = []
    for i, s in enumerate(sections, start=1):
        title = s["displayName"].split("·", 1)[-1].strip()
        pages.append(ReportPage(i, slugify(title) or f"page-{i}", title, s["name"]))
    return tuple(pages)


def get_page(slug):
    return next((p for p in report_pages() if p.slug == slug), None)


def clean_embed_url(url):
    """Return the configured embed URL if it is an https Power BI link, else ''."""
    url = (url or "").strip()
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname not in ALLOWED_HOSTS:
        return ""
    if not (parts.path.startswith("/view") or parts.path.startswith("/reportEmbed")):
        return ""
    return url


def _section(page):
    return page if isinstance(page, str) else page.section


def service_url(page=None, base=None):
    """Direct link to the report in the Power BI Service (opens as a normal tab, no iframe sign-in).

    `base` is the embed link of the report (defaults to the Axe 1 report); `page` is a ReportPage or a
    Power BI page name.
    """
    base = clean_embed_url(settings.POWERBI_EMBED_URL if base is None else base)
    parts = urlsplit(base)
    if not base or not parts.path.startswith("/reportEmbed"):
        return base
    query = dict(parse_qsl(parts.query))
    report_id = query.get("reportId", "")
    if not report_id:
        return ""
    group = query.get("groupId", "me")
    path = f"/groups/{group}/reports/{report_id}"
    if page is not None:
        path += f"/{_section(page)}"
    extra = {"ctid": query["ctid"]} if query.get("ctid") else {}
    return urlunsplit(("https", parts.hostname, path, urlencode(extra), ""))


def embed_url(page=None, base=None, hide_tabs=True):
    """Embed link for the whole report, opened on `page` when given.

    hide_tabs: hide Power BI's own page tabs (when the Django menu lists the pages instead).
    """
    base = clean_embed_url(settings.POWERBI_EMBED_URL if base is None else base)
    if not base:
        return ""
    parts = urlsplit(base)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    if page is not None:
        query["pageName"] = _section(page)
    if hide_tabs and parts.path.startswith("/reportEmbed"):
        # page tabs are replaced by the Django menu; keep the filter pane available
        query.setdefault("navContentPaneEnabled", "false")
    return urlunsplit(parts._replace(query=urlencode(query)))
