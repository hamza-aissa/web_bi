from django.conf import settings
from django.http import Http404
from django.shortcuts import redirect, render

from . import axe6, ml, powerbi, team_models
from .axes import AXES, GLOBAL_OBJECTIVE, get_axis
from .forms import CollisionForm


def _context(axis=None, **extra):
    """Common template context: the axes for the top menu, the current axis, the Axe 1 report pages."""
    return {"axes": AXES, "axis": axis, "pages": powerbi.report_pages(),
            "configured": bool(powerbi.embed_url()),
            "axis_has_report": bool(axis and powerbi.clean_embed_url(axis.report_url)), **extra}


def _axis_or_404(slug):
    axis = get_axis(slug)
    if axis is None:
        raise Http404("Axe inconnu")
    return axis


def home(request):
    """Project home: the global objective and one card per axis."""
    cards = [(a, bool(powerbi.clean_embed_url(a.report_url))) for a in AXES]
    return render(request, "bi/home.html", _context(objective=GLOBAL_OBJECTIVE, cards=cards))


def axis_page(request, slug):
    """Overview of one axis: objectives, key figures and the list of result pages."""
    axis = _axis_or_404(slug)
    extra = {}
    if axis.number == 1:
        extra["card"] = ml.model_card() if ml.is_available() else None
    return render(request, "bi/axis.html", _context(axis, **extra))


def axis_step(request, slug, step):
    """One result page of an axis (one section of the teammate's notebook)."""
    axis = _axis_or_404(slug)
    if not 1 <= step <= len(axis.sections):
        raise Http404("Étape inconnue")
    return render(request, "bi/axis_step.html", _context(
        axis, step=step, section=axis.sections[step - 1],
        previous=step - 1 if step > 1 else None, next=step + 1 if step < len(axis.sections) else None))


def axis_report(request, slug, page=None):
    """Teammate's Power BI report for an axis (Axe 1 has its own page-by-page story under /rapport/)."""
    axis = _axis_or_404(slug)
    if axis.number == 1:
        first = powerbi.report_pages()[0] if powerbi.report_pages() else None
        return redirect("bi:page", first.slug) if first else redirect("bi:setup")
    if not powerbi.clean_embed_url(axis.report_url):
        raise Http404("Pas de rapport Power BI pour cet axe")
    names = [name for name, _ in axis.report_pages]
    if page is not None and page not in names:
        raise Http404("Page inconnue")
    current = page or (names[0] if names else None)
    with_tabs = bool(axis.report_pages)          # our own tabs replace Power BI's when the page list is known
    return render(request, "bi/axis_report.html", _context(
        axis,
        current=current,
        iframe_src=powerbi.embed_url(current, base=axis.report_url, hide_tabs=with_tabs),
        service_url=powerbi.service_url(current, base=axis.report_url),
    ))


def report_page(request, slug):
    page = powerbi.get_page(slug)
    if page is None:
        raise Http404("Page inconnue")
    if not powerbi.embed_url():
        return redirect("bi:setup")
    pages = powerbi.report_pages()
    i = pages.index(page)
    return render(request, "bi/report.html", _context(
        get_axis("gravite"),
        page=page,
        iframe_src=powerbi.embed_url(page),
        service_url=powerbi.service_url(page),
        previous=pages[i - 1] if i > 0 else None,
        next=pages[i + 1] if i + 1 < len(pages) else None,
    ))


def prediction(request):
    """Axe 1 ML page: score one collision with the trained XGBoost model and explain the result."""
    axis = get_axis("gravite")
    if not ml.is_available():
        return render(request, "bi/prediction.html", _context(axis, ml_page=True, unavailable=True))
    form = CollisionForm(request.POST or None)
    result = ml.predict(form.cleaned_data) if request.method == "POST" and form.is_valid() else None
    return render(request, "bi/prediction.html", _context(
        axis, ml_page=True, form=form, result=result, card=ml.model_card()))


def axis_prediction(request, slug):
    """Prédiction (ML) page of an axis."""
    axis = _axis_or_404(slug)
    if axis.number == 1:
        return redirect("bi:prediction")
    view = {2: _zone_prediction, 3: _demand_prediction, 4: _conditions_prediction, 6: _driver_prediction, 7: _vulnerable_prediction}
    return view[axis.number](request, axis)


def _demand_prediction(request, axis):
    """Show the author's saved forecast; no model is trained during a request."""
    from .axe3 import forecast_tables
    return render(request, "bi/axe3_prediction.html", _context(
        axis, ml_page=True, tables=forecast_tables()))


def _driver_prediction(request, axis):
    """Axe 6: severity score of a collision from the driver profile (teammate's saved model)."""
    if not axe6.is_available():
        return render(request, "bi/axe6_prediction.html", _context(axis, ml_page=True, unavailable=True))
    form = axe6.DriverCollisionForm(request.POST or None)
    result = axe6.predict(form.cleaned_data) if request.method == "POST" and form.is_valid() else None
    return render(request, "bi/axe6_prediction.html", _context(axis, ml_page=True, form=form, result=result))


def _score_page(request, axis, file, form_class, predict, template):
    if not team_models.available(file):
        return render(request, template, _context(axis, ml_page=True, unavailable=True))
    form = form_class(request.POST or None)
    result = predict(form.cleaned_data) if request.method == "POST" and form.is_valid() else None
    return render(request, template, _context(axis, ml_page=True, form=form, result=result,
                                              metrics=team_models.team_metrics(f"axe{axis.number}")))


def _conditions_prediction(request, axis):
    """Axe 4: is a collision likely to be serious, given the conditions and the infrastructure?"""
    return _score_page(request, axis, team_models.AXE4_FILE, team_models.ConditionsForm,
                       team_models.predict_conditions, "bi/axe4_prediction.html")


def _vulnerable_prediction(request, axis):
    """Axe 7: will a vulnerable road user be seriously injured or killed?"""
    return _score_page(request, axis, team_models.AXE7_FILE, team_models.VulnerableForm,
                       team_models.predict_vulnerable, "bi/axe7_prediction.html")


def _zone_prediction(request, axis):
    """Axe 2: which 1-km zones around a place will be at risk next semester?"""
    template = "bi/axe2_prediction.html"
    if not team_models.available(team_models.AXE2_FILE):
        return render(request, template, _context(axis, ml_page=True, unavailable=True))
    form = team_models.ZoneForm(request.GET or None)
    result = None
    if request.GET and form.is_valid():
        d = form.cleaned_data
        zones, n, n_risk = team_models.zones_near(d["latitude"], d["longitude"], d["radius_km"])
        result = {"zones": zones, "n": n, "n_risk": n_risk, "lat": d["latitude"], "lon": d["longitude"],
                  "radius": d["radius_km"]}
    return render(request, template, _context(
        axis, ml_page=True, form=form, result=result, top=team_models.top_zones(),
        summary=team_models.zone_summary(), metrics=team_models.team_metrics("axe2")))


def setup(request):
    """Shown until POWERBI_EMBED_URL is set: how to publish the report and get the link."""
    return render(request, "bi/setup.html", _context(
        get_axis("gravite"),
        pbip_path=settings.POWERBI_PBIP_PATH,
        raw_url=settings.POWERBI_EMBED_URL,
        url_rejected=bool(settings.POWERBI_EMBED_URL) and not powerbi.embed_url(),
    ))
