from django.urls import path

from . import views

app_name = "bi"

urlpatterns = [
    path("", views.home, name="home"),
    path("configuration/", views.setup, name="setup"),
    # Axe 1 (gravité): page-by-page Power BI story and XGBoost prediction
    path("prediction/", views.prediction, name="prediction"),
    path("rapport/<slug:slug>/", views.report_page, name="page"),
    # every axis: overview, result pages, Power BI report, prediction
    path("axe/<slug:slug>/", views.axis_page, name="axis"),
    path("axe/<slug:slug>/etape/<int:step>/", views.axis_step, name="axis_step"),
    path("axe/<slug:slug>/prediction/", views.axis_prediction, name="axis_prediction"),
    path("axe/<slug:slug>/power-bi/", views.axis_report, name="axis_report"),
    path("axe/<slug:slug>/power-bi/<str:page>/", views.axis_report, name="axis_report_page"),
]
