# web_bi: the Power BI report in Django

A Django site that shows the Power BI report `PowerBI_Gravite/Gravite_Collisions.pbip`
(Axe 1, collision severity). Each report page gets its own Django page
(`/rapport/lenjeu/`, ..., `/rapport/machine-learning/`). The page list is read from the saved
`report.json`, so the menu always matches the report.

## Run

```powershell
cd web_bi
.venv\Scripts\activate          # or: python -m venv .venv ; pip install -r requirements.txt
copy .env.example .env          # then fill in POWERBI_EMBED_URL
python manage.py runserver
```

Open http://127.0.0.1:8000/. Until `POWERBI_EMBED_URL` is set, the report pages redirect to
`/configuration/`, which explains how to get the link.

## Get the embed link

1. Power BI Desktop: **Home > Publish**, then choose a workspace (needs a Microsoft work or school account).
2. The report reads SQL Server on `localhost`. To refresh it in the service, install an
   **On-premises data gateway** and map it to `localhost / project_road_safety`.
3. Power BI Service: open the report, then **File > Embed report**:
   - **Website or portal**: secure link, so viewers sign in (recommended):
     `https://app.powerbi.com/reportEmbed?reportId=...&autoAuth=true&ctid=...`
   - **Publish to web**: public link with no sign-in, so the data becomes public:
     `https://app.powerbi.com/view?r=...`
4. Put the link in `.env` as `POWERBI_EMBED_URL=...` and restart the server.

The Python visuals on page 5 run in the Power BI Service and need a Pro or Premium licence.
Only `https://app.powerbi.com/view` and `/reportEmbed` links are accepted.

## Tests

```powershell
python manage.py test bi
```

## ML prediction page (`/prediction/`)

Fill in a collision's circumstances. The XGBoost model returns the probability that it is serious or
fatal, raises an alert above the threshold that catches 80 % of fatal collisions, and explains the result
with SHAP contributions (built into XGBoost).

- Model: `ml/artifacts/model.json`, with metrics, labels and threshold in `ml/artifacts/metadata.json`.
- Retrain after the warehouse is reloaded:
  1. Export `dbo.mart_ml_collision` with headers to `ml/data/mart_ml_collision.csv`
     (SSMS: run `SELECT * FROM dbo.mart_ml_collision`, then right-click > Save Results As, with column headers).
  2. `python ml/train_model.py`
  3. Restart the server.
- The model is not class-weighted, so its output is a real probability. Leakage columns
  (number of casualties, police attendance, location, date keys) are excluded, as in the notebook.
- This `.venv` uses the system Python packages (`include-system-site-packages = true` in
  `.venv/pyvenv.cfg`) for xgboost, numpy and pandas. On a fresh machine, run `pip install -r requirements.txt` instead.

## Team site: all the axes

The home page shows the project's global objective (−15 % serious and fatal collisions by end of 2028) and one page per axis:

Each axis is split like Axe 1: an overview (`/axe/<axis>/`), one page per result step (`/axe/<axis>/etape/<n>/`),
its Power BI report when there is one (`/axe/<axis>/power-bi/`) and a **Prédiction (ML)** page (`/axe/<axis>/prediction/`).

| URL | Axis | Content |
|---|---|---|
| `/axe/gravite/` | 1 · Gravité | Power BI story (5 pages, `/rapport/...`) and XGBoost prediction (`/prediction/`) |
| `/axe/zones-a-risque/` | 2 · Zones à risque | Risk index, hotspot clustering, predictive scoring, regression (notebook results) |
| `/axe/conditions-infrastructure/` | 4 · Conditions | Profiling, odds ratios, clustering, Apriori rules, classification (notebook results) |
| `/axe/profils-conducteurs/` | 6 · Conducteurs | Driver profiles, model comparison, threshold; Power BI report `RoadSafety` (6 pages); prediction with the Axe 6 model (`/axe/profils-conducteurs/prediction/`) |
| `/axe/usagers-vulnerables/` | 7 · Usagers vulnérables | Segmentation, risk scenarios, Apriori rules, classification; Power BI report `Axe7_Usagers_Vulnerables_final` |

- Texts, numbers and tables of each axis live in `bi/axes.py` (copied from the saved outputs of each teammate's notebook).
- Figures and the Axe 6 model are copied by `python tools/import_team_results.py`
  (into `bi/static/bi/team/` and `ml/team/axe6_modele_gravite.joblib`). Run it again after a teammate re-runs a notebook;
  if a notebook gains or loses cells, update the cell numbers at the top of the script.
- The teammates' Power BI links go in `.env`: `POWERBI_AXE2_URL`, `POWERBI_AXE4_URL`, `POWERBI_AXE6_URL` and `POWERBI_AXE7_URL`. Viewers must have access to each
  report in the Power BI Service (shared with them or published in a workspace they belong to).

### Prediction models of the other axes

- Axe 6 uses the teammate's saved model (`outputs_axe6/modele_gravite.joblib`, copied by `tools/import_team_results.py`).
- Axes 2, 4 and 7 did not save a model, so `python ml/train_team_models.py` retrains them from the DfT CSVs in each
  teammate's folder, with the preparation and settings of their notebook (about 40 s). It writes `ml/team/axe2_zones.csv`
  (every 1-km zone with its probability of being at risk next semester), `axe4_model.joblib`, `axe7_model.joblib` and
  `team_metrics.json`. Test AUC: Axe 2 0.850 (notebook 0.850), Axe 4 0.583 (0.584), Axe 7 0.672 (0.677; the web model
  keeps 16 form-friendly variables instead of 30).
