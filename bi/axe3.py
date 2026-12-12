"""Axis 3 presentation, using only saved results from the author's notebook."""
import json
from pathlib import Path

RESULTS = json.loads((Path(__file__).parent / "data" / "axe3_results.json").read_text(encoding="utf-8"))


def saved_table(key, caption, headers, *, best_model=None, drop_index=False, note=""):
    from .axes import Table

    rows = tuple(tuple(row[1:] if drop_index else row) for row in RESULTS["tables"][key])
    best = next((i for i, row in enumerate(rows) if row[0] == best_model), -1)
    return Table(caption, headers, rows, best=best, note=note)


def forecast_tables():
    return (
        saved_table("forecast_24h", "Prévisions enregistrées — 1er janvier 2026",
                    ("Date et heure", "Collisions attendues", "Demande classée"),
                    note="High = demande élevée ; Normal = demande normale. La classe est produite indépendamment "
                         "par Random Forest : elle peut différer du seuil appliqué au volume prévu."),
        saved_table("shifts", "Répartition indicative par créneau de six heures",
                    ("Créneau", "Collisions attendues", "Heures à demande élevée", "Part de demande (%)", "Priorité"),
                    best_model="12:00–18:00",
                    note="Reinforced = priorité renforcée. Les parts répartissent une capacité flexible ; "
                         "elles ne représentent pas des effectifs de secours."),
    )


def build_axis():
    # Imported here so axes.py can register this definition after declaring the shared types.
    from .axes import Axis, Figure, Section

    def figures(*items):
        return tuple(Figure(f"axe3/{name}.png", caption) for name, caption in items)

    forecast_headers = ("Modèle", "MAE (collisions/h)", "RMSE (collisions/h)", "R²")
    risk_headers = ("Modèle", "Accuracy", "Précision", "Rappel", "F1", "ROC-AUC")
    return Axis(
        number=3, slug="demande-ressources", short="Demande et ressources",
        title="Prévoir la demande et planifier les ressources",
        question="Quand anticiper une forte demande et comment répartir les ressources dans la journée ?",
        objectifs=(
            "Prévoir le nombre de collisions enregistrées pour chacune des 24 heures du lendemain.",
            "Identifier les créneaux horaires à forte demande à partir du calendrier et des volumes passés.",
            "Proposer une répartition temporelle indicative de capacité par créneau de six heures.",
        ),
        methods="Analyse temporelle · ACP · K-Means, CAH, GMM, DBSCAN · Apriori · classification et régression · "
                "prévision horaire par Gradient Boosting · détection de demande élevée par Random Forest",
        kpis=(("513 801", "collisions agrégées sur 43 824 heures entre 2021 et 2025"),
              ("3,012", "collisions/heure d'erreur absolue moyenne sur le test de prévision"),
              ("0,787", "R² du Gradient Boosting sur le test chronologique"),
              ("86,2 %", "des heures à forte demande détectées sur le test"),
              ("0,740", "F1 de Random Forest pour les heures à forte demande")),
        sections=(
            Section("Exploration", "Comprendre les collisions et leur rythme temporel",
                    ("Le notebook part de 9 116 625 collisions et conserve 9 116 617 lignes après retrait de huit dates "
                     "invalides. Il explore les années, les mois, les jours, les heures et les contextes routiers.",
                     "Les comparaisons pré-COVID (2015–2019) et post-COVID (2021 et après) excluent 2020. "
                     "Les volumes observés décrivent des collisions corporelles enregistrées par la police, "
                     "et non toutes les collisions ni toutes les interventions."),
                    figures=figures(("tendance", "Évolution annuelle des collisions enregistrées"),
                                    ("heures", "Distribution des collisions selon l'heure"))),
            Section("ACP et profils", "ACP et clustering : des profils exploratoires",
                    ("L'ACP est ajustée sur 100 000 collisions après imputation et standardisation. Sept composantes "
                     "conservent 83,36 % de la variance de neuf variables numériques.",
                     "Les quatre méthodes de clustering utilisent le même échantillon de 2 500 collisions. "
                     "Les blocs numériques et catégoriels sont pondérés ; la gravité sert uniquement à décrire "
                     "les groupes après leur formation. K-Means et Ward retiennent deux groupes ; GMM en retient "
                     "huit selon le BIC. Les silhouettes faibles indiquent des groupes qui se chevauchent.",
                     "Aucun réglage DBSCAN testé ne satisfait les critères retenus. Le résultat affiché est un "
                     "diagnostic : un groupe et 21 observations considérées comme bruit."),
                    tables=(saved_table("pca", "Variance expliquée par l'ACP",
                                        ("Composante (indice à partir de 0)", "Variance (%)", "Variance cumulée (%)")),
                            saved_table("clusters", "Comparaison sur les mêmes 2 500 collisions",
                                        ("Méthode", "Groupes", "Couverture (%)", "Bruit (%)", "Silhouette",
                                         "Davies–Bouldin", "Statut"),
                                        note="NaN : score non défini pour un seul groupe. Les partitions sont exploratoires.")),
                    figures=figures(("acp", "Variance cumulée et seuil de conservation de 80 %"),
                                    ("kmeans", "Choix du nombre de groupes K-Means"),
                                    ("cah", "Dendrogramme et sélection des groupes Ward"),
                                    ("gmm", "Sélection GMM par le BIC et silhouette"),
                                    ("dbscan_distances", "Distances aux voisins pour DBSCAN"),
                                    ("dbscan", "Partition de diagnostic DBSCAN"),
                                    ("clusters", "Projection ACP des quatre partitions"))),
            Section("Associations", "Apriori : associations entre conditions et gravité",
                    ("Apriori utilise 20 000 collisions et recherche des règles à deux items, avec support minimal "
                     "de 1 %, confiance minimale de 30 % et lift minimal de 1,05.",
                     "La règle retenue associe l'obscurité sans éclairage à une collision grave ou mortelle : "
                     "confiance 32,8 %, lift 1,658. Il s'agit d'une association descriptive, sans preuve de causalité ; "
                     "sa stabilité temporelle reste à vérifier."),
                    tables=(saved_table("apriori", "Règle associée aux collisions graves ou mortelles",
                                        ("Condition", "Conséquence", "Support", "Confiance", "Lift"), drop_index=True,
                                        note="light_conditions=6.0 : obscurité sans éclairage ; "
                                             "Fatal_or_serious : collision grave ou mortelle."),)),
            Section("Gravité", "Classification : estimer la gravité d'une collision déjà survenue",
                    ("Les modèles sont entraînés sur 20 000 collisions tirées de l'historique jusqu'en 2023. "
                     "Les seuils et le modèle sont choisis sur les 100 927 collisions de 2024, puis évalués sur "
                     "les 101 525 collisions de 2025. L'imputation et la standardisation sont apprises sur l'entraînement.",
                     "Random Forest est sélectionné en validation. Sur le test, son F1 est de 0,4231, sa précision "
                     "de 30,29 % et son rappel de 70,16 %. Le gain est modeste face à la référence qui signale "
                     "toutes les collisions (F1 de 0,4158). KNN, CART et Bagging signalent tous les cas aux seuils retenus.",
                     "Cette expérience concerne une collision déjà survenue : le nombre de véhicules impliqués "
                     "est une entrée. Elle ne mesure pas la probabilité d'avoir un accident pendant un trajet."),
                    tables=(saved_table("classification_validation", "Sélection sur la validation 2024",
                                        ("Modèle", "Seuil", "F1"), drop_index=True, best_model="Random Forest"),
                            saved_table("classification_test", "Comparaison sur le même test 2025",
                                        ("Modèle", "Accuracy", "Précision", "Rappel", "F1", "AP", "ROC-AUC"),
                                        best_model="Random Forest", note="Le modèle mis en évidence est celui retenu en validation.")),
                    figures=figures(("classification", "Matrice de confusion et F1 des classifieurs sur le test 2025"))),
            Section("Victimes", "Régression : estimer le nombre de victimes par collision",
                    ("Les régressions utilisent les mêmes périodes que la classification. La cible est le nombre "
                     "de victimes, entier et supérieur ou égal à un. Les sorties décimales représentent un nombre "
                     "attendu ; les prédictions sont bornées à une victime.",
                     "Elastic Net est sélectionné sur le RMSE de validation. Sur le test, son RMSE est de 0,7993 "
                     "et son R² de 0,0421 : le gain sur la moyenne historique est d'environ 2,5 % en RMSE. "
                     "La médiane reste meilleure en MAE. Pour les collisions à trois victimes ou plus, "
                     "le biais de −2,14 victimes montre une sous-estimation des bilans élevés."),
                    tables=(saved_table("regression_validation", "Sélection sur la validation 2024",
                                        ("Modèle", "RMSE"), best_model="Elastic Net"),
                            saved_table("regression_test", "Comparaison sur le même test 2025",
                                        ("Modèle", "MAE", "RMSE", "R²", "Biais (≥ 3 victimes)"), best_model="Elastic Net")),
                    figures=figures(("regression", "Comparaison des erreurs de régression sur le test 2025"))),
            Section("Prévision horaire", "Prévoir les volumes horaires de collisions",
                    ("L'unité d'analyse devient une heure calendaire à l'échelle de la Grande-Bretagne : "
                     "513 801 collisions sont agrégées sur 43 824 heures de 2021 à 2025. Les heures sans collision "
                     "sont complétées par zéro sous l'hypothèse d'une couverture continue du fichier.",
                     "Les entrées sont le calendrier, les volumes à la même heure la veille et la semaine précédente, "
                     "et une moyenne sur 168 heures décalée de 24 heures. Aucune circonstance de collision future "
                     "n'est utilisée. La validation va du 4 juillet 2024 au 2 avril 2025 ; le test du 3 avril au "
                     "31 décembre 2025. L'entraînement commence le 8 janvier 2021 à 23 h, après constitution de l'historique.",
                     "Gradient Boosting est retenu au meilleur RMSE de validation, puis réentraîné avant le test. "
                     "Son RMSE de test de 4,158 réduit l'erreur d'environ 29,6 % par rapport à la référence saisonnière "
                     "(5,903). Le test simule une prévision renouvelée chaque jour avec l'historique disponible, "
                     "et non une prévision unique de plusieurs mois."),
                    tables=(saved_table("forecast_validation", "Comparaison en validation", forecast_headers,
                                        best_model="Gradient Boosting"),
                            saved_table("forecast_test", "Évaluation chronologique finale", forecast_headers,
                                        best_model="Gradient Boosting")),
                    figures=figures(("demande", "Série hebdomadaire issue de l'agrégation horaire"),
                                    ("prevision_test", "Prévisions quotidiennes et observations de la dernière semaine du test"))),
            Section("Forte demande", "Identifier les heures à forte demande",
                    ("Une heure est classée à demande élevée à partir de 17 collisions : ce seuil est le 75e "
                     "percentile de l'entraînement arrondi à l'entier supérieur. Il reste fixe pour la validation, "
                     "le test et la prévision. C'est un seuil statistique de démonstration, sans statut officiel.",
                     "Random Forest est sélectionné sur le F1 de validation. Sur le test, il obtient un F1 de 0,740, "
                     "un rappel de 86,2 %, une précision de 64,8 % et une AUC de 0,930. La classe concerne le volume "
                     "national de collisions ; elle ne représente ni la gravité ni un risque individuel."),
                    tables=(saved_table("risk_validation", "Comparaison des classifieurs en validation", risk_headers,
                                        best_model="Random Forest"),
                            saved_table("risk_test", "Détection de forte demande sur le test final", risk_headers,
                                        best_model="Random Forest")),
                    figures=figures(("demande_confusion", "Matrice de confusion des heures à forte demande sur le test"))),
            Section("Ressources", "Planifier une capacité flexible selon la demande prévue",
                    ("Après l'évaluation, les modèles sont réentraînés sur tout l'historique et produisent "
                     "la prévision du 1er janvier 2026 : 228,7 collisions attendues. C'est l'exemple enregistré "
                     "dans le notebook, à la suite du 31 décembre 2025 ; il ne s'agit pas d'une prévision en temps réel.",
                     "Le créneau 12 h–18 h concentre 43,05 % de la demande prévue, avec deux heures classées élevées. "
                     "La répartition est indicative : les effectifs réels dépendent des durées d'intervention, "
                     "de la géographie, des capacités locales et d'un minimum permanent de service. "
                     "Les volumes nationaux ne permettent pas de choisir l'implantation des équipes."),
                    tables=(forecast_tables()[1],),
                    figures=figures(("ressources", "Demande attendue par créneau de six heures — 1er janvier 2026"))),
        ),
        source=RESULTS["source"], tags=("Prévision", "Classification", "Planification"),
    )
