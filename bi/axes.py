"""The project's axes and the team's results shown on the site.

Each axis was worked on in its own notebook; the numbers below are copied from the saved outputs of
those notebooks (and, for Axe 6, from outputs_axe6/*.csv). The figures are extracted by
tools/import_team_results.py into bi/static/bi/team/<axe>/.

Sources:
  Axe 1  PowerBI_Gravite/ + web_bi/ml/train_model.py
  Axe 2  Projet AI/Projet AI/zones_risque_modeles_separes (6).ipynb
  Axe 4  AI Project/AI Project/road_safety_axe4_complet3emee.ipynb
  Axe 6  Machine learning Project/Machine learning Project/ (Axe6_Partie2_Modelisation.ipynb, outputs_axe6/)
  Axe 7  Axe7 Ala/Axe7 Ala/Axe7_Usagers_Vulnerables_Road_safety_v10 (2).ipynb
"""
from dataclasses import dataclass, field

from django.conf import settings

GLOBAL_OBJECTIVE = (
    "Réduire de 15 % les collisions graves et mortelles en Grande-Bretagne d'ici fin 2028, grâce à des modèles "
    "de Machine Learning appliqués aux données STATS19, avec un rappel d'au moins 80 % sur les collisions mortelles."
)


@dataclass(frozen=True)
class Figure:
    file: str           # path under static/bi/team/
    caption: str


@dataclass(frozen=True)
class Table:
    caption: str
    headers: tuple
    rows: tuple
    best: int = -1      # index of the row to highlight (the retained model), -1 for none
    note: str = ""


@dataclass(frozen=True)
class Section:
    short: str          # label in the axis menu
    title: str
    text: tuple = ()
    tables: tuple = ()
    figures: tuple = ()


@dataclass(frozen=True)
class Axis:
    number: int
    slug: str
    title: str
    question: str
    objectifs: tuple
    methods: str
    kpis: tuple = ()                    # (value, label)
    sections: tuple = ()
    source: str = ""
    report_setting: str = ""            # settings name holding the embed link of the axis' Power BI report
    report_title: str = ""
    report_pages: tuple = ()            # (Power BI page name, title); empty = keep Power BI's own tabs
    has_prediction: bool = True
    tags: tuple = field(default=())
    short: str = ""                     # label in the top menu

    @property
    def report_url(self):
        return getattr(settings, self.report_setting, "") if self.report_setting else ""


AXE1 = Axis(
    number=1, slug="gravite", short="Gravité",
    title="Anticiper la gravité des collisions",
    question="Quelles circonstances font basculer une collision de « légère » à « grave ou mortelle » ?",
    objectifs=(
        "Classifier chaque collision : grave ou mortelle (Fatal + Serious) contre légère (Slight).",
        "Profiler les circonstances associées aux collisions graves (route, vitesse, lumière, usagers, véhicules).",
        "Atteindre un rappel d'au moins 80 % sur les collisions mortelles.",
    ),
    methods="Profiling · KNN, SVM, CART, régression logistique, gradient boosting, Random Forest, XGBoost · "
            "seuil pour 80 % de rappel sur les mortelles · K-Means, DBSCAN, CAH · rapport Power BI en 5 pages",
    kpis=(
        ("24,8 %", "des 100 924 collisions sont graves ou mortelles (1,49 % mortelles)"),
        ("0,749", "ROC-AUC de XGBoost, le meilleur modèle"),
        ("79,4 %", "des collisions mortelles détectées au seuil ajusté (objectif 80 %)"),
        ("30,2 %", "des collisions seulement sont alertées pour y parvenir"),
        ("6", "profils de collisions (K-Means), confirmés par la CAH (ARI 0,89)"),
    ),
    sections=(
        Section(
            "Profiling", "Profiling : quelles circonstances rendent une collision grave ?",
            ("Taux de collisions graves ou mortelles selon chaque circonstance (taux moyen 24,8 %). La vitesse autorisée, "
             "la nuit sans éclairage, la zone rurale et la présence d'un motard ou d'un piéton sont les signaux les plus forts. "
             "Les poids lourds et bus ont le taux de mortalité le plus élevé (3,5 %).",),
            tables=(Table(
                "Gravité selon les usagers impliqués",
                ("Profil", "Collisions", "% graves ou mortelles", "% mortelles"),
                (("Motard impliqué", "16 736", "34,1", "2,07"),
                 ("Piéton impliqué", "18 458", "31,8", "2,22"),
                 ("Conducteur senior (70+)", "10 427", "30,0", "2,55"),
                 ("Poids lourd ou bus impliqué", "7 116", "26,3", "3,46"),
                 ("Cycliste impliqué", "15 042", "25,6", "0,57"),
                 ("Jeune conducteur (< 25 ans)", "25 746", "25,6", "1,37"),
                 ("Enfant victime (< 16 ans)", "10 160", "25,0", "0,83"),
                 ("Voiture seule (aucun usager vulnérable)", "52 899", "19,4", "1,30"))),
                Table(
                "Gravité selon la limitation de vitesse et la zone",
                ("Circonstance", "Collisions", "% graves ou mortelles", "% mortelles"),
                (("60 mph", "12 709", "34,5", "3,69"),
                 ("50 mph", "4 678", "27,9", "2,91"),
                 ("30 mph", "50 257", "23,1", "0,85"),
                 ("20 mph", "18 881", "20,9", "0,56"),
                 ("Nuit sans éclairage", "5 695", "34,6", "4,58"),
                 ("Zone rurale", "33 620", "29,6", "2,82"),
                 ("Zone urbaine", "67 301", "22,5", "0,82")))),
            figures=(Figure("axe1/usagers.png", "Taux de gravité selon les usagers impliqués"),
                     Figure("axe1/vitesse.png", "Taux de gravité par limitation de vitesse"),
                     Figure("axe1/luminosite.png", "Taux de gravité par luminosité"),
                     Figure("axe1/temporel.png", "Profil temporel (heure et jour)")),
        ),
        Section(
            "KNN, SVM, CART", "Premiers modèles : KNN, SVM et CART",
            ("Classification Fatal/Serious contre Slight sur 55 variables, avec un train équilibré (Slight sous-échantillonné) "
             "et un test équilibré de 10 028 collisions dont 300 mortelles. Les hyperparamètres (k, noyau, profondeur) sont "
             "choisis en validation, le test ne sert qu'à la fin. Le SVM à noyau RBF détecte 88 % des collisions mortelles.",),
            tables=(Table(
                "Résultats sur le test équilibré",
                ("Modèle", "Réglage retenu", "Accuracy (train)", "Accuracy (test)", "Rappel graves", "Rappel mortelles"),
                (("SVM (noyau RBF)", "C = 1", "–", "0,660", "–", "0,883"),
                 ("SVM (linéaire)", "C = 1", "0,655", "0,648", "0,68", "0,843"),
                 ("KNN", "k = 51", "0,654", "0,637", "0,61", "0,713"),
                 ("CART", "max_depth = 12", "0,723", "0,633", "0,68", "0,787")),
                best=0, note="L'arbre CART complet atteint 0,813 sur le train mais 0,614 sur le test : sur-apprentissage, "
                             "d'où l'élagage à max_depth = 12."),),
            figures=(Figure("axe1/cart_arbre.png", "Les 3 premiers niveaux de l'arbre CART"),),
        ),
        Section(
            "Modèles finaux et seuil", "Modèles finaux et seuil pour 80 % de rappel sur les mortelles",
            ("Classification binaire grave contre légère sur le test réel (25 % de graves). XGBoost et le gradient boosting "
             "sont les meilleurs (ROC-AUC 0,75). Au seuil 0,5, ils détectent déjà 86 à 88 % des collisions mortelles mais "
             "alertent sur 42 % des collisions ; en remontant le seuil jusqu'au quantile à 20 % des probabilités des "
             "mortelles, XGBoost garde 79,4 % de rappel sur les mortelles en n'alertant que sur 30 % des collisions.",),
            tables=(Table(
                "Résultats sur le test",
                ("Modèle", "Seuil", "ROC-AUC", "PR-AUC", "Rappel graves", "Précision graves", "Rappel mortelles",
                 "% de collisions alertées"),
                (("XGBoost (seuil ajusté)", "0,565", "0,749", "0,509", "0,559", "0,459", "0,794", "30,2"),
                 ("Random Forest (seuil ajusté)", "0,524", "0,735", "0,487", "0,574", "0,435", "0,791", "32,8"),
                 ("XGBoost", "0,5", "0,749", "0,509", "0,687", "0,410", "0,864", "41,6"),
                 ("Gradient boosting", "0,5", "0,747", "0,509", "0,697", "0,404", "0,884", "42,9"),
                 ("Random Forest", "0,5", "0,735", "0,487", "0,646", "0,406", "0,864", "39,6"),
                 ("Régression logistique", "0,5", "0,728", "0,473", "0,683", "0,393", "0,844", "43,2"),
                 ("Classe majoritaire", "0,5", "0,500", "0,248", "0", "0", "0", "0")),
                best=0, note="Le modèle de la page Prédiction (ML) est un XGBoost réentraîné sur le mart du data warehouse, "
                             "avec le même objectif de 80 % de rappel sur les mortelles."),),
            figures=(Figure("axe1/comparaison_modeles.png", "Courbes ROC et précision-rappel des modèles"),),
        ),
        Section(
            "Clustering K-Means", "Profils de collisions : K-Means",
            ("K-Means sur 16 variables standardisées (vitesse, véhicules, moment, usagers, âges), K = 6 (silhouette 0,231). "
             "La gravité n'a pas servi à former les groupes. Le profil « voitures sans usager vulnérable » rassemble 38,5 % des "
             "collisions avec seulement 17,3 % de graves ; les profils motards, nuit et seniors dépassent 30 %.",),
            tables=(Table(
                "Les 6 profils K-Means",
                ("Profil", "Collisions", "% des collisions", "% graves ou mortelles", "% mortelles"),
                (("Motards", "13 695", "13,6", "33,0", "1,88"),
                 ("Piétons en ville", "15 960", "15,8", "30,3", "1,75"),
                 ("Conducteurs seniors", "9 428", "9,3", "30,1", "2,67"),
                 ("Nuit et obscurité", "10 263", "10,2", "30,0", "2,81"),
                 ("Cyclistes en ville", "12 719", "12,6", "24,1", "0,41"),
                 ("Voitures, aucun usager vulnérable", "38 859", "38,5", "17,3", "0,96"))),),
            figures=(Figure("axe1/kmeans_centres.png", "Centres des clusters (variables standardisées)"),
                     Figure("axe1/kmeans_clusters.png", "Les clusters dans l'espace de l'ACP")),
        ),
        Section(
            "DBSCAN et CAH", "DBSCAN et CAH : confirmer les profils",
            ("DBSCAN (eps = 2,88, min_samples = 32) ne fixe pas K : il trouve un grand groupe dense (76 %), des niches et 2 % de "
             "bruit. Ces collisions atypiques sont nettement plus graves (40 % de graves, 7,5 % de mortelles). "
             "La CAH (Ward, 7 groupes) retrouve presque exactement les profils de K-Means (ARI 0,89), ce qui confirme leur solidité.",),
            tables=(Table(
                "Comparaison des trois méthodes",
                ("Méthode", "Groupes", "Bruit", "Accord avec K-Means (ARI)", "Point fort"),
                (("K-Means", "6", "0 %", "1", "Profils lisibles, stables (ARI 0,72 entre deux initialisations)"),
                 ("CAH (Ward)", "7", "0 %", "0,893", "Confirme les profils de K-Means"),
                 ("DBSCAN", "13", "2,0 %", "0,217", "Isole les collisions atypiques : 40 % graves, 7,5 % mortelles"))),),
            figures=(Figure("axe1/dbscan.png", "DBSCAN : clusters et bruit"),
                     Figure("axe1/dendrogramme.png", "Dendrogramme de la CAH (30 derniers groupes)"),
                     Figure("axe1/cah_profils.png", "Gravité par cluster CAH")),
        ),
    ),
    source="road_safety_axe1.ipynb · PowerBI_Gravite/Gravite_Collisions.pbip · web_bi/ml/train_model.py",
    report_setting="POWERBI_EMBED_URL", report_title="Gravite_Collisions",
    has_prediction=True, tags=("Power BI", "XGBoost", "Prédiction"),
)

AXE2 = Axis(
    number=2, slug="zones-a-risque", short="Zones à risque",
    title="Identifier les zones à risque",
    question="Où concentrer les contrôles, les aménagements et les budgets routiers ?",
    objectifs=(
        "Clustering spatial des hotspots (DBSCAN, K-Means, CAH) sur des cellules de 1 km.",
        "Scoring des zones par niveau de risque, observé (2024) puis prédit pour le semestre suivant.",
        "Régression du nombre de collisions attendu par zone.",
    ),
    methods="K-Means, CAH, DBSCAN · KNN, SVM, CART, Random Forest, XGBoost (classification et régression)",
    kpis=(
        ("32 715", "cellules de 1 km avec au moins une collision"),
        ("5,1 %", "des zones (niveau Critique) concentrent 32,3 % des collisions"),
        ("289", "points noirs détectés par DBSCAN"),
        ("0,850", "ROC-AUC du scoring prédictif (XGBoost)"),
        ("0,727", "R² de la régression du nombre de collisions (XGBoost)"),
    ),
    sections=(
        Section(
            "Indice de risque", "Indice de risque observé (2024)",
            ("Chaque collision reçoit un poids selon sa gravité (légère 1, grave 3, mortelle 5) ; l'indice d'une zone "
             "est la somme de ces poids. Seuils : Moyen ≥ 3, Élevé ≥ 7, Critique ≥ 16.",
             "Les 18 % de zones classées Élevé ou Critique regroupent 57 % des collisions et 50 % des décès : "
             "c'est là que les contrôles et les budgets ont le plus d'effet."),
            tables=(Table(
                "Répartition des 32 715 zones par niveau de risque",
                ("Niveau", "Zones", "% des zones", "% des collisions", "% des collisions graves", "% des décès",
                 "% du risque total"),
                (("Critique", "1 662", "5,1", "32,3", "28,8", "16,7", "30,9"),
                 ("Élevé", "4 208", "12,9", "25,1", "28,8", "33,6", "26,5"),
                 ("Moyen", "12 352", "37,8", "25,1", "42,4", "49,6", "31,2"),
                 ("Faible", "14 493", "44,3", "17,4", "0,0", "0,0", "11,4"))),),
            figures=(Figure("axe2/carte_niveaux_risque.png", "Niveau de risque des cellules de 1 km, zoom sur Londres"),
                     Figure("axe2/concentration.png", "Courbe de concentration : part du risque couverte par les zones les plus risquées")),
        ),
        Section(
            "Typologie des zones", "Typologie des zones (clustering)",
            ("Les 5 149 cellules ayant au moins 5 collisions sont décrites par 7 variables (volume, taux de graves, "
             "part d'usagers vulnérables, de nuit, d'urbain, d'intersections, vitesse moyenne). K-Means (k = 5, méthode du "
             "coude) donne les profils les plus nets : Routes rapides rurales, Zones urbaines graves (44 % de graves), "
             "Hotspots de fréquence, Zones urbaines peu dangereuses et Zones nocturnes.",),
            tables=(Table(
                "Comparaison des trois méthodes",
                ("Méthode", "Groupes", "% bruit", "Silhouette", "Davies-Bouldin", "Calinski-Harabasz"),
                (("K-Means", "5", "0", "0,189", "1,528", "1 269"),
                 ("CAH (Ward)", "5", "0", "0,140", "1,839", "974"),
                 ("DBSCAN", "1", "8,4", "–", "–", "–")),
                best=0),),
            figures=(Figure("axe2/profils_kmeans.png", "Profil des 5 groupes K-Means (écart à la moyenne)"),),
        ),
        Section(
            "Points noirs", "Points noirs : clustering spatial des hotspots",
            ("Les 5 870 cellules Critique ou Élevé sont regroupées selon leur position. DBSCAN (eps = 1,5 km, "
             "min_samples = 3) relie les cellules dangereuses qui se touchent : 289 points noirs, 22,5 % de cellules isolées. "
             "Le premier, au centre de Londres, couvre 1 057 cellules, 20 370 collisions et 110 décès.",
             "K-Means et la CAH découpent les mêmes zones en 10 secteurs d'intervention (accord ARI = 0,77)."),
            tables=(Table(
                "Comparaison des trois modèles",
                ("Modèle", "Groupes", "% non affecté", "Taille médiane (cellules)", "Silhouette"),
                (("DBSCAN", "289", "22,5", "5", "0,278"),
                 ("K-Means", "10", "0", "390", "0,500"),
                 ("CAH (Ward)", "10", "0", "384", "0,468"))),),
            figures=(Figure("axe2/points_noirs.png", "Points noirs DBSCAN : les 10 premiers en couleur"),),
        ),
        Section(
            "Scoring prédictif", "Scoring prédictif : quelles zones seront à risque au semestre suivant ?",
            ("Validation temporelle sans fuite : chaque zone est décrite au 1er semestre (16 variables) et la cible est "
             "« zone à risque au 2e semestre » (indice ≥ 4, 23 % des 21 735 zones). Le seuil de décision est réglé pour "
             "chaque modèle ; la référence « toujours non » a une accuracy de 77,0 %.",),
            tables=(Table(
                "Résultats sur le test (5 434 zones)",
                ("Modèle", "Échantillonnage", "Accuracy", "Rappel", "Précision", "F1", "ROC-AUC", "PR-AUC"),
                (("XGBoost", "Over aléatoire", "83,0", "60,0", "63,8", "61,8", "85,0", "70,5"),
                 ("Random Forest", "Aucun", "82,5", "63,1", "61,7", "62,4", "84,7", "70,4"),
                 ("KNN", "Aucun", "81,0", "64,5", "57,8", "61,0", "83,5", "68,9"),
                 ("CART", "Aucun", "82,4", "58,8", "62,7", "60,6", "84,2", "67,7"),
                 ("SVM", "Aucun", "81,7", "63,9", "59,6", "61,7", "79,1", "67,3")),
                best=0, note="Valeurs en %. Modèle retenu : meilleure PR-AUC."),),
            figures=(Figure("axe2/comparaison_scoring.png", "Accuracy de chaque modèle, seuil 0,5 et seuil réglé"),),
        ),
        Section(
            "Régression", "Régression du nombre de collisions par zone",
            ("Combien de collisions attendre dans chaque zone au semestre suivant ? Tous les modèles battent la référence "
             "« même nombre qu'au semestre précédent » ; XGBoost a le meilleur R² et prédit 70 % des zones à une collision près.",),
            tables=(Table(
                "Résultats sur le test (5 434 zones)",
                ("Modèle", "MAE", "RMSE", "R²", "% à ±1 collision", "% à ±2 collisions"),
                (("XGBoost", "1,065", "1,854", "0,727", "69,8", "86,0"),
                 ("Random Forest", "1,073", "1,863", "0,724", "69,4", "85,9"),
                 ("SVM", "1,064", "2,003", "0,681", "69,1", "85,9"),
                 ("CART", "1,102", "1,929", "0,704", "69,4", "85,2"),
                 ("KNN", "1,113", "1,931", "0,704", "68,3", "85,6"),
                 ("Référence S2 = S1", "1,339", "1,969", "0,692", "67,8", "81,3"),
                 ("Référence moyenne", "1,956", "3,547", "0,000", "33,3", "86,2")),
                best=0),),
            figures=(Figure("axe2/comparaison_regression.png", "Comparaison des modèles de régression"),),
        ),
    ),
    source="Projet AI/zones_risque_modeles_separes (6).ipynb",
    report_setting="POWERBI_AXE2_URL", report_title="Projet-ai",
    tags=("Power BI", "Clustering", "Prédiction"),
)

AXE4 = Axis(
    number=4, slug="conditions-infrastructure", short="Conditions",
    title="Mesurer l'effet des conditions et de l'infrastructure",
    question="Comment la météo, la lumière, l'état de la route, la vitesse et les intersections influencent-ils la gravité ?",
    objectifs=(
        "Classification de la gravité à partir des conditions et de l'infrastructure.",
        "Règles d'association entre conditions et gravité (ex. nuit non éclairée + route rapide).",
        "Quantifier l'effet de chaque condition (risque relatif, odds ratios ajustés).",
    ),
    methods="Profiling, ACP, K-means programmé à la main, DBSCAN, CAH · Apriori · régression logistique · 6 classifieurs",
    kpis=(
        ("24,8 %", "des collisions sont graves ou mortelles (taux de base)"),
        ("× 1,42", "risque de collision grave de nuit sans éclairage"),
        ("34,5 %", "de collisions graves à 60 mph, contre 23,1 % à 30 mph"),
        ("× 5,2", "lift « mortelle » : nuit sans éclairage + 2x2 voies + rural"),
        ("0,584", "AUC du meilleur classifieur (conditions seules)"),
    ),
    sections=(
        Section(
            "Profiling", "Profiling : taux de gravité par condition",
            ("La vitesse autorisée et l'éclairage sont les conditions qui séparent le plus les taux de gravité : "
             "à 60 mph, plus d'une collision sur trois est grave et 3,7 % sont mortelles.",),
            tables=(Table(
                "Gravité selon la limitation de vitesse",
                ("Limite", "Collisions", "% graves", "% mortelles", "Odds ratio grave (réf. 30 mph)"),
                (("20 mph", "18 881", "20,9", "0,56", "0,87"),
                 ("30 mph", "50 257", "23,1", "0,85", "1,00"),
                 ("40 mph", "8 949", "26,6", "1,85", "1,29"),
                 ("50 mph", "4 678", "27,9", "2,91", "1,35"),
                 ("60 mph", "12 709", "34,5", "3,69", "1,69"),
                 ("70 mph", "5 450", "26,0", "3,61", "1,32"))),
                Table(
                "Gravité selon la luminosité",
                ("Luminosité", "Collisions", "% graves", "% mortelles"),
                (("Nuit, sans éclairage", "5 695", "34,6", "4,58"),
                 ("Nuit, éclairage éteint", "756", "32,5", "1,72"),
                 ("Nuit, éclairage allumé", "21 240", "25,9", "1,48"),
                 ("Jour", "71 548", "23,8", "1,25")))),
            figures=(Figure("axe4/vitesse.png", "Taux de gravité par limitation de vitesse"),
                     Figure("axe4/luminosite.png", "Taux de gravité par luminosité")),
        ),
        Section(
            "Effet des conditions", "Effet de chaque condition",
            ("Risque relatif brut, puis odds ratio ajusté par une régression logistique multivariée estimée à la main "
             "(Newton-Raphson, vérifiée contre scikit-learn). La vitesse élevée (≥ 50 mph), la zone rurale et l'obscurité "
             "restent significatives une fois les autres conditions prises en compte.",),
            tables=(Table(
                "Effet sur le risque de collision grave",
                ("Condition", "Risque relatif brut", "Odds ratio ajusté"),
                (("Vitesse élevée (≥ 50 mph)", "1,35", "1,31"),
                 ("Zone rurale", "1,32", "1,25"),
                 ("Obscurité", "1,15", "1,21"),
                 ("Vent fort", "1,17", "1,15"),
                 ("Passage piéton", "0,89", "1,09"),
                 ("Nuit sans éclairage", "1,42", "1,08"))),),
            figures=(Figure("axe4/odds_ratios.png", "Risque relatif brut et odds ratios ajustés (IC 95 %)"),
                     Figure("axe4/paliers_vitesse.png", "Effet de la limitation de vitesse, palier par palier")),
        ),
        Section(
            "Groupes de conditions", "Groupes de conditions (clustering)",
            ("K-means programmé à la main sur les deux premières composantes de l'ACP (K = 4, méthode du coude). "
             "Les deux groupes « routes rapides rurales » ont un taux de mortalité 4 à 5 fois plus élevé que le groupe urbain.",),
            tables=(Table(
                "Les 4 groupes K-means",
                ("Groupe", "Collisions", "Conditions dominantes", "% graves", "% mortelles"),
                (("K1", "60 018 (59,5 %)", "Urbain, 28 mph, rien de particulier", "22,4", "0,79"),
                 ("K2", "15 729 (15,6 %)", "Pluie, chaussée mouillée, nuit, passages piétons", "24,4", "1,13"),
                 ("K3", "7 202 (7,1 %)", "Rural, ≥ 50 mph, chaussée mouillée, nuit sans éclairage", "31,3", "4,01"),
                 ("K4", "17 975 (17,8 %)", "Rural, ≥ 50 mph, temps sec", "30,8", "3,14"))),
                Table(
                "Comparaison des trois méthodes",
                ("Méthode", "Groupes", "Silhouette", "Davies-Bouldin", "Écart de taux grave (points)"),
                (("K-means", "4", "0,549", "0,708", "8,9"),
                 ("CAH (Ward)", "4", "0,555", "0,687", "8,9"),
                 ("DBSCAN", "2 (98 % dans un groupe)", "0,476", "1,225", "0,0")))),
            figures=(Figure("axe4/groupes_kmeans.png", "Pourcentage de collisions avec chaque condition, par groupe"),),
        ),
        Section(
            "Règles d'association", "Règles d'association (Apriori)",
            ("Une collision = une transaction. Les règles les plus fortes vers « mortelle » combinent toutes la nuit sans "
             "éclairage avec une route rapide : elles multiplient par 4 à 5 le taux de base de 1,49 %.",),
            tables=(Table(
                "Règles vers une collision MORTELLE (taux de base 1,49 %)",
                ("Règle", "Collisions", "Confiance", "Lift"),
                (("Nuit sans éclairage + 2x2 voies + rural", "943", "7,7 %", "5,20"),
                 ("Nuit sans éclairage + 2x2 voies + vitesse élevée", "1 012", "7,7 %", "5,18"),
                 ("Nuit sans éclairage + 2x2 voies", "1 123", "7,3 %", "4,91"),
                 ("Nuit sans éclairage + route principale + vitesse élevée", "2 563", "6,9 %", "4,64"),
                 ("Nuit sans éclairage + route principale + rural", "2 766", "6,6 %", "4,45"),
                 ("Nuit sans éclairage + vitesse élevée", "4 537", "5,2 %", "3,51"))),
                Table(
                "Règles vers une collision GRAVE (taux de base 24,8 %)",
                ("Règle", "Collisions", "Confiance", "Lift"),
                (("Nuit sans éclairage", "6 451", "34,4 %", "1,38"),
                 ("Carrefour + vitesse élevée", "5 635", "32,7 %", "1,32"),
                 ("Obscurité + rural", "9 335", "31,5 %", "1,27"),
                 ("Obscurité + vent fort", "1 071", "31,3 %", "1,26"),
                 ("Vitesse élevée", "22 837", "31,1 %", "1,25"),
                 ("Carrefour + route principale + rural", "4 758", "30,8 %", "1,24")))),
            figures=(Figure("axe4/regles_apriori.png", "Les 10 meilleures règles comparées au taux de base"),),
        ),
        Section(
            "Classification", "Classification supervisée",
            ("Données équilibrées par undersampling (50 % de graves), 18 variables de conditions et d'infrastructure, "
             "test sur 15 041 collisions. Les six modèles plafonnent autour de 0,58 d'AUC : les conditions seules "
             "repèrent des contextes à risque mais ne suffisent pas à prédire la gravité d'une collision donnée "
             "(il manque les usagers et les véhicules, voir Axes 1 et 7).",),
            tables=(Table(
                "Résultats sur le test équilibré",
                ("Modèle", "Accuracy", "Rappel graves", "Précision graves", "F1 graves", "AUC"),
                (("Random Forest", "0,562", "0,453", "0,579", "0,509", "0,584"),
                 ("Gradient boosting", "0,561", "0,451", "0,578", "0,507", "0,584"),
                 ("KNN", "0,559", "0,490", "0,569", "0,526", "0,581"),
                 ("SVM", "0,558", "0,506", "0,564", "0,534", "0,575"),
                 ("CART", "0,558", "0,521", "0,563", "0,541", "0,573"),
                 ("Naive Bayes", "0,554", "0,429", "0,571", "0,490", "0,570")),
                best=0, note="« Gradient boosting » : HistGradientBoostingClassifier, utilisé à la place de XGBoost "
                             "(non installé lors de l'exécution du notebook)."),),
            figures=(Figure("axe4/comparaison_modeles.png", "Comparaison des 6 modèles"),),
        ),
    ),
    source="AI Project/road_safety_axe4_complet3emee.ipynb",
    report_setting="POWERBI_AXE4_URL", report_title="Axe4_Conditions_Infrastructure",
    tags=("Power BI", "Apriori", "Prédiction"),
)

AXE6 = Axis(
    number=6, slug="profils-conducteurs", short="Conducteurs",
    title="Comprendre les profils de conducteurs",
    question="Quels profils de conducteurs sont associés aux collisions graves ?",
    objectifs=(
        "Clustering des conducteurs en profils (âge, sexe, véhicule, distance au domicile, niveau de vie, contexte).",
        "Comparer la gravité des collisions entre profils.",
        "Modèle supervisé de gravité par profil de conducteur, avec choix du seuil de décision.",
    ),
    methods="K-means (K = 3) · KNN, SVM, CART, Random Forest, XGBoost en validation croisée · gradient boosting réglé",
    kpis=(
        ("3", "profils de conducteurs (stabilité ARI 0,988)"),
        ("26,9 %", "de collisions graves pour le profil « Longue distance », contre 24,1 % pour les jeunes urbains"),
        ("0,667", "ROC-AUC du modèle final sur le test"),
        ("75,5 %", "des collisions graves détectées au seuil 0,45"),
    ),
    sections=(
        Section(
            "Profils", "Les profils de conducteurs",
            ("K-means sur les 151 441 conducteurs identifiés (K = 3, silhouette 0,197, Davies-Bouldin 1,668). "
             "Les profils « Longue distance » et « Seniors » ont les taux de collisions graves les plus élevés.",),
            tables=(Table(
                "Description des profils",
                ("Profil", "Conducteurs", "Âge médian", "% femmes", "Limite moyenne (mph)", "% urbain", "% nuit",
                 "% collisions graves"),
                (("Jeunes urbains", "69 787", "30", "29,1", "33,8", "74,8", "11,9", "24,1"),
                 ("Longue distance", "38 549", "39", "24,8", "45,6", "40,0", "9,8", "26,9"),
                 ("Seniors", "43 105", "59", "35,7", "36,5", "62,2", "5,1", "26,8"),
                 ("Non identifié", "32 073", "–", "–", "–", "–", "–", "15,5"))),),
            figures=(Figure("axe6/02_signature_clusters.png", "Signature des profils"),
                     Figure("axe6/03_gravite_par_cluster.png", "Taux de collisions graves par profil")),
        ),
        Section(
            "Comparaison des modèles", "Comparaison des modèles (validation croisée)",
            ("Cinq modèles comparés en validation croisée sur « grave contre légère ». Random Forest et XGBoost sont en tête ; "
             "le modèle final est un gradient boosting réglé, avec pondération des classes.",),
            tables=(Table(
                "Validation croisée, grave contre légère",
                ("Modèle", "Balanced accuracy", "F1 macro", "Rappel graves", "ROC-AUC", "Average precision"),
                (("Random Forest", "0,602", "0,583", "0,503", "0,653 ± 0,014", "0,370"),
                 ("XGBoost", "0,600", "0,569", "0,552", "0,648 ± 0,009", "0,365"),
                 ("SVM", "0,593", "0,565", "0,536", "0,632 ± 0,014", "0,342"),
                 ("CART", "0,589", "0,557", "0,546", "0,620 ± 0,005", "0,334"),
                 ("KNN", "0,502", "0,438", "0,007", "0,600 ± 0,007", "0,311"),
                 ("Classe majoritaire", "0,500", "0,432", "0,000", "0,500", "0,241")),
                best=0),),
            figures=(Figure("axe6/10_comparaison_modeles.png", "Comparaison des modèles"),
                     Figure("axe6/11_courbes_roc.png", "Courbes ROC")),
        ),
        Section(
            "Modèle final et seuil", "Modèle final et choix du seuil",
            ("Sur le test : ROC-AUC 0,667, PR-AUC 0,387 (référence 0,236 = taux de graves). Le seuil 0,45 privilégie le "
             "rappel : 3 collisions graves sur 4 sont détectées. Variable la plus importante : le nombre de véhicules, "
             "puis le type de véhicule et le type de route.",),
            tables=(Table(
                "Effet du seuil sur le test",
                ("Seuil", "Précision", "Rappel", "F1", "Balanced accuracy"),
                (("0,35", "0,264", "0,935", "0,411", "0,557"),
                 ("0,40", "0,281", "0,859", "0,423", "0,584"),
                 ("0,45", "0,305", "0,749", "0,433", "0,607"),
                 ("0,50", "0,336", "0,606", "0,432", "0,615"),
                 ("0,55", "0,366", "0,458", "0,407", "0,605")),
                best=2, note="Seuil retenu : 0,45."),),
            figures=(Figure("axe6/06_choix_seuil.png", "Précision, rappel et F1 selon le seuil"),
                     Figure("axe6/08_importance_variables.png", "Importance des variables (baisse de ROC-AUC par permutation)")),
        ),
    ),
    source="Machine learning Project/Axe6_Partie2_Modelisation.ipynb et outputs_axe6/",
    report_setting="POWERBI_AXE6_URL", report_title="RoadSafety",
    report_pages=(("p1_vue", "Vue d'ensemble"), ("p2_conditions", "Conditions de circulation"),
                  ("p3_geo", "Géographie"), ("p4_profils", "Profils de conducteurs"),
                  ("p5_clustering", "Validation du clustering"), ("p6_modele", "Modèle de gravité")),
    has_prediction=True, tags=("Power BI", "Clustering", "Prédiction"),
)

AXE7 = Axis(
    number=7, slug="usagers-vulnerables", short="Usagers vulnérables",
    title="Protéger les usagers vulnérables",
    question="Comment réduire les blessures graves et les décès chez les piétons, cyclistes, motards et usagers de trottinette ?",
    objectifs=(
        "Segmentation des victimes vulnérables selon le type d'usager, l'âge, le sexe, le type de route, la vitesse, "
        "la luminosité et la manœuvre du véhicule impliqué.",
        "Règles d'association : combinaisons de circonstances liées aux blessures graves ou mortelles.",
        "Classification : prédire si une victime vulnérable sera gravement blessée ou tuée.",
    ),
    methods="ACP, K-means programmé à la main, DBSCAN, CAH · Apriori · KNN, SVM, CART, Naive Bayes, Random Forest, XGBoost",
    kpis=(
        ("50 781", "victimes vulnérables en 2024 (piétons, cyclistes, motards, trottinettes)"),
        ("30,4 %", "sont gravement blessées ou tuées"),
        ("× 1,82", "risque pour un motard sur route à 50 mph ou plus"),
        ("0,679", "AUC du meilleur modèle (XGBoost)"),
    ),
    sections=(
        Section(
            "Segmentation", "Segmentation des victimes",
            ("K-means programmé à la main sur la projection ACP des 7 variables de l'axe (K = 3). La gravité n'a pas servi à "
             "former les groupes : elle les décrit. Le groupe des usagers sur routes rapides, plus âgés et souvent motards, "
             "a un taux de blessés graves de 45,5 %, contre 25 à 28 % pour les deux groupes urbains.",),
            tables=(Table(
                "Les 3 groupes K-means (train)",
                ("Groupe", "Victimes", "Âge moyen", "Vitesse moy. (mph)", "% femmes", "% urbain", "Usagers dominants",
                 "% graves ou mortels"),
                (("Piétonnes urbaines", "10 234", "38,5", "26,8", "94,9", "90,2", "72 % piétons", "28,4"),
                 ("Routes rapides", "8 331", "51,5", "45,0", "6,6", "43,9", "51 % motards", "45,5"),
                 ("Jeunes hommes urbains", "22 061", "28,3", "27,0", "0,2", "90,6", "35 % motards, 34 % cyclistes", "25,5"))),
                Table(
                "Comparaison des trois méthodes (même échantillon de 3 000 victimes)",
                ("Méthode", "Groupes", "Silhouette", "R²", "Écart de taux grave (points)"),
                (("K-means", "3", "0,506", "0,674", "21,7"),
                 ("CAH (Ward)", "3", "0,457", "0,647", "14,5"),
                 ("DBSCAN", "5 (97 % dans un groupe)", "0,193", "0,028", "–")),
                best=0)),
            figures=(Figure("axe7/profils_kmeans.png", "Analyse descriptive des groupes K-means"),
                     Figure("axe7/trois_methodes.png", "Les trois partitions côte à côte")),
        ),
        Section(
            "Scénarios et règles", "Scénarios à risque et règles d'association",
            ("Taux de blessés graves ou mortels par scénario, comparé à la moyenne (30,3 %). Apriori (support ≥ 1 %, "
             "confiance ≥ 40 %) donne 51 règles non redondantes vers « grave ou mortel » ; les plus fortes concernent les "
             "motards de 35 à 64 ans sur routes à 50-60 mph et les accidents sans autre véhicule en zone rurale.",),
            tables=(Table(
                "Scénarios à risque (lift = taux du scénario / taux moyen)",
                ("Scénario", "Victimes", "% graves ou mortels", "Lift"),
                (("Motard, limite ≥ 50 mph", "2 720", "55,2", "1,82"),
                 ("Limite de vitesse ≥ 50 mph", "3 939", "52,9", "1,74"),
                 ("Piéton âgé (65+) hors passage", "1 022", "52,1", "1,72"),
                 ("Motard seul (aucun autre véhicule)", "1 901", "51,1", "1,68"),
                 ("Victime vulnérable de nuit sans éclairage", "1 169", "48,5", "1,60"),
                 ("Piéton heurté par un poids lourd ou un bus", "857", "39,7", "1,31"),
                 ("Enfant piéton (< 12 ans)", "2 038", "26,5", "0,87"),
                 ("Cycliste en carrefour", "6 815", "23,9", "0,79"))),
                Table(
                "Règles d'association vers « grave ou mortel »",
                ("Règle", "Support", "Confiance", "Lift"),
                (("Motard de 35 à 64 ans + limite 50-60 mph", "1,6 %", "58,0 %", "1,91"),
                 ("Aucun autre véhicule + zone rurale", "1,7 %", "56,0 %", "1,85"),
                 ("35 à 64 ans + aucun autre véhicule", "1,4 %", "56,0 %", "1,85"),
                 ("Motard de 35 à 64 ans + zone rurale", "2,4 %", "55,7 %", "1,83"),
                 ("Motard + limite 50-60 mph", "3,2 %", "55,3 %", "1,82")))),
        ),
        Section(
            "Classification", "Classification : victime grave ou légère ?",
            ("Six modèles, séparation train/test par accident (pas de fuite entre passagers d'un même accident), "
             "30 variables retenues par chi². Sans équilibrage, les modèles prédisent presque toujours « léger » "
             "(rappel 15 à 25 %) ; avec un train équilibré, le rappel dépasse 50 % au prix de quelques points d'accuracy.",),
            tables=(Table(
                "Résultats sur le même test (10 155 victimes)",
                ("Modèle", "Accuracy (non équilibré)", "Rappel (non équilibré)", "Accuracy (équilibré)",
                 "Rappel (équilibré)", "F1 (équilibré)", "AUC (équilibré)"),
                (("XGBoost", "0,716", "0,225", "0,647", "0,560", "0,490", "0,677"),
                 ("Random Forest", "0,714", "0,185", "0,650", "0,545", "0,486", "0,675"),
                 ("SVM", "0,713", "0,188", "0,648", "0,544", "0,484", "0,662"),
                 ("KNN", "0,710", "0,152", "0,649", "0,505", "0,466", "0,658"),
                 ("CART", "0,703", "0,231", "0,634", "0,536", "0,471", "0,656"),
                 ("Naive Bayes", "0,682", "0,394", "0,681", "0,405", "0,435", "0,655")),
                best=0, note="Référence « toujours léger » : accuracy 0,697, rappel 0."),),
            figures=(Figure("axe7/equilibre_vs_non.png", "Données non équilibrées contre données équilibrées"),),
        ),
    ),
    source="Axe7 Ala/Axe7_Usagers_Vulnerables_Road_safety_v10 (2).ipynb",
    report_setting="POWERBI_AXE7_URL", report_title="Axe7_Usagers_Vulnerables_final",
    tags=("Power BI", "Segmentation", "Prédiction"),
)

from .axe3 import build_axis as build_axe3

AXE3 = build_axe3()

AXES = (AXE1, AXE2, AXE3, AXE4, AXE6, AXE7)


def get_axis(slug):
    return next((a for a in AXES if a.slug == slug), None)
