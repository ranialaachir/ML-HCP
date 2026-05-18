# flask_app/app.py

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask import render_template

app = Flask(__name__)
CORS(app)  # autorise les requêtes depuis le frontend

# Charger le modèle au démarrage
artifact = joblib.load("model_gb_optimise.pkl")
model         = artifact["model"]
feature_names = artifact["feature_names"]

# Labels descriptifs pour l'UI
QUINTILE_LABELS = {
    1: {"label": "Q1 — Précaire",      "color": "#d62728",
        "description": "Dépenses < 7,150 DH/an/tête. Besoins d'existence non pleinement couverts."},
    2: {"label": "Q2 — Vulnérable",    "color": "#ff7f0e",
        "description": "Dépenses 7,150–9,964 DH/an/tête. Fragile face aux chocs économiques."},
    3: {"label": "Q3 — Intermédiaire", "color": "#bcbd22",
        "description": "Dépenses 9,965–13,640 DH/an/tête. Classe moyenne basse émergente."},
    4: {"label": "Q4 — Confort",       "color": "#2ca02c",
        "description": "Dépenses 13,640–20,394 DH/an/tête. Besoins sociaux couverts."},
    5: {"label": "Q5 — Aisé",          "color": "#1f77b4",
        "description": "Dépenses > 20,394 DH/an/tête. Besoins de distinction sociale."},
}

# ──────────────────────────────────────────
# Fonction de feature engineering
# (reproduit exactement ce qu'on a fait en EDA)
# ──────────────────────────────────────────

def build_features(data: dict) -> pd.DataFrame:
    """
    Reçoit un dict avec les dépenses brutes (DAP_Gxx)
    et les variables socio-démographiques.
    Retourne un DataFrame avec les 48 features du modèle.
    """
    d = data

    # Coefficients budgétaires
    dap = d["DAP"] + 1e-9  # éviter division par zéro

    features = {
        # Existence
        "CB_alimentation":    d["DAP_G1"]  / dap,
        "CB_cereales":        d["DAP_G01"] / dap,
        "CB_huiles":          d["DAP_G04"] / dap,
        "CB_poissons":        d["DAP_G03"] / dap,
        "CB_logement_energ":  d["DAP_G4"]  / dap,
        # Social
        "CB_habillement":     d["DAP_G3"]  / dap,
        "CB_enseignement":    d["DAP_G85"] / dap,
        "CB_transport":       d["DAP_G7"]  / dap,
        # Distinction
        "CB_sante_priv":      d["DAP_G61"] / dap,
        "CB_hospitalisation": d["DAP_G63"] / dap,
        "CB_restaurants":     d["DAP_G91"] / dap,
        "CB_hotels_voyages":  d["DAP_G92"] / dap,
        "CB_textile_maison":  d["DAP_G52"] / dap,
        # Ratios
        "ratio_viande_poisson":  d["DAP_G02"] / (d["DAP_G03"] + 1),
        "part_cereales_alim":    d["DAP_G01"] / (d["DAP_G1"]  + 1),
        "indice_existence":      (d["DAP_G1"] + d["DAP_G4"])  / dap,
        "indice_distinction":    (d["DAP_G9"] + d["DAP_G6"] + d["DAP_G7"]) / dap,
        "ratio_luxe_existence":  ((d["DAP_G9"] + d["DAP_G6"] + d["DAP_G7"]) / dap)
                                 / ((d["DAP_G1"] + d["DAP_G4"]) / dap + 0.01),
        # Socio-démographiques
        "taille_menage": d["taille_menage"],
        "age_cm":        d["age_cm"],
    }

    # One-hot encoding manuel — doit correspondre exactement
    # aux colonnes générées lors du fit sklearn
    for col, vals in [
        ("milieu",             [1.0, 2.0]),
        ("sexe_cm",            [1.0, 2.0]),
        ("niveau_scolaire_cm", [0.0,1.0,2.0,3.0,4.0,5.0,6.0]),
        ("type_activite_cm",   [1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0,10.0,11.0]),
        ("secteur_activite_cm",[0.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0]),
    ]:
        for v in vals:
            features[f"{col}_{v}"] = 1.0 if d.get(col) == v else 0.0

    df = pd.DataFrame([features])

    # Réordonner exactement comme lors du fit
    df = df.reindex(columns=feature_names, fill_value=0.0)

    return df


# ──────────────────────────────────────────
# Routes
# ──────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "GradientBoosting",
                    "features": len(feature_names)})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        X = build_features(data)
        quintile     = int(model.predict(X)[0])
        probabilities = model.predict_proba(X)[0].tolist()

        return jsonify({
            "quintile":     quintile,
            "label":        QUINTILE_LABELS[quintile]["label"],
            "color":        QUINTILE_LABELS[quintile]["color"],
            "description":  QUINTILE_LABELS[quintile]["description"],
            "probabilities": {
                f"Q{i+1}": round(p, 3)
                for i, p in enumerate(probabilities)
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    try:
        file = request.files.get("file")
        if not file:
            return jsonify({"error": "Aucun fichier reçu"}), 400

        df = pd.read_csv(file)

        results = []
        for _, row in df.iterrows():
            data = row.to_dict()
            X = build_features(data)
            quintile = int(model.predict(X)[0])
            probs    = model.predict_proba(X)[0].tolist()
            results.append({
                "quintile":      quintile,
                "label":         QUINTILE_LABELS[quintile]["label"],
                "color":         QUINTILE_LABELS[quintile]["color"],
                "probabilities": {
                    f"Q{i+1}": round(p, 3)
                    for i, p in enumerate(probs)
                }
            })

        return jsonify({"count": len(results), "predictions": results})

    except Exception as e:
        return jsonify({"error": str(e)}), 400

artifact_v2  = joblib.load("model_gb_enrichi_v2.pkl")
model_v2     = artifact_v2["model"]
features_v2  = artifact_v2["feature_names"]

def build_features_v2(data: dict) -> pd.DataFrame:
    d   = data
    dap = d["DAP"] + 1e-9
    f   = {
        # Coefficients budgétaires (identiques)
        "CB_alimentation":    d["DAP_G1"]  / dap,
        "CB_cereales":        d["DAP_G01"] / dap,
        "CB_logement_energ":  d["DAP_G4"]  / dap,
        "CB_transport":       d["DAP_G7"]  / dap,
        "CB_restaurants":     d["DAP_G91"] / dap,
        "CB_hotels_voyages":  d["DAP_G92"] / dap,
        "CB_sante_priv":      d["DAP_G61"] / dap,
        "CB_enseignement":    d["DAP_G85"] / dap,
        "CB_habillement":     d["DAP_G3"]  / dap,
        "indice_existence":   (d["DAP_G1"] + d["DAP_G4"]) / dap,
        "indice_distinction": (d["DAP_G9"] + d["DAP_G6"]+ d["DAP_G7"]) / dap,
        "Taille_ménage":      d["taille_menage"],
        "Age_CM":             d["age_cm"],
        "Milieu":             d["milieu"],
        "Sexe_CM":            d["sexe_cm"],
        # Features individus
        "ratio_actifs":          d.get("ratio_actifs", 0),
        "nb_diplomes_sup":       d.get("nb_diplomes_sup", 0),
        "max_niveau_scolaire":   d.get("max_niveau_scolaire", 0),
        "ratio_enfants":         d.get("ratio_enfants", 0),
        "age_moyen":             d.get("age_moyen", d["age_cm"]),
        "nb_enfants_scol":       d.get("nb_enfants_scol", 0),
        "ratio_femmes":          d.get("ratio_femmes", 0.5),
        # [NOUVEAU] Interactions
        "inter_actifs_alim":  d.get("ratio_actifs", 0)  * (d["DAP_G1"] / dap),
        "inter_diplome_dist": d.get("nb_diplomes_sup", 0)  * ((d["DAP_G9"]+d["DAP_G6"]+d["DAP_G7"]) / dap),
        "inter_enfants_alim": d.get("ratio_enfants", 0) * (d["DAP_G1"] / dap),
        "std_age":            d.get("std_age", 0),
        "std_niveau":         d.get("std_niveau", 0),
    }
    return pd.DataFrame([f]).reindex(columns=features_v2, fill_value=0)

@app.route("/predict_v2", methods=["POST"])
def predict_v2():
    try:
        data     = request.get_json(force=True)
        X        = build_features_v2(data)
        quintile = int(model_v2.predict(X)[0])
        probs    = model_v2.predict_proba(X)[0].tolist()
        return jsonify({
            "quintile":      quintile,
            "label":         QUINTILE_LABELS[quintile]["label"],
            "color":         QUINTILE_LABELS[quintile]["color"],
            "description":   QUINTILE_LABELS[quintile]["description"],
            "model":         "v2_enrichi",
            "probabilities": {f"Q{i+1}": round(p, 3) for i, p in enumerate(probs)},
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True, port=5000)
