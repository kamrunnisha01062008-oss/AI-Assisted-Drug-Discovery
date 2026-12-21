from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import gzip
import os
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

MODEL_FOLDER = os.path.join(BASE_DIR, "models")

chemical_model = joblib.load(MODEL_FOLDER + "/Drug_Activity_Model/random_forest_model.pkl")
chemical_imputer = joblib.load(MODEL_FOLDER + "/Drug_Activity_Model/median_imputer_13.pkl")
genomic_model = joblib.load(MODEL_FOLDER + "/Genomic_Classification_Model/genomic_random_forest_model.pkl")
ae_model = joblib.load(MODEL_FOLDER + "/Adverse_Event_Model/ae_severity_model.pkl")
ae_encoder = joblib.load(MODEL_FOLDER + "/Adverse_Event_Model/ae_encoder.pkl")
with gzip.open(MODEL_FOLDER + "/Toxicity_Model/toxicity_model.pkl.gz", "rb") as f:
    toxicity_model = joblib.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/health")
def health():
    return jsonify({"status": "Application running"})

@app.route("/genomic")
def genomic():
    return render_template("genomic.html")
@app.route("/predict_genomic", methods=["POST"])
def predict_genomic():
    file = request.files["file"]
    data = pd.read_csv(file)

    data = data[genomic_model.feature_names_in_]

    predictions = genomic_model.predict(data)

    return "Predicted Cancer Types: " + ", ".join(predictions)    
@app.route("/chemical")
def chemical():
    return render_template("chemical.html")

@app.route("/predict_chemical", methods=["POST"])
def predict_chemical():
    features = list(chemical_model.feature_names_in_)

    values = [float(request.form[f]) for f in features]

    data = pd.DataFrame([values], columns=features)
    imputed = chemical_imputer.transform(data)

    prediction = chemical_model.predict(imputed)[0]
    result = "Active" if prediction == 1 else "Inactive"

    return f"Predicted Drug Activity: {result}"


@app.route("/adverse-event")
def adverse_event():
    return render_template("adverse_event.html")


@app.route("/predict_adverse_event", methods=["POST"])
def predict_adverse_event():
    data = pd.DataFrame([{
        "AE_TERM": request.form["AE_TERM"],
        "SERIOUS_FLAG": request.form["SERIOUS_FLAG"],
        "RELATED_TO_TREATMENT": request.form["RELATED_TO_TREATMENT"]
    }])

    encoded_data = ae_encoder.transform(data)
    prediction = ae_model.predict(encoded_data)[0]

    return "Predicted Adverse Event Severity: " + prediction

@app.route("/toxicity", methods=["GET", "POST"])
def toxicity():
    prediction = None
    error = None

    if request.method == "POST":
        smiles = request.form.get("smiles", "").strip()
        molecule = Chem.MolFromSmiles(smiles)

        if molecule is None:
            error = "Invalid SMILES. Please enter a valid chemical structure."
        else:
            fingerprint = AllChem.GetMorganFingerprintAsBitVect(
                molecule, radius=2, nBits=2048
            )
            features = np.array(fingerprint).reshape(1, -1)
            result = toxicity_model.predict(features)[0]
            prediction = "Active" if result == 1 else "Inactive"

    return render_template(
        "toxicity.html", prediction=prediction, error=error
    )



@app.route("/molecular-docking")
def molecular_docking():
    results_path = os.path.join(BASE_DIR, "data", "docking_results.csv")
    docking_data = pd.read_csv(results_path)

    poses = list(zip(
        docking_data["Mode"],
        docking_data["Binding_Affinity_kcal_mol"]
    ))

    return render_template(
        "molecular_docking.html",
        poses=poses
    )



@app.route("/clinical-trial")
def clinical_trial():
    summary_path = os.path.join(
        BASE_DIR, "data", "clinical_trial_summary.csv"
    )
    logrank_path = os.path.join(
        BASE_DIR, "data", "logrank_test_results.csv"
    )

    summary = pd.read_csv(summary_path)
    logrank = pd.read_csv(logrank_path)

    return render_template(
        "clinical_trial.html",
        summary=summary.to_dict(orient="records"),
        logrank=logrank.to_dict(orient="records")
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
