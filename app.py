"""Flask demo for fictional IBM-style records. Files are processed in memory."""
import io
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, render_template, request

from model import ROOT, NUMS, CATS, RAW

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
ACTIONS = {
    "High": "Offer a voluntary manager check-in and ask about workload or career support.",
    "Medium": "Offer a routine check-in and share available development resources.",
    "Low": "Continue regular team-wide support and feedback.",
}


@lru_cache(maxsize=1)
def bundle():
    from tensorflow import keras
    base = ROOT / "models"
    pipeline = joblib.load(base/"pipeline.joblib")["dnn_pipeline"]
    net = keras.models.load_model(base/"attrition.keras", compile=False)
    metadata = json.loads((base/"profile.json").read_text())
    threshold = json.loads((base/"metrics.json").read_text())["models"]["DNN"]["threshold"]
    shap_background = np.load(base/"shap_values.npz")["background"]
    return pipeline, net, metadata, threshold, shap_background


def validate(frame, profile):
    if not set(RAW).issubset(frame):
        raise ValueError("Missing required columns: " + ", ".join(sorted(set(RAW)-set(frame))))
    clean = frame[RAW].replace(r"^\s*$", np.nan, regex=True).copy()
    for key in NUMS:
        numeric = pd.to_numeric(clean[key], errors="coerce")
        lo, hi = profile["limits"][key]
        if (clean[key].notna() & numeric.isna()).any() or ((numeric < lo) | (numeric > hi)).any():
            raise ValueError(f"{key} must be numeric in the demo range {lo:g}–{hi:g}.")
        clean[key] = numeric
    for key in CATS:
        clean[key] = clean[key].str.strip()
        if (clean[key].notna() & ~clean[key].isin(profile["categories"][key])).any():
            raise ValueError(f"Unsupported category in {key}. See the sample CSV.")
    if clean.isna().all(axis=1).any():
        raise ValueError("An input record cannot be entirely blank.")
    return clean


def score(frame, explain=False):
    pipeline, net, profile, threshold, background = bundle()
    data = pipeline.transform(validate(frame, profile)).astype("float32")
    def predict(z):
        return net(np.asarray(z,dtype="float32"),training=False).numpy().ravel()
    probabilities = predict(data)
    tiers = np.where(probabilities>=threshold,"High",np.where(probabilities>=threshold/2,"Medium","Low"))
    result = pd.DataFrame({"DemoRow":np.arange(1,len(frame)+1), "ModelScore":probabilities,
                           "PriorityTier":tiers,"SuggestedSupport":[ACTIONS[t] for t in tiers]})
    local = []
    if explain:
        import shap
        labels = pipeline.steps[-1][1].get_feature_names_out()
        values = shap.PermutationExplainer(predict,background,seed=42)(data,max_evals=2*len(labels)+1,silent=True)
        contributions = values.values[0]
        local = [(str(labels[i]),float(contributions[i])) for i in np.argsort(abs(contributions))[-5:][::-1]]
    return result, local


def template(**kwargs):
    return render_template("index.html", nums=NUMS, cats=CATS, profile=bundle()[2], **kwargs)


@app.route("/", methods=["GET","POST"])
def single():
    if request.method=="GET":
        return template()
    try:
        rows, factors = score(pd.DataFrame([{k:request.form.get(k,"") for k in RAW}]),explain=True)
        return template(single=rows.iloc[0].to_dict(),factors=factors,filled=request.form)
    except ValueError as exc:
        return template(error=str(exc),filled=request.form),400


@app.get("/sample.csv")
def sample():
    profile=bundle()[2]
    frame=pd.DataFrame([profile["defaults"], profile["defaults"]|{"OverTime":"Yes","WorkLifeBalance":2}])
    return Response(frame.to_csv(index=False),mimetype="text/csv",
                    headers={"Content-Disposition":"attachment; filename=fictional_cohort.csv"})


@app.post("/batch")
def batch():
    upload=request.files.get("file")
    if not upload:
        return template(error="Choose a CSV file."),400
    try:
        frame=pd.read_csv(io.BytesIO(upload.read()),nrows=501)
        if not 1 <= len(frame) <= 500:
            raise ValueError("Supply 1–500 fictional records.")
        rows,_=score(frame)
    except (ValueError,UnicodeError,TypeError,AttributeError) as exc:
        return template(error=str(exc)),400
    rows=rows.sort_values("ModelScore",ascending=False)
    if request.form.get("format")=="csv":
        return Response(rows.to_csv(index=False),mimetype="text/csv",
                         headers={"Content-Disposition":"attachment; filename=retention_strategy_demo.csv"})
    return template(batch=rows.head(25).to_dict("records"), counts=rows.PriorityTier.value_counts().to_dict())


@app.errorhandler(413)
def oversized(_):
    return template(error="Upload a CSV under 2 MB."),413
