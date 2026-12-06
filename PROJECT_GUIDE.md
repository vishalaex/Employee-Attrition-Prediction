# Employee Attrition Prediction Using Deep Learning

Educational Flask demonstration on the fictional IBM HR Analytics benchmark. Use only fictional records. Model scores are uncalibrated and unsuitable for employment decisions.

Install with Python 3.12: `python -m pip install -r requirements.txt`.

Launch: `python -m waitress --listen=127.0.0.1:8000 app:app` and open http://127.0.0.1:8000. Models and preprocessors are included. Use the sample CSV to try batch scoring and the downloadable suggested-support report.

Retrain with `python train.py`. Make plots with `python evidence.py`. The IBM source used is https://github.com/IBM/employee-attrition-aif360/blob/master/data/emp_attrition.csv. The data provide one tabular record per employee, so the trained network is DNN-only. A conditional LSTM architecture is included in model.py for genuine historical monthly inputs.

Training uses five-fold CV on the 80% development partition. Development out-of-fold scores choose thresholds, and the 20% holdout measures final performance. The DNN preserves its inner-validation checkpoint and associated training-only transformer. Age, gender, marital status, employee number and constant columns are excluded from the accepted input schema.

For the packaged run, see models/metrics.json. Never load untrusted Joblib or Keras bundles.
