"""Static survey features and a reproducible preprocessing pipeline."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer

ROOT = Path(__file__).resolve().parent
CATS = ["BusinessTravel", "Department", "EducationField", "JobRole", "OverTime"]
NUMS = ["DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction", "HourlyRate",
        "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome", "MonthlyRate",
        "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating", "RelationshipSatisfaction",
        "StockOptionLevel", "TotalWorkingYears", "TrainingTimesLastYear", "WorkLifeBalance",
        "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"]
DERIVED = ["IncomePerLevel", "TenureRatio", "PromotionGap", "ManagerStability", "SatisfactionComposite", "OverworkedFlag"]
RAW = NUMS + CATS


def engineer(frame):
    x = frame.copy()
    x["IncomePerLevel"] = x.MonthlyIncome / (x.JobLevel + 1)
    x["TenureRatio"] = x.YearsAtCompany / (x.TotalWorkingYears + 1)
    x["PromotionGap"] = x.YearsSinceLastPromotion
    x["ManagerStability"] = x.YearsWithCurrManager / (x.YearsAtCompany + 1)
    x["SatisfactionComposite"] = x[["JobSatisfaction","EnvironmentSatisfaction",
                                    "RelationshipSatisfaction","WorkLifeBalance"]].mean(axis=1)
    x["OverworkedFlag"] = ((x.OverTime == "Yes") & (x.WorkLifeBalance < 3)).astype(float)
    return x


def preprocessor():
    impute = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMS),
        ("cat", SimpleImputer(strategy="most_frequent"), CATS),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    encode = ColumnTransformer([
        ("num", StandardScaler(), NUMS + DERIVED),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATS),
    ], verbose_feature_names_out=False)
    return make_pipeline(impute, FunctionTransformer(engineer, validate=False), encode)


def network(columns, monthly_features=None):
    from tensorflow import keras
    L = keras.layers
    employee = keras.Input((columns,), name="static_features")
    x = L.Dense(128, activation="relu")(employee)
    x = L.Dropout(.3)(L.BatchNormalization()(x))
    x = L.Dense(64, activation="relu")(x)
    x = L.Dropout(.3)(L.BatchNormalization()(x))
    x = L.Dense(32, activation="relu")(x)
    inputs = employee
    if monthly_features is not None:
        monthly = keras.Input((12, monthly_features), name="monthly_features")
        y = L.LSTM(64, return_sequences=True)(monthly)
        y = L.LSTM(32)(L.Dropout(.3)(y))
        y = L.Dense(32, activation="relu")(y)
        x = L.Dense(64, activation="relu")(L.Concatenate()([x, y]))
        inputs = [employee, monthly]
    output = L.Dense(1, activation="sigmoid")(L.Dropout(.2 if monthly_features is None else .3)(x))
    model = keras.Model(inputs, output)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=["accuracy", keras.metrics.AUC(name="auc")])
    return model
