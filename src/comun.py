# -*- coding: utf-8 -*-
"""
Modulo COMUN — Carga y numerizacion del dataset.

Lo usan todos los pasos (3, 4, 5 y 6) para no repetir la preparacion de datos.
Expone una unica funcion: get_data().
"""

import os
import sqlite3
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "..", "db", "Practica4_Clustering.db")
FIG_DIR = os.path.join(HERE, "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

RANDOM_STATE = 42


def get_data():
    """Devuelve (X, Xo, Xn, y):
        X  : DataFrame numerizado (101763 x 92)
        Xo : matriz de valores ORIGINALES
        Xn : matriz de valores NORMALIZADOS (z-score)
        y  : clase objetivo 'readmitted' (para pasos posteriores)
    """
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM diabetic_data", con)
    con.close()

    # Quitar identificadores y columnas problematicas
    df = df.drop(columns=["encounter_id", "patient_nbr"])
    df = df[df["gender"] != "Unknown/Invalid"].copy()
    df = df.drop(columns=["weight"])                       # ~97% faltantes

    # a) ORDINALES -> entero que respeta el orden natural
    df["age"] = df["age"].map({f"[{i}-{i+10})": i + 5 for i in range(0, 100, 10)})
    df["max_glu_serum"] = df["max_glu_serum"].map(
        {"None": 0, "Norm": 1, ">200": 2, ">300": 3})
    df["A1Cresult"] = df["A1Cresult"].map(
        {"None": 0, "Norm": 1, ">7": 2, ">8": 3})
    df["change"] = df["change"].map({"No": 0, "Ch": 1})
    df["diabetesMed"] = df["diabetesMed"].map({"No": 0, "Yes": 1})
    df["gender"] = df["gender"].map({"Female": 0, "Male": 1})

    y = df["readmitted"].map({"NO": 0, ">30": 1, "<30": 2}).reset_index(drop=True)

    drug_cols = ["metformin", "repaglinide", "nateglinide", "chlorpropamide",
                 "glimepiride", "acetohexamide", "glipizide", "glyburide",
                 "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
                 "miglitol", "troglitazone", "tolazamide", "examide",
                 "citoglipton", "insulin", "glyburide-metformin",
                 "glipizide-metformin", "glimepiride-pioglitazone",
                 "metformin-rosiglitazone", "metformin-pioglitazone"]
    for c in drug_cols:
        df[c] = df[c].map({"No": 0, "Down": 1, "Steady": 2, "Up": 3})

    # b) NOMINALES -> one-hot (sin orden falso)
    df["race"] = df["race"].replace("?", "Unknown")
    nominal = ["race", "admission_type_id", "discharge_disposition_id",
               "admission_source_id"]
    df[nominal] = df[nominal].astype(str)

    numeric = ["age", "gender", "time_in_hospital", "num_lab_procedures",
               "num_procedures", "num_medications", "number_outpatient",
               "number_emergency", "number_inpatient", "number_diagnoses",
               "max_glu_serum", "A1Cresult", "change", "diabetesMed"] + drug_cols

    X = pd.concat(
        [df[numeric].reset_index(drop=True),
         pd.get_dummies(df[nominal]).astype(int).reset_index(drop=True)],
        axis=1)
    X = X.loc[:, X.nunique() > 1].astype(float)            # quita constantes

    Xo = X.values                                          # ORIGINALES
    Xn = StandardScaler().fit_transform(X)                 # NORMALIZADOS
    return X, Xo, Xn, y


if __name__ == "__main__":
    X, Xo, Xn, y = get_data()
    print("Matriz numerizada:", X.shape)
    print("Primeras columnas:", list(X.columns[:10]))
