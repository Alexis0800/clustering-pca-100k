# -*- coding: utf-8 -*-
"""
PASO 4 — Clustering (K-Means) de datos ORIGINALES y NORMALIZADOS
         para diferentes tamanos de grupo (k = 2 .. 8).

Imprime la tabla de tamanos de cada grupo para presentar y explicar.
"""

import pandas as pd
from sklearn.cluster import KMeans

from comun import get_data, RANDOM_STATE

K_RANGE = range(2, 9)


def tamanos_de_grupos(datos, nombre):
    print(f"\n== Tamanos de grupos — datos {nombre} ==")
    for k in K_RANGE:
        labels = KMeans(n_clusters=k, n_init=10,
                        random_state=RANDOM_STATE).fit_predict(datos)
        tam = pd.Series(labels).value_counts().sort_index().tolist()
        minimo = min(tam)
        flag = "   <- aparece grupo degenerado (outliers)" if minimo < 0.01 * len(datos) else ""
        print(f"  k={k}: {tam}{flag}")


def main():
    _, Xo, Xn, _ = get_data()
    tamanos_de_grupos(Xo, "ORIGINALES")
    tamanos_de_grupos(Xn, "NORMALIZADOS")


if __name__ == "__main__":
    main()
