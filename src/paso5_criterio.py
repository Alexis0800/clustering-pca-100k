# -*- coding: utf-8 -*-
"""
PASO 5 — Criterio para determinar el numero de grupos.

Combina:
  1) Metodo del codo (inercia / SSE)
  2) Coeficiente de silueta
  3) No-degeneracion (descarta k con algun grupo < 1% de los datos)

Genera:
    figures/criterio_k_originales.png
    figures/criterio_k_normalizados.png
e imprime el mejor k para cada caso.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from comun import get_data, FIG_DIR, RANDOM_STATE

K_RANGE = list(range(2, 9))
N_SIL = 5000   # muestra para la silueta (su costo es O(n^2))
rng = np.random.default_rng(RANDOM_STATE)


def criterio_k(datos, nombre, archivo):
    print(f"\n== Evaluando k — datos {nombre} ==")
    sample = rng.choice(len(datos), size=min(N_SIL, len(datos)), replace=False)
    min_size = 0.01 * len(datos)          # umbral de no-degeneracion (1%)
    inercias, siluetas, degen = [], [], []

    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(datos)
        inercias.append(km.inertia_)
        sil = silhouette_score(datos[sample], km.labels_[sample])
        siluetas.append(sil)
        menor = pd.Series(km.labels_).value_counts().min()
        es_deg = menor < min_size
        degen.append(es_deg)
        flag = "  <- DEGENERADO" if es_deg else ""
        print(f"  k={k}: inercia={km.inertia_:.3e}  silueta={sil:.4f}"
              f"  grupo_min={menor}{flag}")

    # mejor k = mayor silueta entre las soluciones NO degeneradas
    valido = np.where(~np.array(degen), siluetas, -np.inf)
    best_k = K_RANGE[int(np.argmax(valido))]

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.5))
    a.plot(K_RANGE, inercias, "o-", color="#4C72B0")
    a.set_title(f"Metodo del codo — {nombre}")
    a.set_xlabel("numero de grupos k"); a.set_ylabel("inercia (SSE)"); a.grid(alpha=.3)

    b.plot(K_RANGE, siluetas, "o-", color="#C44E52")
    for k, d in zip(K_RANGE, degen):
        if d:
            b.plot(k, siluetas[k - 2], "x", color="gray", ms=10)
    b.axvline(best_k, ls="--", color="gray")
    b.set_title(f"Silueta — {nombre} (mejor k no degenerado = {best_k})")
    b.set_xlabel("numero de grupos k"); b.set_ylabel("silueta promedio"); b.grid(alpha=.3)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, archivo), dpi=120)
    plt.close(fig)
    print(f"  figura guardada: {archivo}  -> mejor k = {best_k}")
    return best_k


def main():
    _, Xo, Xn, _ = get_data()
    k_o = criterio_k(Xo, "originales", "criterio_k_originales.png")
    k_n = criterio_k(Xn, "normalizados", "criterio_k_normalizados.png")
    print(f"\nMejor k -> originales: {k_o} | normalizados: {k_n}")


if __name__ == "__main__":
    main()
