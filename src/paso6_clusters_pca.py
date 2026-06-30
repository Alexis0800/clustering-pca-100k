# -*- coding: utf-8 -*-
"""
PASO 6 — Graficar los clusters (k=3) proyectados con PCA en 1D / 2D / 3D.

k=3 proviene del criterio del paso 5 (codo + silueta + no-degeneracion).

Genera:
    figures/clusters_pca_originales.png
    figures/clusters_pca_normalizados.png
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from comun import get_data, FIG_DIR, RANDOM_STATE

K = 3            # numero de grupos elegido en el paso 5
N_PLOT = 8000
rng = np.random.default_rng(RANDOM_STATE)


def plot_clusters(scores, evr, labels, titulo, archivo):
    idx = rng.choice(len(scores), size=min(N_PLOT, len(scores)), replace=False)
    s, c = scores[idx], np.asarray(labels)[idx]
    fig = plt.figure(figsize=(16, 5))
    fig.suptitle(titulo, fontsize=13, fontweight="bold")

    # 1D
    ax = fig.add_subplot(1, 3, 1)
    ax.scatter(s[:, 0], rng.uniform(0, 1, len(s)), c=c, cmap="tab10", s=6, alpha=.6)
    ax.set_yticks([]); ax.set_title(f"1D  (PC1, {evr[0]*100:.1f}% var.)")
    ax.set_xlabel("PC1")

    # 2D
    ax = fig.add_subplot(1, 3, 2)
    sc = ax.scatter(s[:, 0], s[:, 1], c=c, cmap="tab10", s=6, alpha=.5)
    ax.set_title(f"2D  ({(evr[0]+evr[1])*100:.1f}% var. acum.)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")

    # 3D
    ax = fig.add_subplot(1, 3, 3, projection="3d")
    ax.scatter(s[:, 0], s[:, 1], s[:, 2], c=c, cmap="tab10", s=5, alpha=.5)
    ax.set_title(f"3D  ({sum(evr[:3])*100:.1f}% var. acum.)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")

    fig.colorbar(sc, ax=[ax], ticks=sorted(np.unique(c)), label="grupo",
                 fraction=.046, pad=.04)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG_DIR, archivo), dpi=120)
    plt.close(fig)
    print(f"  figura guardada: {archivo}")


def main():
    _, Xo, Xn, _ = get_data()

    pca_o = PCA(n_components=3, random_state=RANDOM_STATE).fit(Xo)
    pca_n = PCA(n_components=3, random_state=RANDOM_STATE).fit(Xn)

    lab_o = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE).fit_predict(Xo)
    lab_n = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE).fit_predict(Xn)

    plot_clusters(pca_o.transform(Xo), pca_o.explained_variance_ratio_, lab_o,
                  f"Clusters sobre PCA — ORIGINALES (k={K})",
                  "clusters_pca_originales.png")
    plot_clusters(pca_n.transform(Xn), pca_n.explained_variance_ratio_, lab_n,
                  f"Clusters sobre PCA — NORMALIZADOS (k={K})",
                  "clusters_pca_normalizados.png")


if __name__ == "__main__":
    main()
