# -*- coding: utf-8 -*-
"""
PASO 3 — PCA en 1D / 2D / 3D con valores ORIGINALES y NORMALIZADOS.

Genera:
    figures/pca_originales.png
    figures/pca_normalizados.png
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registra proyeccion 3d)
from sklearn.decomposition import PCA

from comun import get_data, FIG_DIR, RANDOM_STATE

rng = np.random.default_rng(RANDOM_STATE)
N_PLOT = 8000   # muestra de puntos para que el grafico sea legible


def plot_pca(scores, evr, titulo, archivo):
    idx = rng.choice(len(scores), size=min(N_PLOT, len(scores)), replace=False)
    s = scores[idx]
    fig = plt.figure(figsize=(16, 5))
    fig.suptitle(titulo, fontsize=13, fontweight="bold")

    # 1D — histograma sobre PC1
    ax = fig.add_subplot(1, 3, 1)
    ax.hist(s[:, 0], bins=60, color="#4C72B0", alpha=0.85)
    ax.set_title(f"1D  (PC1, {evr[0]*100:.1f}% var.)")
    ax.set_xlabel("PC1"); ax.set_ylabel("frecuencia")

    # 2D — PC1 vs PC2
    ax = fig.add_subplot(1, 3, 2)
    ax.scatter(s[:, 0], s[:, 1], s=6, alpha=0.5, color="#4C72B0")
    ax.set_title(f"2D  ({(evr[0]+evr[1])*100:.1f}% var. acum.)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")

    # 3D — PC1 vs PC2 vs PC3
    ax = fig.add_subplot(1, 3, 3, projection="3d")
    ax.scatter(s[:, 0], s[:, 1], s[:, 2], s=5, alpha=0.5, color="#4C72B0")
    ax.set_title(f"3D  ({sum(evr[:3])*100:.1f}% var. acum.)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG_DIR, archivo), dpi=120)
    plt.close(fig)
    print(f"  figura guardada: {archivo}")


def main():
    _, Xo, Xn, _ = get_data()

    pca_o = PCA(n_components=3, random_state=RANDOM_STATE).fit(Xo)
    pca_n = PCA(n_components=3, random_state=RANDOM_STATE).fit(Xn)
    proj_o = pca_o.transform(Xo)
    proj_n = pca_n.transform(Xn)

    print("Var. explicada ORIGINAL    PC1-3:", pca_o.explained_variance_ratio_[:3])
    print("Var. explicada NORMALIZADO PC1-3:", pca_n.explained_variance_ratio_[:3])

    plot_pca(proj_o, pca_o.explained_variance_ratio_,
             "PCA con valores ORIGINALES (1D / 2D / 3D)", "pca_originales.png")
    plot_pca(proj_n, pca_n.explained_variance_ratio_,
             "PCA con valores NORMALIZADOS (1D / 2D / 3D)", "pca_normalizados.png")


if __name__ == "__main__":
    main()
