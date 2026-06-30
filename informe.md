# Práctica 4 — PCA y Clustering

**Dataset:** Diabetes 130-US Hospitals (1999–2008) · 101,766 registros · 50 columnas
**Base de datos:** `db/Practica4_Clustering.db` (tabla `diabetic_data`)

## Estructura del código (un archivo por requerimiento)

El código está **separado en módulos**, uno por cada paso pedido, más un módulo
común con la preparación de datos:

| Archivo | Qué hace |
|---------|----------|
| `src/comun.py` | Carga desde SQLite + **numerización** (compartido por todos) |
| `src/paso3_pca.py` | **Paso 3** — PCA 1D/2D/3D, originales vs normalizados |
| `src/paso4_clustering.py` | **Paso 4** — clustering para distintos tamaños de grupo |
| `src/paso5_criterio.py` | **Paso 5** — criterio para el número de grupos |
| `src/paso6_clusters_pca.py` | **Paso 6** — clusters proyectados con PCA 1D/2D/3D |

**Ejecución** (cada paso es independiente; todos guardan en `figures/`):

```bash
cd src
python paso3_pca.py
python paso4_clustering.py
python paso5_criterio.py
python paso6_clusters_pca.py
```

> Requisitos: `numpy`, `pandas`, `matplotlib`, `scikit-learn`.

---

## Módulo común — Numerización de las dimensiones discretas
**Archivo:** `src/comun.py`

PCA y K-Means trabajan con distancias euclidianas, por lo que **toda variable de
texto debe convertirse a número**. Se usaron tres estrategias según el tipo:

| Tipo | Variables | Método de numerización |
|------|-----------|------------------------|
| **Ordinal** (tienen orden) | `age`, `max_glu_serum`, `A1Cresult`, los 23 fármacos, `change`, `diabetesMed` | Enteros que respetan el orden. Ej.: `age [0-10)→5, [10-20)→15…`; dosis `No<Down<Steady<Up → 0,1,2,3`. |
| **Nominal** (sin orden) | `race`, `admission_type_id`, `discharge_disposition_id`, `admission_source_id` | **One-hot** (una columna binaria por categoría) para no inventar un orden falso. |
| **Numérica** | `time_in_hospital`, `num_lab_procedures`, `num_medications`, … | Se conservan tal cual. |

**Limpieza:** se eliminan los IDs (`encounter_id`, `patient_nbr`), la columna
`weight` (≈97% faltante), las 3 filas de `gender = Unknown/Invalid`, y las columnas
constantes (`examide`, `citoglipton`). `race = '?'` se trata como `Unknown`.

**Resultado:** matriz numérica de **101,763 × 92 dimensiones**.
La variable `readmitted` se reserva como **clase objetivo** para pasos posteriores.

---

## Paso 3 — PCA en 1D / 2D / 3D: originales vs normalizados
**Archivo:** `src/paso3_pca.py`

PCA reduce las 92 dimensiones a los ejes (componentes principales, PC) que
capturan la **mayor varianza**. Se ejecuta dos veces:

**a) Valores ORIGINALES** → varianza explicada **PC1 = 53.7%, PC2 = 34.6%, PC3 = 8.5%**
(96.8% acumulado en 3D). La varianza la dominan unas pocas variables de **rango
grande** (`num_lab_procedures` llega a ~132, `num_medications` a ~80); PCA solo
"ve" esas columnas y las otras 90 quedan aplastadas → aparece estructura en **bandas**.

**b) Valores NORMALIZADOS (z-score)** → varianza explicada **PC1 = 3.6%, PC2 = 3.0%,
PC3 = 2.8%** (9.3% acumulado en 3D). Al pesar todas las variables igual, la varianza
se reparte entre muchas direcciones (alta dimensionalidad real), pero la proyección
revela **dos nubes separadas** a lo largo de PC1 que no se veían en los originales.

**Conclusión:** la normalización es imprescindible — sin ella PCA solo refleja la
escala de 2 variables; con ella refleja la estructura multivariada real.

**Imágenes a insertar:**
- `figures/pca_originales.png`
- `figures/pca_normalizados.png`

---

## Paso 4 — Clustering para diferentes tamaños de grupo
**Archivo:** `src/paso4_clustering.py`

Se aplica **K-Means** sobre ambas versiones (originales y normalizados) para
k = 2…8. Tamaños de grupo obtenidos:

**Datos originales**

| k | Tamaños de los grupos |
|---|------------------------|
| 2 | 42,188 / 59,575 |
| 3 | 25,660 / 45,822 / 30,281 |
| 4 | 35,125 / 23,779 / 24,802 / 18,057 |
| 5 | 15,625 / 32,910 / 23,826 / 12,906 / 16,496 |

**Datos normalizados**

| k | Tamaños de los grupos |
|---|------------------------|
| 2 | 40,940 / 60,823 |
| 3 | 59,500 / 8,735 / 33,528 |
| 5 | 45,819 / 10,434 / 8,576 / 17,053 / 19,881 |
| 7 | 18,981 / 10,781 / 18,206 / **125** / 53,580 / **5** / **85** |

**Explicación:** en los originales los grupos son grandes y estables (se separan
por el número de procedimientos/medicamentos). En los normalizados, a partir de
**k ≥ 7 aparecen grupos degenerados** (5, 85, 125 puntos): K-Means aísla **valores
atípicos**, no poblaciones reales. Esto justifica el criterio del paso 5.

**Imagen a insertar:** *no aplica* (es una tabla; puedes capturar la salida de
consola). Opcionalmente reutiliza la figura del paso 5.

---

## Paso 5 — Criterio para determinar el número de grupos
**Archivo:** `src/paso5_criterio.py`

Se combinan **dos criterios + una verificación de robustez**:

1. **Método del codo (inercia / SSE):** se grafica la suma de distancias al
   cuadrado intra-grupo vs k; el "codo" (donde añadir grupos ya no reduce mucho
   el error) indica el k adecuado → **codo claro en k = 3**.
2. **Coeficiente de silueta:** mide cohesión y separación de los grupos (−1 a 1,
   más alto = mejor) → **máximo en k = 3** (0.30 en originales).
3. **No-degeneración:** se descartan los k con algún grupo < 1% de los datos,
   porque la silueta se infla artificialmente al aislar outliers (justo lo que
   ocurre en los normalizados con k = 7). Esos casos se marcan con "×" en la figura.

**Decisión: k = 3** para ambos casos — coincide con el codo, maximiza la silueta
entre las soluciones no degeneradas y produce grupos grandes e interpretables.

**Imágenes a insertar:**
- `figures/criterio_k_originales.png`
- `figures/criterio_k_normalizados.png`

---

## Paso 6 — Graficar los clusters con PCA en 1D / 2D / 3D
**Archivo:** `src/paso6_clusters_pca.py`

Con **k = 3** se reentrena K-Means y se colorea cada punto por su grupo sobre los
componentes principales:

- **Originales:** los 3 grupos se separan limpiamente a lo largo de PC1 (bandas),
  confirmando que la partición responde a la escala de unas pocas variables.
- **Normalizados:** los 3 grupos coinciden con las nubes que el PCA normalizado ya
  insinuaba; la separación es **multivariada** (no depende de una sola variable),
  una segmentación de pacientes más rica aunque con fronteras más difusas.

**Imágenes a insertar:**
- `figures/clusters_pca_originales.png`
- `figures/clusters_pca_normalizados.png`

---

## Resumen: qué imagen va en cada paso

| Paso | Archivo de código | Imagen(es) a insertar |
|------|-------------------|------------------------|
| 3 | `paso3_pca.py` | `pca_originales.png`, `pca_normalizados.png` |
| 4 | `paso4_clustering.py` | (tabla de tamaños — sin figura) |
| 5 | `paso5_criterio.py` | `criterio_k_originales.png`, `criterio_k_normalizados.png` |
| 6 | `paso6_clusters_pca.py` | `clusters_pca_originales.png`, `clusters_pca_normalizados.png` |

## Conclusiones del bloque PCA + Clustering

1. **La numerización importa:** ordinal para variables con orden, one-hot para
   nominales; nunca etiquetar nominales con enteros arbitrarios.
2. **Normalizar cambia todo:** sin normalizar, PCA y K-Means quedan dominados por
   2–3 variables de gran escala; normalizando se descubre la estructura real.
3. **El número óptimo de grupos es k = 3**, sostenido por codo + silueta + no-degeneración.
4. Los clusters en datos **normalizados** son la segmentación válida para
   interpretar perfiles de pacientes; los de datos **originales** sirven como
   contraste didáctico.
