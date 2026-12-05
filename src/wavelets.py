"""Características de textura por transformada wavelet discreta 2D (notebook 08).

Cada corte preprocesado (notebook 02) se descompone en NIVELES niveles con la wavelet biortogonal 9/7 (la misma
del notebook 06). Cada nivel j separa los detalles de una escala (j = 1 fina, j = 3 gruesa) en tres orientaciones:
H (bordes horizontales), V (bordes verticales) y D (diagonales). Para cada una de las 9 sub-bandas se calcula la
energía media de los coeficientes dentro de la región profunda del cerebro, en escala logarítmica.

A diferencia de la GLCM del notebook 04, la región incluye las lesiones: las wavelets miden la textura de todo el
cerebro profundo sin depender de la segmentación por umbral adaptativo.
"""
import numpy as np
import pandas as pd
import pywt
from scipy import ndimage as ndi

from src.datos import DATA
from src.preproceso import preprocesar
from src.caracteristicas import D_PROFUNDA
from src.compresion import WAVELET

NIVELES = 3
MODO = "periodization"      # cada nivel reduce el tamaño exactamente a la mitad: 256 -> 128 -> 64 -> 32
ORIENTACIONES = ["H", "V", "D"]
COEF_MIN = 16               # mínimo de coeficientes en la región por sub-banda; si hay menos, la energía es NaN
COLUMNAS = [f"W{j}_{o}" for j in range(1, NIVELES + 1) for o in ORIENTACIONES]


def region_wavelet(mask, d_min=D_PROFUNDA):
    """Píxeles a más de d_min px del borde de la máscara cerebral (incluye las lesiones).
    Se aleja del borde porque el salto cerebro-fondo genera coeficientes de detalle grandes que no son textura."""
    return ndi.distance_transform_edt(mask) > d_min


def submascara(region, j):
    """Coeficientes del nivel j cuyo bloque de 2^j x 2^j píxeles cae entero dentro de la región."""
    b = 2 ** j
    h, w = region.shape
    return region[:h - h % b, :w - w % b].reshape(h // b, b, w // b, b).all(axis=(1, 3))


def descomponer(z, nivel=NIVELES, wavelet=WAVELET):
    """Detalles de la DWT 2D: {(j, orientación): coeficientes}, con j = 1 el nivel más fino.
    Fuera del cerebro z vale 0, que es la mediana del cerebro (z-score robusto), así el borde salta poco."""
    coefs = pywt.wavedec2(z, wavelet, mode=MODO, level=nivel)
    detalles = {}
    for k, (cH, cV, cD) in enumerate(coefs[1:]):        # coefs[1] es el nivel más grueso
        j = nivel - k
        detalles.update({(j, "H"): cH, (j, "V"): cV, (j, "D"): cD})
    return detalles, coefs[0]


def energias(z, mask, nivel=NIVELES, wavelet=WAVELET, coef_min=COEF_MIN):
    """log10 de la energía media (media de los coeficientes al cuadrado) de cada sub-banda de detalle,
    usando solo los coeficientes dentro de la región profunda. Devuelve un dict con las columnas W{j}_{o}."""
    detalles, _ = descomponer(z, nivel, wavelet)
    region = region_wavelet(mask)
    out = {}
    for j in range(1, nivel + 1):
        m = submascara(region, j)
        for o in ORIENTACIONES:
            c = detalles[(j, o)]
            out[f"W{j}_{o}"] = float(np.log10(np.mean(c[m] ** 2) + 1e-12)) if m.sum() >= coef_min else np.nan
    return out


def extraer(rutas, csv=None, recalcular=False):
    """Energías wavelet de cada ruta (relativa a DATA). Si `csv` existe y tiene las mismas rutas, se carga."""
    rutas = list(rutas)
    if csv is not None and not recalcular:
        try:
            df = pd.read_csv(csv)
            if df["Ruta"].tolist() == rutas:
                return df
        except FileNotFoundError:
            pass
    filas = []
    for r in rutas:
        z, mask = preprocesar(DATA / r)
        filas.append({"Ruta": r, **energias(z, mask)})
    df = pd.DataFrame(filas)
    if csv is not None:
        df.to_csv(csv, index=False)
    return df
