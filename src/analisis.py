"""Lógica de la interfaz gráfica: analiza un corte con el pipeline del TP. No depende de Qt.

Une las funciones ya validadas en los notebooks 02 a 09 (preprocesamiento, segmentación, características,
regla de clasificación por umbrales, compresión, textura por wavelets, CNN y random forest) en una sola llamada,
`analizar_corte`.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from src.datos import DATA
from src.compresion import comprimir_jpeg, comprimir_wavelet, calidad_imagen, preprocesar_img
from src.segmentacion import umbral_adaptativo
from src.caracteristicas import medidas_corte, glcm_features, region_profunda, UMBRAL_FRAC
from src.clasificacion_umbrales import REGLA, preparar, ajustar_umbrales
from src.wavelets import energias
from src import random_forest as rf

# Umbrales finales del notebook 05 (percentil 95 de los controles de cada eje, calculado con todos los cortes).
# Están redondeados a 4 decimales; si existe el CSV del notebook 04 se recalculan sin redondear.
UMBRALES_POR_DEFECTO = {
    ("Axial", "Area_rel"): 0.0070, ("Axial", "Entropia"): 6.0005,
    ("Sagital", "Area_rel"): 0.0110, ("Sagital", "Entropia"): 6.0083,
}
CSV_CARACTERISTICAS = DATA.parent.parent / "caracteristicas_cortes.csv"   # data/caracteristicas_cortes.csv
CARPETA_CNN = DATA.parent.parent / "modelos_cnn"     # data/modelos_cnn/<nombre>/particion_<k>.pt (notebook 07)
NOMBRE_CNN = "propia_flair"                          # configuración de la CNN que usa la interfaz (solo FLAIR)

METODOS_COMPRESION = ("Ninguna", "JPEG", "Wavelet")
NOMBRES = {"Area_rel": "Área relativa de lesión", "Entropia": "Entropía (textura)"}


def cargar_umbrales(csv=CSV_CARACTERISTICAS):
    """Devuelve (umbrales, origen). Los umbrales son {(eje, característica): valor} de la regla del notebook 05.
    Si existe `csv` se recalculan con `ajustar_umbrales`; si no (o si falla), se usan los valores por defecto."""
    if Path(csv).exists():
        try:
            return ajustar_umbrales(preparar(pd.read_csv(csv)), REGLA), "recalculados con data/caracteristicas_cortes.csv"
        except Exception:
            pass
    return dict(UMBRALES_POR_DEFECTO), "valores del notebook 05 (redondeados a 4 decimales)"


def cargar_modelo_rf():
    """Devuelve (modelo, origen). El modelo es el random forest final del notebook 09 (sección 9.6), o None si
    todavía no se generó data/modelos/rf_final.joblib: en ese caso la interfaz muestra solo la regla de umbrales."""
    try:
        paquete = rf.cargar_final()
    except Exception as e:                       # archivo dañado o de otra versión de scikit-learn
        return None, f"no se pudo cargar el random forest ({type(e).__name__})"
    if paquete is None:
        return None, "random forest no disponible: correr la sección 9.6 del notebook 09"
    return paquete, f"random forest {paquete['conjunto']} ({len(paquete['columnas'])} características)"


def cargar_modelo_cnn(nombre=NOMBRE_CNN, carpeta=CARPETA_CNN):
    """Devuelve (redes, origen). `redes` es la lista de (red, Config) del notebook 07: una por partición de la
    validación cruzada, cada una entrenada sin una partición de los cortes. Es None si no se pueden cargar (faltan
    los pesos de data/modelos_cnn/ o PyTorch no está instalado): en ese caso la interfaz funciona igual, sin la CNN.

    A diferencia del random forest, no hay una red final entrenada con todos los cortes: la interfaz promedia las
    probabilidades de las 5 redes."""
    archivos = sorted((Path(carpeta) / nombre).glob("particion_*.pt"))
    if not archivos:
        return None, "CNN no disponible: faltan los pesos de data/modelos_cnn/ (se generan en el notebook 07)"
    try:
        from src import cnn                          # PyTorch se importa recién acá: la interfaz abre rápido sin él
        redes = [cnn.cargar_modelo(nombre, int(a.stem.split("_")[1]), carpeta) for a in archivos]
    except Exception as e:                           # PyTorch ausente, pesos dañados o de otra versión
        return None, f"no se pudo cargar la CNN ({type(e).__name__})"
    return redes, f"CNN {nombre} (promedio de {len(redes)} redes)"


def probabilidad_cnn(redes, z, seg):
    """Probabilidad de EM de un corte según la CNN: promedio de las probabilidades de cada red.

    `z` y `seg` son la imagen normalizada y la máscara de lesiones (256 x 256) del corte. Devuelve (promedio,
    lista con la probabilidad de cada red). La entrada se arma con `cnn.a_tensor`, igual que en el entrenamiento
    (con z redondeado a float16, como en `cnn.preparar_arreglos`)."""
    import torch
    from src.cnn import a_tensor
    z16 = z.astype(np.float16)
    probs = []
    with torch.no_grad():
        for red, cfg in redes:
            x = a_tensor(z16, seg, cfg).unsqueeze(0).to(next(red.parameters()).device)
            probs.append(float(torch.sigmoid(red(x)).item()))
    return float(np.mean(probs)), probs


def adivinar_eje(ruta):
    """Eje probable según el nombre del archivo o de su carpeta: 'Sagital' si contiene 'sag' o el nombre empieza
    con 'S' y un número (como 'S1 (12)'); si no, 'Axial'. Es solo la opción inicial: el usuario puede cambiarla."""
    ruta = Path(ruta)
    nombre = ruta.stem.lower()
    if "sag" in str(ruta).lower() or (nombre[:1] == "s" and nombre[1:2].isdigit()):
        return "Sagital"
    return "Axial"


def _comprimir(img, metodo, nivel):
    """Aplica la compresión elegida a la imagen original. `nivel` es la calidad (1-100) en JPEG y el porcentaje de
    coeficientes conservados (0-100) en wavelet. Devuelve (imagen reconstruida, calidad o None)."""
    if metodo == "JPEG":
        rec, _ = comprimir_jpeg(img, int(nivel))
    elif metodo == "Wavelet":
        rec, _ = comprimir_wavelet(img, float(nivel) / 100)
    else:
        return img, None
    return rec, calidad_imagen(img, rec)


def analizar_corte(img, eje, umbrales, metodo="Ninguna", nivel=None, modelo_rf=None, modelo_cnn=None):
    """Corre el pipeline completo sobre un corte (imagen 2D uint8), aplica la regla del notebook 05 y, si se pasan,
    el random forest del notebook 09 (`modelo_rf`, de cargar_modelo_rf) y la CNN del notebook 07 (`modelo_cnn`, de
    cargar_modelo_cnn).

    Pasos: compresión opcional -> preprocesar -> segmentar lesiones -> medidas y textura -> descarte por poco
    cerebro (mismo criterio que el notebook 04) -> regla "Area_rel O Entropía superan el umbral de su eje".
    Con compresión, la regla usa los umbrales fijados con imágenes originales, igual que en el notebook 06.

    Devuelve un dict con las imágenes (`procesada`, `z`, `mascara`, `segmentacion`), `medidas`, `textura`,
    `calidad` (PSNR y SSIM, o None sin compresión), `umbral_frac`, `criterios` (una fila por característica de
    la regla), `veredicto` ('descartado', 'marcado' o 'sin_hallazgos'), `wavelets` (las 9 energías del notebook
    08), `prob_rf` (probabilidad de EM según el random forest) y `prob_cnn` (probabilidad media de EM de las redes
    de la CNN) con `probs_cnn` (la de cada red). Las tres son None si no hay modelo o si el corte se descarta.
    """
    procesada, calidad = _comprimir(img, metodo, nivel)
    z, mascara = preprocesar_img(procesada)
    seg = umbral_adaptativo(z, mascara)
    medidas = medidas_corte(mascara, seg)
    textura = glcm_features(z, region_profunda(mascara, seg))
    ondas = energias(z, mascara)
    valores = {**medidas, **textura, **ondas}

    umbral_frac = UMBRAL_FRAC[eje]
    criterios = []
    for car, sentido in REGLA:
        valor, umbral = valores[car], umbrales[(eje, car)]
        evaluable = not np.isnan(valor)
        criterios.append({"Caracteristica": car, "Valor": valor, "Umbral": umbral,
                          "Evaluable": evaluable, "Supera": bool(evaluable and valor > umbral)})

    if medidas["Frac_cerebro"] < umbral_frac:
        veredicto = "descartado"
    elif any(c["Supera"] for c in criterios):
        veredicto = "marcado"
    else:
        veredicto = "sin_hallazgos"

    evaluar = veredicto != "descartado"      # la CNN y el random forest se entrenaron solo con cortes que pasan el descarte
    prob_rf = rf.probabilidad(modelo_rf, valores) if modelo_rf is not None and evaluar else None
    prob_cnn, probs_cnn = probabilidad_cnn(modelo_cnn, z, seg) if modelo_cnn is not None and evaluar else (None, None)

    return {"eje": eje, "procesada": procesada, "z": z, "mascara": mascara, "segmentacion": seg,
            "medidas": medidas, "textura": textura, "calidad": calidad, "umbral_frac": umbral_frac,
            "criterios": criterios, "veredicto": veredicto, "wavelets": ondas, "prob_rf": prob_rf,
            "prob_cnn": prob_cnn, "probs_cnn": probs_cnn}