"""Clasificación EM vs. control con random forest (notebook 09).

- Entrada: una fila por corte con características numéricas: las del notebook 04 (carga lesional y textura GLCM)
  y, opcionalmente, las de textura por wavelets del notebook 08.
- Modelo: RandomForestClassifier de scikit-learn, con pesos por clase (hay más cortes de control que de EM).
- Validación: las mismas 5 particiones por grupo de paciente que la regla de umbrales (notebook 05) y la CNN
  (notebook 07). Los hiperparámetros se eligen dentro de las particiones de entrenamiento, con una validación
  cruzada interna también por grupo (validación cruzada anidada): la partición de prueba no se usa para elegir nada.
- Interpretación: importancia de cada característica por permutación, medida en la partición de prueba.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, GroupKFold

from src.datos import DATA
from src.clasificacion_umbrales import preparar, auc, metricas
from src.wavelets import COLUMNAS as COLUMNAS_WAVELET

CARPETA_DATOS = DATA.parent.parent      # data/
RUTA_MODELO_FINAL = CARPETA_DATOS / "modelos" / "rf_final.joblib"   # modelo que usa la interfaz (python app.py)

# Características del notebook 04. Se dejan afuera Area_cerebro_px, Frac_cerebro y Area_lesion_px: las dos primeras
# describen el recorte de la imagen y no la enfermedad (el modelo podría usarlas como atajo), y la tercera es
# Area_rel sin normalizar por el tamaño del cerebro.
COLUMNAS_TPI = ["Area_rel", "N_regiones", "Area_media_region_px", "Area_max_region_px",
                "Contraste", "Homogeneidad", "Energia", "Correlacion", "Entropia"]
CONJUNTOS = {"TPI": COLUMNAS_TPI, "TPI+wavelets": COLUMNAS_TPI + COLUMNAS_WAVELET}

N_ARBOLES = 500
GRILLA = {                               # hiperparámetros que se prueban en la validación interna
    "max_depth": [None, 8, 4],           # profundidad máxima de cada árbol (None = sin límite)
    "min_samples_leaf": [1, 5, 20],      # cortes mínimos en cada hoja
    "max_features": ["sqrt", 0.5],       # características sorteadas en cada nodo (raíz del total o la mitad)
}
K_INTERNO = 3
SEMILLA = 0


def cargar_datos():
    """Cortes del notebook 05 (pasaron el descarte, con y y Grupo) con las características wavelet del 08."""
    feat = pd.read_csv(CARPETA_DATOS / "caracteristicas_cortes.csv")
    w = pd.read_csv(CARPETA_DATOS / "caracteristicas_wavelet.csv")
    datos = preparar(feat).merge(w, on="Ruta", how="left")
    return datos


def crear_modelo(semilla=SEMILLA, **params):
    return RandomForestClassifier(n_estimators=N_ARBOLES, class_weight="balanced", n_jobs=-1,
                                  random_state=semilla, **params)


def validacion_cruzada(datos, columnas, particion, grilla=GRILLA, semilla=SEMILLA, verbose=True):
    """Validación cruzada anidada. Para cada partición k:
    1. con las otras 4, una búsqueda en grilla con K_INTERNO particiones internas por grupo elige los
       hiperparámetros de mayor AUC;
    2. se reentrena con esos hiperparámetros y las 4 particiones completas;
    3. se predice la partición k.
    Devuelve (DataFrame con la probabilidad de EM de cada corte, tabla de hiperparámetros elegidos, modelos)."""
    X, y, g = datos[columnas].to_numpy(float), datos["y"].to_numpy(), datos["Grupo"].to_numpy()
    prob = np.full(len(datos), np.nan)
    elegidos, modelos = [], {}
    for k in np.unique(particion):
        tr, te = particion != k, particion == k
        busqueda = GridSearchCV(crear_modelo(semilla), grilla, scoring="roc_auc",
                                cv=GroupKFold(n_splits=K_INTERNO), n_jobs=1, refit=True)
        busqueda.fit(X[tr], y[tr], groups=g[tr])
        modelos[int(k)] = busqueda.best_estimator_
        prob[te] = busqueda.best_estimator_.predict_proba(X[te])[:, 1]
        elegidos.append({"Particion": int(k), **busqueda.best_params_, "AUC_interno": busqueda.best_score_})
        if verbose:
            print(f"Partición {k}: {busqueda.best_params_} (AUC interno = {busqueda.best_score_:.3f})")
    pred = datos[["Ruta", "Clase", "Eje", "Grupo", "y"]].copy()
    pred["Particion"] = particion
    pred["Prob_EM"] = prob
    return pred, pd.DataFrame(elegidos), modelos


def importancia_permutacion(modelos, datos, columnas, particion, n_repeticiones=20, semilla=SEMILLA):
    """Caída media del AUC en la partición de prueba al mezclar al azar cada característica, promediada sobre las
    particiones. Una caída grande significa que el modelo depende de esa característica. Se mide en datos que el
    modelo no vio, a diferencia de la importancia por impureza, que se calcula con los de entrenamiento."""
    X, y = datos[columnas].to_numpy(float), datos["y"].to_numpy()
    filas = []
    for k, m in modelos.items():
        te = particion == k
        r = permutation_importance(m, X[te], y[te], scoring="roc_auc", n_repeats=n_repeticiones,
                                   random_state=semilla, n_jobs=-1)
        filas.append(pd.Series(r.importances_mean, index=columnas, name=k))
    imp = pd.concat(filas, axis=1)
    return pd.DataFrame({"Media": imp.mean(axis=1), "Desvio": imp.std(axis=1)}).sort_values("Media", ascending=False)


def correr_o_cargar(datos, nombre, particion, verbose=True):
    """validacion_cruzada + importancia con el conjunto de características `nombre` (clave de CONJUNTOS). Los
    resultados se guardan en data/rf_*_<nombre>.csv; si ya existen, se cargan (los modelos no se guardan: para
    recalcular la importancia hay que borrar los CSV)."""
    cols = CONJUNTOS[nombre]
    archivos = {a: CARPETA_DATOS / f"rf_{a}_{nombre}.csv" for a in ["predicciones", "hiperparametros", "importancia"]}
    if all(p.exists() for p in archivos.values()):
        pred = pd.read_csv(archivos["predicciones"])
        if len(pred) == len(datos) and (pred["Ruta"].to_numpy() == datos["Ruta"].to_numpy()).all():
            if verbose:
                print(f"[{nombre}] resultados cargados de data/")
            return (pred, pd.read_csv(archivos["hiperparametros"]),
                    pd.read_csv(archivos["importancia"], index_col=0))
    pred, hip, modelos = validacion_cruzada(datos, cols, particion, verbose=verbose)
    imp = importancia_permutacion(modelos, datos, cols, particion)
    pred.to_csv(archivos["predicciones"], index=False)
    hip.to_csv(archivos["hiperparametros"], index=False)
    imp.to_csv(archivos["importancia"])
    return pred, hip, imp


def entrenar_final(datos, nombre="TPI+wavelets", grilla=GRILLA, ruta=RUTA_MODELO_FINAL, semilla=SEMILLA):
    """Modelo final para la interfaz: elige los hiperparámetros con validación cruzada por grupo (5 particiones)
    sobre todos los cortes, lo reentrena con todos y lo guarda en `ruta` junto con la lista de columnas.

    Su rendimiento esperado es el de la validación cruzada anidada (secciones 9.2 y 9.3), no el AUC de esta
    búsqueda, que es optimista porque elige la mejor combinación con los mismos datos con que se mide."""
    cols = CONJUNTOS[nombre]
    X, y, g = datos[cols].to_numpy(float), datos["y"].to_numpy(), datos["Grupo"].to_numpy()
    busqueda = GridSearchCV(crear_modelo(semilla), grilla, scoring="roc_auc", cv=GroupKFold(n_splits=5),
                            n_jobs=1, refit=True).fit(X, y, groups=g)
    paquete = {"modelo": busqueda.best_estimator_, "columnas": cols, "conjunto": nombre,
               "hiperparametros": busqueda.best_params_, "n_cortes": len(datos)}
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(paquete, ruta, compress=3)
    return paquete


def cargar_final(ruta=RUTA_MODELO_FINAL):
    """Modelo final guardado por entrenar_final (dict con modelo, columnas, conjunto e hiperparámetros), o None si
    todavía no se generó."""
    return joblib.load(ruta) if Path(ruta).exists() else None


def probabilidad(paquete, valores):
    """Probabilidad de EM de un corte, a partir de un dict con sus características (las del notebook 04 y las
    wavelets del 08). Los NaN se admiten, como en el entrenamiento."""
    x = np.array([[valores[c] for c in paquete["columnas"]]], dtype=float)
    return float(paquete["modelo"].predict_proba(x)[0, 1])


def resumen(y, prob, umbral=0.5):
    """Métricas de clasificación (EM = positivo) con un umbral de probabilidad, más el AUC."""
    m = metricas(y, np.asarray(prob) > umbral)
    m["AUC"] = auc(np.asarray(y), np.asarray(prob))
    return m


def por_grupo(pred, umbral=0.5):
    """Agrega los cortes de cada grupo de paciente: puntaje = probabilidad media de EM."""
    g = pred.groupby("Grupo").agg(y=("y", "first"), Prob_EM=("Prob_EM", "mean"), n=("Prob_EM", "size"))
    return g, resumen(g["y"], g["Prob_EM"], umbral)


def mcnemar(y, pred_a, pred_b):
    """Prueba de McNemar (exacta, binomial) entre dos clasificadores evaluados sobre los mismos cortes.
    Devuelve (cortes en que solo A acierta, cortes en que solo B acierta, p-valor). Orientativo: los cortes de un
    mismo paciente no son independientes."""
    from scipy.stats import binomtest
    y = np.asarray(y).astype(bool)
    ok_a, ok_b = np.asarray(pred_a, bool) == y, np.asarray(pred_b, bool) == y
    b, c = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, p