"""Clasificación EM vs. control con una red neuronal convolucional propia (notebook 07).

- Entrada: los cortes ya preprocesados por el pipeline clásico (notebook 02: mediana, máscara cerebral, z-score
  robusto, 256 x 256) y, opcionalmente, la máscara de lesiones del umbral adaptativo (notebook 03). #FALTA MODIFICAR CON NLM
- Modelo: RedPropia, una CNN diseñada por el grupo y entrenada desde cero (sin pesos preentrenados).
- Validación: las mismas 5 particiones por grupo de paciente que la regla de umbrales del notebook 05. Dentro de
  cada partición de entrenamiento se separa ~15 % de los grupos para validación interna (elección de la época).
- Interpretación: Grad-CAM sobre el último bloque convolucional, y la fracción del mapa que cae dentro de las
  lesiones segmentadas.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.v2.functional as TF

from src.datos import DATA
from src.preproceso import preprocesar
from src.segmentacion import umbral_adaptativo
from src.caracteristicas import Z_RANGO
from src.clasificacion_umbrales import auc, metricas

CARPETA_DATOS = DATA.parent.parent                       # data/
CACHE_ARREGLOS = CARPETA_DATOS / "cnn_arreglos.npz"      # cortes preprocesados (se genera la primera vez)
CARPETA_MODELOS = CARPETA_DATOS / "modelos_cnn"          # pesos de cada partición (para Grad-CAM)


@dataclass
class Config:
    canales: str = "flair"                    # "flair" (1 canal) o "flair+lesion" (agrega la máscara de lesiones)
    filtros: tuple = (16, 32, 64, 128, 256)   # filtros de cada bloque convolucional (uno por bloque)
    dropout: float = 0.3                      # dropout antes de la capa final
    dropout_conv: float = 0.1                 # dropout espacial en los bloques 3 en adelante
    epocas: int = 30
    lote: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    frac_validacion: float = 0.15             # fracción de grupos de entrenamiento para elegir la mejor época
    rotacion: float = 10.0                    # grados (aumento de datos)
    traslacion: int = 10                      # px (aumento de datos)
    semilla: int = 0

    @property
    def nombre(self):
        """Nombre corto para archivos y tablas: "propia_flair" o "propia_flair+lesion"."""
        return f"propia_{self.canales}"


def dispositivo():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fijar_semilla(semilla):
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)


def csv_predicciones(cfg):
    return CARPETA_DATOS / f"cnn_predicciones_{cfg.nombre}.csv"


def csv_historial(cfg):
    return CARPETA_DATOS / f"cnn_historial_{cfg.nombre}.csv"


# ----------------------------------------------------------------------------------------------------------
# 1. Datos
# ----------------------------------------------------------------------------------------------------------

def preparar_arreglos(datos, cache=None, recalcular=False):
    """Preprocesa (notebook 02) y segmenta (notebook 03) cada corte de `datos` (columna Ruta, relativa a DATA).

    Devuelve un dict con z (N x 256 x 256, float16), mascara y lesion (bool). Se guarda en `cache` (por defecto
    data/cnn_arreglos.npz) y, si ya existe con las mismas rutas, se carga en lugar de recalcular.
    """
    cache = CACHE_ARREGLOS if cache is None else cache
    rutas = datos["Ruta"].to_numpy().astype(str)
    if Path(cache).exists() and not recalcular:
        c = np.load(cache, allow_pickle=False)
        if len(c["rutas"]) == len(rutas) and (c["rutas"] == rutas).all():
            return {k: c[k] for k in ["z", "mascara", "lesion"]}
    z, mascara, lesion = [], [], []
    for r in rutas:
        zi, mi = preprocesar(DATA / r)
        z.append(zi.astype(np.float16))
        mascara.append(mi)
        lesion.append(umbral_adaptativo(zi, mi))
    arr = {"z": np.stack(z), "mascara": np.stack(mascara), "lesion": np.stack(lesion)}
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, rutas=rutas, **arr)
    return arr


def n_canales(cfg):
    return {"flair": 1, "flair+lesion": 2}[cfg.canales]


def a_tensor(z, lesion, cfg):
    """Arma la entrada de la red (C x 256 x 256): z llevado a [0, 1] dentro de Z_RANGO (el mismo rango que la GLCM
    del notebook 04) y luego a [-1, 1]. Con "flair+lesion" se agrega la máscara de lesiones como segundo canal."""
    if cfg.canales not in ("flair", "flair+lesion"):
        raise ValueError(f"canales desconocido: {cfg.canales}")
    zmin, zmax = Z_RANGO
    zn = torch.from_numpy(np.clip((z.astype(np.float32) - zmin) / (zmax - zmin), 0, 1))
    x = zn.unsqueeze(0) if cfg.canales == "flair" else torch.stack([zn, torch.from_numpy(lesion.astype(np.float32))])
    return x * 2 - 1


def valor_fondo(cfg):
    """Valor de cada canal para un píxel de fondo (z = 0 y sin lesión), para rellenar al rotar o trasladar."""
    cero = np.zeros((1, 1), np.float32)
    return a_tensor(cero, cero, cfg).flatten().tolist()


class Cortes(torch.utils.data.Dataset):
    """Dataset de cortes. Con `aumentar`, aplica una rotación y traslación chicas al azar y, solo en axial,
    espejado izquierda-derecha (en sagital el espejado invertiría adelante-atrás, que no es anatómico)."""

    def __init__(self, arreglos, indices, y, ejes, cfg, aumentar=False):
        self.a, self.idx, self.y, self.ejes = arreglos, np.asarray(indices), np.asarray(y), np.asarray(ejes)
        self.cfg, self.aumentar, self.fondo = cfg, aumentar, valor_fondo(cfg)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        x = a_tensor(self.a["z"][j], self.a["lesion"][j], self.cfg)
        if self.aumentar:
            if self.ejes[j] == "Axial" and torch.rand(1).item() < 0.5:
                x = TF.horizontal_flip(x)
            ang = float(np.random.uniform(-self.cfg.rotacion, self.cfg.rotacion))
            tx, ty = np.random.randint(-self.cfg.traslacion, self.cfg.traslacion + 1, size=2)
            x = TF.affine(x, angle=ang, translate=[int(tx), int(ty)], scale=1.0, shear=[0.0], fill=self.fondo)
        return x, torch.tensor(float(self.y[j]))


# ----------------------------------------------------------------------------------------------------------
# 2. Red propia
# ----------------------------------------------------------------------------------------------------------

def bloque_conv(c_in, c_out, p_dropout=0.0):
    """Bloque convolucional: (convolución 3x3 + normalización por lote + ReLU) x 2 y max pooling 2x2, que reduce la
    imagen a la mitad. Opcionalmente, dropout espacial (apaga mapas de características enteros al azar)."""
    capas = [
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    ]
    if p_dropout > 0:
        capas.append(nn.Dropout2d(p_dropout))
    return nn.Sequential(*capas)


class RedPropia(nn.Module):
    """CNN diseñada por el grupo, entrenada desde cero.

    Con 5 bloques: 256x256 -> 128 -> 64 -> 32 -> 16 -> 8x8 (con 16, 32, 64, 128 y 256 mapas)
    -> promedio global (un número por mapa) -> dropout -> capa lineal -> 1 logit; sigmoid(logit) = P(EM).

    - Las convoluciones aprenden filtros 2D: las primeras, bordes y cambios de intensidad; las siguientes, texturas
      y formas (por ejemplo, hiperintensidades redondeadas en la sustancia blanca).
    - El promedio global hace que la decisión no dependa de dónde está la lesión en el corte, y usa muchos menos
      parámetros que aplanar el mapa de 8x8.
    - La normalización por lote, el dropout y el weight decay reducen el sobreajuste, importante con ~2700 cortes.
    Grad-CAM se calcula sobre el último bloque (`capa_cam`), cuya salida es de 8x8.
    """

    def __init__(self, canales_entrada=1, filtros=(16, 32, 64, 128, 256), dropout=0.3, dropout_conv=0.1):
        super().__init__()
        cs = [canales_entrada, *filtros]
        self.bloques = nn.Sequential(*[bloque_conv(a, b, dropout_conv if i >= 2 else 0.0)
                                       for i, (a, b) in enumerate(zip(cs[:-1], cs[1:]))])
        self.clasificador = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                          nn.Linear(filtros[-1], 1))
        for m in self.modules():                     # inicialización de He, adecuada para ReLU
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    @property
    def capa_cam(self):
        return self.bloques[-1]

    def forward(self, x):
        return self.clasificador(self.bloques(x))


def crear_modelo(cfg):
    return RedPropia(n_canales(cfg), tuple(cfg.filtros), cfg.dropout, cfg.dropout_conv)


def contar_parametros(modelo):
    """Cantidad de parámetros entrenables."""
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------------------------------------
# 3. Entrenamiento y validación cruzada
# ----------------------------------------------------------------------------------------------------------

@torch.no_grad()
def predecir(modelo, arreglos, indices, y, ejes, cfg, lote=64):
    """Probabilidad de EM de cada corte de `indices`."""
    dev = dispositivo()
    modelo.eval()
    dl = torch.utils.data.DataLoader(Cortes(arreglos, indices, y, ejes, cfg), batch_size=lote, shuffle=False)
    return np.concatenate([torch.sigmoid(modelo(x.to(dev)).squeeze(1)).cpu().numpy() for x, _ in dl])


def separar_validacion(grupos, y, frac, semilla):
    """Máscara booleana de validación interna: ~`frac` de los grupos de cada clase, enteros."""
    clase = pd.Series(np.asarray(y), index=np.asarray(grupos)).groupby(level=0).first()
    rng = np.random.default_rng(semilla)
    val = set()
    for c in sorted(clase.unique()):
        gs = np.array(sorted(clase[clase == c].index))
        rng.shuffle(gs)
        val.update(gs[:max(1, round(frac * len(gs)))])
    return np.isin(np.asarray(grupos), list(val))


def entrenar(arreglos, idx_tr, idx_val, y, ejes, cfg, verbose=True):
    """Entrena una red con idx_tr y devuelve (modelo con los pesos de la época de mayor AUC en idx_val, historial).

    Pérdida: entropía cruzada binaria, con más peso a EM para compensar que hay más controles. Optimizador AdamW
    con tasa de aprendizaje que baja como un coseno a lo largo de las épocas."""
    dev = dispositivo()
    modelo = crear_modelo(cfg).to(dev)
    ytr = np.asarray(y)[idx_tr]
    pos_weight = torch.tensor([(ytr == 0).sum() / max((ytr == 1).sum(), 1)], device=dev)
    perdida = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(modelo.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epocas)
    dl = torch.utils.data.DataLoader(Cortes(arreglos, idx_tr, y, ejes, cfg, aumentar=True),
                                     batch_size=cfg.lote, shuffle=True, num_workers=2, drop_last=True)
    yval = np.asarray(y)[idx_val]
    mejor, mejor_estado, hist = -np.inf, None, []
    for ep in range(cfg.epocas):
        t0 = time.time()
        modelo.train()
        total, n = 0.0, 0
        for x, t in dl:
            x, t = x.to(dev), t.to(dev)
            opt.zero_grad()
            l = perdida(modelo(x).squeeze(1), t)
            l.backward()
            opt.step()
            total += l.item() * len(t)
            n += len(t)
        sched.step()
        p = predecir(modelo, arreglos, idx_val, y, ejes, cfg)
        a = auc(yval, p) if len(np.unique(yval)) == 2 else np.nan
        hist.append({"Epoca": ep + 1, "Perdida_entrenamiento": total / max(n, 1), "AUC_validacion": a,
                     "Segundos": time.time() - t0})
        if verbose:
            print(f"  época {ep + 1:2d}: pérdida = {total / max(n, 1):.4f}, AUC validación = {a:.3f} "
                  f"({time.time() - t0:.0f} s)")
        if mejor_estado is None or (not np.isnan(a) and a > mejor):
            mejor, mejor_estado = a, copy.deepcopy(modelo.state_dict())
    modelo.load_state_dict(mejor_estado)
    return modelo, pd.DataFrame(hist)


def validacion_cruzada(datos, arreglos, particion, cfg, guardar_modelos=True, verbose=True):
    """Entrena una red por partición (con las otras 4) y predice la partición de prueba.

    `datos` necesita las columnas Ruta, Clase, Eje, Grupo e y (salen de clasificacion_umbrales.preparar).
    Devuelve (DataFrame con la probabilidad de EM de cada corte, historial de entrenamiento de las particiones).
    Los pesos se guardan en data/modelos_cnn/<nombre>/particion_<k>.pt.
    """
    fijar_semilla(cfg.semilla)
    y, grupos, ejes = datos["y"].to_numpy(), datos["Grupo"].to_numpy(), datos["Eje"].to_numpy()
    prob = np.full(len(datos), np.nan)
    hists = []
    carpeta = CARPETA_MODELOS / cfg.nombre
    if guardar_modelos:
        carpeta.mkdir(parents=True, exist_ok=True)
    for k in np.unique(particion):
        te = np.flatnonzero(particion == k)
        tr_total = np.flatnonzero(particion != k)
        val = separar_validacion(grupos[tr_total], y[tr_total], cfg.frac_validacion, cfg.semilla + int(k))
        idx_tr, idx_val = tr_total[~val], tr_total[val]
        if verbose:
            print(f"[{cfg.nombre}] partición {k}: {len(idx_tr)} entrenamiento, {len(idx_val)} validación, "
                  f"{len(te)} prueba")
        modelo, h = entrenar(arreglos, idx_tr, idx_val, y, ejes, cfg, verbose)
        prob[te] = predecir(modelo, arreglos, te, y, ejes, cfg)
        hists.append(h.assign(Particion=int(k)))
        if guardar_modelos:
            d = asdict(cfg)
            d["filtros"] = list(cfg.filtros)
            torch.save({"estado": modelo.state_dict(), "config": d}, carpeta / f"particion_{k}.pt")
    pred = datos[["Ruta", "Clase", "Eje", "Grupo", "y"]].copy()
    pred["Particion"] = particion
    pred["Prob_EM"] = prob
    return pred, pd.concat(hists, ignore_index=True)


def correr_o_cargar(datos, arreglos, particion, cfg, guardar_modelos=True):
    """validacion_cruzada con resultados guardados en data/: si los CSV de esta configuración ya existen, se cargan
    en lugar de reentrenar (para reentrenar, borrarlos)."""
    cp, ch = csv_predicciones(cfg), csv_historial(cfg)
    if cp.exists() and ch.exists():
        pred, hist = pd.read_csv(cp), pd.read_csv(ch)
        if len(pred) != len(datos) or (pred["Ruta"].to_numpy() != datos["Ruta"].to_numpy()).any():
            raise ValueError(f"{cp.name} no corresponde a estos cortes: borrarlo y volver a correr")
        print(f"[{cfg.nombre}] resultados cargados de {cp.name}")
        return pred, hist
    pred, hist = validacion_cruzada(datos, arreglos, particion, cfg, guardar_modelos)
    pred.to_csv(cp, index=False)
    hist.to_csv(ch, index=False)
    return pred, hist


def cargar_modelo(nombre, k, carpeta=None):
    """Modelo (y su Config) de la configuración `nombre`, entrenado sin la partición k."""
    carpeta = CARPETA_MODELOS if carpeta is None else carpeta
    d = torch.load(Path(carpeta) / nombre / f"particion_{k}.pt", map_location=dispositivo())
    c = dict(d["config"])
    c["filtros"] = tuple(c["filtros"])
    cfg = Config(**c)
    m = crear_modelo(cfg)
    m.load_state_dict(d["estado"])
    return m.to(dispositivo()).eval(), cfg


# ----------------------------------------------------------------------------------------------------------
# 4. Evaluación
# ----------------------------------------------------------------------------------------------------------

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
    Cuenta los cortes en que solo uno de los dos acierta. Devuelve (solo A acierta, solo B acierta, p-valor).
    Los cortes de un mismo paciente no son independientes, así que el p-valor es orientativo."""
    from scipy.stats import binomtest
    y = np.asarray(y).astype(bool)
    ok_a, ok_b = np.asarray(pred_a, bool) == y, np.asarray(pred_b, bool) == y
    b, c = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, p


# ----------------------------------------------------------------------------------------------------------
# 5. Grad-CAM
# ----------------------------------------------------------------------------------------------------------

def grad_cam(modelo, x):
    """Grad-CAM (Selvaraju et al., 2017) sobre el último bloque convolucional, para la salida EM.

    x: tensor C x H x W. Devuelve (mapa H x W en [0, 1], probabilidad de EM). Cada mapa de activación del último
    bloque (8 x 8) se pondera por el promedio espacial del gradiente del logit respecto de él; se suma, se aplica
    ReLU y se interpola al tamaño de la imagen."""
    act, grad = {}, {}
    capa = modelo.capa_cam
    h1 = capa.register_forward_hook(lambda m, i, o: act.__setitem__("a", o))
    h2 = capa.register_full_backward_hook(lambda m, gi, go: grad.__setitem__("g", go[0]))
    try:
        modelo.eval()
        xb = x.unsqueeze(0).to(next(modelo.parameters()).device).requires_grad_(True)
        logit = modelo(xb).squeeze()
        modelo.zero_grad()
        logit.backward()
        pesos = grad["g"].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((pesos * act["a"]).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cam.detach().cpu().numpy(), torch.sigmoid(logit).item()
    finally:
        h1.remove()
        h2.remove()


def medidas_cam(cam, mascara, lesion):
    """Dónde se concentra el mapa de Grad-CAM:
    - Frac_fuera_cerebro: fracción del mapa fuera de la máscara cerebral (alta = la red mira el fondo o el borde).
    - Frac_en_lesion: fracción del mapa (dentro del cerebro) que cae en las lesiones segmentadas.
    - Frac_area_lesion: fracción del cerebro que es lesión (lo que daría un mapa uniforme).
    - Enriquecimiento: Frac_en_lesion / Frac_area_lesion (> 1 = la red mira las lesiones más que al azar).
    """
    total = cam.sum()
    en_cerebro = cam[mascara].sum()
    area_les = lesion.sum() / max(mascara.sum(), 1)
    frac_les = cam[lesion].sum() / en_cerebro if en_cerebro > 0 else np.nan
    return {
        "Frac_fuera_cerebro": float(1 - en_cerebro / total) if total > 0 else np.nan,
        "Frac_en_lesion": float(frac_les),
        "Frac_area_lesion": float(area_les),
        "Enriquecimiento": float(frac_les / area_les) if area_les > 0 else np.nan,
    }


def cam_de_cortes(nombre, pred, arreglos, indices):
    """Grad-CAM de la configuración `nombre` para cada corte de `indices` (posiciones en pred/arreglos), usando el
    modelo de la partición en la que el corte fue de prueba (una red que no lo vio).
    Devuelve (DataFrame de medidas, dict índice -> mapa)."""
    filas, mapas, modelos = [], {}, {}
    for i in indices:
        k = int(pred["Particion"].iloc[i])
        if k not in modelos:
            modelos[k] = cargar_modelo(nombre, k)
        modelo, cfg = modelos[k]
        cam, p = grad_cam(modelo, a_tensor(arreglos["z"][i], arreglos["lesion"][i], cfg))
        mapas[i] = cam
        filas.append({"indice": i, "Ruta": pred["Ruta"].iloc[i], "Clase": pred["Clase"].iloc[i], "Prob_EM": p,
                      **medidas_cam(cam, arreglos["mascara"][i], arreglos["lesion"][i])})
    return pd.DataFrame(filas), mapas