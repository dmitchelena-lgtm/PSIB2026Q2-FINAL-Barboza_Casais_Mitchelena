import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology, measure
from skimage.transform import resize
from skimage.restoration import denoise_nl_means
from src.datos import a_gris 

TAM = 256   # lado del cuadrado final (px)

# Filtro de reducción de ruido:
#   "mediana": el del TPI. Filtro de mediana 3x3, usado solo para calcular la máscara; z sale de la imagen sin filtrar.
#   "nlm": Non-Local Means. Filtra la imagen y se usa tanto para la máscara (Otsu) como para calcular z.
FILTRO = "mediana"
H_NLM = 3.0          # intensidad del NLM, en niveles de gris (0-255): más alto suaviza más


def suavizar(img, tam=3):
    """Filtro de mediana tam x tam."""
    return ndi.median_filter(img.astype(float), size=tam)


def nlm(img, h=H_NLM, patch=5, distancia=6):
    """Non-Local Means: reemplaza cada píxel por un promedio de píxeles cuyo entorno (parche de patch x patch)
    se parece al suyo, buscando en una ventana de radio `distancia`. A diferencia de la mediana, que promedia
    vecinos cercanos aunque sean de otro tejido, promedia solo zonas parecidas, así que preserva mejor los bordes
    de las lesiones. `h` regula cuánto se parecen tienen que ser los parches para pesar en el promedio."""
    return denoise_nl_means(img.astype(float), h=h, patch_size=patch, patch_distance=distancia,
                            fast_mode=True, preserve_range=True)


def filtrar(img, metodo=None):
    """Imagen filtrada con el método elegido (por defecto, FILTRO)."""
    metodo = FILTRO if metodo is None else metodo
    if metodo == "mediana":
        return suavizar(img)
    if metodo == "nlm":
        return nlm(img)
    if metodo == "ninguno":
        return img.astype(float)
    raise ValueError(f"filtro desconocido: {metodo}")


def mascara_cerebral(img, radio=6, frac_area=0.25, solidez_min=0.3, metodo=None):
    """Máscara booleana del cerebro: filtrado (mediana o NLM), Otsu, erosión, islas compactas y grandes, relleno y
    dilatación. Devuelve una máscara vacía si ninguna isla es compacta (corte sin cerebro útil)."""
    s = filtrar(img, metodo)
    mask = s > filters.threshold_otsu(s)
    estructura = morphology.disk(radio)
    er = ndi.binary_erosion(mask, structure=estructura)
    lab = measure.label(er)
    compactas = [p for p in measure.regionprops(lab) if p.solidity >= solidez_min]
    if not compactas:
        return np.zeros_like(mask)
    amax = max(p.area for p in compactas)
    conservar = [p.label for p in compactas if p.area >= frac_area * amax]
    m = ndi.binary_fill_holes(np.isin(lab, conservar))
    return ndi.binary_dilation(m, structure=estructura)


def normalizar(img, mask):
    """Z-score: (x - mediana) / IQR, con mediana e IQR calculados solo dentro de la máscara.
    Solo tiene sentido interpretar los valores dentro de la máscara."""
    if not mask.any():
        return np.zeros(img.shape)
    v = img[mask].astype(float)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = (q3 - q1) or 1.0
    return (img.astype(float) - med) / iqr


def a_tamano_comun(arr, tam=TAM, orden=1):
    """Escala manteniendo la proporción (el lado mayor queda en `tam`) y centra en un cuadrado tam x tam, rellenando con ceros."""
    h, w = arr.shape
    f = tam / max(h, w)
    nh, nw = round(h * f), round(w * f)
    chico = resize(arr.astype(float), (nh, nw), order=orden, anti_aliasing=(orden > 0), preserve_range=True)
    out = np.zeros((tam, tam))
    y0, x0 = (tam - nh) // 2, (tam - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = chico
    return out


def preprocesar_img(img, metodo=None):
    """Preprocesamiento de una imagen ya leída. Devuelve (imagen normalizada TAMxTAM, máscara TAMxTAM).
    Con "mediana" (TPI), la mediana se usa solo para la máscara y z sale de la imagen original.
    Con "nlm", la imagen se filtra una vez y de ella salen la máscara (Otsu) y z."""
    metodo = FILTRO if metodo is None else metodo
    if metodo == "nlm":
        base = nlm(img)
        m = mascara_cerebral(base, metodo="ninguno")      # ya está filtrada: Otsu directo
    else:
        base = img
        m = mascara_cerebral(img, metodo=metodo)
    z = a_tamano_comun(np.where(m, normalizar(base, m), 0))
    return z, a_tamano_comun(m, orden=0) > 0.5


def preprocesar(ruta, metodo=None):
    """Pipeline completo de preprocesamiento. Devuelve (imagen normalizada TAMxTAM, máscara TAMxTAM)."""
    return preprocesar_img(a_gris(ruta), metodo)