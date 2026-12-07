import numpy as np
from scipy import ndimage as ndi
from skimage import morphology

SIGMA = 15
OFFSET = 1.0
Z_MIN = 1.0
AREA_MIN = 50
EROSION = 3
APERTURA = 2

# Cómo se calcula la media local con la que se compara cada píxel:
#   "con_lcr": la del TPI. Promedia todo el cerebro dentro de la máscara, incluido el líquido cefalorraquídeo (LCR).
#   "sin_lcr": excluye del promedio los píxeles de LCR (z < Z_LCR). Junto a los ventrículos y los surcos el LCR, que
#              en FLAIR es muy oscuro, bajaba la media local y hacía que el tejido normal del borde pareciera
#              hiperintenso. En una muestra de 800 cortes, los controles con alguna marca bajaron de ~18-29 % a ~6-7 %.
MEDIA_LOCAL = "sin_lcr"
Z_LCR = -1.0            # z por debajo del cual un píxel se considera LCR (z-score robusto: mediana 0, IQR 1)


def umbral_adaptativo(z, mask, sigma=SIGMA, offset=OFFSET, z_min=Z_MIN,
                      area_min=AREA_MIN, erosion=EROSION, apertura=APERTURA, media_local=None, z_lcr=Z_LCR):
    """Segmenta lesiones hiperintensas con umbral adaptativo + apertura.

    Un píxel es candidato si supera la media local (gaussiana, calculada solo
    dentro de la máscara cerebral y, con media_local="sin_lcr", sin el LCR) en
    `offset` unidades de z y además z > z_min.
    Luego se aplica apertura morfológica y se descartan regiones de área < area_min.
    """
    media_local = MEDIA_LOCAL if media_local is None else media_local
    if media_local == "con_lcr":
        tejido = mask
    elif media_local == "sin_lcr":
        tejido = mask & (z > z_lcr)
    else:
        raise ValueError(f"media_local desconocida: {media_local}")
    m = tejido.astype(float)

    media = ndi.gaussian_filter(z * m, sigma) / np.maximum(ndi.gaussian_filter(m, sigma), 1e-6)
    interior = ndi.binary_erosion(mask, structure=morphology.disk(erosion))

    seg = (z > media + offset) & (z > z_min) & interior

    if apertura > 0:
        seg = ndi.binary_opening(seg, structure=morphology.disk(apertura))   # saca tiras finas

    return morphology.remove_small_objects(seg, area_min)