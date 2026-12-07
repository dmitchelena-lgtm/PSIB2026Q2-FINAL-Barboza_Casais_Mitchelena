# PSIB 2026 2C — TPI Grupo 07 (entrega final)

**Detección de lesiones de esclerosis múltiple en resonancia magnética FLAIR y clasificación EM vs. control**

16.63 Procesamiento de Señales e Imágenes Biomédicas — ITBA, 2.º cuatrimestre 2026
Tobías Barboza · Martina Casais · Dolores Mitchelena

---

## Objetivo

Construir un pipeline de procesamiento de imágenes que:

1. aísle el cerebro y normalice la intensidad de cortes FLAIR 2D;
2. segmente las lesiones hiperintensas compatibles con esclerosis múltiple (EM);
3. extraiga características de cada corte (carga lesional y textura de la sustancia blanca) y las compare entre pacientes con EM y controles;
4. clasifique los cortes como EM o control con una regla de umbrales, sin aprendizaje automático;
5. evalúe si la segmentación y la clasificación **sobreviven a la compresión** con pérdida (JPEG y wavelets);
6. reúna todo en una **interfaz gráfica** que analiza un corte a la vez.

En la **entrega final** se agregan tres métodos de clasificación, que se comparan con la regla de umbrales usando las mismas particiones:

7. una **red neuronal convolucional propia**, entrenada desde cero sobre los cortes preprocesados e interpretada con **Grad-CAM**;
8. **características de textura por wavelets**: energía de los coeficientes de detalle de la transformada wavelet discreta 2D;
9. un **random forest** que combina las características del TPI con las de wavelets.

## Datos

**Multiple Sclerosis Dataset** de Kaggle (Macin et al., 2022): 3427 cortes FLAIR en PNG, ya recortados, de 131 sujetos (72 con EM y 59 controles), en cortes axiales y sagitales. Las imágenes se adquirieron en 2021 en la Facultad de Medicina de la Universidad Özal (Turquía).

| | Axial | Sagital |
|---|---|---|
| Control | 1002 | 1014 |
| EM | 650 | 761 |

Enlace: <https://www.kaggle.com/datasets/buraktaci/multiple-sclerosis>

**El dataset ya está incluido en el repo**, en `data/multiple-sclerosis/MS/`, así que no hace falta descargarlo. La estructura es:

```
data/
└── multiple-sclerosis/
    └── MS/
        ├── Control Axial_crop/
        ├── Control Saggital_crop/     («Saggital» con doble g, como viene en el dataset)
        ├── MS Axial_crop/
        └── MS Saggital_crop/
```

**Dos características del dataset condicionan todo el análisis:**
- **No hay ground truth de lesiones.** La segmentación solo se puede evaluar de forma cualitativa o por consistencia.
- **En EM no hay ID de paciente.** Los archivos se llaman `A1 (n)` y `S1 (n)`, con un contador continuo. En Control, parte de los archivos sí tiene ID (`kontrol <ID> (<corte>)`).

## Instalación

Requiere **Python 3.11 o superior** (lo exige `scikit-image` 0.26).

```bash
git clone https://github.com/dmitchelena-lgtm/PSIB2026Q2-FINAL-Barboza_Casais_Mitchelena.git
cd PSIB2026Q2-FINAL-Barboza_Casais_Mitchelena
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Cómo reproducir los resultados

Correr los notebooks **en orden**, desde la carpeta `Notebooks/`, reiniciando el kernel antes de cada uno (*Restart Kernel and Run All*).

| Notebook | Qué hace | Genera | Tiempo aprox. (de cero) |
|---|---|---|---|
| `01_EXPLORACION` | Inventario, formatos, estructura por paciente, histogramas | — | < 1 min |
| `02_PREPROCESAMIENTO` | Suavizado, máscara cerebral, normalización, tamaño común | — | < 1 min |
| `03_SEGMENTACION` | Comparación de tres métodos de segmentación | — | ~ 2 min |
| `04_CARACTERISTICAS` | Medidas por corte, descarte de cortes, estadística EM vs. control, textura GLCM | `data/caracteristicas_cortes.csv` | 15–20 min |
| `05_CLASIFICACION_UMBRALES` | Regla de clasificación por umbrales y su validación | — | < 1 min |
| `06_COMPRESION` | JPEG y wavelets: calidad de imagen y efecto sobre segmentación y clasificación | `data/compresion_muestra.csv` | 10–20 min |
| `07_CNN` | Red neuronal convolucional propia: entrenamiento con validación cruzada por grupo, comparación con la regla de umbrales y Grad-CAM | `data/cnn_*` (predicciones e historial) y `data/modelos_cnn/` (pesos) | 20–40 min con GPU; varias horas en CPU |
| `08_WAVELETS` | Textura por transformada wavelet discreta 2D: energía de las sub-bandas de detalle, comparación EM vs. control y relación con la GLCM | `data/caracteristicas_wavelet.csv` | ~ 15 min |
| `09_RANDOM_FOREST` | Random forest con las características del TPI, con y sin wavelets: validación cruzada anidada, importancia por permutación, comparación con la regla y modelo final para la interfaz | `data/rf_*.csv` y `data/modelos/rf_final.joblib` | ~ 10 min + 2 min (modelo final) |

- **Dependencias entre notebooks:**
  - el 05 y el 06 leen el CSV que genera el 04, y el 06 usa además la regla del 05;
  - el 07 usa el CSV del 04 y las particiones y la regla del 05;
  - el 08 usa el CSV del 04;
  - el 09 usa los CSV del 04 y del 08 y las particiones del 05.
- **El 07 conviene correrlo en Google Colab con GPU** (*Entorno de ejecución → Cambiar tipo de entorno → GPU T4*). La primera celda clona el repo e instala lo necesario. Para conservar los resultados y los pesos, descargarlos de Colab a `data/`.
- **Resultados ya incluidos:** los CSV de resultados y los modelos entrenados (CNN y random forest) ya están en `data/`. Si existen, los notebooks los cargan en lugar de recalcular, así que todos corren en pocos minutos. **Para recalcular desde cero, hay que borrar los archivos correspondientes de `data/`.** Lo único que no se sube es el caché de cortes preprocesados de la CNN (`data/cnn_arreglos.npz`), que el 07 regenera la primera vez.
- Las celdas largas (extracción del 04 y del 08, pipeline sobre imágenes comprimidas del 06) no muestran avance hasta terminar: no hay que interrumpirlas.

## Interfaz gráfica

Desde la raíz del repo:

```bash
python app.py
```

La interfaz (PySide6 + pyqtgraph) aplica el pipeline completo a **un corte a la vez**.

**Uso:**
1. **Cargar corte…**: elegir una imagen (PNG, JPG, BMP o TIFF). Puede ser cualquier corte de `data/multiple-sclerosis/MS/`.
2. **Eje**: se propone automáticamente según el nombre del archivo (`S1 (n)` o «sag» → sagital; el resto → axial). Se puede cambiar a mano, y conviene revisarlo, porque los umbrales dependen del eje.
3. **Compresión previa** (opcional): ninguna, JPEG (calidad de 1 a 100) o wavelet (de 0,5 % a 20 % de coeficientes conservados). Sirve para ver en un caso concreto el efecto que estudia el notebook 06.
4. **Analizar**: se ejecuta automáticamente al cargar el corte, y de nuevo cada vez que se aprieta el botón.
5. **Guardar captura…**: guarda la ventana como PNG.

**Qué muestra:**
- **Tres paneles:** el corte original (o el comprimido), la máscara cerebral (contorno celeste) y las lesiones detectadas (en rojo).
- **Un veredicto de la regla de umbrales:**
  - **«Corte marcado: hallazgos compatibles con EM»:** la fracción de cerebro segmentada como lesión (`Area_rel`) o la entropía de la sustancia blanca superan el umbral del eje;
  - **«Sin hallazgos por encima de los umbrales»:** ninguna de las dos lo supera;
  - **«Corte descartado: poco cerebro en el corte»:** el corte es de un extremo de la cabeza y no se analiza (mismo criterio que el notebook 04).
- **La probabilidad de EM del random forest** (notebook 09, con las características del 04 y las wavelets del 08), con la clase que corresponde con un umbral de 0,5: «compatible con EM» o «compatible con control». No se calcula en los cortes descartados.
- **Una tabla** con cada medida, su valor, su umbral y si lo supera; además, la cantidad de regiones detectadas, el área de lesión y el área de la región más grande, en píxeles.
- **PSNR y SSIM** contra la imagen original, si se aplicó compresión.

**Random forest:** la interfaz carga el modelo final de `data/modelos/rf_final.joblib`, que genera la sección 9.6 del notebook 09. Si el archivo no existe, la interfaz funciona igual pero muestra solo la regla de umbrales. Como ese modelo se entrenó con todos los cortes del dataset, sus probabilidades sobre esos mismos cortes son optimistas: el rendimiento esperado es el de la validación cruzada del notebook 09.

**Umbrales:** la barra de estado indica de dónde salen. Si existe `data/caracteristicas_cortes.csv` (generado por el notebook 04), se recalculan a partir de él. Si no, se usan los valores del notebook 05 redondeados a 4 decimales. En los dos casos, el resultado prácticamente no cambia.

> **No es una herramienta diagnóstica.** Por corte, la regla detecta alrededor del 58 % de los cortes de EM y acierta alrededor del 90 % de los controles; el random forest, alrededor del 70 % y el 91 %. Un corte sin hallazgos no descarta EM.

## Estructura del repo

```
├── app.py                 # lanza la interfaz gráfica
├── Notebooks/             # desarrollo experimental, en orden (incluye las pruebas descartadas)
├── src/                   # funciones del pipeline final, validadas en los notebooks
│   ├── datos.py                    # inventario del dataset y lectura en grises
│   ├── preproceso.py               # mediana 3×3 (o NLM, evaluado y descartado), máscara cerebral, z-score robusto, 256×256
│   ├── segmentacion.py             # umbral adaptativo (media local sin LCR) + apertura
│   ├── caracteristicas.py          # medidas por corte, descarte, textura GLCM
│   ├── clasificacion_umbrales.py   # grupos de paciente, umbrales, regla de decisión, validación
│   ├── compresion.py               # JPEG, wavelets, PSNR/SSIM, Dice, pipeline sobre imágenes comprimidas
│   ├── cnn.py                      # red neuronal convolucional propia, entrenamiento, validación cruzada y Grad-CAM
│   ├── wavelets.py                 # energía de las sub-bandas de detalle de la DWT 2D (textura)
│   ├── random_forest.py            # random forest: validación cruzada anidada, importancia, modelo final
│   ├── analisis.py                 # análisis de un corte para la interfaz: regla de umbrales y random forest (sin Qt)
│   └── interfaz.py                 # ventana de la interfaz (PySide6 + pyqtgraph)
├── data/                  # dataset, CSV de resultados y modelos entrenados
└── requirements.txt
```

Cada notebook sigue la misma estructura: un subtítulo por sección, celdas con las pruebas (las que no funcionaron no se borran) y un texto de cierre con lo que se hizo, la conclusión y las limitaciones.

## Método

1. **Preprocesamiento** (notebook 02):
   - filtro de mediana 3×3, que se usa solo para calcular la máscara;
   - máscara cerebral: umbral de Otsu, erosión (radio 6), selección de las islas compactas y grandes, relleno de huecos y dilatación;
   - normalización z-score robusta (mediana e IQR calculados dentro de la máscara);
   - redimensionado a 256 × 256 px preservando la proporción.

   Como alternativa a la mediana se evaluó un filtro **Non-Local Means** (NLM). Se descartó porque, con los parámetros de segmentación del TPI, casi duplicó los falsos positivos en controles (13 % frente a 7 %) y no mejoró la clasificación.
2. **Segmentación** (notebook 03): **umbral adaptativo**. Un píxel es candidato a lesión si cumple dos condiciones:
   - supera en 1 unidad de z la media de su entorno (gaussiana con σ = 15 px, calculada dentro de la máscara);
   - tiene z > 1.

   La media local excluye los píxeles de líquido cefalorraquídeo (z < −1). En FLAIR el LCR es muy oscuro y bajaba la media cerca de los ventrículos y los surcos. Después se aplica una apertura de radio 2 y se descartan las regiones de menos de 50 px. Se eligió frente a *region growing* (demasiado conservador) y a textura + k-means (sobresegmenta).
3. **Características** (notebook 04):
   - fracción de cerebro en el corte;
   - número de regiones;
   - área de lesión absoluta (px) y relativa al cerebro (`Area_rel`);
   - área media y máxima de las regiones;
   - textura de la región profunda del cerebro sin lesiones (GLCM: contraste, homogeneidad, energía, correlación y entropía).
4. **Descarte de cortes** (notebook 04): se excluyen los cortes de los extremos de la cabeza, con fracción de cerebro menor que 0,17 (axial) o 0,13 (sagital). El umbral es el mismo para las dos clases.
5. **Clasificación por umbrales** (notebook 05), **sin aprendizaje automático**: un corte es EM si `Area_rel` **o** la entropía superan el **percentil 95 de los controles** de su eje. Con ese percentil se acepta de antemano alrededor de un 5 % de falsos positivos por característica. La regla se evalúa con validación cruzada en 5 particiones, manteniendo juntos los cortes de cada paciente (aproximado en EM). **Estas mismas 5 particiones se usan para evaluar la CNN y el random forest.**
6. **Compresión** (notebook 06): JPEG (calidad 95 a 5) y wavelets biortogonales 9/7 (20 % a 0,5 % de los coeficientes) sobre una muestra de 300 cortes. Se mide la calidad de imagen y se repite el pipeline sobre cada versión comprimida.
7. **Red neuronal convolucional** (notebook 07):
   - **Arquitectura:** CNN propia entrenada desde cero, con cinco bloques convolucionales (dos convoluciones 3×3 con normalización por lote y ReLU, y max pooling 2×2), promedio global, dropout y una salida (probabilidad de EM).
   - **Entrada:** el corte preprocesado del paso 1.
   - **Entrenamiento:** entropía cruzada binaria con peso por clase, AdamW, aumento de datos (rotación, traslación y espejado en axial) y elección de la mejor época con una validación interna por grupo.
   - **Interpretación:** **Grad-CAM** muestra qué zonas del corte usa la red, y se mide cuánto coinciden con las lesiones segmentadas.
8. **Textura por wavelets** (notebook 08):
   - **Descomposición:** transformada wavelet discreta 2D (biortogonal 9/7, 3 niveles) del corte preprocesado.
   - **Características:** para cada una de las 9 sub-bandas de detalle (escalas de ~2, ~4 y ~8 px; orientaciones horizontal, vertical y diagonal), el log10 de la energía media de los coeficientes dentro de la región profunda del cerebro.
   - **Diferencia con la GLCM:** la región incluye las lesiones, así que estas características no dependen de la segmentación.
9. **Random forest** (notebook 09):
   - **Modelo:** 500 árboles con pesos por clase, con dos conjuntos de características: las 9 del TPI (carga lesional y GLCM) y esas mismas más las 9 de wavelets.
   - **Hiperparámetros:** profundidad, tamaño mínimo de hoja y características por nodo, elegidos con **validación cruzada anidada** por grupo, de modo que la partición de prueba nunca se usa para elegir nada.
   - **Interpretación:** importancia de cada característica por permutación, medida en la partición de prueba.

## Resultados principales

- **EM vs. control:** todas las medidas de la segmentación son mayores en EM. La probabilidad de que un corte de EM tomado al azar supere a uno de control (CLES) es de ≈ 0,77 en axial y ≈ 0,67 en sagital. La sustancia blanca de EM es además más heterogénea: más contraste y entropía (CLES ≈ 0,69–0,73).
- **Falsos positivos de la segmentación:** el método marca alguna región en el 6–8 % de los cortes de control (23–29 % antes de excluir el líquido cefalorraquídeo de la media local).
- **Wavelets:** las 9 energías son mayores en EM (AUC individual de 0,58 a 0,69). Son casi independientes de la segmentación (correlación ≤ 0,22), pero se superponen con la textura GLCM, salvo el nivel más grueso.
- **Clasificación por corte** (mismas 5 particiones por grupo para todos los métodos):

| Método | Sensibilidad | Especificidad | Exactitud balanceada | AUC |
|---|---|---|---|---|
| Regla de umbrales (05) | 0,584 | 0,900 | 0,742 | — |
| Random forest, TPI (09) | 0,662 | 0,873 | 0,768 | 0,833 |
| Random forest, TPI + wavelets (09) | 0,696 | 0,905 | 0,801 | 0,863 |
| CNN propia (07) | 0,915 | 0,965 | 0,940 | 0,983 |

  - Ninguna característica separa bien sola (AUC ≤ 0,78). La regla es mejor en axial (exactitud balanceada 0,80) que en sagital (0,70). Agregando los cortes de cada paciente (aproximado en EM), detecta el 79 % de los grupos de EM con un 7 % de falsos positivos.
  - El random forest mejora a la regla, sobre todo en sensibilidad, y **las wavelets mejoran el random forest** en todas las métricas. Las características más importantes son la entropía GLCM y la energía wavelet del nivel más fino.
  - La CNN obtiene el mejor resultado, pero **debe leerse como una cota superior optimista**:
    - supera por mucho al random forest sin tener más información de entrada;
    - según Grad-CAM, en los cortes detectados la red mira las lesiones algo más que al azar (enriquecimiento mediano 1,33), pero una cuarta parte del mapa cae fuera del cerebro;
    - por eso es probable que parte del rendimiento venga de reconocer pacientes (filtración entre particiones) o condiciones de adquisición, y no de la enfermedad.
- **Compresión:**
  - la segmentación y la clasificación se mantienen estables hasta ≈ 1:24 con JPEG (calidad ≥ 25) y ≈ 1:20 con wavelets;
  - con más compresión, la entropía baja (los artefactos aplanan la textura) y la segmentación genera falsos positivos, lo que hace caer la especificidad. Un SSIM alto no garantiza que se conserven las lesiones chicas.

## Limitaciones

- **Sin ground truth de lesiones:** la segmentación se eligió por inspección visual y no se validó contra anotaciones de especialistas. Todas las medidas reflejan lo que marca el método, falsos positivos incluidos. Grad-CAM también se compara contra esta segmentación.
- **Sin ID de paciente en EM:** los grupos de la validación cruzada son bloques de archivos consecutivos, una aproximación. Si cortes de un mismo paciente quedaron en particiones distintas, el rendimiento de los clasificadores entrenados (sobre todo de la CNN) está sobreestimado. Además, los cortes de un mismo paciente no son independientes, así que los p-valores están sobreestimados (pseudorreplicación); los tamaños de efecto son más informativos.
- **Falsos positivos del método:** bordes de los ventrículos, tejido extracerebral en cortes de base de cráneo y médula en cortes sagitales mediales. Las lesiones yuxtacorticales y las muy chicas pueden no detectarse.
- **Sensibilidad baja por corte de la regla:** el 42 % de los cortes de EM no se detecta, en parte porque muchos no contienen lesiones visibles.
- **Descarte asimétrico:** se descarta el 30 % y el 24 % de los cortes de control (axial y sagital), contra el 10 % y el 7 % de EM, porque los controles tienen más cortes por paciente.
- **Posibles diferencias de adquisición** entre EM y control, que el dataset no informa y que podrían reflejarse en las características, sobre todo en la textura (GLCM y wavelets del nivel fino) y en la CNN.
- **Clasificación por corte:** un corte aislado no alcanza para diagnosticar EM; en la práctica se usa el estudio completo y los criterios de McDonald.
- **Dataset chico** (131 sujetos), de un solo centro, y ya procesado (PNG recortados y remuestreados, sin espaciado de píxel).

## Referencias

- Macin, G., Tasci, B., Tasci, I., Faust, O., Barua, P. D., Dogan, S., Tuncer, T., Tan, R.-S. y Acharya, U. R. (2022). An Accurate Multiple Sclerosis Detection Model Based on Exemplar Multiple Parameters Local Phase Quantization: ExMPLPQ. *Applied Sciences*, 12(10), 4920. <https://doi.org/10.3390/app12104920>
- Multiple Sclerosis Dataset (Kaggle). <https://www.kaggle.com/datasets/buraktaci/multiple-sclerosis>
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D. y Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626.
- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- Buades, A., Coll, B. y Morel, J.-M. (2005). A non-local algorithm for image denoising. *IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)*, 2, 60–65.
