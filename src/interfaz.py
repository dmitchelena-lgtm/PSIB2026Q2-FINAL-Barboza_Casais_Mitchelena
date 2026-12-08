"""Interfaz gráfica del TPI (Repo de Fran (PyQt/PySide)).

Flujo: cargar un corte -> elegir eje y compresión -> Analizar. Muestra el corte original, la máscara cerebral,
las lesiones detectadas, el resultado de la regla del notebook 05, la probabilidad de EM del random forest del
notebook 09 (si existe data/modelos/rf_final.joblib) y la de la CNN del notebook 07 (si existen los pesos de
data/modelos_cnn/ y PyTorch), con una leyenda que dice si el random forest y la CNN coinciden. La lógica está en
`src/analisis.py`.
Se ejecuta con `python app.py` desde la raíz del repo.
OBS: Las carpetas que dicen control se tratan de pacientes sanos y no se debería detectar nada.
"""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
                               QGroupBox, QPushButton, QLabel, QComboBox, QDoubleSpinBox, QFileDialog,
                               QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox)

from src.datos import a_gris
from src.analisis import (analizar_corte, cargar_umbrales, cargar_modelo_rf, cargar_modelo_cnn, adivinar_eje,
                          METODOS_COMPRESION, NOMBRES)

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)

Z_MIN_VISTA, Z_MAX_VISTA = -3.0, 5.0     # rango de z que se muestra en gris
COLOR_MASCARA = (0, 220, 255)
COLOR_LESION = (255, 40, 40)

VEREDICTOS = {
    "marcado": ("Umbrales adaptativos → compatible con EM", "#b3261e"),
    "sin_hallazgos": ("Umbrales adaptativos → compatible con control", "#2e7d32"),
    "descartado": ("Umbrales adaptativos: no se evalúa (corte descartado)", "#5f6368"),
}
AVISO = ("Herramienta de apoyo para el TP, no es un diagnóstico. Por corte, la regla de umbrales detecta ~58 % de los "
         "cortes de MS (sensibilidad) y acierta ~90 % de los controles (especificidad); el random forest, ~70 % y ~91 %; "
         "la CNN, ~92 % y ~96 %, una cota optimista (posible filtración entre cortes de un mismo paciente). "
         "Un corte sin hallazgos no descarta EM.")
LEYENDA_METODOS = ("Qué mira cada método. Regla de umbrales: área relativa de lesión y entropía de la textura, contra el "
                   "percentil 95 de los controles. Random forest: características de lesión, textura (GLCM) y wavelets. "
                   "CNN: aprende directamente de los píxeles del corte preprocesado (promedio de 5 redes).")
UMBRAL_RF = 0.5
UMBRAL_CNN = 0.5
ESTILO_GRIS = "background: #e0e0e0; color: #202124; border-radius: 6px;"
COLOR_EM, COLOR_CONTROL = "#b3261e", "#2e7d32"
COLOR_COINCIDEN, COLOR_NO_COINCIDEN = "#1a5fb4", "#b26a00"


def _gris_rgb(z, mascara):
    """Imagen z en escala de grises (RGB uint8); lo que está fuera de la máscara queda negro."""
    g = np.clip((z - Z_MIN_VISTA) / (Z_MAX_VISTA - Z_MIN_VISTA), 0, 1)
    g = np.where(mascara, g, 0)
    return np.repeat((g * 255).astype(np.uint8)[..., None], 3, axis=-1)


def _borde(m):
    """Píxeles del borde interno de una máscara booleana."""
    return m & ~ndi.binary_erosion(m)


def panel_mascara(z, mascara):
    """Imagen normalizada con el contorno de la máscara cerebral."""
    rgb = _gris_rgb(z, mascara)
    rgb[_borde(mascara)] = COLOR_MASCARA
    return rgb


def panel_lesiones(z, mascara, seg):
    """Imagen normalizada con las lesiones candidatas en rojo (relleno semitransparente y contorno)."""
    rgb = _gris_rgb(z, mascara)
    rgb[seg] = (0.55 * rgb[seg] + 0.45 * np.array(COLOR_LESION)).astype(np.uint8)
    rgb[_borde(seg)] = COLOR_LESION
    return rgb


class VentanaPrincipal(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TPI Grupo 07 — Detección de lesiones de EM en cortes de RM (FLAIR)")
        self.resize(1280, 780)
        self.umbrales, self.origen_umbrales = cargar_umbrales()
        self.modelo_rf, self.origen_rf = cargar_modelo_rf()
        self.modelo_cnn, self.origen_cnn = cargar_modelo_cnn()
        self.img = None
        self.ruta = None

        central = QWidget()
        self.setCentralWidget(central)
        raiz = QHBoxLayout(central)
        raiz.addWidget(self._crear_controles(), 0)
        raiz.addLayout(self._crear_resultados(), 1)
        self.statusBar().showMessage(f"Umbrales: {self.origen_umbrales}. Modelos: {self.origen_rf}; {self.origen_cnn}. "
                                     "Cargá un corte para empezar.")

    # ---------- construcción de la ventana ----------
    def _crear_controles(self):
        caja = QWidget()
        caja.setFixedWidth(290)
        v = QVBoxLayout(caja)

        self.boton_cargar = QPushButton("Cargar corte…")
        self.boton_cargar.clicked.connect(self.cargar_imagen)
        self.etiqueta_archivo = QLabel("Ningún archivo cargado")
        self.etiqueta_archivo.setWordWrap(True)
        v.addWidget(self.boton_cargar)
        v.addWidget(self.etiqueta_archivo)

        g_eje = QGroupBox("Corte")
        f = QFormLayout(g_eje)
        self.combo_eje = QComboBox()
        self.combo_eje.addItems(["Axial", "Sagital"])
        f.addRow("Eje:", self.combo_eje)
        v.addWidget(g_eje)

        g_comp = QGroupBox("Compresión previa (opcional)")
        f = QFormLayout(g_comp)
        self.combo_metodo = QComboBox()
        self.combo_metodo.addItems(METODOS_COMPRESION)
        self.combo_metodo.currentTextChanged.connect(self._ajustar_nivel)
        self.spin_nivel = QDoubleSpinBox()
        self.etiqueta_nivel = QLabel("Nivel:")
        f.addRow("Método:", self.combo_metodo)
        f.addRow(self.etiqueta_nivel, self.spin_nivel)
        v.addWidget(g_comp)
        self._ajustar_nivel("Ninguna")

        self.boton_analizar = QPushButton("Analizar")
        self.boton_analizar.setEnabled(False)
        self.boton_analizar.clicked.connect(self.analizar)
        self.boton_guardar = QPushButton("Guardar captura…")
        self.boton_guardar.setEnabled(False)
        self.boton_guardar.clicked.connect(self.guardar_captura)
        v.addWidget(self.boton_analizar)
        v.addWidget(self.boton_guardar)

        aviso = QLabel(AVISO)
        aviso.setWordWrap(True)
        aviso.setStyleSheet("color: #5f6368; font-size: 11px;")
        v.addStretch(1)
        v.addWidget(aviso)
        return caja

    def _crear_resultados(self):
        v = QVBoxLayout()

        self.grafico = pg.GraphicsLayoutWidget()
        self.grafico.setBackground("k")
        self.items, self.plots = [], []
        for col, titulo in enumerate(["Original", "Máscara cerebral", "Lesiones detectadas"]):
            plot = self.grafico.addPlot(row=0, col=col, title=titulo)
            self.plots.append(plot)
            plot.hideAxis("left")
            plot.hideAxis("bottom")
            plot.setAspectLocked(True)
            plot.invertY(True)
            plot.setMenuEnabled(False)
            item = pg.ImageItem()
            plot.addItem(item)
            self.items.append(item)
        v.addWidget(self.grafico, 2)

        self.veredicto = self._crear_barra_modelo("Umbrales adaptativos: sin resultados todavía")
        v.addWidget(self.veredicto)

        self.veredicto_rf = self._crear_barra_modelo("Random forest: sin resultados todavía")
        v.addWidget(self.veredicto_rf)

        self.veredicto_cnn = self._crear_barra_modelo("CNN: sin resultados todavía")
        v.addWidget(self.veredicto_cnn)

        # Leyenda de coincidencia entre el random forest y la CNN: aparece solo si los dos evaluaron el corte
        self.etiqueta_acuerdo = QLabel("")
        self.etiqueta_acuerdo.setAlignment(Qt.AlignCenter)
        self.etiqueta_acuerdo.setWordWrap(True)
        self.etiqueta_acuerdo.setMinimumHeight(30)
        self.etiqueta_acuerdo.setStyleSheet("font-weight: bold;")
        self.etiqueta_acuerdo.setVisible(False)
        v.addWidget(self.etiqueta_acuerdo)

        leyenda = QLabel(LEYENDA_METODOS)
        leyenda.setWordWrap(True)
        leyenda.setStyleSheet("color: #5f6368; font-size: 11px;")
        v.addWidget(leyenda)

        self.tabla = QTableWidget(0, 4)
        self.tabla.setHorizontalHeaderLabels(["Medida", "Valor", "Umbral", "Resultado"])
        self.tabla.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tabla.verticalHeader().setVisible(False)
        self.tabla.verticalHeader().setDefaultSectionSize(26)
        self.tabla.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tabla.setSelectionMode(QTableWidget.NoSelection)
        v.addWidget(self.tabla, 2)

        self.etiqueta_calidad = QLabel("")
        v.addWidget(self.etiqueta_calidad)
        return v

    @staticmethod
    def _crear_barra_modelo(texto):
        """Barra de resultado de un modelo (random forest o CNN), en gris hasta que haya un análisis."""
        barra = QLabel(texto)
        fuente = QFont()
        fuente.setPointSize(12)
        fuente.setBold(True)
        barra.setFont(fuente)
        barra.setAlignment(Qt.AlignCenter)
        barra.setMinimumHeight(36)
        barra.setStyleSheet(ESTILO_GRIS)
        return barra

    def _ajustar_nivel(self, metodo):
        """Adapta el control de nivel al método de compresión elegido."""
        s = self.spin_nivel
        s.setEnabled(metodo != "Ninguna")
        if metodo == "JPEG":
            self.etiqueta_nivel.setText("Calidad (1–100):")
            s.setDecimals(0); s.setRange(1, 100); s.setSingleStep(5); s.setSuffix(""); s.setValue(50)
        elif metodo == "Wavelet":
            self.etiqueta_nivel.setText("Coef. conservados:")
            s.setDecimals(1); s.setRange(0.5, 20); s.setSingleStep(0.5); s.setSuffix(" %"); s.setValue(5)
        else:
            self.etiqueta_nivel.setText("Nivel:")
            s.setSuffix("")

    # ---------- acciones ----------
    def cargar_imagen(self):
        ruta, _ = QFileDialog.getOpenFileName(self, "Elegir un corte", "", "Imágenes (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if not ruta:
            return
        try:
            self.img = a_gris(ruta)
        except Exception as e:
            QMessageBox.warning(self, "No se pudo abrir la imagen", str(e))
            return
        self.ruta = Path(ruta)
        self.etiqueta_archivo.setText(f"{self.ruta.name}\n{self.img.shape[1]} × {self.img.shape[0]} px")
        self.combo_eje.setCurrentText(adivinar_eje(ruta))
        self.boton_analizar.setEnabled(True)
        self.analizar()

    def analizar(self):
        if self.img is None:
            return
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            r = analizar_corte(self.img, self.combo_eje.currentText(), self.umbrales,
                               self.combo_metodo.currentText(), self.spin_nivel.value(), self.modelo_rf,
                               self.modelo_cnn)
        except Exception as e:
            QMessageBox.critical(self, "Error al analizar", f"{type(e).__name__}: {e}")
            return
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.mostrar(r)

    def mostrar(self, r):
        self.items[0].setImage(r["procesada"], levels=(0, 255))
        self.items[1].setImage(panel_mascara(r["z"], r["mascara"]))
        self.items[2].setImage(panel_lesiones(r["z"], r["mascara"], r["segmentacion"]))
        for plot in self.plots:
            plot.autoRange()

        texto, color = VEREDICTOS[r["veredicto"]]
        self.veredicto.setText(texto)
        self.veredicto.setStyleSheet(ESTILO_GRIS if r["veredicto"] == "descartado"
                                     else f"background: {color}; color: white; border-radius: 6px;")        
        self._mostrar_prob(self.veredicto_rf, "Random forest", r["prob_rf"], UMBRAL_RF, self.origen_rf, r)
        self._mostrar_prob(self.veredicto_cnn, "CNN", r["prob_cnn"], UMBRAL_CNN, self.origen_cnn, r)
        self._mostrar_acuerdo(r)
        self._llenar_tabla(r)

        q = r["calidad"]
        self.etiqueta_calidad.setText(f"Compresión: PSNR = {q['PSNR']:.1f} dB, SSIM = {q['SSIM']:.3f} (contra el original)"
                                      if q else "Sin compresión previa.")
        self.boton_guardar.setEnabled(True)
        self.statusBar().showMessage(f"Analizado: {self.ruta.name if self.ruta else ''} ({r['eje']})")

    def _mostrar_prob(self, barra, nombre, p, umbral, origen, r):
        """Resultado de un modelo (random forest o CNN): probabilidad de EM y clase con el umbral dado. Si no hay
        probabilidad, dice por qué: corte descartado o modelo no disponible (`origen` explica el motivo)."""
        if p is None:
            if r["veredicto"] == "descartado":
                texto = f"{nombre}: no se evalúa (corte descartado)"
            else:
                texto = origen[:1].upper() + origen[1:]
            barra.setText(texto)
            barra.setStyleSheet(ESTILO_GRIS)
            return
        em = p > umbral
        clase = "compatible con EM" if em else "compatible con control"
        barra.setText(f"{nombre}: probabilidad de EM = {p:.2f} → {clase}".replace(".", ","))
        barra.setStyleSheet(f"background: {COLOR_EM if em else COLOR_CONTROL}; color: white; border-radius: 6px;")

    def _mostrar_acuerdo(self, r):
        """Leyenda de coincidencia entre el random forest y la CNN. Se muestra solo si los dos evaluaron el corte."""
        if r["prob_rf"] is None or r["prob_cnn"] is None:
            self.etiqueta_acuerdo.setVisible(False)
            return
        clase_rf = "EM" if r["prob_rf"] > UMBRAL_RF else "control"
        clase_cnn = "EM" if r["prob_cnn"] > UMBRAL_CNN else "control"
        if clase_rf == clase_cnn:
            texto = f"Random forest y CNN coinciden: ambos compatibles con {clase_rf}"
            color = COLOR_COINCIDEN
        else:
            texto = f"Random forest y CNN no coinciden: random forest → {clase_rf}, CNN → {clase_cnn}"
            color = COLOR_NO_COINCIDEN
        self.etiqueta_acuerdo.setText(texto)
        self.etiqueta_acuerdo.setStyleSheet(f"font-weight: bold; color: {color};")
        self.etiqueta_acuerdo.setVisible(True)

    def _llenar_tabla(self, r):
        m, descartado = r["medidas"], r["veredicto"] == "descartado"
        filas = [("Fracción de cerebro en el corte", f"{m['Frac_cerebro']:.3f}", f"≥ {r['umbral_frac']:.2f}",
                  "Descartado" if descartado else "Se analiza")]
        for c in r["criterios"]:
            if descartado:
                res = "No se evalúa"
            elif not c["Evaluable"]:
                res = "No evaluable (región chica)"
            else:
                res = "Supera el umbral" if c["Supera"] else "No supera"
            valor = "—" if not c["Evaluable"] else f"{c['Valor']:.4f}" if c["Caracteristica"] == "Area_rel" else f"{c['Valor']:.3f}"
            filas.append((NOMBRES[c["Caracteristica"]], valor, f"> {c['Umbral']:.4f}", res))
        if r["prob_rf"] is not None:
            filas.append(("Probabilidad de EM (random forest)", f"{r['prob_rf']:.2f}", f"> {UMBRAL_RF:.2f}",
                          "Supera el umbral" if r["prob_rf"] > UMBRAL_RF else "No supera"))
        if r["prob_cnn"] is not None:
            redes, p_cnn = r["probs_cnn"], r["prob_cnn"]
            filas.append((f"Probabilidad de EM (CNN, {len(redes)} redes)",
                          f"{p_cnn:.2f} ({min(redes):.2f}–{max(redes):.2f})", f"> {UMBRAL_CNN:.2f}",
                          "Supera el umbral" if p_cnn > UMBRAL_CNN else "No supera"))
        filas += [("Regiones detectadas", str(m["N_regiones"]), "", ""),
                  ("Área de lesión (px)", str(m["Area_lesion_px"]), "", ""),
                  ("Región más grande (px)", str(m["Area_max_region_px"]), "", "")]
        self.tabla.setRowCount(len(filas))
        for i, fila in enumerate(filas):
            for j, texto in enumerate(fila):
                item = QTableWidgetItem(texto)
                if j == 3 and texto == "Supera el umbral":
                    item.setForeground(pg.mkColor("#b3261e"))
                self.tabla.setItem(i, j, item)

    def guardar_captura(self):
        ruta, _ = QFileDialog.getSaveFileName(self, "Guardar captura", "resultado.png", "PNG (*.png)")
        if ruta:
            self.grab().save(ruta)


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    ventana = VentanaPrincipal()
    ventana.show()
    sys.exit(app.exec())