import os
import sys
import numpy as np
from scipy.io import wavfile
import matplotlib.pyplot as plt
from PySide6.QtCore import Qt, QTimer, QEvent
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QSlider, QPushButton, QComboBox, QCheckBox, QGroupBox,
    QScrollArea, QGridLayout, QSpinBox, QDoubleSpinBox, QFileDialog, QFrame,
    QTabWidget, QMessageBox
)
import pyqtgraph as pg

from synth_core import AdditiveSynthEngine
from audio_engine import AudioEngine
from spectral_analysis import (
    analyze_spectrum,
    detect_fundamental_and_harmonics,
    reconstruct_from_rfft,
    compute_mse_and_ser,
)


FOURIER_LAB_QSS = """
QMainWindow, QWidget {
    background-color: #0b0f17;
    color: #e2e8f0;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 10pt;
}
QTabWidget::pane {
    border: 1px solid #1e293b;
    border-radius: 10px;
    background-color: #0b0f17;
    margin-top: 4px;
}
QTabBar::tab {
    background-color: #111827;
    color: #94a3b8;
    border: 1px solid #1e293b;
    padding: 8px 18px;
    margin-right: 4px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #0284c7;
    color: #ffffff;
    border-color: #38bdf8;
}
QGroupBox {
    background-color: #111827;
    border: 1px solid #1e293b;
    border-radius: 10px;
    margin-top: 8px;
    padding: 10px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #38bdf8;
}
QPushButton {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 6px 12px;
    color: #f8fafc;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #273549;
    border-color: #38bdf8;
}
QPushButton#playBtn {
    background-color: #0284c7;
    border-color: #38bdf8;
    color: #ffffff;
}
QPushButton#playBtn:hover {
    background-color: #0369a1;
}
QPushButton#stopBtn {
    background-color: #1e293b;
    border-color: #475569;
    color: #f8fafc;
}
QPushButton#stopBtn:hover {
    background-color: #334155;
    border-color: #f87171;
}
QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #090d16;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 3px 6px;
    color: #f1f5f9;
}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #38bdf8;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #1e293b;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #38bdf8;
    width: 14px;
    margin: -4px 0;
    border-radius: 7px;
}
QLabel#badge {
    background-color: #111827;
    border: 1px solid #1e293b;
    border-radius: 6px;
    padding: 4px 10px;
    color: #7dd3fc;
    font-weight: 600;
}
QLabel#brandTitle {
    font-size: 13pt;
    font-weight: 700;
    color: #f8fafc;
    letter-spacing: 0.5px;
}
"""


class FourierLabWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FOURIER LAB")
        self.resize(1480, 920)
        self.setStyleSheet(FOURIER_LAB_QSS)

        self.synth = AdditiveSynthEngine(num_oscillators=16, sample_rate=48000, f0=440.0, gain=0.45)
        self.audio = AudioEngine(self.synth, block_size=512, analysis_size=4096)
        self.wav_buffer = None
        self.wav_sample_rate = 48000
        self.wav_cursor = 0
        self._last_frame = None

        self.osc_controls = []
        self._freq_spinboxes = []
        self._build_ui()
        self._install_freq_scroll_support()
        self._sync_osc_ui_from_synth()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_all)
        self.timer.start(80)

    def _install_freq_scroll_support(self):
        self._freq_spinboxes = [self.f0_spin]
        for ctrls in self.osc_controls:
            _, _, freq_s, _, _ = ctrls
            self._freq_spinboxes.append(freq_s)

        for spin in self._freq_spinboxes:
            spin.setFocusPolicy(Qt.WheelFocus)
            spin.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Wheel and obj in getattr(self, "_freq_spinboxes", []):
            delta_y = event.angleDelta().y()
            if delta_y != 0:
                steps = delta_y / 120.0
                multiplier = 5.0 if (event.modifiers() & Qt.ShiftModifier) else 1.0
                new_val = obj.value() + (steps * obj.singleStep() * multiplier)
                clamped_val = max(obj.minimum(), min(obj.maximum(), new_val))
                obj.setValue(clamped_val)
            event.accept()
            return True
        return super().eventFilter(obj, event)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        header = QHBoxLayout()
        brand = QLabel("FOURIER LAB")
        brand.setObjectName("brandTitle")
        header.addWidget(brand)
        header.addStretch()

        self.f0_badge = QLabel("f0: 440.0 Hz")
        self.f0_badge.setObjectName("badge")
        self.harm_badge = QLabel("Armónicos: 1")
        self.harm_badge.setObjectName("badge")
        self.metric_badge = QLabel("IDFT | MSE: 0.00e+00 | SER: inf dB")
        self.metric_badge.setObjectName("badge")

        header.addWidget(self.f0_badge)
        header.addWidget(self.harm_badge)
        header.addWidget(self.metric_badge)
        root.addLayout(header)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, stretch=1)

        self._build_synth_analysis_tab()
        self._build_idft_tab()

    def _build_synth_analysis_tab(self):
        tab1 = QWidget()
        main_v = QVBoxLayout(tab1)
        main_v.setContentsMargins(8, 8, 8, 8)
        main_v.setSpacing(10)

        top_controls = QHBoxLayout()
        top_controls.setSpacing(10)
        main_v.addLayout(top_controls, stretch=4)

        # Panel 1: Sintesis y Audio
        synth_box = QGroupBox("Síntesis y Audio")
        g1 = QGridLayout(synth_box)
        g1.setVerticalSpacing(6)

        g1.addWidget(QLabel("Fundamental f0 (Hz):"), 0, 0)
        self.f0_spin = QDoubleSpinBox()
        self.f0_spin.setRange(20.0, 10000.0)
        self.f0_spin.setValue(self.synth.f0)
        self.f0_spin.setSingleStep(10.0)
        self.f0_spin.valueChanged.connect(self._on_f0_changed)
        g1.addWidget(self.f0_spin, 0, 1)

        g1.addWidget(QLabel("Ganancia:"), 1, 0)
        self.gain_slider = QSlider(Qt.Horizontal)
        self.gain_slider.setRange(0, 100)
        self.gain_slider.setValue(int(self.synth.gain * 100))
        self.gain_slider.valueChanged.connect(self._on_gain_changed)
        g1.addWidget(self.gain_slider, 1, 1)

        g1.addWidget(QLabel("Forma de onda:"), 2, 0)
        self.wave_combo = QComboBox()
        self.wave_combo.addItems(["Sinusoidal", "Cuadrada", "Triangular", "Diente de sierra", "Acorde mayor"])
        self.wave_combo.currentTextChanged.connect(self._on_waveform_changed)
        g1.addWidget(self.wave_combo, 2, 1)

        self.aa_check = QCheckBox("Anti-Aliasing (fk < fs/2)")
        self.aa_check.setChecked(True)
        self.aa_check.toggled.connect(self._on_aa_toggled)
        g1.addWidget(self.aa_check, 3, 0, 1, 2)

        btn_row = QHBoxLayout()
        self.play_btn = QPushButton("Reproducir")
        self.play_btn.setObjectName("playBtn")
        self.play_btn.clicked.connect(self._start_synth_audio)
        self.stop_btn = QPushButton("Pausar")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.clicked.connect(self.audio.stop_all)
        self.sync_btn = QPushButton("Sincronizar Fase")
        self.sync_btn.clicked.connect(self._reset_phases_ui)
        btn_row.addWidget(self.play_btn)
        btn_row.addWidget(self.stop_btn)
        btn_row.addWidget(self.sync_btn)
        g1.addLayout(btn_row, 4, 0, 1, 2)

        top_controls.addWidget(synth_box, stretch=3)

        # Panel 2: Analizador FFT
        ana_box = QGroupBox("Analizador FFT")
        g2 = QGridLayout(ana_box)
        g2.setVerticalSpacing(6)

        g2.addWidget(QLabel("Bloque N:"), 0, 0)
        self.block_combo = QComboBox()
        self.block_combo.addItems(["1024", "2048", "4096", "8192"])
        self.block_combo.setCurrentText("2048")
        g2.addWidget(self.block_combo, 0, 1)

        g2.addWidget(QLabel("Ventana:"), 1, 0)
        self.win_combo = QComboBox()
        self.win_combo.addItems(["Hann", "Rectangular"])
        g2.addWidget(self.win_combo, 1, 1)

        g2.addWidget(QLabel("Escala:"), 2, 0)
        self.scale_combo = QComboBox()
        self.scale_combo.addItems(["Lineal", "Logarítmica (dB)"])
        g2.addWidget(self.scale_combo, 2, 1)

        self.exp_png_btn = QPushButton("Exportar PNG")
        self.exp_png_btn.clicked.connect(self._export_snapshot_png)
        g2.addWidget(self.exp_png_btn, 3, 0, 1, 2)

        top_controls.addWidget(ana_box, stretch=2)

        # Panel 3: Banco de Osciladores
        osc_box = QGroupBox("Banco de Osciladores")
        osc_lay = QVBoxLayout(osc_box)
        osc_lay.setSpacing(6)

        count_row = QHBoxLayout()
        count_row.addWidget(QLabel("Cantidad en banco:"))
        self.osc_count_spin = QSpinBox()
        self.osc_count_spin.setRange(1, 64)
        self.osc_count_spin.setValue(len(self.synth.oscillators))
        self.osc_count_spin.valueChanged.connect(self._on_osc_count_changed)
        count_row.addWidget(self.osc_count_spin)
        count_row.addStretch()
        osc_lay.addLayout(count_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        self.osc_grid_container = QWidget()
        self.osc_grid = QGridLayout(self.osc_grid_container)
        self.osc_grid.setContentsMargins(2, 2, 2, 2)
        self._rebuild_osc_rows()
        scroll.setWidget(self.osc_grid_container)
        osc_lay.addWidget(scroll)

        top_controls.addWidget(osc_box, stretch=5)

        # Seccion Inferior: GRAFICAS ABAJO
        bottom_plots = QHBoxLayout()
        bottom_plots.setSpacing(10)
        main_v.addLayout(bottom_plots, stretch=6)

        pg.setConfigOptions(antialias=False, background="#111827", foreground="#cbd5e1")

        self.time_plot = pg.PlotWidget(title="Osciloscopio (Dominio del Tiempo)")
        self.time_plot.setLabel("bottom", "Tiempo", units="ms")
        self.time_plot.setLabel("left", "Amplitud")
        self.time_plot.setYRange(-1.1, 1.1)
        self.time_plot.showGrid(x=True, y=True, alpha=0.22)
        self.time_curve = self.time_plot.plot(pen=pg.mkPen("#fbbf24", width=2.0))
        bottom_plots.addWidget(self.time_plot)

        self.mag_plot = pg.PlotWidget(title="Espectro de Magnitud (FFT)")
        self.mag_plot.setLabel("bottom", "Frecuencia", units="Hz")
        self.mag_plot.setLabel("left", "Magnitud")
        self.mag_plot.setXRange(0, 8000)
        self.mag_plot.showGrid(x=True, y=True, alpha=0.22)
        self.mag_curve = self.mag_plot.plot(pen=pg.mkPen("#34d399", width=1.8))
        self.peaks_scatter = pg.ScatterPlotItem(size=8, brush=pg.mkBrush("#f87171"), pen=pg.mkPen("#ffffff", width=1))
        self.mag_plot.addItem(self.peaks_scatter)
        bottom_plots.addWidget(self.mag_plot)

        self.phase_plot = pg.PlotWidget(title="Espectro de Fase (rad)")
        self.phase_plot.setLabel("bottom", "Frecuencia", units="Hz")
        self.phase_plot.setLabel("left", "Fase", units="rad")
        self.phase_plot.setXRange(0, 8000)
        self.phase_plot.setYRange(-3.5, 3.5)
        self.phase_plot.showGrid(x=True, y=True, alpha=0.22)
        self.phase_curve = self.phase_plot.plot(pen=pg.mkPen("#c084fc", width=1.6))
        bottom_plots.addWidget(self.phase_plot)

        self.tabs.addTab(tab1, "Síntesis y Análisis Espectral")

    def _build_idft_tab(self):
        tab2 = QWidget()
        main_v = QVBoxLayout(tab2)
        main_v.setContentsMargins(8, 8, 8, 8)
        main_v.setSpacing(10)

        top_row = QHBoxLayout()
        top_row.setSpacing(10)
        main_v.addLayout(top_row, stretch=3)

        src_box = QGroupBox("Fuente de Señal")
        g_src = QVBoxLayout(src_box)
        self.src_label = QLabel("Fuente activa: Señal del sintetizador")
        self.src_label.setWordWrap(True)
        g_src.addWidget(self.src_label)

        btn_src_row = QHBoxLayout()
        self.use_synth_btn = QPushButton("Usar Sintetizador")
        self.use_synth_btn.clicked.connect(self._use_synth_source)
        self.load_wav_btn = QPushButton("Cargar WAV")
        self.load_wav_btn.clicked.connect(self._load_wav)
        btn_src_row.addWidget(self.use_synth_btn)
        btn_src_row.addWidget(self.load_wav_btn)
        g_src.addLayout(btn_src_row)
        top_row.addWidget(src_box, stretch=3)

        rec_box = QGroupBox("Reconstrucción IDFT")
        g_rec = QGridLayout(rec_box)

        g_rec.addWidget(QLabel("Modo:"), 0, 0)
        self.idft_mode_combo = QComboBox()
        self.idft_mode_combo.addItems(["Top Magnitudes (%)", "Pasa-Bajas (Hz)", "Pasa-Altas (Hz)"])
        g_rec.addWidget(self.idft_mode_combo, 0, 1)

        g_rec.addWidget(QLabel("Umbral:"), 1, 0)
        self.idft_slider = QSlider(Qt.Horizontal)
        self.idft_slider.setRange(1, 100)
        self.idft_slider.setValue(100)
        self.idft_slider.valueChanged.connect(self._update_idft_val_label)
        g_rec.addWidget(self.idft_slider, 1, 1)

        self.idft_val_lbl = QLabel("Conservando: 100% de coeficientes")
        g_rec.addWidget(self.idft_val_lbl, 2, 0, 1, 2)

        preset_row = QHBoxLayout()
        b100 = QPushButton("100%")
        b10 = QPushButton("10%")
        b1 = QPushButton("1%")
        b100.clicked.connect(lambda: self._set_top_mag_preset(100))
        b10.clicked.connect(lambda: self._set_top_mag_preset(10))
        b1.clicked.connect(lambda: self._set_top_mag_preset(1))
        preset_row.addWidget(b100)
        preset_row.addWidget(b10)
        preset_row.addWidget(b1)
        g_rec.addLayout(preset_row, 3, 0, 1, 2)

        rec_audio_row = QHBoxLayout()
        self.play_rec_btn = QPushButton("Escuchar Reconstruido")
        self.play_rec_btn.setObjectName("playBtn")
        self.play_rec_btn.clicked.connect(self._play_reconstructed_audio)
        self.stop_rec_btn = QPushButton("Detener Audio")
        self.stop_rec_btn.setObjectName("stopBtn")
        self.stop_rec_btn.clicked.connect(self.audio.stop_all)
        rec_audio_row.addWidget(self.play_rec_btn)
        rec_audio_row.addWidget(self.stop_rec_btn)
        g_rec.addLayout(rec_audio_row, 4, 0, 1, 2)

        self.exp_wav_btn = QPushButton("Exportar WAV Reconstruido")
        self.exp_wav_btn.clicked.connect(self._export_reconstructed_wav)
        g_rec.addWidget(self.exp_wav_btn, 5, 0, 1, 2)

        top_row.addWidget(rec_box, stretch=4)

        metrics_box = QGroupBox("Métricas de Error")
        m_lay = QVBoxLayout(metrics_box)
        self.mse_detail_lbl = QLabel("MSE: 0.000000e+00")
        self.ser_detail_lbl = QLabel("SER: inf dB")
        self.bins_detail_lbl = QLabel("Selección activa: 100%")
        m_lay.addWidget(self.mse_detail_lbl)
        m_lay.addWidget(self.ser_detail_lbl)
        m_lay.addWidget(self.bins_detail_lbl)
        top_row.addWidget(metrics_box, stretch=3)

        # Graficas IDFT abajo
        plots_row = QHBoxLayout()
        plots_row.setSpacing(10)
        main_v.addLayout(plots_row, stretch=7)

        self.idft_time_plot = pg.PlotWidget(title="Original vs Reconstruida IDFT")
        self.idft_time_plot.setLabel("bottom", "Tiempo", units="ms")
        self.idft_time_plot.setLabel("left", "Amplitud")
        self.idft_time_plot.setYRange(-1.15, 1.15)
        self.idft_time_plot.showGrid(x=True, y=True, alpha=0.22)
        self.idft_orig_curve = self.idft_time_plot.plot(pen=pg.mkPen("#fbbf24", width=2.0))
        self.idft_rec_curve = self.idft_time_plot.plot(pen=pg.mkPen("#38bdf8", width=1.8, style=Qt.DashLine))
        plots_row.addWidget(self.idft_time_plot)

        self.idft_err_plot = pg.PlotWidget(title="Error Instantáneo e[n] = x[n] - x_rec[n]")
        self.idft_err_plot.setLabel("bottom", "Tiempo", units="ms")
        self.idft_err_plot.setLabel("left", "Error")
        self.idft_err_plot.setYRange(-0.6, 0.6)
        self.idft_err_plot.showGrid(x=True, y=True, alpha=0.22)
        self.idft_err_curve = self.idft_err_plot.plot(pen=pg.mkPen("#f87171", width=1.6))
        plots_row.addWidget(self.idft_err_plot)

        self.idft_spec_plot = pg.PlotWidget(title="Espectro Reconstruido")
        self.idft_spec_plot.setLabel("bottom", "Frecuencia", units="Hz")
        self.idft_spec_plot.setLabel("left", "Magnitud")
        self.idft_spec_plot.setXRange(0, 8000)
        self.idft_spec_plot.showGrid(x=True, y=True, alpha=0.22)
        self.idft_spec_curve = self.idft_spec_plot.plot(pen=pg.mkPen("#38bdf8", width=1.8))
        plots_row.addWidget(self.idft_spec_plot)

        self.tabs.addTab(tab2, "Reconstrucción IDFT")

    def _set_top_mag_preset(self, pct: int):
        self.idft_mode_combo.setCurrentIndex(0)
        self.idft_slider.setValue(pct)

    def _update_idft_val_label(self):
        mode = self.idft_mode_combo.currentIndex()
        val = self.idft_slider.value()
        if mode == 0:
            txt = f"Conservando: {val}% de mayores magnitudes"
        elif mode == 1:
            txt = f"Corte Pasa-Bajas: <= {val * 80} Hz"
        else:
            txt = f"Corte Pasa-Altas: >= {val * 80} Hz"
        self.idft_val_lbl.setText(txt)
        self.bins_detail_lbl.setText(txt)

    def _use_synth_source(self):
        self.audio.stop_custom()
        self.wav_buffer = None
        self.wav_cursor = 0
        self.src_label.setText("Fuente activa: Señal del sintetizador")

    def _start_synth_audio(self):
        if self.wav_buffer is not None:
            self._use_synth_source()
        try:
            self.audio.start()
        except Exception as exc:
            QMessageBox.warning(self, "Audio", f"No se pudo iniciar la salida de audio:\n{exc}")

    def _load_wav(self):
        path, _ = QFileDialog.getOpenFileName(self, "Seleccionar archivo WAV", "", "Archivos WAV (*.wav)")
        if not path:
            return
        try:
            sr, data = wavfile.read(path)
        except Exception as exc:
            QMessageBox.warning(self, "Error al leer WAV", f"No se pudo abrir el archivo:\n{exc}")
            return

        if data.ndim > 1:
            data = data.mean(axis=1)
        x = data.astype(np.float32)
        max_v = float(np.max(np.abs(x))) if len(x) > 0 else 0.0
        if max_v > 0.0:
            x = x / max_v

        self.wav_buffer = x
        self.wav_sample_rate = int(sr) if sr > 0 else self.synth.sample_rate
        self.wav_cursor = 0
        self.src_label.setText(
            f"Fuente activa: {os.path.basename(path)} ({len(x)} muestras @ {self.wav_sample_rate} Hz)"
        )
        try:
            self.audio.play_buffer(x, sample_rate=self.wav_sample_rate)
        except Exception as exc:
            QMessageBox.warning(self, "Audio WAV", f"Se cargó el WAV pero falló la reproducción:\n{exc}")

    def _reset_phases_ui(self):
        with self.audio.lock:
            self.synth.reset_all_phases()

    def _sync_osc_ui_from_synth(self):
        freqs = self.synth.get_oscillator_freqs()
        for idx, (osc, fk, ctrls) in enumerate(zip(self.synth.oscillators, freqs, self.osc_controls)):
            chk, num_lbl, freq_s, amp_s, phase_s = ctrls
            for w in (chk, freq_s, amp_s, phase_s):
                w.blockSignals(True)
            chk.setChecked(osc.active)
            display_f = fk if fk > 0 else (osc.freq_override if osc.freq_override is not None else (idx + 1) * self.synth.f0)
            freq_s.setValue(float(display_f))
            amp_s.setValue(float(osc.amp))
            phase_s.setValue(float(osc.phase_offset))
            num_lbl.setStyleSheet("color: #f87171;" if fk == 0 else "color: #e2e8f0;")
            for w in (chk, freq_s, amp_s, phase_s):
                w.blockSignals(False)

    def _on_f0_changed(self, val):
        if self.wav_buffer is not None:
            self._use_synth_source()
        with self.audio.lock:
            self.synth.f0 = float(val)
            for osc in self.synth.oscillators:
                osc.freq_override = None
        self._sync_osc_ui_from_synth()

    def _on_gain_changed(self, val):
        with self.audio.lock:
            self.synth.gain = val / 100.0

    def _on_waveform_changed(self, text):
        if self.wav_buffer is not None:
            self._use_synth_source()
        with self.audio.lock:
            self.synth.set_waveform(text, amp=0.8)
        self._sync_osc_ui_from_synth()

    def _on_aa_toggled(self, checked):
        with self.audio.lock:
            self.synth.anti_aliasing = checked
        self._sync_osc_ui_from_synth()

    def _rebuild_osc_rows(self):
        while self.osc_grid.count():
            item = self.osc_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.osc_controls.clear()

        self.osc_grid.addWidget(QLabel("On"), 0, 0)
        self.osc_grid.addWidget(QLabel("#"), 0, 1)
        self.osc_grid.addWidget(QLabel("Freq (Hz)"), 0, 2)
        self.osc_grid.addWidget(QLabel("Amp"), 0, 3)
        self.osc_grid.addWidget(QLabel("Fase (rad)"), 0, 4)

        for idx, _ in enumerate(self.synth.oscillators):
            r = idx + 1
            chk = QCheckBox()
            num_lbl = QLabel(f"k={r}")

            freq_s = QDoubleSpinBox()
            freq_s.setRange(1.0, 23999.0)
            freq_s.setSingleStep(10.0)
            freq_s.setDecimals(1)

            amp_s = QDoubleSpinBox()
            amp_s.setRange(0.0, 2.0)
            amp_s.setSingleStep(0.05)
            amp_s.setDecimals(3)

            phase_s = QDoubleSpinBox()
            phase_s.setRange(-6.28, 6.28)
            phase_s.setSingleStep(0.1)
            phase_s.setDecimals(2)

            chk.toggled.connect(lambda val, i=idx: self._on_osc_param(i, active=val))
            freq_s.valueChanged.connect(lambda val, i=idx: self._on_osc_param(i, freq=val))
            amp_s.valueChanged.connect(lambda val, i=idx: self._on_osc_param(i, amp=val))
            phase_s.valueChanged.connect(lambda val, i=idx: self._on_osc_param(i, phase=val))

            self.osc_grid.addWidget(chk, r, 0)
            self.osc_grid.addWidget(num_lbl, r, 1)
            self.osc_grid.addWidget(freq_s, r, 2)
            self.osc_grid.addWidget(amp_s, r, 3)
            self.osc_grid.addWidget(phase_s, r, 4)
            self.osc_controls.append((chk, num_lbl, freq_s, amp_s, phase_s))

        if hasattr(self, "f0_spin"):
            self._install_freq_scroll_support()

    def _on_osc_count_changed(self, count):
        with self.audio.lock:
            self.synth.set_num_oscillators(count)
        self._rebuild_osc_rows()
        self._sync_osc_ui_from_synth()

    def _on_osc_param(self, idx, active=None, freq=None, amp=None, phase=None):
        if self.wav_buffer is not None:
            self._use_synth_source()
        needs_sync = False
        with self.audio.lock:
            osc = self.synth.oscillators[idx]
            if active is not None:
                osc.active = active
                if active and amp is None and osc.amp <= 0.0:
                    osc.amp = 0.25
                    needs_sync = True
            if freq is not None:
                osc.freq_override = float(freq)
                needs_sync = True
            if amp is not None:
                osc.amp = float(amp)
                if osc.amp > 0.0 and not osc.active:
                    osc.active = True
                    needs_sync = True
            if phase is not None:
                osc.phase_offset = float(phase)
        if needs_sync:
            self._sync_osc_ui_from_synth()

    def _get_wav_window(self, N: int) -> np.ndarray:
        if self.wav_buffer is None or len(self.wav_buffer) == 0:
            return np.zeros(N, dtype=np.float32)
        if self.audio.custom_playing:
            return self.audio.get_latest_samples(N)
        n = len(self.wav_buffer)
        if n < N:
            return np.pad(self.wav_buffer, (0, N - n)).astype(np.float32)
        end = self.wav_cursor + N
        if end <= n:
            seg = self.wav_buffer[self.wav_cursor:end]
        else:
            seg = np.concatenate((self.wav_buffer[self.wav_cursor:], self.wav_buffer[:end - n]))
        self.wav_cursor = (self.wav_cursor + 512) % n
        return seg.astype(np.float32)

    def _get_active_samples(self, N: int) -> tuple[np.ndarray, int]:
        if self.wav_buffer is not None and len(self.wav_buffer) > 0:
            return self._get_wav_window(N), self.wav_sample_rate
        if self.audio.is_playing:
            return self.audio.get_latest_samples(N), self.synth.sample_rate
        return self.synth.render_preview_snapshot(N), self.synth.sample_rate

    def _compute_reconstruction(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        mode_idx = self.idft_mode_combo.currentIndex()
        slider_val = self.idft_slider.value()
        if mode_idx == 0:
            return reconstruct_from_rfft(
                samples, keep_ratio=slider_val / 100.0, filter_mode="top_mag", sample_rate=sample_rate
            )
        elif mode_idx == 1:
            return reconstruct_from_rfft(
                samples, filter_mode="lowpass", cutoff_hz=slider_val * 80.0, sample_rate=sample_rate
            )
        else:
            return reconstruct_from_rfft(
                samples, filter_mode="highpass", cutoff_hz=slider_val * 80.0, sample_rate=sample_rate
            )

    def _export_snapshot_png(self):
        if self._last_frame is None:
            return
        os.makedirs("resultados_experimentos", exist_ok=True)
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar captura de gráficas",
            os.path.join("resultados_experimentos", "captura_fourier_lab.png"),
            "Imágenes PNG (*.png)",
        )
        if not out_path:
            return

        t_ms, orig_seg, freqs, mag_disp, phase_disp = self._last_frame
        fig, axes = plt.subplots(3, 1, figsize=(11, 8))
        axes[0].plot(t_ms, orig_seg)
        axes[0].set_title("FOURIER LAB - Dominio Temporal")
        axes[0].set_xlabel("Tiempo (ms)")
        axes[0].set_ylabel("Amplitud")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(freqs, mag_disp)
        axes[1].set_xlim(0, 8000)
        axes[1].set_title("Espectro de Magnitud")
        axes[1].set_xlabel("Frecuencia (Hz)")
        axes[1].set_ylabel("Magnitud")
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(freqs, phase_disp)
        axes[2].set_xlim(0, 8000)
        axes[2].set_ylim(-3.5, 3.5)
        axes[2].set_title("Espectro de Fase")
        axes[2].set_xlabel("Frecuencia (Hz)")
        axes[2].set_ylabel("Fase (rad)")
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()

    def _play_reconstructed_audio(self):
        if self.wav_buffer is not None and len(self.wav_buffer) > 0:
            sr = self.wav_sample_rate
            full_rec = self._compute_reconstruction(self.wav_buffer, sr)
        else:
            sr = self.synth.sample_rate
            full_samples = self.synth.render_preview_snapshot(sr * 2)
            full_rec = self._compute_reconstruction(full_samples, sr)
        self.audio.play_buffer(full_rec, sample_rate=sr)

    def _export_reconstructed_wav(self):
        if self.wav_buffer is not None and len(self.wav_buffer) > 0:
            sr = self.wav_sample_rate
            rec = self._compute_reconstruction(self.wav_buffer, sr)
        else:
            sr = self.synth.sample_rate
            samples = self.synth.render_preview_snapshot(sr * 2)
            rec = self._compute_reconstruction(samples, sr)

        os.makedirs("resultados_experimentos", exist_ok=True)
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar audio reconstruido WAV",
            os.path.join("resultados_experimentos", "reconstruida_idft.wav"),
            "Archivos WAV (*.wav)",
        )
        if not out_path:
            return
        wavfile.write(out_path, sr, rec.astype(np.float32))

    def _update_all(self):
        N = int(self.block_combo.currentText())
        samples, active_sr = self._get_active_samples(N)

        f_ref = max(self.synth.f0, 40.0) if self.wav_buffer is None else 120.0
        cycles_samples = int(4.0 * active_sr / f_ref)
        disp_n = int(np.clip(cycles_samples, 64, N))
        t_ms = np.arange(disp_n) * 1000.0 / active_sr

        win_type = self.win_combo.currentText()
        db_scale = self.scale_combo.currentText().startswith("Log")
        freqs, mag_disp, phase_disp, mag_lin = analyze_spectrum(
            samples, active_sr, window_type=win_type, db_scale=db_scale
        )

        f0_est, harmonics = detect_fundamental_and_harmonics(freqs, mag_lin)
        self.f0_badge.setText(f"f0: {f0_est:.1f} Hz")
        self.harm_badge.setText(f"Armónicos: {len(harmonics)}")
        self._last_frame = (t_ms, samples[:disp_n], freqs, mag_disp, phase_disp)

        if self.tabs.currentIndex() == 0:
            self.time_curve.setData(t_ms, samples[:disp_n])
            self.mag_curve.setData(freqs, mag_disp)
            self.phase_curve.setData(freqs, phase_disp)

            if harmonics:
                pk_f = [h[1] for h in harmonics]
                pk_m = [20.0 * np.log10(max(h[2], 1e-12)) for h in harmonics] if db_scale else [h[2] for h in harmonics]
                self.peaks_scatter.setData(pk_f, pk_m)
            else:
                self.peaks_scatter.setData([], [])
        else:
            rec = self._compute_reconstruction(samples, active_sr)
            self.idft_orig_curve.setData(t_ms, samples[:disp_n])
            self.idft_rec_curve.setData(t_ms, rec[:disp_n])
            self.idft_err_curve.setData(t_ms, (samples - rec)[:disp_n])

            _, rec_mag, _, _ = analyze_spectrum(rec, active_sr, window_type=win_type, db_scale=db_scale)
            self.idft_spec_curve.setData(freqs, rec_mag)

            mse, ser = compute_mse_and_ser(samples, rec)
            ser_str = "inf" if np.isinf(ser) else f"{ser:.2f}"
            self.metric_badge.setText(f"IDFT | MSE: {mse:.2e} | SER: {ser_str} dB")
            self.mse_detail_lbl.setText(f"MSE: {mse:.6e}")
            self.ser_detail_lbl.setText(f"SER: {ser_str} dB")
            self._update_idft_val_label()

    def closeEvent(self, event):
        self.audio.stop_all()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = FourierLabWindow()
    win.show()
    sys.exit(app.exec())
