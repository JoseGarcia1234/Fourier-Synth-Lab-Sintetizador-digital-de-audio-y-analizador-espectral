# Fourier Synth Lab
Aplicación interactiva en Python para síntesis aditiva de audio, análisis espectral en tiempo real (DFT/FFT) y reconstrucción de señales mediante IDFT.

## Estructura del Proyecto
- `synth_core.py`: **Paso 1** — Osciladores sinusoidales con continuidad de fase, banco de osciladores, control anti-aliasing y presets de ondas (seno, cuadrada, triangular, diente de sierra, acorde mayor).
- `spectral_analysis.py`: **Paso 2** — DFT directa, FFT en tiempo real con caché de ventanas (Rectangular y Hann), normalización unilateral de magnitud/fase y reconstrucción IDFT.
- `audio_engine.py`: **Paso 3** — Reproducción continua por bloques mediante `sounddevice`, detección automática de dispositivo/frecuencia de muestreo/canales y búfer circular compartido.
- `main_gui.py`: **Paso 4** — Interfaz gráfica (`PySide6` + `PyQtGraph`) con modos de Síntesis, Análisis y Reconstrucción, scroll en frecuencias y renderizado optimizado por pestaña activa.
- `run_experiments.py`: **Paso 5** — Script automatizado para ejecutar los Experimentos A, B y C, calcular métricas (MSE, SER) y generar las gráficas para el reporte técnico.

## Instalación
```bash
pip install -r requirements.txt
```

## Ejecución
1. **Aplicación principal (GUI):**
   ```bash
   python main_gui.py
   ```
2. **Pruebas experimentales y generación de gráficas:**
   ```bash
   python run_experiments.py
   ```
