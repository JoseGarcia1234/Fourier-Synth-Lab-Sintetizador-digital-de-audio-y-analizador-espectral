import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

from synth_core import AdditiveSynthEngine
from spectral_analysis import (
    compute_dft_direct, analyze_spectrum,
    reconstruct_from_rfft, compute_mse_and_ser
)

os.makedirs("resultados_experimentos", exist_ok=True)


def validate_dft_vs_fft():
    fs = 48000
    N = 512
    t = np.arange(N) / fs
    x = 0.6 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 1320 * t)
    X_dft = compute_dft_direct(x)
    X_fft = np.fft.fft(x)
    max_err = np.max(np.abs(X_dft - X_fft))
    print(f"[Validación DFT directa vs FFT] Error máximo absoluto: {max_err:.3e}")


def experiment_a():
    fs = 48000
    N = 4096
    f0 = 440.0
    waves = ["sinusoidal", "cuadrada", "triangular", "diente de sierra"]

    fig, axes = plt.subplots(len(waves), 2, figsize=(13, 10))
    fig.suptitle("Experimento A: Síntesis Aditiva y Espectro de Magnitud (f0 = 440 Hz, 16 osciladores)", fontsize=13)

    for idx, w in enumerate(waves):
        engine = AdditiveSynthEngine(num_oscillators=16, sample_rate=fs, f0=f0, gain=1.0)
        engine.set_waveform(w, amp=0.5, num_terms=16)
        sig = engine.process_block(N)

        freqs, mag, _, _ = analyze_spectrum(sig, fs, window_type="hann", db_scale=False)

        t_ms = np.arange(350) * 1000.0 / fs
        axes[idx, 0].plot(t_ms, sig[:350], color="tab:blue")
        axes[idx, 0].set_title(f"{w.capitalize()} — Tiempo")
        axes[idx, 0].set_xlabel("Tiempo (ms)")
        axes[idx, 0].set_ylabel("Amplitud")
        axes[idx, 0].grid(True, alpha=0.3)

        axes[idx, 1].plot(freqs, mag, color="tab:green")
        axes[idx, 1].set_xlim(0, 8000)
        axes[idx, 1].set_title(f"{w.capitalize()} — Espectro de Magnitud")
        axes[idx, 1].set_xlabel("Frecuencia (Hz)")
        axes[idx, 1].set_ylabel("Magnitud")
        axes[idx, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("resultados_experimentos/experimento_A.png", dpi=150)
    plt.close()
    print("[Experimento A] Gráfica guardada en resultados_experimentos/experimento_A.png")


def experiment_b():
    fs = 48000
    N = 4096
    f0 = 40.0 * fs / N
    phases = [0.0, np.pi / 4.0, np.pi / 2.0, np.pi]
    labels = ["0", "π/4", "π/2", "π"]
    A = 0.6

    fig, axes = plt.subplots(len(phases), 3, figsize=(15, 10))
    fig.suptitle(f"Experimento B: Influencia de la Fase en x(t) = A sin(w0 t) + (A/3) sin(3 w0 t + φ) [f0={f0:.2f} Hz]", fontsize=12)

    for idx, (phi, lbl) in enumerate(zip(phases, labels)):
        engine = AdditiveSynthEngine(num_oscillators=4, sample_rate=fs, f0=f0, gain=1.0)
        engine.oscillators[0].amp = A
        engine.oscillators[0].phase_offset = 0.0
        engine.oscillators[0].active = True

        engine.oscillators[2].amp = A / 3.0
        engine.oscillators[2].phase_offset = phi
        engine.oscillators[2].active = True

        sig = engine.process_block(N)
        freqs, mag, phase_spec, _ = analyze_spectrum(sig, fs, window_type="rectangular", db_scale=False)

        t_ms = np.arange(300) * 1000.0 / fs
        axes[idx, 0].plot(t_ms, sig[:300], color="tab:orange")
        axes[idx, 0].set_title(f"Tiempo (φ = {lbl})")
        axes[idx, 0].set_xlabel("ms")
        axes[idx, 0].grid(True, alpha=0.3)

        axes[idx, 1].stem(freqs[:150], mag[:150], basefmt=" ")
        axes[idx, 1].set_title(f"Magnitud (φ = {lbl})")
        axes[idx, 1].set_xlabel("Hz")
        axes[idx, 1].grid(True, alpha=0.3)

        axes[idx, 2].stem(freqs[:150], phase_spec[:150], basefmt=" ")
        axes[idx, 2].set_title(f"Fase [rad] (φ = {lbl})")
        axes[idx, 2].set_xlabel("Hz")
        axes[idx, 2].set_ylim(-3.5, 3.5)
        axes[idx, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("resultados_experimentos/experimento_B.png", dpi=150)
    plt.close()
    print("[Experimento B] Gráfica guardada en resultados_experimentos/experimento_B.png")


def experiment_c(wav_path: str | None = None):
    if wav_path and os.path.exists(wav_path):
        fs, data = wavfile.read(wav_path)
        if data.ndim > 1:
            data = data.mean(axis=1)
        x = data.astype(np.float32) / np.max(np.abs(data))
    else:
        fs = 48000
        t = np.arange(fs) / fs
        env = np.exp(-2.5 * t) * (1.0 - np.exp(-40 * t))
        x = env * (
            0.5 * np.sin(2 * np.pi * 220 * t)
            + 0.35 * np.sin(2 * np.pi * 440 * t)
            + 0.25 * np.sin(2 * np.pi * 660 * t)
            + 0.15 * np.sin(2 * np.pi * 1100 * t)
            + 0.08 * np.sin(2 * np.pi * 2450 * t)
        )
        x = (x / np.max(np.abs(x))).astype(np.float32)
        wavfile.write("resultados_experimentos/muestra_base.wav", fs, x)

    ratios = [1.0, 0.10, 0.01]
    fig, axes = plt.subplots(len(ratios), 1, figsize=(12, 8))
    fig.suptitle("Experimento C: Reconstrucción por IDFT conservando 100%, 10% y 1% de coeficientes", fontsize=12)

    print("\n--- Resultados Experimento C ---")
    for idx, r in enumerate(ratios):
        rec = reconstruct_from_rfft(x, keep_ratio=r)
        mse, ser = compute_mse_and_ser(x, rec)
        pct = int(r * 100)
        wavfile.write(f"resultados_experimentos/reconstruida_{pct}pct.wav", fs, rec)
        print(f"Conservando {pct:3d}% -> MSE = {mse:.6e} | SER = {ser:.2f} dB")

        axes[idx].plot(x[:2000], label="Original", alpha=0.75)
        axes[idx].plot(rec[:2000], "--", label=f"Reconstruida ({pct}%)", alpha=0.85)
        axes[idx].set_title(f"Conservando {pct}% — MSE: {mse:.3e} | SER: {ser:.2f} dB")
        axes[idx].legend(loc="upper right")
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("resultados_experimentos/experimento_C.png", dpi=150)
    plt.close()
    print("[Experimento C] Gráficas y audios WAV guardados en resultados_experimentos/")


if __name__ == "__main__":
    validate_dft_vs_fft()
    experiment_a()
    experiment_b()
    experiment_c()
