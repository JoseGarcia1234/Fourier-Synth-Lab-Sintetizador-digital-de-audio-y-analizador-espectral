import numpy as np

_WINDOW_CACHE: dict[tuple[str, int], np.ndarray] = {}


def compute_dft_direct(x: np.ndarray) -> np.ndarray:
    """Calcula la DFT directamente desde su definición matemática (O(N^2))."""
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    n = np.arange(N)
    m = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * m * n / N)
    return W @ x


def get_window(window_type: str, N: int) -> np.ndarray:
    w_type = window_type.lower().strip()
    key = (w_type, int(N))
    if key in _WINDOW_CACHE:
        return _WINDOW_CACHE[key]

    if w_type == "rectangular":
        win = np.ones(N, dtype=np.float64)
    elif w_type == "hann":
        if N <= 1:
            win = np.ones(N, dtype=np.float64)
        else:
            n = np.arange(N, dtype=np.float64)
            win = 0.5 * (1.0 - np.cos((2.0 * np.pi * n) / (N - 1)))
    else:
        raise ValueError(f"Ventana no soportada: {window_type}")

    _WINDOW_CACHE[key] = win
    return win


def analyze_spectrum(signal: np.ndarray, sample_rate: int, window_type: str = "hann", db_scale: bool = False):
    """Calcula frecuencias, magnitudes normalizadas (lineal y opcional dB) y fases mediante rfft."""
    x = np.asarray(signal, dtype=np.float64)
    N = len(x)
    win = get_window(window_type, N)
    xw = x * win

    X = np.fft.rfft(xw)
    freqs = np.fft.rfftfreq(N, d=1.0 / sample_rate)

    win_sum = np.sum(win)
    raw_mag = np.abs(X)
    mag_lin = (2.0 * raw_mag) / max(win_sum, 1e-12)
    mag_lin[0] /= 2.0
    if N % 2 == 0 and len(mag_lin) > 1:
        mag_lin[-1] /= 2.0

    if db_scale:
        mag_disp = 20.0 * np.log10(np.maximum(mag_lin, 1e-12))
    else:
        mag_disp = mag_lin

    phase = np.angle(X)
    max_raw = float(np.max(raw_mag)) if len(raw_mag) > 0 else 0.0
    threshold = 1e-6 * max_raw if max_raw > 0 else 0.0
    phase[raw_mag < threshold] = 0.0

    return freqs, mag_disp, phase, mag_lin


def detect_fundamental_and_harmonics(freqs: np.ndarray, mag_linear: np.ndarray, min_freq: float = 20.0):
    """Estima la frecuencia fundamental dominante y los picos armónicos relevantes."""
    valid = freqs >= min_freq
    if not np.any(valid):
        return 0.0, []

    f_sub = freqs[valid]
    m_sub = mag_linear[valid]
    peak_idx = int(np.argmax(m_sub))
    f0_est = float(f_sub[peak_idx])
    peak_mag = float(m_sub[peak_idx])

    if peak_mag <= 1e-6:
        return 0.0, []

    harmonics = []
    df = (freqs[1] - freqs[0]) * 1.5 if len(freqs) > 1 else 0.0
    for k in range(1, 13):
        target_f = k * f0_est
        idx = int(np.argmin(np.abs(freqs - target_f)))
        if len(freqs) <= 1 or abs(freqs[idx] - target_f) <= df:
            if mag_linear[idx] > 0.03 * peak_mag:
                harmonics.append((k, float(freqs[idx]), float(mag_linear[idx])))

    return f0_est, harmonics


def reconstruct_from_rfft(
    signal: np.ndarray,
    keep_ratio: float = 1.0,
    filter_mode: str = "top_mag",
    cutoff_hz: float = 2000.0,
    sample_rate: int = 48000,
) -> np.ndarray:
    """Reconstruye la señal temporal con irfft según porcentaje de magnitudes o filtro espectral."""
    x = np.asarray(signal, dtype=np.float64)
    N = len(x)
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(N, d=1.0 / sample_rate)

    mode = filter_mode.lower().strip()
    if mode == "lowpass":
        X_filtered = np.where(freqs <= cutoff_hz, X, 0.0 + 0.0j)
    elif mode == "highpass":
        X_filtered = np.where(freqs >= cutoff_hz, X, 0.0 + 0.0j)
    elif keep_ratio < 1.0:
        k_keep = max(1, int(np.ceil(len(X) * keep_ratio)))
        order = np.argpartition(np.abs(X), -k_keep)[-k_keep:]
        X_filtered = np.zeros_like(X)
        X_filtered[order] = X[order]
    else:
        X_filtered = X

    return np.fft.irfft(X_filtered, n=N).astype(np.float32)


def compute_mse_and_ser(original: np.ndarray, reconstructed: np.ndarray) -> tuple[float, float]:
    orig = np.asarray(original, dtype=np.float64)
    rec = np.asarray(reconstructed, dtype=np.float64)
    err = orig - rec
    mse = float(np.mean(err ** 2))
    err_energy = float(np.sum(err ** 2))
    sig_energy = float(np.sum(orig ** 2))
    if err_energy == 0.0:
        ser_db = float("inf")
    else:
        ser_db = float(10.0 * np.log10(max(sig_energy, 1e-18) / err_energy))
    return mse, ser_db
