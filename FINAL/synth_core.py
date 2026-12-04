import numpy as np


class SineOscillator:
    """Oscilador sinusoidal discreto con acumulador de fase continuo entre bloques."""

    def __init__(
        self,
        sample_rate: int = 48000,
        amp: float = 0.2,
        phase_offset: float = 0.0,
        active: bool = True,
        freq_override: float | None = None,
    ):
        self.sample_rate = int(sample_rate)
        self.amp = float(amp)
        self.phase_offset = float(phase_offset)
        self.active = bool(active)
        self.freq_override = freq_override
        self.phase = 0.0

    def reset_phase(self):
        self.phase = 0.0

    def render(self, freq: float, num_samples: int) -> np.ndarray:
        if not self.active or self.amp == 0.0 or freq <= 0.0:
            return np.zeros(num_samples, dtype=np.float32)

        step = (2.0 * np.pi * freq) / self.sample_rate
        phases = self.phase + step * np.arange(num_samples, dtype=np.float64)
        signal = self.amp * np.sin(phases + self.phase_offset)

        self.phase = float((self.phase + step * num_samples) % (2.0 * np.pi))
        return signal.astype(np.float32)


class AdditiveSynthEngine:
    """Banco de osciladores y motor de síntesis aditiva con control de frecuencia, amplitud, fase y aliasing."""

    def __init__(self, num_oscillators: int = 16, sample_rate: int = 48000, f0: float = 440.0, gain: float = 0.45):
        self.sample_rate = int(sample_rate)
        self.f0 = float(f0)
        self.gain = float(gain)
        self.anti_aliasing = True
        self.last_clipping = False
        self.oscillators = [
            SineOscillator(sample_rate=self.sample_rate, amp=0.0, active=(i == 0))
            for i in range(num_oscillators)
        ]
        self.set_waveform("sinusoidal", amp=0.8, num_terms=num_oscillators)

    def set_sample_rate(self, sample_rate: int):
        self.sample_rate = int(sample_rate)
        for osc in self.oscillators:
            osc.sample_rate = self.sample_rate

    def set_num_oscillators(self, new_count: int):
        new_count = max(1, min(128, int(new_count)))
        current = len(self.oscillators)
        if new_count > current:
            for _ in range(current, new_count):
                self.oscillators.append(
                    SineOscillator(
                        sample_rate=self.sample_rate,
                        amp=0.0,
                        phase_offset=0.0,
                        active=False,
                        freq_override=None,
                    )
                )
        elif new_count < current:
            self.oscillators = self.oscillators[:new_count]

    def reset_all_phases(self):
        for osc in self.oscillators:
            osc.reset_phase()

    def get_oscillator_freqs(self) -> list[float]:
        nyquist = self.sample_rate / 2.0
        freqs = []
        for k, osc in enumerate(self.oscillators, start=1):
            fk = osc.freq_override if osc.freq_override is not None else (k * self.f0)
            if self.anti_aliasing and fk >= nyquist:
                freqs.append(0.0)
            else:
                freqs.append(float(fk))
        return freqs

    def set_waveform(self, waveform: str, amp: float = 0.8, num_terms: int | None = None):
        n_osc = len(self.oscillators)
        limit = n_osc if num_terms is None else min(num_terms, n_osc)
        w = waveform.lower().strip()

        for osc in self.oscillators:
            osc.amp = 0.0
            osc.phase_offset = 0.0
            osc.active = False
            osc.freq_override = None
            osc.reset_phase()

        for k in range(1, limit + 1):
            coeff = 0.0
            if w in ("sine", "seno", "sinusoidal"):
                coeff = amp if k == 1 else 0.0
            elif w in ("square", "cuadrada"):
                if k % 2 == 1:
                    coeff = (4.0 * amp / np.pi) * (1.0 / k)
            elif w in ("triangle", "triangular"):
                if k % 2 == 1:
                    m = (k - 1) // 2
                    coeff = (8.0 * amp / (np.pi ** 2)) * ((-1.0) ** m) / (k ** 2)
            elif w in ("sawtooth", "sierra", "diente de sierra"):
                coeff = (2.0 * amp / np.pi) * (((-1.0) ** (k + 1)) / k)
            elif w in ("acorde mayor", "major chord", "acorde"):
                ratios = [1.0, 1.25, 1.5, 2.0]
                if k <= len(ratios):
                    osc = self.oscillators[k - 1]
                    osc.freq_override = ratios[k - 1] * self.f0
                    osc.amp = amp / k
                    osc.phase_offset = 0.0
                    osc.active = True
                continue
            else:
                raise ValueError(f"Forma de onda no soportada: {waveform}")

            osc = self.oscillators[k - 1]
            if coeff < 0.0:
                osc.amp = abs(coeff)
                osc.phase_offset = np.pi
            else:
                osc.amp = coeff
                osc.phase_offset = 0.0
            osc.active = osc.amp > 0.0

    def render_preview_snapshot(self, num_samples: int) -> np.ndarray:
        """Renderiza un snapshot limpio desde fase 0 sin alterar el acumulador del audio en vivo."""
        mix = np.zeros(num_samples, dtype=np.float64)
        freqs = self.get_oscillator_freqs()
        t = np.arange(num_samples, dtype=np.float64) / self.sample_rate
        for osc, fk in zip(self.oscillators, freqs):
            if fk > 0.0 and osc.active and osc.amp > 0.0:
                mix += osc.amp * np.sin(2.0 * np.pi * fk * t + osc.phase_offset)
        raw_out = self.gain * mix
        return np.clip(raw_out, -1.0, 1.0).astype(np.float32)

    def process_block(self, num_samples: int) -> np.ndarray:
        mix = np.zeros(num_samples, dtype=np.float32)
        freqs = self.get_oscillator_freqs()
        for osc, fk in zip(self.oscillators, freqs):
            if fk > 0.0 and osc.active:
                mix += osc.render(fk, num_samples)

        raw_out = self.gain * mix
        self.last_clipping = bool(np.any(np.abs(raw_out) > 1.0))
        return np.clip(raw_out, -1.0, 1.0).astype(np.float32)
