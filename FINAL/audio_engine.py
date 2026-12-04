import threading
import numpy as np
import sounddevice as sd
from synth_core import AdditiveSynthEngine


class AudioEngine:
    """Motor de audio en tiempo real con búfer circular compartido para análisis y visualización."""

    def __init__(self, synth: AdditiveSynthEngine, block_size: int = 512, analysis_size: int = 4096, device=None):
        self.synth = synth
        self.block_size = int(block_size)
        self.analysis_size = int(analysis_size)
        self.device = device
        self.ring_buffer = np.zeros(self.analysis_size * 4, dtype=np.float32)
        self.write_idx = 0
        self.lock = threading.Lock()
        self.stream = None
        self.is_playing = False

        self.custom_buffer = None
        self.custom_cursor = 0
        self.custom_playing = False
        self.custom_stream = None
        self.out_channels = 1

    def _resolve_output_device(self):
        if self.device is not None:
            return self.device
        try:
            default_out = sd.default.device[1]
            if default_out is not None and int(default_out) >= 0:
                info = sd.query_devices(int(default_out))
                if info.get("max_output_channels", 0) > 0:
                    return int(default_out)
        except Exception:
            pass

        try:
            for idx, dev in enumerate(sd.query_devices()):
                if dev.get("max_output_channels", 0) > 0:
                    return idx
        except Exception:
            pass
        return None

    def _resolve_audio_params(self, desired_sr: int) -> tuple[int, int, object]:
        dev = self._resolve_output_device()
        sr = int(desired_sr)
        channels = 1

        try:
            if dev is not None:
                info = sd.query_devices(dev)
                max_ch = int(info.get("max_output_channels", 1))
                channels = 1 if max_ch >= 1 else max_ch
                default_sr = int(info.get("default_samplerate", sr))
            else:
                default_sr = sr
        except Exception:
            default_sr = sr

        for test_sr in (sr, default_sr, 44100, 48000):
            for test_ch in (1, 2):
                try:
                    sd.check_output_settings(device=dev, channels=test_ch, samplerate=test_sr, dtype="float32")
                    return int(test_sr), int(test_ch), dev
                except Exception:
                    continue

        return sr, channels, dev

    def _write_ring_buffer(self, block: np.ndarray):
        n_buf = len(self.ring_buffer)
        frames = len(block)
        if frames >= n_buf:
            self.ring_buffer[:] = block[-n_buf:]
            self.write_idx = 0
            return
        end_idx = self.write_idx + frames
        if end_idx <= n_buf:
            self.ring_buffer[self.write_idx:end_idx] = block
        else:
            first_part = n_buf - self.write_idx
            self.ring_buffer[self.write_idx:] = block[:first_part]
            self.ring_buffer[:frames - first_part] = block[first_part:]
        self.write_idx = end_idx % n_buf

    def _audio_callback(self, outdata, frames, time_info, status):
        with self.lock:
            block = self.synth.process_block(frames)
            if outdata.shape[1] == 1:
                outdata[:, 0] = block
            else:
                outdata[:, :] = block[:, None]
            self._write_ring_buffer(block)

    def start(self):
        self.stop_custom()
        if self.is_playing:
            return
        sr, ch, dev = self._resolve_audio_params(self.synth.sample_rate)
        self.out_channels = ch
        with self.lock:
            self.synth.set_sample_rate(sr)
        self.stream = sd.OutputStream(
            samplerate=sr,
            blocksize=self.block_size,
            channels=ch,
            dtype="float32",
            device=dev,
            callback=self._audio_callback,
        )
        self.stream.start()
        self.is_playing = True

    def stop(self):
        if not self.is_playing:
            return
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        self.is_playing = False

    def _custom_callback(self, outdata, frames, time_info, status):
        with self.lock:
            if self.custom_buffer is None or len(self.custom_buffer) == 0:
                outdata.fill(0.0)
                return
            buf = self.custom_buffer
            n = len(buf)
            end = self.custom_cursor + frames
            if end <= n:
                chunk = buf[self.custom_cursor:end]
            else:
                p1 = buf[self.custom_cursor:]
                p2 = buf[:end - n]
                chunk = np.concatenate((p1, p2))
            self.custom_cursor = end % n
            if len(chunk) < frames:
                chunk = np.pad(chunk, (0, frames - len(chunk)))
            chunk_f32 = chunk.astype(np.float32)
            if outdata.shape[1] == 1:
                outdata[:, 0] = chunk_f32
            else:
                outdata[:, :] = chunk_f32[:, None]
            self._write_ring_buffer(chunk_f32)

    def play_buffer(self, samples: np.ndarray, sample_rate: int | None = None):
        self.stop()
        self.stop_custom()
        arr = np.asarray(samples, dtype=np.float32).flatten()
        if len(arr) == 0:
            return
        max_v = float(np.max(np.abs(arr)))
        if max_v > 1.0:
            arr = arr / max_v
        desired_sr = int(sample_rate) if sample_rate else self.synth.sample_rate
        sr, ch, dev = self._resolve_audio_params(desired_sr)
        with self.lock:
            self.custom_buffer = arr
            self.custom_cursor = 0
        self.custom_stream = sd.OutputStream(
            samplerate=sr,
            blocksize=self.block_size,
            channels=ch,
            dtype="float32",
            device=dev,
            callback=self._custom_callback,
        )
        self.custom_stream.start()
        self.custom_playing = True

    def stop_custom(self):
        if not self.custom_playing:
            return
        if self.custom_stream is not None:
            try:
                self.custom_stream.stop()
                self.custom_stream.close()
            except Exception:
                pass
            self.custom_stream = None
        self.custom_playing = False
        with self.lock:
            self.custom_cursor = 0

    def stop_all(self):
        self.stop()
        self.stop_custom()

    def get_latest_samples(self, num_samples: int) -> np.ndarray:
        with self.lock:
            n_buf = len(self.ring_buffer)
            num_samples = min(num_samples, n_buf)
            start_idx = (self.write_idx - num_samples) % n_buf
            if start_idx < self.write_idx:
                return self.ring_buffer[start_idx:self.write_idx].copy()
            return np.concatenate((self.ring_buffer[start_idx:], self.ring_buffer[:self.write_idx])).copy()
