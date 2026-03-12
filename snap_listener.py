from __future__ import annotations

import queue
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

try:
    import sounddevice as sd
except Exception:
    sd = None


_now = time.perf_counter
_sleep = time.sleep

VERBOSE = False

# Double-snap timing
DOUBLE_SNAP_MIN_GAP = 0.10
DOUBLE_SNAP_MAX_GAP = 0.30

# IPC
WORKER_HOST = "127.0.0.1"
WORKER_PORT = 50555

# Idle loop
IDLE_SLEEP_SEC = 0.010


def log(msg: str) -> None:
    if VERBOSE:
        print(msg, flush=True)


class SnapDetector:
    """
    Tiny always-on audio snap detector.
    """

    def __init__(
        self,
        samplerate: int = 16000,
        blocksize: int = 512,
        cooldown_sec: float = 0.08,
        peak_threshold: float = 0.20,
        crest_threshold: float = 4.8,
        highfreq_ratio_threshold: float = 0.28,
        min_rms_threshold: float = 0.015,
        rearm_rms_threshold: float = 0.008,
        attack_ratio_threshold: float = 2.4,
    ):
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.cooldown_sec = cooldown_sec
        self.peak_threshold = peak_threshold
        self.crest_threshold = crest_threshold
        self.highfreq_ratio_threshold = highfreq_ratio_threshold
        self.min_rms_threshold = min_rms_threshold
        self.rearm_rms_threshold = rearm_rms_threshold
        self.attack_ratio_threshold = attack_ratio_threshold

        self._stream = None
        self._last_trigger_time = 0.0
        self._events = queue.SimpleQueue()
        self.available = sd is not None

        self._in_event = False
        self._prev_rms_slow = 1e-6

    def start(self) -> None:
        if not self.available:
            raise RuntimeError("sounddevice is not installed or unavailable")

        self._stream = sd.InputStream(
            channels=1,
            samplerate=self.samplerate,
            blocksize=self.blocksize,
            dtype="float32",
            latency="low",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def consume_all_snaps(self) -> list[float]:
        out = []
        get_nowait = self._events.get_nowait
        while True:
            try:
                out.append(get_nowait())
            except Exception:
                break
        return out

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            return

        audio = np.asarray(indata[:, 0], dtype=np.float32)
        if audio.size == 0:
            return

        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio * audio)) + 1e-8)
        crest = peak / rms

        windowed = audio * np.hanning(len(audio))
        spec = np.fft.rfft(windowed)
        mag2 = np.abs(spec) ** 2
        freqs = np.fft.rfftfreq(len(windowed), d=1.0 / self.samplerate)

        total_energy = float(np.sum(mag2) + 1e-8)
        high_energy = float(np.sum(mag2[freqs >= 2000.0]))
        high_ratio = high_energy / total_energy

        rms_slow = 0.92 * self._prev_rms_slow + 0.08 * rms
        attack_ratio = rms / max(rms_slow, 1e-6)

        is_candidate = (
            peak >= self.peak_threshold
            and rms >= self.min_rms_threshold
            and crest >= self.crest_threshold
            and high_ratio >= self.highfreq_ratio_threshold
            and attack_ratio >= self.attack_ratio_threshold
        )

        now = _now()

        if (not self._in_event) and is_candidate and (now - self._last_trigger_time) >= self.cooldown_sec:
            self._last_trigger_time = now
            self._in_event = True
            self._events.put(now)

        rearm_ok = (
            peak < (self.peak_threshold * 0.45)
            and rms < max(self.rearm_rms_threshold, rms_slow * 1.20)
        )

        if self._in_event and rearm_ok:
            self._in_event = False

        self._prev_rms_slow = rms_slow


def send_worker_command(command: str) -> bool:
    data = command.encode("utf-8")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.sendto(data, (WORKER_HOST, WORKER_PORT))
        return True
    except Exception:
        return False
    finally:
        sock.close()


def launch_worker() -> subprocess.Popen | None:
    worker_path = Path(__file__).resolve().with_name("hand_mouse.py")
    if not worker_path.exists():
        log(f"Worker not found: {worker_path}")
        return None

    kwargs = {
        "args": [sys.executable, str(worker_path)],
        "cwd": str(worker_path.parent),
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }

    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    try:
        proc = subprocess.Popen(**kwargs)
        return proc
    except Exception as exc:
        log(f"Failed to launch worker: {exc}")
        return None


def main() -> None:
    if sd is None:
        raise RuntimeError("Install sounddevice first")

    detector = SnapDetector()
    detector.start()

    worker_proc: subprocess.Popen | None = None
    pending_snap_time = None

    log("Listener started")

    try:
        while True:
            # Reap dead worker handle
            if worker_proc is not None and worker_proc.poll() is not None:
                worker_proc = None
                log("Worker exited")

            now = _now()
            snaps = detector.consume_all_snaps()

            for snap_t in snaps:
                if pending_snap_time is None:
                    pending_snap_time = snap_t
                else:
                    dt = snap_t - pending_snap_time

                    if DOUBLE_SNAP_MIN_GAP <= dt <= DOUBLE_SNAP_MAX_GAP:
                        pending_snap_time = None

                        # Idle -> double snap = launch worker
                        if worker_proc is None:
                            worker_proc = launch_worker()
                            if worker_proc is not None:
                                log("Double snap -> launched worker")
                        # Active -> double snap = stop worker
                        else:
                            send_worker_command("STOP")
                            log("Double snap -> stop worker")
                    else:
                        pending_snap_time = snap_t

            # Single snap while worker active = reset
            if pending_snap_time is not None and (now - pending_snap_time) > DOUBLE_SNAP_MAX_GAP:
                pending_snap_time = None
                if worker_proc is not None:
                    send_worker_command("RESET")
                    log("Single snap -> reset worker")

            _sleep(IDLE_SLEEP_SEC)

    finally:
        detector.stop()


if __name__ == "__main__":
    main()
