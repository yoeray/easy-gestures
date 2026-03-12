from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
import numpy as np

try:
    import sounddevice as sd
except Exception:
    sd = None


SAMPLE_RATE = 16000
CLIP_SEC = 0.8
BLOCK = 256
HOP = 128

# More positives = better. More negatives = much better.
NUM_POSITIVE = 40
NUM_NEGATIVE = 80


@dataclass
class FeatureRow:
    label: int  # 1 = snap, 0 = not snap
    peak: float
    rms: float
    crest: float
    high_ratio: float
    attack_ratio: float


def record_clip(seconds: float, samplerate: int) -> np.ndarray:
    if sd is None:
        raise RuntimeError("sounddevice is not installed")

    frames = int(seconds * samplerate)
    audio = sd.rec(frames, samplerate=samplerate, channels=1, dtype="float32")
    sd.wait()
    return audio[:, 0].copy()


def sliding_windows(audio: np.ndarray, block: int, hop: int):
    if len(audio) < block:
        padded = np.zeros(block, dtype=np.float32)
        padded[: len(audio)] = audio
        yield padded
        return

    for start in range(0, len(audio) - block + 1, hop):
        yield audio[start : start + block]


def extract_features(audio: np.ndarray, samplerate: int) -> dict[str, float]:
    peak_max = 0.0
    rms_max = 0.0
    crest_max = 0.0
    high_ratio_max = 0.0
    attack_ratio_max = 0.0

    rms_slow = 1e-6

    for win in sliding_windows(audio, BLOCK, HOP):
        peak = float(np.max(np.abs(win)))
        rms = float(np.sqrt(np.mean(win * win)) + 1e-8)
        crest = peak / rms

        windowed = win * np.hanning(len(win))
        spec = np.fft.rfft(windowed)
        mag2 = np.abs(spec) ** 2
        freqs = np.fft.rfftfreq(len(windowed), d=1.0 / samplerate)

        total_energy = float(np.sum(mag2) + 1e-8)
        high_energy = float(np.sum(mag2[freqs >= 2000.0]))
        high_ratio = high_energy / total_energy

        rms_slow = 0.92 * rms_slow + 0.08 * rms
        attack_ratio = rms / max(rms_slow, 1e-6)

        peak_max = max(peak_max, peak)
        rms_max = max(rms_max, rms)
        crest_max = max(crest_max, crest)
        high_ratio_max = max(high_ratio_max, high_ratio)
        attack_ratio_max = max(attack_ratio_max, attack_ratio)

    return {
        "peak": peak_max,
        "rms": rms_max,
        "crest": crest_max,
        "high_ratio": high_ratio_max,
        "attack_ratio": attack_ratio_max,
    }


def prompt_and_record(kind: str, idx: int, total: int) -> np.ndarray:
    print()
    print(f"[{kind} {idx}/{total}]")
    print("Get ready...")
    time.sleep(0.6)
    print("3")
    time.sleep(0.4)
    print("2")
    time.sleep(0.4)
    print("1")
    time.sleep(0.4)
    print("RECORD")
    audio = record_clip(CLIP_SEC, SAMPLE_RATE)
    print("Done.")
    return audio


def collect_dataset() -> list[FeatureRow]:
    rows: list[FeatureRow] = []

    print("=== SNAP CALIBRATION ===")
    print("Record SNAP samples first.")
    print("Each recording is one short clip.")
    print()

    for i in range(1, NUM_POSITIVE + 1):
        audio = prompt_and_record("SNAP", i, NUM_POSITIVE)
        feats = extract_features(audio, SAMPLE_RATE)
        rows.append(FeatureRow(
            label=1,
            peak=feats["peak"],
            rms=feats["rms"],
            crest=feats["crest"],
            high_ratio=feats["high_ratio"],
            attack_ratio=feats["attack_ratio"],
        ))

    print()
    print("Now record NON-SNAP samples.")
    print("Do keyboard taps, mouse clicks, desk taps, claps, speech bursts, silence, random noise.")
    print()

    for i in range(1, NUM_NEGATIVE + 1):
        audio = prompt_and_record("NONSNAP", i, NUM_NEGATIVE)
        feats = extract_features(audio, SAMPLE_RATE)
        rows.append(FeatureRow(
            label=0,
            peak=feats["peak"],
            rms=feats["rms"],
            crest=feats["crest"],
            high_ratio=feats["high_ratio"],
            attack_ratio=feats["attack_ratio"],
        ))

    return rows


def evaluate(rows: list[FeatureRow], th: dict[str, float]) -> dict[str, float]:
    tp = fp = tn = fn = 0

    for r in rows:
        pred = (
            r.peak >= th["peak"]
            and r.rms >= th["rms"]
            and r.crest >= th["crest"]
            and r.high_ratio >= th["high_ratio"]
            and r.attack_ratio >= th["attack_ratio"]
        )

        if pred and r.label == 1:
            tp += 1
        elif pred and r.label == 0:
            fp += 1
        elif (not pred) and r.label == 0:
            tn += 1
        else:
            fn += 1

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    beta = 0.5  # prefer precision
    beta2 = beta * beta
    f05 = (1 + beta2) * precision * recall / max(beta2 * precision + recall, 1e-9)

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f05": f05,
    }


def build_candidates(values: np.ndarray) -> np.ndarray:
    qs = np.array([0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99])
    cand = np.quantile(values, qs)
    return np.unique(np.round(cand, 6))


def search_thresholds(rows: list[FeatureRow]) -> tuple[dict[str, float], dict[str, float]]:
    peaks = np.array([r.peak for r in rows], dtype=np.float32)
    rmss = np.array([r.rms for r in rows], dtype=np.float32)
    crests = np.array([r.crest for r in rows], dtype=np.float32)
    highs = np.array([r.high_ratio for r in rows], dtype=np.float32)
    attacks = np.array([r.attack_ratio for r in rows], dtype=np.float32)

    peak_cands = build_candidates(peaks)
    rms_cands = build_candidates(rmss)
    crest_cands = build_candidates(crests)
    high_cands = build_candidates(highs)
    attack_cands = build_candidates(attacks)

    best_th = None
    best_metrics = None

    # Precision-first search:
    # prefer higher precision, then higher recall, then higher F0.5
    for p, r, c, h, a in itertools.product(
        peak_cands, rms_cands, crest_cands, high_cands, attack_cands
    ):
        th = {
            "peak": float(p),
            "rms": float(r),
            "crest": float(c),
            "high_ratio": float(h),
            "attack_ratio": float(a),
        }
        m = evaluate(rows, th)

        if best_metrics is None:
            best_th = th
            best_metrics = m
            continue

        better = False
        if m["precision"] > best_metrics["precision"]:
            better = True
        elif m["precision"] == best_metrics["precision"]:
            if m["recall"] > best_metrics["recall"]:
                better = True
            elif m["recall"] == best_metrics["recall"] and m["f05"] > best_metrics["f05"]:
                better = True

        if better:
            best_th = th
            best_metrics = m

    return best_th, best_metrics


def summarize_class(rows: list[FeatureRow], label: int, name: str):
    sub = [r for r in rows if r.label == label]
    print()
    print(f"=== {name} SUMMARY ===")
    for field in ["peak", "rms", "crest", "high_ratio", "attack_ratio"]:
        vals = np.array([getattr(r, field) for r in sub], dtype=np.float32)
        p10 = np.quantile(vals, 0.10)
        p50 = np.quantile(vals, 0.50)
        p90 = np.quantile(vals, 0.90)
        print(f"{field:12s} p10={p10:.4f}  p50={p50:.4f}  p90={p90:.4f}")


def main():
    if sd is None:
        raise RuntimeError("Install sounddevice first: pip install sounddevice numpy")

    rows = collect_dataset()

    summarize_class(rows, 1, "SNAP")
    summarize_class(rows, 0, "NON-SNAP")

    best_th, best_metrics = search_thresholds(rows)

    print()
    print("=== RECOMMENDED THRESHOLDS ===")
    print(f'peak_threshold = {best_th["peak"]:.4f}')
    print(f'min_rms_threshold = {best_th["rms"]:.4f}')
    print(f'crest_threshold = {best_th["crest"]:.4f}')
    print(f'highfreq_ratio_threshold = {best_th["high_ratio"]:.4f}')
    print(f'attack_ratio_threshold = {best_th["attack_ratio"]:.4f}')

    print()
    print("=== FIT METRICS ON YOUR CALIBRATION SET ===")
    for k in ["tp", "fp", "tn", "fn", "precision", "recall", "f05"]:
        v = best_metrics[k]
        if isinstance(v, float):
            print(f"{k:10s}: {v:.4f}")
        else:
            print(f"{k:10s}: {v}")

    print()
    print("Paste those thresholds into SnapDetector.")
    print("Keep rearm/cooldown separate; those control double-trigger behavior, not snap identity.")


if __name__ == "__main__":
    main()
