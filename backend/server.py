"""
RESONANCE — Vibrational Frequency Analyzer
Backend: Full STFT + Binaural + LUFS + Confidence + Weighted Scoring
Following the Measurable Classification methodology
432 Hz alignment + Solfeggio framework with 440 Hz as a hard penalty
"""

import os, uuid, shutil, tempfile, traceback, subprocess, re
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
import librosa

# pyloudnorm for proper LUFS measurement (BS.1770)
try:
    import pyloudnorm as pyln
    HAS_PYLN = True
except ImportError:
    HAS_PYLN = False
    print("⚠ pyloudnorm not installed — LUFS will be approximated from RMS")

app = Flask(__name__)
CORS(app)
TEMP_DIR = tempfile.gettempdir()

SOLFEGGIO = np.array([174, 285, 396, 417, 528, 639, 741, 852, 963], dtype=float)
SOLFEGGIO_NAMES = ["Foundation","Quantum Cognition","Liberation","Transformation",
                   "DNA Repair / Love","Relationships","Awakening","Intuition","Crown / Oneness"]


# ─────────────────────────────────────────────
#  Audio Loading — preserve stereo for binaural
# ─────────────────────────────────────────────

def load_audio(filepath):
    """Load audio preserving native sample rate and stereo channels."""
    y, sr = librosa.load(filepath, sr=None, mono=False, duration=180)
    if y.ndim == 1:
        mono   = y - np.mean(y)
        stereo = None
    else:
        y      = y - np.mean(y, axis=1, keepdims=True)
        stereo = y
        mono   = np.mean(y, axis=0)
    return mono.astype(np.float32), stereo, int(sr)


# ─────────────────────────────────────────────
#  STFT Power Spectrogram
# ─────────────────────────────────────────────

def stft_power(y, sr, n_fft=8192, hop_length=1024):
    """Compute power spectrogram via STFT."""
    D     = librosa.stft(y, n_fft=n_fft, hop_length=hop_length,
                         win_length=n_fft, window="hann", center=True)
    P     = np.abs(D) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    return P, freqs


# ─────────────────────────────────────────────
#  Band Energy Percentages
# ─────────────────────────────────────────────

def band_energy_percent(P, freqs):
    """Compute energy share for each frequency band as % of audible total."""
    aud   = (freqs >= 20) & (freqs <= 20000)
    total = float(P[aud, :].sum()) + 1e-12
    bands = {
        "infrasound":       (0,    20),
        "sub_bass":         (20,   60),
        "bass":             (60,   250),
        "midrange":         (250,  4000),
        "treble":           (4000, 20000),
        "low_55":           (20,   55),
        "clarity_250_4000": (250,  4000),
        "treble_4k_12k":    (4000, 12000),
    }
    out = {}
    for name, (lo, hi) in bands.items():
        mask     = (freqs >= lo) & (freqs < hi)
        out[name] = 100.0 * float(P[mask, :].sum()) / total
    return out


# ─────────────────────────────────────────────
#  Tuning Estimation (A4 inference)
# ─────────────────────────────────────────────

def estimate_a4(mono, sr):
    """Estimate the song's A4 reference frequency."""
    try:
        deviation = librosa.estimate_tuning(
            y=mono, sr=sr, n_fft=8192, resolution=0.01, bins_per_octave=12
        )
        a4 = 440.0 * (2.0 ** (float(deviation) / 12.0))
    except Exception:
        return None, "low"

    # Confidence via voiced-fraction from pyin
    try:
        f0, voiced_flag, _ = librosa.pyin(
            mono,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr, frame_length=4096, hop_length=512
        )
        voiced_fraction = float(np.mean(~np.isnan(f0)))
        if voiced_fraction >= 0.30:   tconf = "high"
        elif voiced_fraction >= 0.15: tconf = "medium"
        else:                         tconf = "low"
    except Exception:
        tconf = "medium"

    return round(a4, 2), tconf


# ─────────────────────────────────────────────
#  Solfeggio Detection — with time-presence
# ─────────────────────────────────────────────

def detect_solfeggio(P, freqs):
    """Detect solfeggio frequency presence using energy share AND time presence."""
    aud   = (freqs >= 20) & (freqs <= 20000)
    total = float(P[aud, :].sum()) + 1e-12
    results = []

    for target, name in zip(SOLFEGGIO, SOLFEGGIO_NAMES):
        tol   = max(5.0, 0.01 * target)
        core  = (freqs >= target - tol) & (freqs <= target + tol)
        local = (freqs >= target - 3 * tol) & (freqs <= target + 3 * tol)

        core_e  = float(P[core, :].sum())
        local_e = float(P[local, :].sum()) + 1e-12

        # Per-frame share of energy in the target band vs neighborhood
        frame_core  = P[core, :].sum(axis=0)
        frame_local = P[local, :].sum(axis=0) + 1e-12
        local_ratio = frame_core / frame_local

        # Stricter presence: target must dominate its neighborhood
        presence = 100.0 * float(np.mean(local_ratio >= 0.35))

        pct_local = 100.0 * core_e / local_e

        # Classification: only recognize a match if local dominance is above 50%
        if pct_local >= 50 and presence >= 20:
            match = "match"
        elif pct_local >= 90:
            # Pure-tone fallback — overwhelming dominance counts even with low presence
            match = "match"
        else:
            match = "none"

        results.append({
            "hz":           int(target),
            "name":         name,
            "pct_local":    round(pct_local, 1),
            "presence_pct": round(presence, 1),
            "match":        match,
        })

    # Keep only the HIGHEST Hz that matched — others demoted to "none"
    # The highest-frequency match represents the dominant healing alignment
    highest_match_idx = -1
    for i in range(len(results) - 1, -1, -1):
        if results[i]["match"] == "match":
            highest_match_idx = i
            break
    if highest_match_idx >= 0:
        for i, r in enumerate(results):
            if i != highest_match_idx:
                r["match"] = "none"
    return results


# ─────────────────────────────────────────────
#  Binaural Beat Detection (Stereo)
# ─────────────────────────────────────────────

def detect_binaural_candidates(stereo, sr, n_fft=16384, hop_length=2048):
    """Detect stable left/right frequency differences (binaural candidates)."""
    if stereo is None or stereo.shape[0] < 2:
        return []

    left, right = stereo[0], stereo[1]
    PL, freqs   = stft_power(left,  sr, n_fft=n_fft, hop_length=hop_length)
    PR, _       = stft_power(right, sr, n_fft=n_fft, hop_length=hop_length)

    valid = (freqs >= 80) & (freqs <= 1000)
    f     = freqs[valid]
    PLv   = PL[valid, :]
    PRv   = PR[valid, :]

    if PLv.shape[0] == 0 or PLv.shape[1] == 0:
        return []

    idx_l   = np.argmax(PLv, axis=0)
    idx_r   = np.argmax(PRv, axis=0)
    peak_l  = f[idx_l]
    peak_r  = f[idx_r]
    diff    = np.abs(peak_l - peak_r)
    carrier = 0.5 * (peak_l + peak_r)

    candidates = []
    mask  = (diff >= 0.5) & (diff <= 40.0) & (carrier <= 1000.0)
    if not np.any(mask):
        return candidates

    # Group consecutive frames into stable segments
    start = None
    for i, ok in enumerate(mask):
        if ok and start is None:
            start = i
        if (not ok or i == len(mask) - 1) and start is not None:
            end   = i if not ok else i + 1
            dur_s = (end - start) * hop_length / sr
            if dur_s >= 2.0:
                d_med = float(np.median(diff[start:end]))
                c_med = float(np.median(carrier[start:end]))
                if d_med < 4:     band = "Delta"
                elif d_med < 8:   band = "Theta"
                elif d_med < 13:  band = "Alpha"
                elif d_med < 20:  band = "Low Beta"
                elif d_med < 30:  band = "High Beta"
                else:             band = "Gamma"
                candidates.append({
                    "difference_hz": round(d_med, 2),
                    "carrier_hz":    round(c_med, 1),
                    "duration_s":    round(dur_s, 1),
                    "band":          band,
                })
            start = None

    # Sort by duration (longest most reliable)
    candidates.sort(key=lambda x: x["duration_s"], reverse=True)
    return candidates[:5]


# ─────────────────────────────────────────────
#  Loudness — LUFS via BS.1770
# ─────────────────────────────────────────────

def measure_loudness(mono, stereo, sr):
    """Compute integrated LUFS loudness and RMS metrics."""
    lufs = None
    if HAS_PYLN:
        try:
            sig_for_lufs = stereo.T if stereo is not None else mono
            meter        = pyln.Meter(sr)
            lufs         = float(meter.integrated_loudness(sig_for_lufs))
        except Exception as e:
            print(f"[lufs] failed: {e}")
            lufs = None

    # Fallback: approximate from RMS if pyloudnorm unavailable
    if lufs is None:
        rms_global = float(np.sqrt(np.mean(mono**2)) + 1e-12)
        # Rough mapping: RMS to approximate LUFS (-23 LUFS ≈ 0.05 RMS)
        lufs = round(20 * np.log10(rms_global) - 1.0, 2) if rms_global > 0 else -60.0

    rms_frames = librosa.feature.rms(y=mono, frame_length=2048, hop_length=512)[0]
    return round(float(lufs), 2), round(float(np.mean(rms_frames)), 6), round(float(np.percentile(rms_frames, 95)), 6)


# ─────────────────────────────────────────────
#  BPM Detection — multiple fallbacks
# ─────────────────────────────────────────────

def detect_bpm(mono, sr):
    """Detect BPM with multiple fallback methods."""
    bpm = 0.0
    try:
        tempo, _ = librosa.beat.beat_track(y=mono, sr=sr)
        bpm = float(tempo)
    except Exception:
        bpm = 0.0

    if bpm < 20 or bpm > 300:
        try:
            onset_env = librosa.onset.onset_strength(y=mono, sr=sr)
            t2 = librosa.feature.rhythm.tempo(onset_envelope=onset_env, sr=sr)
            bpm = float(t2[0]) if hasattr(t2, '__len__') else float(t2)
        except Exception:
            bpm = 0.0

    if bpm < 20:
        try:
            y_perc   = librosa.effects.percussive(mono)
            tempo3, _ = librosa.beat.beat_track(y=y_perc, sr=sr)
            bpm      = float(tempo3)
        except Exception:
            bpm = 0.0

    return round(bpm, 1) if 20 <= bpm <= 300 else 0.0


# ─────────────────────────────────────────────
#  Confidence Score
# ─────────────────────────────────────────────

def confidence_score(duration_s, stereo, tconf, lossy=False):
    """Multi-factor confidence multiplier."""
    c = 1.0
    if duration_s < 30:    c *= 0.50
    elif duration_s < 120: c *= 0.75
    if stereo is None:     c *= 0.70
    if lossy:              c *= 0.80
    if tconf == "medium":  c *= 0.90
    elif tconf == "low":   c *= 0.75
    c = float(np.clip(c, 0.0, 1.0))
    label = "high" if c >= 0.80 else ("medium" if c >= 0.55 else "low")
    return round(c, 2), label


# ─────────────────────────────────────────────
#  Scoring Formula — Weighted 5-Component
# ─────────────────────────────────────────────

def compute_score(a4, tconf, bands, lufs, solfeggio, binaural,
                  dominant_hz, sub_bass_presence, brainwave_state="", target_a4=432.0):
    """
    100 × (0.25T + 0.10S + 0.30B + 0.20R + 0.15L)
    With hard 440 Hz penalty preserved.
    """

    # ── T: Tuning alignment to 432 Hz ──
    # Non-432, non-440 tunings get a neutral baseline of 0.5 — not zero.
    # Only true 432 Hz tuning earns the full bonus.
    if a4 is None or tconf == "low":
        T = 0.5  # neutral when tuning is uncertain (pure tones, etc)
    else:
        err = abs(a4 - target_a4)
        if   err <= 0.5: T = 1.00
        elif err <= 2.0: T = 0.80
        elif err <= 4.0: T = 0.55
        else:            T = 0.50  # other tunings — neutral, not penalized

    # Detect 440 Hz tuning explicitly (for hard penalty)
    is_440 = a4 is not None and abs(a4 - 440) < 4.0

    # ── S: Solfeggio match — neutral if absent (no penalty for not having them) ──
    # Solfeggio presence is a bonus, not a requirement. A song without solfeggio
    # content is not penalized — it just doesn't earn the bonus.
    matches_count = sum(1 for s in solfeggio if s["match"] == "match")
    if matches_count > 0:
        top3 = sorted([s["pct_local"] / 100.0 for s in solfeggio], reverse=True)[:3]
        S = float(np.mean(np.clip(top3, 0.0, 1.0)))
    else:
        S = 0.65  # neutral baseline — no penalty for absence, slight credit

    # ── B: Spectral balance ──
    low55   = bands["low_55"]           / 100.0
    bass    = bands["bass"]             / 100.0
    clarity = bands["clarity_250_4000"] / 100.0
    treble  = bands["treble_4k_12k"]    / 100.0

    def clamp01(x):
        return max(0.0, min(1.0, x))

    B = (0.55
         + 0.30 * clamp01((clarity - 0.35) / 0.25)
         + 0.15 * clamp01((treble  - 0.08) / 0.15)
         - 0.35 * clamp01((low55   - 0.08) / 0.12)
         - 0.20 * clamp01((bass    - 0.35) / 0.20)
         - 0.20 * clamp01((treble  - 0.30) / 0.20))
    B = clamp01(B)

    # ── R: Binaural / Brainwave range ──
    # All brainwave states earn at least a neutral baseline (0.60).
    # Only sub-bass dominant (handled separately at ≤50 Hz) is penalized.
    # Higher healing-mode bands earn more, but no band is penalized.
    band_to_score = {
        "Delta":     0.65,
        "Theta":     0.80,
        "Alpha":     0.85,
        "Low Beta":  0.70,
        "High Beta": 0.60,   # no longer penalized — just neutral
        "Gamma":     0.70,
    }
    if binaural:
        best = binaural[0]
        R = band_to_score.get(best["band"], 0.50)
    else:
        # No binaural — use brainwave state from BPM
        # Extract the band name from "Alpha (8-12 Hz)" -> "Alpha"
        bw_name = brainwave_state.split(" (")[0] if brainwave_state else ""
        R = band_to_score.get(bw_name, 0.50)

    # ── L: Loudness softness ──
    if   lufs <= -16: L = 1.00
    elif lufs <= -12: L = 0.80
    elif lufs <= -10: L = 0.55
    elif lufs <= -8:  L = 0.25
    else:             L = 0.10

    # ── Weighted high score ──
    high = 100.0 * (0.25*T + 0.10*S + 0.30*B + 0.20*R + 0.15*L)

    # ── 440 Hz penalty — proximity-based ──
    # Penalty scales with how close A4 is to exactly 440 Hz:
    #   within 0.5 Hz of 440: -12 (exact match)
    #   within 2 Hz of 440:   -10
    #   within 4 Hz of 440:   -8
    if a4 is not None:
        err_440 = abs(a4 - 440.0)
        if err_440 <= 0.5:
            high -= 12.0
        elif err_440 <= 2.0:
            high -= 10.0
        elif err_440 <= 4.0:
            high -= 8.0

    # ── Sub-bass dominant penalty ──
    # If dominant Hz is at or below 50 Hz, apply a scaling penalty:
    # 1 point deducted per Hz below 50 (e.g. 47 Hz = -3 pts, 30 Hz = -20 pts)
    if dominant_hz <= 50:
        sub_bass_penalty = (50 - dominant_hz)
        high -= sub_bass_penalty

    # ── Pure-tone solfeggio bonus ──
    # If A4 is None it means we detected a pure tone (or untuned audio).
    # Check if the dominant frequency is exactly a solfeggio/432 Hz peak —
    # if so, give a large bonus since this is a pure healing frequency.
    HEALING_PURE = [174, 285, 396, 417, 432, 528, 639, 741, 852, 963]
    if a4 is None:
        closest_h = min(HEALING_PURE, key=lambda h: abs(h - dominant_hz))
        if abs(dominant_hz - closest_h) < max(3, 0.015 * closest_h):
            high += 45.0  # strong bonus for a pure healing tone

    # ── Hard heavy sub-bass energy penalty ──
    if sub_bass_presence == "high":
        high -= 12.0
    elif sub_bass_presence == "moderate":
        high -= 5.0

    high = float(np.clip(high, 0.0, 100.0))
    low  = 100.0 - high

    # Verdict thresholds
    if   high >= 58: verdict = "high"
    elif high >= 38: verdict = "neutral"
    else:            verdict = "low"

    # ── AUTOMATIC HIGH VIBRATIONAL OVERRIDE ──
    # Only fires when there is genuine, strong evidence of healing frequencies —
    # not just a coincidental harmonic in an otherwise mainstream song.
    #
    # Requirements (ALL must be true):
    #   1. At least one solfeggio match passes the strict threshold
    #   2. The matched solfeggio band has VERY strong local dominance (≥65%)
    #      AND substantial time presence (≥45%) — coincidental harmonics
    #      from 440 Hz pop/bass tracks won't pass this bar
    #   3. The song is not bass-dominant (bass band ≤ 40% of total energy)
    #
    # If any of these fail, normal score-based verdict applies.

    strong_matches = [
        s for s in solfeggio
        if s["match"] == "match"
        and s["pct_local"]    >= 65
        and s["presence_pct"] >= 45
    ]
    bass_share = bands.get("bass", 0)

    has_genuine_healing = (
        len(strong_matches) > 0
        and bass_share <= 40
    )

    if has_genuine_healing:
        verdict = "high"
        if high < 65:
            high = max(high, 65.0)

    # Pure-tone healing frequency override — pure tones are obviously intentional
    HEALING_PURE = [174, 285, 396, 417, 432, 528, 639, 741, 852, 963]
    if a4 is None:  # pure tone path
        closest_h = min(HEALING_PURE, key=lambda h: abs(h - dominant_hz))
        if abs(dominant_hz - closest_h) < max(3, 0.015 * closest_h):
            verdict = "high"
            if high < 75:
                high = max(high, 75.0)

    # ── 432 Hz NEUTRAL FLOOR ──
    # If 432 Hz tuning is detected with high confidence, the song cannot
    # be classified as Low Vibrational. Bass-heavy content may keep it
    # from reaching High, but it is at least Neutral. The deliberate
    # 432 Hz tuning shows intentional alignment with the healing framework.
    is_432_confirmed = (a4 is not None and abs(a4 - 432.0) < 4.0 and tconf == "high")
    if is_432_confirmed:
        if verdict == "low":
            verdict = "neutral"
        if high < 42:
            high = max(high, 42.0)  # nudge into neutral range

    # ── FINAL OVERRIDE: sub-bass dominant ≤50 Hz is always low ──
    # This still overrides the 432 Hz floor — explicit sub-bass dominance
    # is the only condition that can pull a song to Low.
    if dominant_hz <= 50:
        verdict = "low"

    return {
        "high_score":      round(high, 1),
        "low_score":       round(low, 1),
        "verdict":         verdict,
        "is_440":          is_440,
        "T": round(T, 3), "S": round(S, 3),
        "B": round(B, 3), "R": round(R, 3), "L": round(L, 3),
    }


# ─────────────────────────────────────────────
#  Main Analysis
# ─────────────────────────────────────────────

def analyze_audio(filepath, lossy_hint=False):
    mono, stereo, sr = load_audio(filepath)
    duration_s       = len(mono) / sr

    # General spectrogram
    P, freqs = stft_power(mono, sr, n_fft=8192, hop_length=1024)

    # Band energies
    bands = band_energy_percent(P, freqs)

    # Dominant Hz across the whole song (sum power across time)
    fft_sum     = P.sum(axis=1)
    dominant_hz = float(freqs[np.argmax(fft_sum)])
    dominant_hz = max(20.0, min(dominant_hz, 20000.0))

    # Sub-bass classification from band shares
    sub_bass_share = bands["low_55"]
    if   sub_bass_share > 20: sub_bass_presence = "high"
    elif sub_bass_share > 8:  sub_bass_presence = "moderate"
    else:                     sub_bass_presence = "low"

    # Spectral centroid (brightness)
    centroid      = librosa.feature.spectral_centroid(y=mono, sr=sr)
    mean_centroid = float(np.mean(centroid))

    # ── Pure-tone detection ──
    # If the audio is dominated by one or a few frequencies (like a pure
    # solfeggio tone), the A4 tuning estimator returns meaningless results.
    # Detect this with multiple signals:
    #   - Energy concentration in top N bins
    #   - Spectral flatness (pure tones have very low flatness)
    #   - Dominant peak proximity to a known healing frequency
    fft_full          = P.sum(axis=1)
    sorted_energies   = np.sort(fft_full)[::-1]
    total_e_sum       = float(sorted_energies.sum()) + 1e-9
    top_10_energy     = float(sorted_energies[:10].sum())
    top_30_energy     = float(sorted_energies[:30].sum())
    concentration_10  = top_10_energy / total_e_sum
    concentration_30  = top_30_energy / total_e_sum

    # Spectral flatness — pure tones have flatness near 0, noise/music near 1
    try:
        flatness  = float(np.mean(librosa.feature.spectral_flatness(y=mono)))
    except Exception:
        flatness  = 1.0

    # Check if dominant frequency is suspiciously close to a healing frequency
    HEALING_LIST  = [174, 285, 396, 417, 432, 528, 639, 741, 852, 963]
    closest_heal  = min(HEALING_LIST, key=lambda h: abs(h - dominant_hz))
    near_healing  = abs(dominant_hz - closest_heal) < max(3, 0.015 * closest_heal)

    # Pure tone if ANY of:
    #   a) Very high concentration (raw pure tone)
    #   b) High concentration + low flatness (YouTube-compressed pure tone)
    #   c) Moderate concentration + near healing freq + low flatness
    is_pure_tone = (
        concentration_10 > 0.75
        or (concentration_30 > 0.80 and flatness < 0.05)
        or (concentration_30 > 0.65 and near_healing and flatness < 0.08)
    )

    # Tuning
    a4, tconf = estimate_a4(mono, sr)

    if is_pure_tone:
        # Check if dominant Hz is at or near a solfeggio frequency
        SOLFEGGIO_LIST = [174, 285, 396, 417, 432, 528, 639, 741, 852, 963]
        closest = min(SOLFEGGIO_LIST, key=lambda h: abs(h - dominant_hz))
        if abs(dominant_hz - closest) < max(3, 0.015 * closest):
            tuning_standard  = f"Pure Tone — {closest} Hz"
            tuning_alignment = "yes"
            a4               = None  # disable A4-based penalties
        else:
            tuning_standard  = f"Pure Tone — {round(dominant_hz, 1)} Hz"
            tuning_alignment = "partial"
            a4               = None
        tconf = "low"  # pure tones have no A4 reference
    elif a4 is None:
        tuning_standard  = "Unknown"
        tuning_alignment = "no"
    elif abs(a4 - 432) < 4:
        tuning_standard  = "432 Hz"
        tuning_alignment = "yes"
    elif abs(a4 - 440) < 4:
        tuning_standard  = "440 Hz"
        tuning_alignment = "no"
    else:
        tuning_standard  = f"{a4:.1f} Hz"
        tuning_alignment = "partial"

    # Solfeggio with time-presence
    solfeggio = detect_solfeggio(P, freqs)

    # Binaural detection (stereo only)
    binaural = detect_binaural_candidates(stereo, sr)

    # Loudness
    lufs, rms_mean, rms_p95 = measure_loudness(mono, stereo, sr)

    # BPM
    bpm = detect_bpm(mono, sr)

    # Brainwave from BPM (or binaural if available)
    if binaural:
        brainwave_state = f"{binaural[0]['band']} ({binaural[0]['difference_hz']} Hz binaural)"
        brainwave_source = "binaural"
    elif bpm > 0:
        if   bpm < 40:  brainwave_state = "Delta (0.5–4 Hz)"
        elif bpm < 60:  brainwave_state = "Alpha (8–12 Hz)" if rms_mean > 0.12 else "Theta (4–8 Hz)"
        elif bpm < 80:  brainwave_state = "Alpha (8–12 Hz)"
        elif bpm < 120: brainwave_state = "Beta (12–30 Hz)"
        else:           brainwave_state = "Gamma (30–100 Hz)"
        brainwave_source = "bpm"
    else:
        if   rms_mean < 0.02: brainwave_state = "Delta (0.5–4 Hz)"
        elif rms_mean < 0.05: brainwave_state = "Theta (4–8 Hz)"
        elif rms_mean < 0.10: brainwave_state = "Alpha (8–12 Hz)"
        elif rms_mean < 0.18: brainwave_state = "Beta (12–30 Hz)"
        else:                 brainwave_state = "Gamma (30–100 Hz)"
        brainwave_source = "energy"

    # 24-band spectrum bars (for chart)
    edges = np.logspace(np.log10(20), np.log10(20000), 25)
    bars  = []
    fft_avg = P.mean(axis=1)
    for i in range(24):
        m = (freqs >= edges[i]) & (freqs < edges[i+1])
        bars.append(float(np.mean(fft_avg[m])) if m.any() else 0.0)
    bmax = max(bars) + 1e-9
    bars = [max(5, int((b/bmax)*95) + 5) for b in bars]

    # Score
    score_data = compute_score(a4, tconf, bands, lufs, solfeggio, binaural,
                                dominant_hz, sub_bass_presence, brainwave_state)

    # Confidence
    conf, conf_label = confidence_score(duration_s, stereo, tconf, lossy_hint)

    return {
        "dominant_hz":         round(dominant_hz, 2),
        "mean_centroid":       round(mean_centroid, 2),
        "bpm":                 bpm,
        "sub_bass_presence":   sub_bass_presence,
        "sub_bass_share":      round(sub_bass_share, 1),
        "spectrum_bars":       bars,
        "tuning_standard":     tuning_standard,
        "tuning_alignment":    tuning_alignment,
        "is_pure_tone":        is_pure_tone,
        "a4_hz":               a4,
        "tuning_confidence":   tconf,
        "solfeggio_alignment": solfeggio,
        "brainwave_state":     brainwave_state,
        "brainwave_source":    brainwave_source,
        "binaural_candidates": binaural,
        "is_stereo":           stereo is not None,
        "lufs":                lufs,
        "rms_mean":            rms_mean,
        "rms_p95":             rms_p95,
        "band_energies":       {k: round(v, 1) for k, v in bands.items()},
        "freq_score":          int(score_data["high_score"]),
        "low_score":           int(score_data["low_score"]),
        "verdict":             score_data["verdict"],
        "is_440":              score_data["is_440"],
        "score_components":    {"T": score_data["T"], "S": score_data["S"],
                                "B": score_data["B"], "R": score_data["R"],
                                "L": score_data["L"]},
        "confidence":          conf,
        "confidence_label":    conf_label,
        "duration_seconds":    round(duration_s, 1),
        "sample_rate":         sr,
    }


def parse_name(raw):
    for sep in [" - ", " – ", " — "]:
        if sep in raw:
            p = raw.split(sep, 1)
            return p[0].strip(), re.sub(r'\s*[\(\[].*?[\)\]]','',p[1]).strip()
    return None, re.sub(r'\s*[\(\[].*?[\)\]]','',raw).strip()


# ─────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────

@app.route("/health")
def health():
    return jsonify({"status": "ok", "message": "RESONANCE backend running",
                    "lufs_method": "pyloudnorm" if HAS_PYLN else "rms-approx"})


@app.route("/analyze/file", methods=["POST"])
def analyze_file():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f      = request.files["file"]
    ext    = os.path.splitext(f.filename)[1].lower() or ".mp3"
    lossy  = ext in [".mp3", ".aac", ".m4a", ".ogg"]
    tmp    = os.path.join(TEMP_DIR, f"{uuid.uuid4()}{ext}")
    try:
        f.save(tmp)
        result             = analyze_audio(tmp, lossy_hint=lossy)
        result["source"]   = "file"
        result["filename"] = f.filename
        raw                = os.path.splitext(f.filename)[0].replace("_"," ")
        artist, title      = parse_name(raw)
        result["parsed_artist"] = artist or ""
        result["parsed_title"]  = title or f.filename
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(tmp): os.remove(tmp)


@app.route("/analyze/youtube", methods=["POST"])
def analyze_youtube():
    data = request.get_json()
    if not data or "url" not in data:
        return jsonify({"error": "No URL provided"}), 400
    url     = data["url"].strip()
    tmp_dir = os.path.join(TEMP_DIR, "resonance_" + str(uuid.uuid4()).replace("-",""))
    os.makedirs(tmp_dir, exist_ok=True)
    title   = "Unknown"
    try:
        tp = subprocess.run(["yt-dlp","--no-playlist","--no-warnings","--print","title",url],
                            capture_output=True, text=True, timeout=30)
        if tp.returncode == 0 and tp.stdout.strip():
            title = tp.stdout.strip().split("\n")[0]

        dp = subprocess.run([
            "yt-dlp","--no-playlist","--extract-audio","--audio-format","mp3",
            "--audio-quality","5","--max-filesize","50m","--no-warnings",
            "--output", os.path.join(tmp_dir,"audio.%(ext)s"), url
        ], capture_output=True, text=True, timeout=120)

        if dp.returncode != 0:
            return jsonify({"error": dp.stderr.strip() or "yt-dlp failed"}), 422

        files = [f for f in os.listdir(tmp_dir) if os.path.isfile(os.path.join(tmp_dir,f))]
        if not files:
            return jsonify({"error": "Audio not created — is ffmpeg in PATH?"}), 500

        result                  = analyze_audio(os.path.join(tmp_dir, files[0]), lossy_hint=True)
        result["source"]        = "youtube"
        result["youtube_title"] = title
        result["youtube_url"]   = url
        artist, ptitle          = parse_name(title)
        result["parsed_artist"] = artist or ""
        result["parsed_title"]  = ptitle or title
        return jsonify(result)
    except subprocess.TimeoutExpired:
        return jsonify({"error": "Download timed out"}), 504
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"🎵 RESONANCE backend starting on port {port}")
    print(f"   LUFS method: {'pyloudnorm (BS.1770)' if HAS_PYLN else 'RMS approximation'}")
    app.run(host="0.0.0.0", port=port, threaded=True)
