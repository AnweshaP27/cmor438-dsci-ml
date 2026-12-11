"""Build the per-sequence movement feature table from AIST++ 3D keypoints.

Usage
-----
    uv run python scripts/build_features.py

The script downloads the AIST++ ``keypoints3d.zip`` release (about 830 MB) into
``data/raw/`` (git-ignored), drops the sequences on the official ignore list,
summarises every remaining dance sequence into one row of movement features and
writes ``data/aist_features.csv``. Rerunning it reproduces the committed CSV.

Coordinates in AIST++ are in centimetres with the y axis pointing up and are
sampled at 60 frames per second. Joints follow the 17-point COCO layout.
"""

from __future__ import annotations

import pickle
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_CSV = ROOT / "data" / "aist_features.csv"

RELEASE = "https://github.com/google/aistplusplus_dataset/releases/download/v1.0"
KEYPOINTS_URL = f"{RELEASE}/keypoints3d.zip"
IGNORE_URL = f"{RELEASE}/ignore_list.txt"

FPS = 60.0
DT = 1.0 / FPS

# COCO joint indices
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_ANKLE, R_ANKLE = 15, 16

GENRES = {
    "gBR": "Break",
    "gPO": "Pop",
    "gLO": "Lock",
    "gMH": "Middle Hip-hop",
    "gLH": "LA Hip-hop",
    "gHO": "House",
    "gWA": "Waack",
    "gKR": "Krump",
    "gJS": "Street Jazz",
    "gJB": "Ballet Jazz",
}


def music_bpm(music_id: str) -> int:
    """Return the tempo of an AIST music track, e.g. ``mBR3`` -> 110.

    Every genre uses six tracks at 80-130 BPM in steps of 10, except House,
    which uses 110-135 BPM in steps of 5 (AIST Dance DB documentation).
    """
    index = int(music_id[-1])
    if music_id.startswith("mHO"):
        return 110 + 5 * index
    return 80 + 10 * index


def download(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` unless the file already exists."""
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, dest)
    return dest


def speed(positions: np.ndarray) -> np.ndarray:
    """Frame-wise speed (m/s) of one joint trajectory given in centimetres."""
    velocity = np.gradient(positions, DT, axis=0) / 100.0
    return np.linalg.norm(velocity, axis=-1)


def accel(positions: np.ndarray) -> np.ndarray:
    """Frame-wise acceleration magnitude (m/s^2)."""
    velocity = np.gradient(positions, DT, axis=0) / 100.0
    return np.linalg.norm(np.gradient(velocity, DT, axis=0), axis=-1)


def jerk(positions: np.ndarray) -> np.ndarray:
    """Frame-wise jerk magnitude (m/s^3), the rate of change of acceleration."""
    velocity = np.gradient(positions, DT, axis=0) / 100.0
    acceleration = np.gradient(velocity, DT, axis=0)
    return np.linalg.norm(np.gradient(acceleration, DT, axis=0), axis=-1)


def dominant_frequency(signal: np.ndarray, lo: float = 0.5, hi: float = 4.0):
    """Peak frequency (Hz) of ``signal`` within [lo, hi] and its power share.

    A Hann window reduces spectral leakage. The power share is the fraction of
    in-band power within +/- 0.1 Hz of the peak, a rough "how rhythmic" score.
    """
    x = signal - signal.mean()
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), d=DT)
    band = (freqs >= lo) & (freqs <= hi)
    if not band.any() or spectrum[band].sum() == 0:
        return np.nan, np.nan
    peak = freqs[band][np.argmax(spectrum[band])]
    near = band & (np.abs(freqs - peak) <= 0.1)
    return float(peak), float(spectrum[near].sum() / spectrum[band].sum())


def sequence_features(kp: np.ndarray) -> dict[str, float]:
    """Summarise one (n_frames, 17, 3) keypoint sequence into scalar features."""
    pelvis = kp[:, [L_HIP, R_HIP]].mean(axis=1)
    neck = kp[:, [L_SHOULDER, R_SHOULDER]].mean(axis=1)

    wrist_speed = (speed(kp[:, L_WRIST]) + speed(kp[:, R_WRIST])) / 2
    ankle_speed = (speed(kp[:, L_ANKLE]) + speed(kp[:, R_ANKLE])) / 2
    all_speed = np.mean([speed(kp[:, j]) for j in range(kp.shape[1])], axis=0)

    # Height of the pelvis above the lowest ankle position in the sequence (m).
    floor = kp[:, [L_ANKLE, R_ANKLE], 1].min()
    pelvis_height = (pelvis[:, 1] - floor) / 100.0

    # Arm extension: wrist-to-shoulder distance relative to total arm length.
    def arm_ext(shoulder: int, elbow: int, wrist: int) -> np.ndarray:
        reach = np.linalg.norm(kp[:, wrist] - kp[:, shoulder], axis=1)
        length = np.median(
            np.linalg.norm(kp[:, elbow] - kp[:, shoulder], axis=1)
            + np.linalg.norm(kp[:, wrist] - kp[:, elbow], axis=1)
        )
        return reach / length

    arm_extension = (
        arm_ext(L_SHOULDER, L_ELBOW, L_WRIST) + arm_ext(R_SHOULDER, R_ELBOW, R_WRIST)
    ) / 2

    # Trunk lean: angle between the pelvis->neck vector and vertical.
    trunk = neck - pelvis
    cos_lean = trunk[:, 1] / np.linalg.norm(trunk, axis=1)
    lean_deg = np.degrees(np.arccos(np.clip(cos_lean, -1, 1)))

    # Turning: yaw of the hip line in the horizontal (x, z) plane.
    hip_line = kp[:, L_HIP] - kp[:, R_HIP]
    yaw = np.unwrap(np.arctan2(hip_line[:, 2], hip_line[:, 0]))
    duration = len(kp) / FPS

    # Horizontal travel of the pelvis.
    step = np.diff(pelvis[:, [0, 2]], axis=0) / 100.0
    travel = np.linalg.norm(step, axis=1).sum()
    x_range = np.subtract(*np.percentile(pelvis[:, 0], [95, 5])) / 100.0
    z_range = np.subtract(*np.percentile(pelvis[:, 2], [95, 5])) / 100.0

    left = speed(kp[:, L_WRIST]).mean() + speed(kp[:, L_ANKLE]).mean()
    right = speed(kp[:, R_WRIST]).mean() + speed(kp[:, R_ANKLE]).mean()

    bounce_hz, bounce_share = dominant_frequency(np.gradient(pelvis[:, 1], DT) / 100.0)
    # Same idea restricted to the tempo band of the AIST music (80-135 BPM is
    # 1.33-2.25 Hz), which removes most half-time and double-time matches.
    beat_hz, _ = dominant_frequency(np.gradient(pelvis[:, 1], DT) / 100.0, 1.25, 2.35)
    wrist_jerk = (jerk(kp[:, L_WRIST]) + jerk(kp[:, R_WRIST])) / 2

    return {
        "duration_s": duration,
        "pelvis_speed_mean": speed(pelvis).mean(),
        "head_speed_mean": speed(kp[:, NOSE]).mean(),
        "wrist_speed_mean": wrist_speed.mean(),
        "wrist_speed_p95": np.percentile(wrist_speed, 95),
        "ankle_speed_mean": ankle_speed.mean(),
        "ankle_speed_p95": np.percentile(ankle_speed, 95),
        "wrist_accel_mean": (
            (accel(kp[:, L_WRIST]) + accel(kp[:, R_WRIST])) / 2
        ).mean(),
        "ankle_accel_mean": (
            (accel(kp[:, L_ANKLE]) + accel(kp[:, R_ANKLE])) / 2
        ).mean(),
        "wrist_log_jerk": np.log10(wrist_jerk.mean()),
        "pelvis_vert_range": np.subtract(*np.percentile(pelvis_height, [95, 5])),
        "pelvis_vert_sd": pelvis_height.std(),
        "crouch_ratio": 1 - np.percentile(pelvis_height, 5) / np.median(pelvis_height),
        "travel_m_per_s": travel / duration,
        "floor_area_m2": x_range * z_range,
        "arm_extension_mean": arm_extension.mean(),
        "hands_above_head_frac": np.mean(
            np.maximum(kp[:, L_WRIST, 1], kp[:, R_WRIST, 1]) > kp[:, NOSE, 1]
        ),
        "trunk_lean_mean_deg": lean_deg.mean(),
        "trunk_lean_sd_deg": lean_deg.std(),
        "turn_rate_deg_s": np.degrees(np.abs(np.diff(yaw)).sum()) / duration,
        "lr_wrist_speed_corr": np.corrcoef(
            speed(kp[:, L_WRIST]), speed(kp[:, R_WRIST])
        )[0, 1],
        "lr_speed_asym": abs(left - right) / (left + right),
        "bounce_freq_hz": bounce_hz,
        "bounce_power_share": bounce_share,
        "beat_band_freq_hz": beat_hz,
        "stillness_frac": np.mean(all_speed < 0.25),
    }


def parse_name(name: str) -> dict[str, object]:
    """Split an AIST++ sequence name such as ``gBR_sBM_cAll_d04_mBR0_ch01``."""
    genre, situation, _camera, dancer, music, choreo = name.split("_")
    return {
        "seq_id": name,
        "genre": genre,
        "genre_name": GENRES[genre],
        "situation": "basic" if situation == "sBM" else "advanced",
        "dancer": dancer,
        "music_id": music,
        "bpm": music_bpm(music),
        "choreo": choreo,
    }


def main() -> None:
    zip_path = download(KEYPOINTS_URL, RAW_DIR / "keypoints3d.zip")
    ignore_path = download(IGNORE_URL, RAW_DIR / "ignore_list.txt")
    ignore = set(ignore_path.read_text().split())

    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(
            n
            for n in zf.namelist()
            if n.startswith("keypoints3d/") and n.endswith(".pkl")
        )
        for member in names:
            seq = Path(member).stem
            if seq in ignore:
                continue
            with zf.open(member) as fh:
                # The release stores numpy arrays in pickles; we only load the
                # official file downloaded from Google's GitHub release.
                kp = pickle.load(fh)["keypoints3d_optim"]
            rows.append({**parse_name(seq), **sequence_features(kp)})

    df = pd.DataFrame(rows)
    num = df.select_dtypes("number").columns
    df[num] = df[num].round(5)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"Wrote {len(df)} sequences x {df.shape[1]} columns to {OUT_CSV}")


if __name__ == "__main__":
    main()
