"""
Afferent estimation pipeline (complete, single file)
====================================================
Estimates muscle-spindle Ia and II firing (simplified Prochazka-inspired model) from a Vicon + Delsys recording
of a right-elbow bottle lift / hold / return task, and tests real-time feasibility. Software only: no signal
is sent to any device.

Run:   python afferent_pipeline.py path/to/recording.c3d
Needs: numpy, scipy, matplotlib, ezc3d      (pip install ezc3d numpy scipy matplotlib)

Order of the brief's tasks -> parts of this file
    Task 2  load, visualise, clean markers ........ step2_*      -> step2_*.png
    Task 3  EMG band-pass, rectify, envelope,
            normalise ............................. step3_*      -> step3_emg_preprocessing.png
    Task 4  elbow joint angle ..................... step4_*      -> step4_elbow_angle_and_emg.png
    Task 5  muscle length and velocity ............ step5_*      -> step5_muscle_kinematics.png
    Task 6  Prochazka-inspired Ia / II model ...... step6_*      -> step6_afferent_model.png
    Task 7  compare cycles, muscles, EMG timing ... step7*       -> step7_*.png
    Task 8  runtime ............................... step8 / time_pipeline()
    Task 9  real-time question .................... step9 (streaming, latency budget, verdict)
Outputs: figures (PNG) and results_steps5to9.json in the folder "output" next to this file.
Settings you may change are at the top of each part (SENSOR_TO_MUSCLE, filters, NOTCH_HZ, EMG_ANALOG_DELAY_MS,
NORM_PERCENTILE, ANGLE_ZERO; and MUSCLES, GAIN, BUDGET_MS in part 2).
"""

import re
import sys
from pathlib import Path

import ezc3d
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt, tf2sos

import contextlib
import io
import json
import time

from scipy.ndimage import uniform_filter1d
from scipy.signal import (correlate, correlation_lags, find_peaks, sosfilt, sosfilt_zi, sosfreqz)
from scipy.stats import circmean, circstd, wilcoxon

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------
try:
    HERE = Path(__file__).resolve().parent
except NameError:                                   # notebook / interactive use
    HERE = Path.cwd()
OUT_DIR = (HERE.parent if HERE.name == ".ipynb_checkpoints" else HERE) / "output"

MARKERS = ["RSHO", "RUPA", "RELB", "RFRM", "RWRA", "RWRB", "RFIN"]
SENSOR_TO_MUSCLE = {5: "Triceps", 6: "Extensor", 7: "Biceps", 8: "Flexor"}   # Delsys sensor number -> muscle

RECOVER_UNLABELED = True    # reattach unlabeled "*" trajectories to the marker they continue (does nothing if none)
MAX_GAP_S = 0.2             # gaps up to this length are interpolated; longer gaps stay NaN
KIN_CUTOFF_HZ = 6.0         # marker / angle low-pass (zero-phase Butterworth, 4th order)
EMG_BAND_HZ = (20.0, 450.0)
ENV_CUTOFF_HZ = 3.0         # linear envelope low-pass (3-6 Hz); 3 Hz gives a smoother envelope than 6 Hz
NORM_PERCENTILE = 95.0      # no MVC trial exists: normalise each muscle to the 95th percentile of its own envelope
                            # over the whole recording (robust to spikes). 100 = peak. With an MVC trial, use its value.
NOTCH_HZ = tuple(range(50, 451, 50))   # mains notch (50 Hz + harmonics, Q = 35); empty tuple () switches it off
NOTCH_Q = 35.0
def notch_sos(fs, freqs=NOTCH_HZ, q=NOTCH_Q):
    """Cascade of narrow notch filters (second-order sections) for 50 Hz and its harmonics below Nyquist."""
    secs = [tf2sos(*iirnotch(f, q, fs=fs)) for f in freqs if f < fs / 2]
    return np.vstack(secs) if secs else None
EMG_ANALOG_DELAY_MS = 48.0  # Delsys lists a fixed 48 ms EMG delay on its analog output; set 48 only if that applies to
                            # your setup (EMG then moves earlier by that amount). 0 = no correction.
ANGLE_ZERO = True           # shift the elbow angle so that its minimum is 0 deg (calibration offset, stated in the README)
EMG_ARTEFACT_SKIP_S = 0.5   # the first 0.5 s of the valid kinematics hold a biceps EMG artefact (envelope 3.1 x the
                            # 95th percentile at 7.9 s); the analysis window starts after it

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})


def save(fig, name, rect=None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.tight_layout(rect=rect) if rect else fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path.name}")


# =====================================================================
# Loading
# =====================================================================
def find_c3d():
    """The recording given on the command line, otherwise the first .c3d file next to this script."""
    if len(sys.argv) > 1 and sys.argv[1].lower().endswith(".c3d"):
        p = Path(sys.argv[1])
        if not p.exists():
            raise FileNotFoundError(f"The file given on the command line does not exist: {p}")
        return p
    found = sorted(HERE.glob("*.c3d"))
    if not found:
        raise FileNotFoundError("No .c3d file given. Run: python afferent_pipeline.py path/to/recording.c3d")
    return found[0]


def load_c3d(path):
    c = ezc3d.c3d(str(path))
    labels = [s.strip() for s in c["parameters"]["POINT"]["LABELS"]["value"]]
    fs_m = float(c["parameters"]["POINT"]["RATE"]["value"][0])
    pts = c["data"]["points"][:3]                               # (3, n_markers, n_frames), mm
    a_labels = [s.strip() for s in c["parameters"]["ANALOG"]["LABELS"]["value"]]
    fs_e = float(c["parameters"]["ANALOG"]["RATE"]["value"][0])
    analog = c["data"]["analogs"][0]                            # (n_channels, n_samples), V
    first = int(c["header"]["points"]["first_frame"])
    return dict(pts=pts, labels=labels, fs_m=fs_m, analog=analog, a_labels=a_labels, fs_e=fs_e, first=first)


# =====================================================================
# STEP 2: mocap load, visualise, clean
# =====================================================================
def step2_get_markers(d):
    """Named markers as dict name -> (n_frames, 3) array with missing frames = NaN."""
    out = {}
    for name in MARKERS:
        idx = [i for i, l in enumerate(d["labels"]) if l == name or l.endswith(":" + name)]
        if not idx:
            raise ValueError(f"Marker {name} not found. Labels in file: {d['labels']}")
        xyz = d["pts"][:, idx[0], :].T.copy()
        xyz[np.isnan(xyz).any(axis=1) | (np.abs(xyz).sum(axis=1) == 0)] = np.nan   # NaN or all-zero = missing
        out[name] = xyz
    return out


def step2_recover_unlabeled(d, markers, tol_mm=5.0):
    """Nexus can leave the early part of a marker as an unlabeled trajectory ('*7', ...) and
    only label the later part. For each marker whose data starts late, find the unlabeled
    trajectory that ends where it starts (within tol_mm) and use it to fill the earlier frames."""
    unl = [i for i, l in enumerate(d["labels"]) if l.startswith("*")]
    if not unl:
        print("No unlabeled trajectories in the file.")
        return markers
    U = {i: d["pts"][:, i, :].T.copy() for i in unl}
    for i in unl:
        U[i][np.isnan(U[i]).any(axis=1) | (np.abs(U[i]).sum(axis=1) == 0)] = np.nan
    for name, xyz in markers.items():
        ok = ~np.isnan(xyz[:, 0])
        if not ok.any() or ok[0]:
            continue
        f0 = int(np.where(ok)[0][0])
        best = None
        for i, u in U.items():
            uv = np.where(~np.isnan(u[:, 0]))[0]
            uv = uv[uv <= f0 + 2]
            if len(uv) == 0 or f0 - int(uv[-1]) > 3:
                continue
            dist = np.linalg.norm(u[uv[-1]] - xyz[f0])
            if dist < tol_mm and (best is None or dist < best[0]):
                best = (dist, i)
        if best is not None:
            u = U[best[1]]
            fill = np.isnan(xyz[:, 0]) & ~np.isnan(u[:, 0])
            xyz[fill] = u[fill]
            print(f"  recovered {int(fill.sum())} frames of {name} from {d['labels'][best[1]]} "
                  f"(joins within {best[0]:.2f} mm)")
    return markers


def step2_plot_xyz(t, markers):
    fig, axes = plt.subplots(len(markers), 3, figsize=(13, 1.7 * len(markers)), sharex=True)
    for r, (name, xyz) in enumerate(markers.items()):
        for k, ax_name in enumerate("xyz"):
            axes[r, k].plot(t, xyz[:, k], lw=0.7, color=f"C{r}")
            if k == 0:
                axes[r, k].set_ylabel(f"{name}\n[mm]")
            if r == 0:
                axes[r, k].set_title(ax_name)
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    fig.suptitle("Marker trajectories as loaded (gaps are blank)")
    save(fig, "step2_markers_xyz.png")


def step2_plot_3d(markers, names=None):
    """3D trajectories of all markers (default) or of the markers listed in `names`."""
    names = list(names) if names else list(markers)
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    for i, n in enumerate(names):
        x = markers[n]
        ax.plot(x[:, 0], x[:, 1], x[:, 2], lw=0.6, color=f"C{i}", label=n)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
    ax.legend(ncol=2, fontsize=8)
    ax.set_title("3D trajectories of " + ("all markers" if len(names) == len(markers) else ", ".join(names)))
    save(fig, "step2_3d_trajectories.png")


def _runs(mask):
    """Start/end (inclusive) of consecutive True runs."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def step2_report_gaps(t, markers, fs):
    print("\nNaN gaps per marker:")
    print(f"  {'marker':6} {'missing':>8} {'%':>6} {'gaps':>5} {'longest [s]':>11} {'valid from-to [s]':>20}")
    for name, xyz in markers.items():
        nan = np.isnan(xyz[:, 0])
        runs = _runs(nan)
        longest = max((b - a + 1 for a, b in runs), default=0) / fs
        ok = np.where(~nan)[0]
        span = f"{t[ok[0]]:.1f}-{t[ok[-1]]:.1f}" if len(ok) else "none"
        print(f"  {name:6} {int(nan.sum()):8d} {100 * nan.mean():6.1f} {len(runs):5d} {longest:11.2f} {span:>20}")


def step2_interpolate_short_gaps(markers, fs, max_gap_s=MAX_GAP_S):
    """Linear interpolation of interior gaps up to max_gap_s. Longer gaps stay NaN."""
    max_gap = int(round(max_gap_s * fs))
    out, filled, left = {}, {}, {}
    for name, xyz in markers.items():
        x = xyz.copy()
        nan = np.isnan(x[:, 0])
        n_fill = n_left = 0
        for a, b in _runs(nan):
            interior = a > 0 and b < len(x) - 1
            if interior and (b - a + 1) <= max_gap:
                for k in range(3):
                    x[a:b + 1, k] = np.interp(np.arange(a, b + 1), [a - 1, b + 1], [x[a - 1, k], x[b + 1, k]])
                n_fill += 1
            else:
                n_left += 1
        out[name], filled[name], left[name] = x, n_fill, n_left
    print(f"\nInterpolated gaps <= {max_gap_s} s (gaps filled / longer gaps left as NaN):")
    for name in out:
        print(f"  {name}: {filled[name]} / {left[name]}")
    return out


def step2_lowpass(markers, fs, cutoff=KIN_CUTOFF_HZ):
    """Zero-phase 4th-order Butterworth low-pass, applied to each continuous valid segment
    (NaN gaps are kept as NaN instead of being smeared into the neighbouring data)."""
    b, a = butter(4, cutoff / (fs / 2), btype="low")
    min_len = 3 * max(len(a), len(b)) + 1                      # filtfilt needs a minimum length
    out = {}
    for name, xyz in markers.items():
        y = np.full_like(xyz, np.nan)
        for s, e in _runs(~np.isnan(xyz[:, 0])):
            if e - s + 1 >= min_len:
                y[s:e + 1] = filtfilt(b, a, xyz[s:e + 1], axis=0)
        out[name] = y
    return out


def step2_plot_before_after(t, raw, clean, name="RELB"):
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    for k, ax_name in enumerate("xyz"):
        axes[k].plot(t, raw[name][:, k], color="0.6", lw=2.5, label="before (loaded)")
        axes[k].plot(t, clean[name][:, k], color="C3", lw=0.9, label="after (gaps filled, 6 Hz low-pass)")
        axes[k].set_ylabel(f"{ax_name} [mm]")
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Time [s]")
    fig.suptitle(f"{name}: before vs after cleaning")
    save(fig, f"step2_before_after_{name}.png")


def step2_plot_before_after_all(t, raw, clean):
    """Before vs after cleaning for every marker (rows) and axis (columns)."""
    names = list(raw)
    fig, axes = plt.subplots(len(names), 3, figsize=(13, 1.7 * len(names)), sharex=True)
    for r, name in enumerate(names):
        for k, ax_name in enumerate("xyz"):
            axes[r, k].plot(t, raw[name][:, k], color="0.6", lw=2.2, label="before")
            axes[r, k].plot(t, clean[name][:, k], color="C3", lw=0.7, label="after")
            if k == 0:
                axes[r, k].set_ylabel(f"{name}\n[mm]")
            if r == 0:
                axes[r, k].set_title(ax_name)
    axes[0, 2].legend(loc="upper right", fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    fig.suptitle("All markers: before (grey, as loaded) vs after (red, gaps filled + 6 Hz low-pass)")
    save(fig, "step2_before_after_all_markers.png")


# =====================================================================
# STEP 3: EMG preprocessing
# =====================================================================
def step3_find_channels(d):
    """Print every analog label, then map Delsys sensor numbers to muscles."""
    print("\nAnalog channels in the file (verify the sensor mapping):")
    for i, lab in enumerate(d["a_labels"]):
        print(f"  [{i}] {lab!r}")
    chans = {}
    for sensor, muscle in SENSOR_TO_MUSCLE.items():
        hits = [i for i, lab in enumerate(d["a_labels"]) if re.search(rf"\({sensor}\)|Sensor {sensor}\b", lab)]
        if not hits:
            raise ValueError(f"No analog channel found for sensor {sensor} ({muscle}).")
        chans[muscle] = hits[0]
        print(f"  sensor {sensor} -> {muscle:9} = channel [{hits[0]}] {d['a_labels'][hits[0]]!r}")
    return chans


def step3_preprocess(raw, fs):
    """offset removal -> band-pass -> rectify -> envelope -> normalise (0-1)."""
    nyq = fs / 2
    x = raw - np.mean(raw)                                                    # remove DC offset
    ns = notch_sos(fs)
    if ns is not None:
        x = sosfiltfilt(ns, x)                                                # notch 50 Hz and harmonics
    b, a = butter(4, [EMG_BAND_HZ[0] / nyq, EMG_BAND_HZ[1] / nyq], btype="band")
    band = filtfilt(b, a, x)                                                  # band-pass 20-450 Hz
    rect = np.abs(band)                                                       # full-wave rectification
    b, a = butter(4, ENV_CUTOFF_HZ / nyq, btype="low")
    env = np.clip(filtfilt(b, a, rect), 0, None)                              # linear envelope
    norm = env / np.percentile(env, NORM_PERCENTILE)                          # 0-1 (peak) normalisation
    if NORM_PERCENTILE >= 100:
        norm = np.clip(norm, 0, 1)
    return dict(raw=raw, band=band, rect=rect, env=env, norm=norm)


def step3_plot(t_e, emg):
    fig, axes = plt.subplots(len(emg), 3, figsize=(15, 2.2 * len(emg)), sharex=True)
    for r, (muscle, s) in enumerate(emg.items()):
        axes[r, 0].plot(t_e, s["raw"], lw=0.2, rasterized=True)
        axes[r, 1].plot(t_e, s["band"], lw=0.2, rasterized=True)
        axes[r, 2].plot(t_e, s["norm"], lw=0.8, color="C2")
        axes[r, 0].set_ylabel(f"{muscle}\n[V]")
        axes[r, 2].set_ylim(-0.02, max(1.05, float(np.percentile(s["norm"], 99.9)) * 1.05))
    for ax, title in zip(axes[0], ("Raw", "Band-passed 20-450 Hz", f"Normalised envelope ({NORM_PERCENTILE:g}th percentile = 1)")):
        ax.set_title(title)
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    save(fig, "step3_emg_preprocessing.png")


# =====================================================================
# STEP 4: elbow angle
# =====================================================================
def step4_elbow_angle(clean):
    """Angle between upper arm (RSHO->RELB) and forearm (RELB->midpoint of RWRA, RWRB).
    0 deg = fully extended arm; increases with flexion."""
    upper = clean["RELB"] - clean["RSHO"]
    fore = (clean["RWRA"] + clean["RWRB"]) / 2 - clean["RELB"]
    cosang = np.sum(upper * fore, axis=1) / (np.linalg.norm(upper, axis=1) * np.linalg.norm(fore, axis=1))
    return np.degrees(np.arccos(np.clip(cosang, -1, 1)))


def step4_zero_offset(angle):
    """Calibration fix: the angle never reaches 0 deg although the arm was extended, so shift it
    to have a minimum of 0 deg. Returns the shifted angle and the offset that was removed."""
    offset = float(np.nanmin(angle))
    return angle - offset, offset


def step4_angular_velocity(angle, t):
    """Central-difference derivative, NaN-aware (segments are differentiated separately)."""
    vel = np.full_like(angle, np.nan)
    for s, e in _runs(~np.isnan(angle)):
        if e - s >= 2:
            vel[s:e + 1] = np.gradient(angle[s:e + 1], t[s:e + 1])
    return vel


def step4_resample_envelopes(emg, fs_e, fs_m, n_frames, delay_ms=None):
    """Envelopes to the mocap rate (100 Hz) and to the mocap length. If the EMG arrives with a known
    fixed delay (EMG_ANALOG_DELAY_MS), it is shifted earlier by that amount."""
    delay_ms = EMG_ANALOG_DELAY_MS if delay_ms is None else delay_ms
    ratio = int(round(fs_e / fs_m))
    out = {}
    for muscle, s in emg.items():
        x = s["norm"][int(round(delay_ms / 1000 * fs_e)):]
        e = resample_poly(x, 1, ratio)
        y = np.full(n_frames, np.nan)
        n = min(n_frames, len(e))
        y[:n] = e[:n]
        out[muscle] = y
    return out


def step4_plot(t, angle, vel, env100):
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    axes[0].plot(t, angle, "k")
    axes[0].set_ylabel("Elbow flexion [deg]")
    axes[0].set_title("Elbow angle (0 deg = straight arm)")
    axes[1].plot(t, vel, color="C3", lw=0.8)
    axes[1].set_ylabel("Angular velocity [deg/s]")
    axes[2].plot(t, angle, "k", lw=1.2, label="elbow angle")
    axes[2].set_ylabel("Elbow flexion [deg]")
    ax2 = axes[2].twinx()
    ax2.plot(t, env100["Biceps"], color="C0", lw=1, label="Biceps envelope")
    ax2.plot(t, env100["Triceps"], color="C1", lw=1, label="Triceps envelope")
    ax2.set_ylabel(f"EMG envelope ({NORM_PERCENTILE:g}th percentile = 1)")
    ax2.set_ylim(0, 1.05 * max(np.nanpercentile(env100["Biceps"], 99.5), np.nanpercentile(env100["Triceps"], 99.5)))
    ax2.grid(False)
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    axes[2].set_xlabel("Time [s]")
    save(fig, "step4_elbow_angle_and_emg.png")


# =====================================================================
# Main
# =====================================================================
def main_steps_2_to_4():
    path = find_c3d()
    print(f"Loading {path}")
    d = load_c3d(path)
    fs_m, fs_e = d["fs_m"], d["fs_e"]
    n = d["pts"].shape[2]
    t = (np.arange(n) + d["first"]) / fs_m
    print(f"Markers: {fs_m:g} Hz, {n} frames ({n / fs_m:.1f} s). EMG: {fs_e:g} Hz.")

    # ---- Step 2: markers ----
    print("\n=== Step 2: motion capture ===")
    markers = step2_get_markers(d)
    step2_report_gaps(t, markers, fs_m)                       # as loaded
    if RECOVER_UNLABELED:
        print("\nRecovering unlabeled trajectories:")
        markers = step2_recover_unlabeled(d, markers)
        step2_report_gaps(t, markers, fs_m)                   # after recovery
    step2_plot_xyz(t, markers)
    step2_plot_3d(markers)
    filled = step2_interpolate_short_gaps(markers, fs_m)
    clean = step2_lowpass(filled, fs_m)
    step2_plot_before_after(t, markers, clean, "RELB")
    step2_plot_before_after_all(t, markers, clean)

    # ---- Step 3: EMG ----
    print("\n=== Step 3: EMG ===")
    chans = step3_find_channels(d)
    t_e = (np.arange(d["analog"].shape[1]) + d["first"] * fs_e / fs_m) / fs_e
    emg = {m: step3_preprocess(d["analog"][i], fs_e) for m, i in chans.items()}
    for m, s in emg.items():
        print(f"  {m:9} peak envelope {s['env'].max():.4f} V, normalisation reference "
              f"{np.percentile(s['env'], NORM_PERCENTILE):.4f} V")
    step3_plot(t_e, emg)

    # ---- Step 4: elbow angle ----
    print("\n=== Step 4: elbow angle ===")
    angle = step4_elbow_angle(clean)
    if ANGLE_ZERO:
        angle, offset = step4_zero_offset(angle)
        print(f"  angle shifted by -{offset:.1f} deg so that its minimum is 0 deg (calibration offset)")
    vel = step4_angular_velocity(angle, t)
    ok = ~np.isnan(angle)
    print(f"  valid angle frames: {int(ok.sum())} of {n} ({100 * ok.mean():.1f} %)")
    if ok.any():
        print(f"  elbow angle {np.nanmin(angle):.1f} to {np.nanmax(angle):.1f} deg; "
              f"|angular velocity| 95th percentile {np.nanpercentile(np.abs(vel), 95):.0f} deg/s")
    env100 = step4_resample_envelopes(emg, fs_e, fs_m, n)
    step4_plot(t, angle, vel, env100)
    print(f"\nDone. Figures are in {OUT_DIR}")


# #####################################################################
# PART 2: steps 5-9 (muscle kinematics, afferent model, analysis, runtime, real time, stimulation)
# #####################################################################


# ---------------------------------------------------------------------
# Settings. MUSCLES, GAIN and BUDGET_MS are assumed placeholder values. Nothing below modifies them.
# ---------------------------------------------------------------------
MUSCLES = {                      # generic moment arms, assumed - not measured on the participant
    "Biceps":  dict(sensor=7, sign=-1, r_m=0.035, L0_m=0.30, ref_deg=90.0),   # shortens with flexion
    "Triceps": dict(sensor=5, sign=+1, r_m=0.025, L0_m=0.30, ref_deg=90.0),   # lengthens with flexion
}
GAIN = dict(ia_base=20.0, ia_vel=4.0, ia_vel_exp=0.6, ia_len=1.0, ia_emg=20.0,     # Ia  [imp/s]
            ii_base=15.0, ii_len=2.0, ii_emg=10.0)                                  # II  [imp/s]
BUDGET_MS = 20.0                 # time available per 20 ms chunk

CHUNK_MS = 20.0                  # streaming chunk length
CYCLE_PROMINENCE_DEG, CYCLE_MIN_PERIOD_S = 10.0, 0.8
CCF_MAX_LAG_S = 0.5              # lag range of the EMG-vs-afferent cross-correlation (+/-)
N_TIMING_REPEATS = 10
PHYS_MAX_IPS = 300.0             # assumed upper limit used to flag "saturated" Ia/II values
PHASE_NAMES = ["rest", "flexion", "hold", "extension", "rest"]

# Proposed stimulation protocol (SOFTWARE ONLY, placeholder values, a hypothesis that needs validation):
# the estimate does NOT set a pulse rate 1:1. Each muscle gets its own channel (spatial encoding); a burst train
# with a fixed burst rate is delivered, and the estimate scales the burst amplitude (fraction of the motor-response
# threshold, MRT), within a small range below MRT. Rationale and sources are given in the report.
# Terms: a BURST is a short train of pulses (here 5 pulses, 600 Hz inside the burst) that is repeated at the burst rate (20 Hz);
# TONIC stimulation is a continuous train of equally spaced pulses. MRT = motor response threshold (lowest amplitude that evokes a
# motor response in the muscle), measured per participant; amplitudes are given as a fraction of it (term used by Formento et al. 2018).
STIM = dict(burst_rate_hz=20.0, pulses_per_burst=5, intra_burst_hz=600.0,
            pulse_width_us=300.0,                           # per phase of a biphasic pulse - ASSUMED placeholder, set per participant
            carrier_hz=None,                                # no kHz carrier (carriers belong to transcutaneous stimulation)
            a_min=0.5, a_max=0.9, a_abs_max=0.9,           # amplitude range, fraction of MRT: the 5th..95th percentile of the Ia estimate -> a_min..a_max
            slew_per_chunk=0.1)                             # max amplitude change per chunk
# Simplified antidromic-collision estimate (illustration only). T = path / velocity is the one-way travel time of a spike between the
# muscle and the stimulation site at the spinal cord; a natural spike is cancelled if a stimulus pulse falls within +/- T of its start
# (window 2T). path_m is set at run time: half of the measured upper-arm length (muscle belly) + shoulder_to_root_m.
COLLISION = dict(path_m=None, velocity_ms=70.0, shoulder_to_root_m=0.15, lower_limb_path_m=1.0)   # all ASSUMED except the measured arm length
LATENCY_TARGET_MS = 100.0        # ASSUMED closed-loop target
# Latency components that cannot be measured from the recording (ASSUMPTIONS, replace by measured values):
LATENCY_ASSUMED_MS = dict(
    vicon_capture_stream=(20.0, 30.0),    # typical, worst: ~2-3 frames at 100 Hz; measure with the DataStream SDK latency functions
    delsys_emg=(48.0, 48.0),              # fixed EMG delay Delsys lists for the analog output; verify for your setup
    stimulator_command=(5.0, 10.0),       # command interface + pulse generation of the stimulator; measure
)


def quiet(fn, *a, **k):
    """Run a steps_2_to_4 function without its printouts (used for timing)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def longest_valid(mask):
    runs = _runs(mask)
    return max(runs, key=lambda r: r[1] - r[0]) if runs else (0, -1)


def analysis_window(angle, fs):
    """Longest run of valid elbow angles, without the first EMG_ARTEFACT_SKIP_S seconds (EMG artefact at its start)."""
    s, e = longest_valid(~np.isnan(angle))
    return s + int(round(EMG_ARTEFACT_SKIP_S * fs)), e


def spec_muscle(spec):
    return SENSOR_TO_MUSCLE[spec["sensor"]]


# =====================================================================
# STEP 5: muscle length and velocity
# =====================================================================
def muscle_kinematics(angle_deg, fs, spec):
    """Constant moment-arm model. Returns length [% L0] and velocity [% L0/s].
    dL/L0 = sign * r * (theta - theta_ref) / L0, so L = 100 % at the reference angle."""
    dL = spec["sign"] * spec["r_m"] * np.radians(angle_deg - spec["ref_deg"]) / spec["L0_m"] * 100.0
    length = 100.0 + dL
    vel = np.full_like(length, np.nan)
    for s, e in _runs(~np.isnan(length)):
        if e - s >= 2:
            vel[s:e + 1] = np.gradient(length[s:e + 1], 1.0 / fs)
    return length, vel


def step5_check_and_plot(t, angle, kin, omega):
    print("\n=== Step 5: muscle length and velocity ===")
    res = {}
    ok = ~np.isnan(angle)
    for name, (L, v) in kin.items():
        sign = MUSCLES[name]["sign"]
        okv = ok & ~np.isnan(omega)
        r_len = float(np.corrcoef(angle[ok], L[ok])[0, 1])
        r_vel = float(np.corrcoef(omega[okv], v[okv])[0, 1])
        expect = "negative" if sign < 0 else "positive"
        passed = bool((r_len * sign > 0.99) and (r_vel * sign > 0.99))
        res[name] = dict(length_min_pct=float(np.nanmin(L)), length_max_pct=float(np.nanmax(L)),
                         vel_abs_p95=float(np.nanpercentile(np.abs(v), 95)), r_angle_length=r_len,
                         r_angvel_velocity=r_vel, signs_ok=passed)
        print(f"  {name:8} L(% L0): {np.nanmin(L):.1f} to {np.nanmax(L):.1f} | v(% L0/s) 95th pct |v| "
              f"{np.nanpercentile(np.abs(v), 95):.1f} | corr(angle, length) {r_len:+.3f}, corr(angular vel, "
              f"velocity) {r_vel:+.3f} (expected {expect}) -> {'OK' if passed else 'CHECK SIGNS'}")
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(t, angle, "k"); axes[0].set_ylabel("Elbow flexion [deg]\n(minimum shifted to 0)")
    for name, (L, v) in kin.items():
        axes[1].plot(t, L, label=name); axes[2].plot(t, v, lw=0.8, label=name)
    axes[1].axhline(100, color="0.5", lw=0.6); axes[1].set_ylabel("Length [% L0]"); axes[1].legend()
    axes[2].axhline(0, color="0.5", lw=0.6); axes[2].set_ylabel("Velocity [% L0/s]"); axes[2].legend()
    axes[2].set_xlabel("Time [s]")
    axes[0].set_title("Biceps shortens and triceps lengthens as the elbow flexes")
    save(fig, "step5_muscle_kinematics.png")
    return res


# =====================================================================
# STEP 6: Prochazka-inspired model
# =====================================================================
def prochazka(length_pct, vel_pct_s, emg, gain=GAIN):
    """Ia = base + velocity term + length term + EMG term;  II = base + length term + EMG term.
    Returns clipped rates (>= 0) and the unclipped values used for the sanity check."""
    dev = length_pct - 100.0                                              # length deviation [% L0]
    vterm = gain["ia_vel"] * np.sign(vel_pct_s) * np.abs(vel_pct_s) ** gain["ia_vel_exp"]
    ia_raw = gain["ia_base"] + vterm + gain["ia_len"] * dev + gain["ia_emg"] * emg
    ii_raw = gain["ii_base"] + gain["ii_len"] * dev + gain["ii_emg"] * emg
    return dict(Ia=np.clip(ia_raw, 0, None), II=np.clip(ii_raw, 0, None), Ia_raw=ia_raw, II_raw=ii_raw)


def step6b_sensitivity(angle, fs, emg, names, n_random=500, seed=0):
    """How much do the placeholder constants matter?
    (a) share of the variance of Ia explained by its velocity term and of II by its length term (r^2 between output and term);
    (b) each gain scaled by 0.5 and by 2 alone, and the muscle constants (moment arm, L0) by 0.7 and 1.4: lowest correlation
        with the baseline estimate;
    (c) all gains scaled together by random log-uniform factors in [0.5, 2] (n_random draws): median and lowest correlation."""
    rng = np.random.default_rng(seed)
    res, corr = {}, lambda a, b: float(np.corrcoef(a, b)[0, 1])
    for name in names:
        spec = MUSCLES[name]
        L, v = muscle_kinematics(angle, fs, spec)
        e = emg[name]
        ok = ~(np.isnan(L) | np.isnan(v) | np.isnan(e))
        base = prochazka(L, v, e)
        dev = L - 100.0
        vterm = GAIN["ia_vel"] * np.sign(v) * np.abs(v) ** GAIN["ia_vel_exp"]
        lterm = GAIN["ii_len"] * dev
        out = dict(var_share_Ia_velocity=corr(base["Ia_raw"][ok], vterm[ok]) ** 2,
                   var_share_II_length=corr(base["II_raw"][ok], lterm[ok]) ** 2)
        g0 = dict(GAIN); g0["ia_emg"] = 0.0; g0["ii_emg"] = 0.0           # same model without the EMG term
        r0 = prochazka(L, v, e, g0)
        out["r_without_emg_term"] = {fib: corr(base[fib][ok], r0[fib][ok]) for fib in ("Ia", "II")}
        single = {"Ia": {}, "II": {}}
        for g in GAIN:
            if g == "ia_vel_exp":
                continue
            for f in (0.5, 2.0):
                gg = dict(GAIN); gg[g] = GAIN[g] * f
                r = prochazka(L, v, e, gg)
                for fib in ("Ia", "II"):
                    single[fib][f"{g} x{f:g}"] = corr(base[fib][ok], r[fib][ok]) if np.nanstd(r[fib][ok]) > 0 else float("nan")
        for key in ("r_m", "L0_m"):
            for f in (0.7, 1.4):
                sp = dict(spec); sp[key] = spec[key] * f
                L2, v2 = muscle_kinematics(angle, fs, sp)
                r = prochazka(L2, v2, e)
                for fib in ("Ia", "II"):
                    single[fib][f"{key} x{f:g}"] = corr(base[fib][ok], r[fib][ok])
        out["single_lowest"] = {fib: dict(r=float(min(single[fib].values())), case=min(single[fib], key=single[fib].get)) for fib in single}
        rnd = {"Ia": [], "II": []}
        keys = [g for g in GAIN if g != "ia_vel_exp"]
        for _ in range(n_random):
            gg = dict(GAIN)
            for g in keys:
                gg[g] = GAIN[g] * float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
            r = prochazka(L, v, e, gg)
            for fib in rnd:
                rnd[fib].append(corr(base[fib][ok], r[fib][ok]) if np.nanstd(r[fib][ok]) > 0 else np.nan)
        out["random_all"] = {fib: dict(median=float(np.nanmedian(a)), lowest=float(np.nanmin(a))) for fib, a in rnd.items()}
        res[name] = out
        print(f"  {name:8} variance explained: Ia by velocity term {100 * out['var_share_Ia_velocity']:.1f} %, "
              f"II by length term {100 * out['var_share_II_length']:.1f} %")
        print(f"           EMG term removed altogether: r with baseline Ia {out['r_without_emg_term']['Ia']:.2f}, II {out['r_without_emg_term']['II']:.2f}")
        for fib in ("Ia", "II"):
            print(f"           {fib}: lowest r, one constant changed at a time: {out['single_lowest'][fib]['r']:.2f} "
                  f"({out['single_lowest'][fib]['case']}); all gains random x0.5-2: median {out['random_all'][fib]['median']:.2f}, "
                  f"lowest {out['random_all'][fib]['lowest']:.2f}")
    return res



def step6_report_and_plot(t, afferent, win=None):
    """Summary statistics inside the analysis window (all valid samples if win is None)."""
    print("\n=== Step 6: Ia and II ===")
    in_win = np.zeros(len(t), bool)
    if win is None:
        in_win[:] = True
    else:
        in_win[win[0]:win[1] + 1] = True
    flags, res = [], {}
    print(f"  {'muscle':8} {'signal':4} {'min':>8} {'mean':>8} {'max':>8} {'% <0':>6} {'% =0':>6}   (unclipped min/max)")
    for name, a in afferent.items():
        res[name] = {}
        for key in ("Ia", "II"):
            raw, clipped = a[key + "_raw"], a[key]
            ok = ~np.isnan(raw) & in_win
            neg = 100 * np.mean(raw[ok] < 0)
            zero = 100 * np.mean(clipped[ok] == 0)
            res[name][key] = dict(min=float(clipped[ok].min()), mean=float(clipped[ok].mean()),
                                  max=float(clipped[ok].max()), pct_negative_before_clip=float(neg),
                                  unclipped_min=float(raw[ok].min()), unclipped_max=float(raw[ok].max()))
            print(f"  {name:8} {key:4} {clipped[ok].min():8.1f} {clipped[ok].mean():8.1f} {clipped[ok].max():8.1f} "
                  f"{neg:6.1f} {zero:6.1f}   ({raw[ok].min():.1f} / {raw[ok].max():.1f})")
            if neg > 0:
                flags.append(f"{name} {key}: {neg:.1f} % of samples would be negative (clipped to 0)")
            if np.ptp(clipped[ok]) < 2.0:
                flags.append(f"{name} {key}: nearly constant (range < 2 imp/s)")
            if np.mean(clipped[ok] > PHYS_MAX_IPS) > 0.01:
                flags.append(f"{name} {key}: >1 % of samples above {PHYS_MAX_IPS:.0f} imp/s (saturated?)")
            if np.mean(clipped[ok] >= 0.99 * clipped[ok].max()) > 0.05:
                flags.append(f"{name} {key}: flat top, >5 % of samples within 1 % of the maximum")
    print("  Flags:" if flags else "  No non-physiological values flagged (negative / constant / saturated).")
    for f in flags:
        print("   -", f)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for name, a in afferent.items():
        axes[0].plot(t, a["Ia"], lw=0.8, label=name); axes[1].plot(t, a["II"], lw=0.8, label=name)
    axes[0].set_ylabel("Ia [imp/s]"); axes[1].set_ylabel("II [imp/s]"); axes[1].set_xlabel("Time [s]")
    axes[0].legend(); axes[0].set_title("Estimated spindle afferent firing (placeholder gains)")
    save(fig, "step6_afferent_model.png")
    return dict(per_muscle=res, flags=flags)


# =====================================================================
# STEP 7: cycles, movement types, event alignment
# =====================================================================
def detect_cycles(angle, fs, win):
    """Movement cycle = elbow-angle minimum to the next minimum."""
    s, e = win
    mins, _ = find_peaks(-angle[s:e + 1], prominence=CYCLE_PROMINENCE_DEG, distance=int(CYCLE_MIN_PERIOD_S * fs))
    return [(s + a, s + b) for a, b in zip(mins[:-1], mins[1:])]


def two_means(v, iters=100):
    c = np.array([v.min(), v.max()], float)
    lab = np.zeros(len(v), int)
    for _ in range(iters):
        lab = np.abs(v[:, None] - c[None, :]).argmin(1)
        c2 = np.array([v[lab == k].mean() if (lab == k).any() else c[k] for k in (0, 1)])
        if np.allclose(c, c2):
            break
        c = c2
    return lab, c


def classify_cycles(angle, cycles, fs):
    """Split the cycles into two movement types by their peak flexion angle (2-means) and describe each type by
    peak angular velocity and duration, so that it is clear whether the types differ in amplitude and speed."""
    print("\n=== Step 7: movement types ===")
    omega = np.gradient(angle) * fs
    feat = np.array([[angle[a:b + 1].max(), omega[a:b + 1].max(), (b - a) / fs] for a, b in cycles])
    lab, c = two_means(feat[:, 0])
    groups = {}
    res = dict(per_cycle=[dict(peak_angle=float(f[0]), peak_velocity=float(f[1]), duration_s=float(f[2]), type=int(l) + 1)
                          for f, l in zip(feat, lab)])
    pooled = np.sqrt(np.mean([feat[lab == k, 0].var() for k in (0, 1) if (lab == k).sum() > 1] or [1.0]))
    res["separation_d"] = float((c[1] - c[0]) / pooled) if pooled > 0 else float("nan")
    for k in (0, 1):
        idx = np.where(lab == k)[0]
        name = f"Type {k + 1}"
        groups[name] = [cycles[i] for i in idx]
        f = feat[idx]
        res[name] = dict(n=int(len(idx)), peak_angle_mean=float(f[:, 0].mean()), peak_angle_sd=float(f[:, 0].std()),
                         peak_velocity_mean=float(f[:, 1].mean()), peak_velocity_sd=float(f[:, 1].std()),
                         duration_mean=float(f[:, 2].mean()), duration_sd=float(f[:, 2].std()))
        print(f"  {name}: n = {len(idx)}, peak angle {f[:, 0].mean():.0f} +/- {f[:, 0].std():.0f} deg, "
              f"peak angular velocity {f[:, 1].mean():.0f} +/- {f[:, 1].std():.0f} deg/s, "
              f"duration {f[:, 2].mean():.1f} +/- {f[:, 2].std():.1f} s")
    lo, hi = ("Type 1", "Type 2") if res["Type 1"]["peak_angle_mean"] <= res["Type 2"]["peak_angle_mean"] else ("Type 2", "Type 1")
    faster = lo if res[lo]["peak_velocity_mean"] > res[hi]["peak_velocity_mean"] else hi
    print(f"  {lo} has the lower peak angle, {hi} the higher; {faster} reaches the higher peak angular velocity. "
          f"Separation of the two amplitude clusters: d' = {res['separation_d']:.1f}"
          f"{'' if res['separation_d'] >= 2 else '  (below 2: the types are not clearly separable)'}")
    res["lower_peak_type"], res["faster_type"] = lo, faster
    return groups, res, lab, feat


def landmarks(seg, f_lo=0.1, f_hi=0.9):
    """Event indices of one cycle: start, flexion onset (10 % of the range), flexion end (90 %), extension onset
    (last point above 90 %), extension end (last point above 10 %), cycle end."""
    lo = min(seg[0], seg[-1])
    rng = seg.max() - lo
    a10 = np.where(seg >= lo + f_lo * rng)[0]
    a90 = np.where(seg >= lo + f_hi * rng)[0]
    return [0, int(a10[0]), int(a90[0]), int(a90[-1]), int(a10[-1]), len(seg) - 1]


def phase_lengths(lms_list):
    d = np.mean([np.diff(l) for l in lms_list], axis=0)
    n = np.maximum(3, np.round(100 * d / d.sum()).astype(int))
    n[-1] = 100 - n[:-1].sum()
    return n


def warp(x, lms, n_ph):
    """Piecewise-linear time warp: every phase of the cycle is stretched to the same number of samples, so the
    events (flexion onset, plateau start, ...) fall on the same position for all cycles. 101 points in total."""
    out = []
    for i, n in enumerate(n_ph):
        s, e = lms[i], lms[i + 1]
        seg = np.full(n + 1, x[s]) if e <= s else np.interp(np.linspace(s, e, n + 1), np.arange(s, e + 1), x[s:e + 1])
        out.append(seg if i == 0 else seg[1:])
    return np.concatenate(out)


def aligned_curves(angle, kin, emg, afferent, cycles):
    """Event-aligned cycles for one movement type. Events come from the elbow angle and are applied to all signals."""
    lms = [landmarks(angle[a:b + 1]) for a, b in cycles]
    n_ph = phase_lengths(lms)
    W = lambda sig: np.array([warp(np.nan_to_num(sig[a:b + 1]), l, n_ph) for (a, b), l in zip(cycles, lms)])
    curves = {"angle": W(angle)}
    for name in afferent:
        curves[name] = dict(EMG=W(emg[name]), Ia=W(afferent[name]["Ia"]), II=W(afferent[name]["II"]),
                            L=W(kin[name][0]), v=W(kin[name][1]))
    bounds = np.cumsum(n_ph)[:-1]                       # % of the cycle where the phases change
    return curves, bounds, n_ph


def alignment_quality(angle, groups, fs):
    """How well are the cycles of one movement type aligned? Compares (1) plain time normalisation (every cycle stretched to 101
    points) with (2) event alignment (piecewise warp), using the elbow angle scaled to 0-1 of each cycle's own range, and reports
    how variable the phase durations are, whether the hold is flat or has several peaks, and how much the landmarks move when the
    10/90 % thresholds are changed to 15/85 %. Small spread after alignment and stable landmarks = alignment can be trusted."""
    print("\n=== Step 7: alignment quality per movement type ===")
    res, store = {}, {}
    for gname, gcyc in groups.items():
        if len(gcyc) < 2:
            continue
        segs = [angle[a:b + 1] for a, b in gcyc]
        norm = [(x - x.min()) / (x.max() - x.min()) for x in segs]
        lms = [landmarks(x) for x in segs]
        n_ph = phase_lengths(lms)
        lin = np.array([np.interp(np.linspace(0, len(x) - 1, 101), np.arange(len(x)), x) for x in norm])
        wr = np.array([warp(x, l, n_ph) for x, l in zip(norm, lms)])
        ph_s = np.array([np.diff(l) / fs for l in lms])                  # phase durations [s] per cycle
        cv = ph_s.std(0) / ph_s.mean(0)
        hold = ph_s[:, 2]
        peaks_in_hold = []
        for x, l in zip(norm, lms):
            h = x[l[2]:l[3] + 1]
            pk, _ = find_peaks(h, prominence=0.05) if len(h) > 3 else ([], None)
            peaks_in_hold.append(len(pk))
        l2 = [landmarks(x, 0.15, 0.85) for x in segs]
        shift_ms = float(np.mean([np.abs(np.array(a[1:5]) - np.array(b[1:5])).mean() for a, b in zip(lms, l2)]) / fs * 1000)
        res[gname] = dict(n=len(gcyc), sd_linear_pct=float(100 * lin.std(0).mean()), sd_aligned_pct=float(100 * wr.std(0).mean()),
                          phase_mean_s=[float(v) for v in ph_s.mean(0)], phase_cv=[float(v) for v in cv],
                          hold_s=[float(v) for v in hold], hold_cv=float(cv[2]),
                          cycles_with_multiple_peaks_in_hold=int(sum(k > 1 for k in peaks_in_hold)),
                          landmark_shift_ms_15_85=shift_ms)
        store[gname] = (lin, wr)
        print(f"  {gname} (n = {len(gcyc)}): spread of the normalised angle (mean SD over the cycle, % of range) "
              f"{res[gname]['sd_linear_pct']:.1f} with plain time normalisation -> {res[gname]['sd_aligned_pct']:.1f} after event alignment")
        print(f"     phase durations [s] (" + ", ".join(PHASE_NAMES) + "): " + ", ".join(f"{m:.2f} (CV {c:.0%})" for m, c in zip(ph_s.mean(0), cv)))
        print(f"     hold duration per cycle [s]: " + ", ".join(f"{h:.1f}" for h in hold) +
              f"; cycles with more than one peak inside the hold: {res[gname]['cycles_with_multiple_peaks_in_hold']} of {len(gcyc)}; "
              f"landmarks move by {shift_ms:.0f} ms on average when the thresholds change from 10/90 % to 15/85 %")
    names = list(store)
    fig, axes = plt.subplots(2, len(names), figsize=(11, 7), squeeze=False)
    x101 = np.arange(101)
    for k, g in enumerate(names):
        for row, (arr, ttl) in enumerate(zip(store[g], ("plain time normalisation", "event alignment (piecewise)"))):
            for c_ in arr:
                axes[row, k].plot(x101, c_, color=f"C{k}", alpha=0.45, lw=0.9)
            axes[row, k].plot(x101, arr.mean(0), "k", lw=1.6)
            axes[row, k].set_title(f"{g}: {ttl}\nmean SD {100 * arr.std(0).mean():.1f} % of range", fontsize=9)
            axes[row, k].set_xlabel("% of cycle"); axes[row, k].set_ylabel("Elbow angle (0 = cycle minimum, 1 = cycle peak)")
    fig.suptitle("Alignment quality of the cycles (angle scaled to each cycle's own range)", fontsize=10)
    save(fig, "step7_alignment_quality.png")
    return res


def mark_phases(ax, bounds, labels=False):
    for b in bounds:
        ax.axvline(b, color="0.5", ls=":", lw=0.8)
    if labels:
        edges = np.r_[0, bounds, 100]
        for i, nm in enumerate(PHASE_NAMES):
            ax.text((edges[i] + edges[i + 1]) / 2, 1.02, nm, transform=ax.get_xaxis_transform(), ha="center", fontsize=7)


def step7_plot_types(t, angle, cycles, lab, feat):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for (a, b), l in zip(cycles, lab):
        axes[0].plot((np.arange(a, b + 1) - a) / 100.0, angle[a:b + 1], color=f"C{l}", lw=1.2)
    axes[0].set_xlabel("Time since cycle start [s]"); axes[0].set_ylabel("Elbow flexion [deg]")
    axes[0].set_title("All cycles, coloured by movement type")
    for l in (0, 1):
        axes[1].scatter(feat[lab == l, 0], feat[lab == l, 1], color=f"C{l}", label=f"Type {l + 1}")
    axes[1].set_xlabel("Peak flexion angle [deg]"); axes[1].set_ylabel("Peak angular velocity [deg/s]")
    axes[1].legend(); axes[1].set_title("Cycle features")
    save(fig, "step7_movement_types.png")


def tag(name):
    return name.lower().replace(" ", "")


def step7a_cycle_averages(gname, curves, bounds, names, n_cycles):
    x = np.arange(101)
    fig, axes = plt.subplots(4, len(names), figsize=(6.2 * len(names), 9), sharex=True, squeeze=False)
    for col, name in enumerate(names):
        rows = [("Elbow angle [deg]", curves["angle"]), ("EMG envelope (norm.)", curves[name]["EMG"]),
                ("Ia [imp/s]", curves[name]["Ia"]), ("II [imp/s]", curves[name]["II"])]
        for row, (lab, C) in enumerate(rows):
            m, sd = C.mean(0), C.std(0)
            axes[row, col].plot(x, C.T, color="0.8", lw=0.5)
            axes[row, col].plot(x, m, color="C3", lw=2)
            axes[row, col].fill_between(x, m - sd, m + sd, color="C3", alpha=0.2)
            axes[row, col].set_ylabel(lab)
            mark_phases(axes[row, col], bounds, labels=(row == 0))
        axes[0, col].set_title(f"{gname}, {name}: event-aligned average (mean +/- SD, n = {n_cycles})", pad=18)
        axes[3, col].set_xlabel("Cycle [%] (dotted: flexion onset, plateau start, plateau end, extension end)")
    save(fig, f"step7_cycle_averages_{tag(gname)}.png")


def peak_phase(curve, smooth=5):
    return float(np.argmax(uniform_filter1d(curve, smooth)))                      # % of the cycle


def wrap50(x):
    return (np.asarray(x) + 50.0) % 100.0 - 50.0


def step7b_compare_muscles(gname, curves, bounds, names):
    """Biceps vs triceps: aligned cycle averages on common axes, per-cycle summaries with a paired Wilcoxon
    signed-rank test, phase of peak activity, and the co-contraction index."""
    a, b = names
    n = len(curves["angle"])
    x = np.arange(101)
    col = {a: "C0", b: "C1"}
    panels = [("Elbow angle [deg]", None), ("EMG envelope (norm.)", "EMG"), ("Length [% L0]", "L"),
              ("Ia [imp/s]", "Ia"), ("II [imp/s]", "II"), ("Velocity [% L0/s]", "v")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for ax, (lab, key) in zip(axes.ravel(), panels):
        if key is None:
            C = curves["angle"]; ax.plot(x, C.mean(0), "k")
            ax.fill_between(x, C.mean(0) - C.std(0), C.mean(0) + C.std(0), color="k", alpha=0.15)
        else:
            for nm in names:
                C = curves[nm][key]
                ax.plot(x, C.mean(0), color=col[nm], label=nm)
                ax.fill_between(x, C.mean(0) - C.std(0), C.mean(0) + C.std(0), color=col[nm], alpha=0.15)
            ax.legend(fontsize=8)
        ax.set_ylabel(lab); mark_phases(ax, bounds)
    for ax in axes[1]:
        ax.set_xlabel("Cycle [%]")
    fig.suptitle(f"{gname}: {a} vs {b}, event-aligned averages (mean +/- SD, n = {n} cycles)")
    save(fig, f"step7_muscle_comparison_{tag(gname)}.png")

    print(f"\n  {gname}: {a} vs {b} (n = {n} cycles)")
    res = {"per_cycle_tests": {}, "peak_phase_pct": {}}
    for key, lab in (("EMG", "EMG envelope"), ("Ia", "Ia [imp/s]"), ("II", "II [imp/s]")):
        ma, mb = curves[a][key].mean(1), curves[b][key].mean(1)
        try:
            p = float(wilcoxon(ma, mb).pvalue)
        except ValueError:
            p = float("nan")
        res["per_cycle_tests"][key] = dict(median_a=float(np.median(ma)), median_b=float(np.median(mb)), p=p)
        print(f"    per-cycle mean {lab:14}: {a} median {np.median(ma):7.2f} | {b} median {np.median(mb):7.2f} | paired Wilcoxon p = {p:.4f}")
    for nm in names:
        res["peak_phase_pct"][nm] = {}
        for key in ("EMG", "Ia", "II"):
            ph = np.array([peak_phase(c) for c in curves[nm][key]])
            res["peak_phase_pct"][nm][key] = [float(circmean(ph, high=100, low=0)), float(circstd(ph, high=100, low=0))]
        pp = res["peak_phase_pct"][nm]
        print(f"    {nm:8} phase of peak (% of cycle): EMG {pp['EMG'][0]:.0f} +/- {pp['EMG'][1]:.0f}, "
              f"Ia {pp['Ia'][0]:.0f} +/- {pp['Ia'][1]:.0f}, II {pp['II'][0]:.0f} +/- {pp['II'][1]:.0f}")
    res["corr_of_cycle_means"] = {k: float(np.corrcoef(curves[a][k].mean(0), curves[b][k].mean(0))[0, 1])
                                  for k in ("EMG", "Ia", "II", "L")}
    print("    correlation of the two averaged curves: " + ", ".join(f"{k} {v:+.2f}" for k, v in res["corr_of_cycle_means"].items()))
    eb, et = curves[a]["EMG"], curves[b]["EMG"]
    cci = 200.0 * np.minimum(eb, et).sum(1) / (eb.sum(1) + et.sum(1))
    res["co_contraction_index_pct"] = [float(cci.mean()), float(cci.std())]
    print(f"    co-contraction index (common EMG area / total EMG area): {cci.mean():.0f} +/- {cci.std():.0f} %")
    return res


def ccf(a, b, fs, max_lag_s):
    """Normalised cross-correlation of a relative to b (positive lag = a is later). Returns lags [ms], r."""
    a, b = a - a.mean(), b - b.mean()
    cc = correlate(a, b, mode="full") / (len(a) * a.std() * b.std())
    lags = correlation_lags(len(a), len(b), mode="full")
    keep = np.abs(lags) <= max_lag_s * fs
    return 1000.0 * lags[keep] / fs, cc[keep]


def ccf_summary(a, b, fs, max_lag_s=CCF_MAX_LAG_S):
    lag, r = ccf(a, b, fs, max_lag_s)
    k = int(np.argmax(r))
    return dict(lag_ms=float(lag[k]), r_max=float(r[k]), r_zero_lag=float(r[np.argmin(np.abs(lag))]),
                at_edge=bool(abs(lag[k]) >= 0.98 * 1000 * max_lag_s))


def step7c_ccf_whole_window(fs, angle, emg, afferent, win):
    """Cross-correlation function of the EMG envelope against Ia, II and the elbow angle over the whole window."""
    print("\n=== Step 7c: EMG timing against the afferent estimates ===")
    s, e = win
    names = list(afferent)
    res = {}
    fig, axes = plt.subplots(1, len(names), figsize=(6.4 * len(names), 4), squeeze=False)
    for col, name in enumerate(names):
        em = emg[name][s:e + 1]
        res[name] = {}
        for k, (lab, sg) in enumerate({"Ia": afferent[name]["Ia"][s:e + 1], "II": afferent[name]["II"][s:e + 1],
                                       "elbow angle": angle[s:e + 1]}.items()):
            lag, r = ccf(sg, em, fs, CCF_MAX_LAG_S)
            axes[0, col].plot(lag, r, label=f"{lab} vs EMG", color=f"C{k}")
            sm = ccf_summary(sg, em, fs)
            res[name][lab] = sm
            txt = "peak at the edge of the +/-500 ms range (no distinct delay)" if sm["at_edge"] else f"peak at {sm['lag_ms']:+.0f} ms"
            print(f"  {name:8} {lab:11} vs EMG, whole window: r(0 ms) = {sm['r_zero_lag']:+.2f}, max r = {sm['r_max']:+.2f}, {txt}")
        axes[0, col].axvline(0, color="0.5", lw=0.6)
        axes[0, col].set_xlabel("Lag of signal relative to EMG [ms]  (positive = later)")
        axes[0, col].set_ylabel("Cross-correlation r"); axes[0, col].legend(fontsize=7)
        axes[0, col].set_title(f"{name}: cross-correlation over the whole window")
    save(fig, "step7_emg_afferent_ccf.png")
    return res


def step7c_group_timing(gname, fs, emg, afferent, group_cycles, curves, bounds, cycle_s):
    """Per movement type: per-cycle cross-correlation lags and peak-phase differences."""
    names = list(afferent)
    res = {"per_cycle_ccf_lag_ms": {}, "peak_phase_difference_pct": {}}
    fig, axes = plt.subplots(2, len(names), figsize=(6.4 * len(names), 7.5), squeeze=False)
    x = np.arange(101)
    print(f"\n  {gname}: per-cycle timing (n = {len(group_cycles)} cycles)")
    for col, name in enumerate(names):
        res["per_cycle_ccf_lag_ms"][name] = {}
        for lab, sig in (("Ia", afferent[name]["Ia"]), ("II", afferent[name]["II"])):
            lags, edges = [], 0
            for a_, b_ in group_cycles:
                sm = ccf_summary(sig[a_:b_ + 1], emg[name][a_:b_ + 1], fs)
                lags.append(sm["lag_ms"]); edges += sm["at_edge"]
            lags = np.array(lags)
            res["per_cycle_ccf_lag_ms"][name][lab] = dict(mean=float(lags.mean()), sd=float(lags.std()), n_at_edge=int(edges), n=len(lags))
            print(f"    {name:8} lag of {lab} vs EMG: {lags.mean():+.0f} +/- {lags.std():.0f} ms ({edges} of {len(lags)} cycles with the peak at the edge of +/-500 ms)")
        for key, lab, c in (("EMG", "EMG envelope", "C2"), ("Ia", "Ia", "C0"), ("II", "II", "C1")):
            m = curves[name][key].mean(0)
            axes[0, col].plot(x, (m - m.min()) / (m.max() - m.min()), color=c, label=lab)
            axes[0, col].axvline(peak_phase(m), color=c, ls=":", lw=1)
        m = curves["angle"].mean(0)
        axes[0, col].plot(x, (m - m.min()) / (m.max() - m.min()), "k--", lw=1, label="elbow angle")
        axes[0, col].set_xlabel("Cycle [%] (event-aligned)"); axes[0, col].set_ylabel("Scaled 0-1"); axes[0, col].legend(fontsize=7)
        axes[0, col].set_title(f"{gname}, {name}: averages scaled 0-1 (dotted: peak)")
        res["peak_phase_difference_pct"][name] = {}
        data, labels = [], []
        for lab, C in (("Ia - EMG", curves[name]["Ia"]), ("II - EMG", curves[name]["II"]), ("angle - EMG", curves["angle"])):
            d = wrap50([peak_phase(c1) - peak_phase(c2) for c1, c2 in zip(C, curves[name]["EMG"])])
            data.append(d); labels.append(lab)
            m_, sd_ = float(circmean(d, high=50, low=-50)), float(circstd(d, high=50, low=-50))
            res["peak_phase_difference_pct"][name][lab] = [m_, sd_]
            print(f"    {name:8} peak-phase difference {lab:12}: {m_:+.0f} +/- {sd_:.0f} % of the cycle (about {m_ / 100 * cycle_s * 1000:+.0f} ms of a {cycle_s:.1f} s cycle)")
        try:
            axes[1, col].boxplot(data, tick_labels=labels)
        except TypeError:
            axes[1, col].boxplot(data, labels=labels)
        axes[1, col].axhline(0, color="0.5", lw=0.6)
        axes[1, col].set_ylabel("Peak phase difference [% of cycle]"); axes[1, col].set_title("Per-cycle peak timing")
    save(fig, f"step7_emg_afferent_timing_{tag(gname)}.png")
    return res


# =====================================================================
# STEP 8: runtime
# =====================================================================
def offline_pipeline(d, chans):
    """Everything from the loaded C3D arrays to Ia/II (no file reading, no plotting)."""
    fs_m, fs_e = d["fs_m"], d["fs_e"]
    n = d["pts"].shape[2]
    t = (np.arange(n) + d["first"]) / fs_m
    markers = step2_get_markers(d)
    markers = quiet(step2_recover_unlabeled, d, markers) if RECOVER_UNLABELED else markers
    clean = step2_lowpass(quiet(step2_interpolate_short_gaps, markers, fs_m), fs_m)
    angle = step4_elbow_angle(clean)
    offset = 0.0
    if ANGLE_ZERO:
        angle, offset = step4_zero_offset(angle)
    emg_all = {m: step3_preprocess(d["analog"][i], fs_e) for m, i in chans.items()}
    env100 = step4_resample_envelopes(emg_all, fs_e, fs_m, n)
    kin, afferent = {}, {}
    for name, spec in MUSCLES.items():
        L, v = muscle_kinematics(angle, fs_m, spec)
        kin[name] = (L, v)
        afferent[name] = prochazka(L, v, np.nan_to_num(env100[spec_muscle(spec)]))
    return dict(t=t, angle=angle, angle_offset=offset, kin=kin, afferent=afferent, env100=env100, emg_all=emg_all, clean=clean)


def time_pipeline(d, chans, repeats=N_TIMING_REPEATS):
    print("\n=== Step 8: runtime ===")
    offline_pipeline(d, chans)                                               # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        offline_pipeline(d, chans)
        times.append(time.perf_counter() - t0)
    data_s = d["pts"].shape[2] / d["fs_m"]
    med = float(np.median(times))
    out = dict(median_s=med, min_s=min(times), max_s=max(times), data_s=data_s,
               s_per_s=med / data_s, realtime_factor=data_s / med, repeats=repeats)
    print(f"  whole offline pipeline (markers + EMG + kinematics + model), median of {repeats} runs: {med * 1000:.0f} ms "
          f"(range {min(times) * 1000:.0f}-{max(times) * 1000:.0f} ms) for {data_s:.1f} s of recording")
    print(f"  = {out['s_per_s']:.4f} s of processing per second of data -> real-time factor {out['realtime_factor']:.0f}x")
    return out


# =====================================================================
# STEP 9: streaming, latency budget, proposed stimulation protocol
# =====================================================================
class Streaming:
    """20 ms chunks (2 mocap frames + 48 EMG samples per channel), causal filters only.
    kin_hz / env_hz / chunk_ms default to the settings above; other values are used to test the reduced-latency design."""

    def __init__(self, fs_m, fs_e, refs, angle_offset, kin_hz=None, env_hz=None, chunk_ms=None):
        self.fs_m, self.offset = fs_m, angle_offset
        self.nf = int(round((chunk_ms or CHUNK_MS) / 1000 * fs_m))
        nyq = fs_e / 2
        self.bp = butter(4, [EMG_BAND_HZ[0] / nyq, EMG_BAND_HZ[1] / nyq], btype="band", output="sos")
        self.lp = butter(4, (env_hz or ENV_CUTOFF_HZ) / nyq, btype="low", output="sos")
        self.nt = notch_sos(fs_e)
        self.zi_nt = None if self.nt is None else np.zeros((self.nt.shape[0], len(MUSCLES), 2))
        self.ang_lp = butter(4, (kin_hz or KIN_CUTOFF_HZ) / (fs_m / 2), btype="low", output="sos")
        self.last_env = None                     # envelope at the mocap frames of the last chunk (for the lag measurement)
        n_m = len(MUSCLES)
        self.zi_bp = np.zeros((self.bp.shape[0], n_m, 2))
        self.zi_lp = np.zeros((self.lp.shape[0], n_m, 2))
        self.zi_ang, self.prev_L = None, {}
        self.refs = np.array([refs[spec_muscle(s)] for s in MUSCLES.values()])[:, None]

    def chunk(self, sho, elb, wri, emg):
        """sho/elb/wri: (nf, 3) marker positions, emg: (n_muscles, nf*ratio). Returns Ia and II per frame."""
        ia_out = np.zeros((self.nf, len(MUSCLES))); ii_out = np.zeros_like(ia_out)
        ang_raw = step4_elbow_angle(dict(RSHO=sho, RELB=elb, RWRA=wri, RWRB=wri))
        if self.zi_ang is None:
            self.zi_ang = sosfilt_zi(self.ang_lp) * ang_raw[0]
        ang, self.zi_ang = sosfilt(self.ang_lp, ang_raw, zi=self.zi_ang)
        ang = ang - self.offset
        if self.nt is not None:
            emg, self.zi_nt = sosfilt(self.nt, emg, axis=-1, zi=self.zi_nt)             # causal notch, 50 Hz + harmonics
        x, self.zi_bp = sosfilt(self.bp, emg, axis=-1, zi=self.zi_bp)                   # band-pass (also removes DC)
        x, self.zi_lp = sosfilt(self.lp, np.abs(x), axis=-1, zi=self.zi_lp)             # rectify + envelope
        env = np.clip(x[:, -1:], 0, None) / self.refs                                   # fixed calibration reference
        ratio = x.shape[-1] // self.nf
        self.last_env = np.clip(x[:, ratio - 1::ratio], 0, None) / self.refs           # (n_muscles, nf), one value per frame
        for j, (name, spec) in enumerate(MUSCLES.items()):
            for k in range(self.nf):
                L, _ = muscle_kinematics(np.array([ang[k]]), self.fs_m, spec)
                v = (L[0] - self.prev_L.get(name, L[0])) * self.fs_m
                self.prev_L[name] = L[0]
                r = prochazka(L[0], v, float(env[j, 0]))
                ia_out[k, j], ii_out[k, j] = r["Ia"], r["II"]
        return ia_out, ii_out


class StimController:
    """Software-only controller for the proposed protocol. One channel per muscle. The Ia estimate is scaled
    to 0-1 between the 5th and 95th percentile of that muscle's own estimate (calibration), and sets the burst
    amplitude between a_min and a_max (fraction of the motor-response threshold). Safety: amplitude is clipped,
    slew-limited per chunk, and set to zero at once if the estimate is missing or not finite."""

    def __init__(self, calib):
        self.calib = calib
        self.a = {n: 0.0 for n in calib}
        self.faults = 0

    def step(self, ia):
        out = {}
        for n, (lo, hi) in self.calib.items():
            v = ia.get(n)
            if v is None or not np.isfinite(v):
                self.a[n], self.faults = 0.0, self.faults + 1
            else:
                m = float(np.clip((v - lo) / max(hi - lo, 1e-9), 0, 1))
                target = STIM["a_min"] + (STIM["a_max"] - STIM["a_min"]) * m
                self.a[n] += float(np.clip(target - self.a[n], -STIM["slew_per_chunk"], STIM["slew_per_chunk"]))
                self.a[n] = float(np.clip(self.a[n], 0.0, STIM["a_abs_max"]))
            out[n] = self.a[n]
        return out


def controller_safety_test(calib):
    """NaN, missing and extreme inputs must give zero or limited amplitude, and recovery must go through the slew limit."""
    c = StimController(calib)
    n0 = list(calib)[0]
    hi = calib[n0][1]
    for _ in range(30):
        c.step({n: calib[n][1] for n in calib})
    a_full = c.a[n0]
    out_nan = c.step({n0: float("nan")})[n0]
    out_none = c.step({})[n0]
    out_rec = c.step({n0: hi})[n0]
    out_big = StimController(calib).step({n0: 1e6})[n0]
    res = dict(amplitude_full=a_full, after_nan=out_nan, after_missing=out_none, first_step_after_recovery=out_rec,
               extreme_input_first_step=out_big,
               passed=bool(a_full <= STIM["a_abs_max"] + 1e-9 and out_nan == 0 and out_none == 0
                           and out_rec <= STIM["slew_per_chunk"] + 1e-9 and out_big <= STIM["slew_per_chunk"] + 1e-9))
    print(f"  controller safety test: full {a_full:.2f} MRT (limit {STIM['a_abs_max']}), after NaN {out_nan:.2f}, after missing data "
          f"{out_none:.2f}, first step after recovery {out_rec:.2f}, extreme input first step {out_big:.2f} -> {'PASS' if res['passed'] else 'FAIL'}")
    return res


def schedule_bursts(amp, fs, t0=0.0):
    """Burst onsets at a fixed burst rate; the amplitude of each burst is the controller output at its onset.
    Pulses inside a burst are spaced at the intra-burst frequency."""
    period = 1.0 / STIM["burst_rate_hz"]
    T = len(amp) / fs
    onsets = np.arange(0.0, T, period)
    amps = amp[np.minimum((onsets * fs).astype(int), len(amp) - 1)]
    onsets, amps = onsets[amps > 0], amps[amps > 0]
    pulses = np.array([o + k / STIM["intra_burst_hz"] for o in onsets for k in range(STIM["pulses_per_burst"])])
    pamp = np.repeat(amps, STIM["pulses_per_burst"])
    return onsets + t0, pulses + t0, pamp


def p_block(rate_hz, burst=False, path_m=None, velocity_ms=None):
    """Simplified geometric estimate of the share of natural spikes cancelled by antidromic collisions.
    A natural spike starts at the muscle at time t and reaches the stimulation site at t + T, T = path / velocity. A stimulus pulse at
    time ts launches an antidromic spike; the two meet on the fibre (and both disappear) if ts lies between t - T and t + T. One pulse
    therefore cancels the natural spikes within a window of 2T. For a burst the windows of its pulses overlap and form one window of
    2T + (pulses - 1) / intra-burst frequency. The share is (window) x (number of pulses or bursts per second), capped at 100 %.
    Assumes natural spikes at random times, every pulse recruits the fibre (upper limit: at 0.5-0.9 x MRT only part of the fibres are
    recruited) and no refractory effects. ILLUSTRATION, not the model of Formento et al."""
    L = COLLISION["path_m"] if path_m is None else path_m
    v = COLLISION["velocity_ms"] if velocity_ms is None else velocity_ms
    w = 2 * np.asarray(L) / v
    if burst:
        w = w + (STIM["pulses_per_burst"] - 1) / STIM["intra_burst_hz"]
    return np.minimum(1.0, np.asarray(rate_hz) * w)


def collision_table(avg_rate):
    """Share of natural spikes cancelled for bursts and tonic stimulation at the same average pulse rate, for several path lengths."""
    rows = {}
    for lab, L in (("proximal end of muscle (shoulder-to-root only)", COLLISION["shoulder_to_root_m"]),
                   ("muscle belly (used)", COLLISION["path_m"]),
                   ("distal end of the upper arm", COLLISION["path_m"] * 2 - COLLISION["shoulder_to_root_m"]),
                   ("lower-limb scale (assumed 1 m)", COLLISION["lower_limb_path_m"])):
        for v in (50.0, 70.0, 90.0):
            rows[f"{lab}; {v:g} m/s"] = dict(path_m=float(L), velocity_ms=v,
                                           burst=float(p_block(STIM["burst_rate_hz"], True, L, v)),
                                           tonic=float(p_block(avg_rate, False, L, v)))
    return rows


def stim_waveform(pulse_times, amps, t, width_us):
    """Biphasic rectangular pulses (cathodic phase first, then anodic phase of equal width, no gap) of amplitude amps [x MRT]."""
    y = np.zeros_like(t)
    w = width_us * 1e-6
    for tp, a in zip(pulse_times, amps):
        y[(t >= tp) & (t < tp + w)] = -a
        y[(t >= tp + w) & (t < tp + 2 * w)] = +a
    return y


def gd_sos_ms(sos, fs, f=2.0, df=0.05):
    """Group delay of a causal filter at low frequency f [Hz], from the phase slope."""
    _, h = sosfreqz(sos, worN=[f - df, f + df], fs=fs)
    ph = np.unwrap(np.angle(h))
    return float(-(ph[1] - ph[0]) / (2 * np.pi * 2 * df) * 1000.0)


def latency_budget(lag_kin, lag_env, ms, chunk_ms=CHUNK_MS, burst_rate_hz=None, label=""):
    """Per-component latency of the two input paths (typical and worst case) and the total.
    lag_kin / lag_env: (typical, worst) software delay MEASURED on the recording (streaming vs offline, see measure_lags):
    lag_kin = delay of the Ia output (angle filter + velocity + model), lag_env = delay of the EMG envelope (causal filters).
    Typical = mean over the muscles, worst = largest muscle."""
    burst_period = 1000.0 / (burst_rate_hz or STIM["burst_rate_hz"])
    comp = {
        f"kinematic path (Vicon -> angle -> length/velocity){label}": {
            "Vicon capture + stream (assumed)": LATENCY_ASSUMED_MS["vicon_capture_stream"],
            "chunk buffering": (chunk_ms / 2, chunk_ms),
            "estimator delay, Ia (measured)": tuple(lag_kin),
            "compute (measured)": (float(ms.mean()), float(np.percentile(ms, 99))),
            "wait for next burst": (burst_period / 2, burst_period),
            "stimulator command (assumed)": LATENCY_ASSUMED_MS["stimulator_command"]},
        f"EMG path (Delsys -> envelope){label}": {
            "Delsys EMG delay (spec, assumed to apply)": LATENCY_ASSUMED_MS["delsys_emg"],
            "chunk buffering": (chunk_ms / 2, chunk_ms),
            "envelope delay (measured)": tuple(lag_env),
            "compute (measured)": (float(ms.mean()), float(np.percentile(ms, 99))),
            "wait for next burst": (burst_period / 2, burst_period),
            "stimulator command (assumed)": LATENCY_ASSUMED_MS["stimulator_command"]}}
    totals = {p: (sum(v[0] for v in c.values()), sum(v[1] for v in c.values())) for p, c in comp.items()}
    return comp, totals


def run_stream(st, sho, elb, wri, emg_stream, ratio, n, first_chunk, last_chunk, ctrl=None):
    """Feed the recording chunk by chunk through a Streaming object (and the controller, if given).
    Returns Ia, envelope and amplitude per frame and the measured compute time per chunk [ms]."""
    names = list(MUSCLES)
    nf = st.nf
    ia = np.full((n, len(names)), np.nan)
    env = np.full((n, len(names)), np.nan)
    amp = np.full((n, len(names)), np.nan)
    ms = []
    for c in range(first_chunk, last_chunk + 1):
        f0, f1 = c * nf, (c + 1) * nf
        t0 = time.perf_counter_ns()
        a_, _ = st.chunk(sho[f0:f1], elb[f0:f1], wri[f0:f1], emg_stream[:, f0 * ratio:f1 * ratio])
        cmd = None if ctrl is None else ctrl.step({nm: float(a_[-1, j]) for j, nm in enumerate(names)})
        ms.append((time.perf_counter_ns() - t0) / 1e6)
        ia[f0:f1] = a_
        env[f0:f1] = st.last_env.T
        if cmd is not None:
            for j, nm in enumerate(names):
                amp[f0:f1, j] = cmd[nm]
    return ia, env, amp, np.array(ms)


def measure_lags(ia, env, ref_ia, ref_env, sl, fs_m, fallback_kin, fallback_env):
    """Measured software delay: lag of the causal (streaming) output behind the zero-phase (offline) output of the same
    recording, from the peak of the cross-correlation (resolution 1 frame = 10 ms). The offline reference uses the same EMG
    timing as the stream (no Delsys shift), so the Delsys delay is not counted twice. If the peak lies at the edge of the
    lag range, the calculated filter group delay is used instead (flagged)."""
    per, flags = {}, []
    for j, name in enumerate(MUSCLES):
        per[name] = {}
        for key, a, b, fb in (("Ia", ia[sl, j], ref_ia[name][sl], fallback_kin), ("env", env[sl, j], ref_env[name][sl], fallback_env)):
            good = ~np.isnan(a) & ~np.isnan(b)
            r0 = float(np.corrcoef(a[good], b[good])[0, 1])
            sm = ccf_summary(a[good], b[good], fs_m, 0.5)
            lag = None if sm["at_edge"] else sm["lag_ms"]
            if lag is None:
                flags.append(f"{name} {key}: no clear lag, calculated group delay {fb:.0f} ms used")
            per[name][key] = dict(r=r0, lag_ms=lag, r_at_best_lag=sm["r_max"], used_ms=float(fb if lag is None else lag))
    summ = {k: (float(np.mean([per[m][k]["used_ms"] for m in per])), float(max(per[m][k]["used_ms"] for m in per))) for k in ("Ia", "env")}
    return per, summ, flags


def streaming_test(d, chans, off):
    print("\n=== Step 9: streaming test (20 ms chunks, causal filters) ===")
    fs_m, fs_e = d["fs_m"], d["fs_e"]
    ratio = int(round(fs_e / fs_m))
    n = d["pts"].shape[2]
    nf = int(round(CHUNK_MS / 1000 * fs_m))
    n_chunks = n // nf
    clean_in = quiet(step2_interpolate_short_gaps,
                     quiet(step2_recover_unlabeled, d, step2_get_markers(d)), fs_m)
    sho, elb = np.nan_to_num(clean_in["RSHO"]), np.nan_to_num(clean_in["RELB"])
    wri = np.nan_to_num((clean_in["RWRA"] + clean_in["RWRB"]) / 2)
    dd = np.asarray(clean_in["RSHO"]) - np.asarray(clean_in["RELB"])
    ua = float(np.nanmedian(np.linalg.norm(dd, axis=0 if dd.shape[0] == 3 else 1)))
    upper_arm_m = ua / 1000.0 if ua > 5 else ua                          # markers are in mm
    COLLISION["path_m"] = 0.5 * upper_arm_m + COLLISION["shoulder_to_root_m"]
    print(f"  upper-arm length from the markers (RSHO-RELB, median): {upper_arm_m * 1000:.0f} mm -> spike path from the muscle belly to the "
          f"cervical root {COLLISION['path_m']:.2f} m (half the upper arm + {COLLISION['shoulder_to_root_m']:.2f} m assumed)")
    refs = {m: float(np.percentile(s["env"], NORM_PERCENTILE)) for m, s in off["emg_all"].items()}
    emg_stream = np.array([d["analog"][chans[spec_muscle(s)]] for s in MUSCLES.values()])
    s, e = longest_valid(~np.isnan(off["angle"]))
    first_chunk, last_chunk = s // nf, min(e // nf, n_chunks - 1)

    # calibration of the controller from the offline estimates (5th / 95th percentile of each muscle's Ia)
    names = list(MUSCLES)
    calib = {nm: (float(np.percentile(off["afferent"][nm]["Ia"][s:e + 1], 5)),
                  float(np.percentile(off["afferent"][nm]["Ia"][s:e + 1], 95))) for nm in names}
    st = Streaming(fs_m, fs_e, refs, off["angle_offset"])
    ctrl = StimController(calib)
    ia, env_s, amp, ms = run_stream(st, sho, elb, wri, emg_stream, ratio, n, first_chunk, last_chunk, ctrl)
    print(f"  chunks processed: {len(ms)} ({len(ms) * CHUNK_MS / 1000:.1f} s of data)")
    print(f"  compute time per chunk (estimator + controller): mean {ms.mean():.3f} ms, p99 {np.percentile(ms, 99):.3f} ms, "
          f"max {ms.max():.3f} ms (budget {BUDGET_MS:g} ms) -> mean load {100 * ms.mean() / BUDGET_MS:.1f} %, "
          f"chunks over budget: {int((ms > BUDGET_MS).sum())}")

    # ---- streaming vs offline: measured software delay ----
    # offline reference with the EMG at the same timing as the stream (no Delsys shift), so the Delsys delay is counted only once
    env0 = step4_resample_envelopes(off["emg_all"], fs_e, fs_m, n, delay_ms=0.0)
    ref_env = {nm: env0[spec_muscle(sp)] for nm, sp in MUSCLES.items()}
    ref_ia = {nm: prochazka(*off["kin"][nm], np.nan_to_num(ref_env[nm]))["Ia"] for nm in names}
    skip = int(2 * fs_m)
    sl = slice(s + skip, last_chunk * nf)
    gd_ang, gd_env = gd_sos_ms(st.ang_lp, fs_m), gd_sos_ms(st.lp, fs_e)
    lag_per, lag_sum, lag_flags = measure_lags(ia, env_s, ref_ia, ref_env, sl, fs_m, gd_ang + 5.0, gd_env)
    fid = {nm: {k: lag_per[nm]["Ia"][k] for k in ("r", "lag_ms", "r_at_best_lag")} for nm in names}
    for name in names:
        for key, lab in (("Ia", "Ia"), ("env", "EMG envelope")):
            p = lag_per[name][key]
            lag_txt = "n/a" if p["lag_ms"] is None else f"{p['lag_ms']:.0f} ms"
            print(f"  {name:8} streaming vs offline {lab:12}: r = {p['r']:.3f}; the streaming output is later by "
                  f"{lag_txt} (r at that lag {p['r_at_best_lag']:.3f})")
    for f_ in lag_flags:
        print("   NOTE:", f_)

    # ---- latency budget ----
    comp, totals = latency_budget(lag_sum["Ia"], lag_sum["env"], ms)
    print(f"\n  measured software delay (mean / largest muscle): Ia {lag_sum['Ia'][0]:.0f} / {lag_sum['Ia'][1]:.0f} ms, "
          f"EMG envelope {lag_sum['env'][0]:.0f} / {lag_sum['env'][1]:.0f} ms (resolution 10 ms)")
    print(f"  for comparison, calculated filter group delay at 2 Hz: elbow-angle low-pass {gd_ang:.0f} ms ({KIN_CUTOFF_HZ:g} Hz), "
          f"EMG envelope low-pass {gd_env:.0f} ms ({ENV_CUTOFF_HZ:g} Hz)")
    print("  latency budget per path [ms] (expected / worst case):")
    for path, parts in comp.items():
        print(f"   {path}")
        for k, (a, b) in parts.items():
            print(f"     {k:46} {a:6.1f} / {b:6.1f}")
        print(f"     {'TOTAL':46} {totals[path][0]:6.1f} / {totals[path][1]:6.1f}")
    print("   Assumed items are placeholders to replace with measurements (Vicon: DataStream SDK latency functions;")
    print("   Delsys: 48 ms fixed delay listed for the analog output; stimulator: bench measurement).")
    print("  Trade-off of the causal envelope cutoff (EMG-path group delay at 2 Hz) and the angle cutoff:")
    nyq_e = fs_e / 2
    tradeoff = {"env": {}, "angle": {}}
    for fc in (3, 4, 6, 8, 10):
        tradeoff["env"][fc] = gd_sos_ms(butter(4, fc / nyq_e, btype="low", output="sos"), fs_e)
    for fc in (6, 8, 10, 15):
        tradeoff["angle"][fc] = gd_sos_ms(butter(4, fc / (fs_m / 2), btype="low", output="sos"), fs_m)
    print("     envelope low-pass " + ", ".join(f"{k} Hz: {v:.0f} ms" for k, v in tradeoff["env"].items()))
    print("     angle low-pass    " + ", ".join(f"{k} Hz: {v:.0f} ms" for k, v in tradeoff["angle"].items()))

    # reduced-latency design: 10 ms chunks, 10 Hz angle low-pass, 8 Hz envelope (run on the recording, delays and compute
    # MEASURED like above); 40 Hz burst rate (only in the budget, the stimulator is not changed)
    st2 = Streaming(fs_m, fs_e, refs, off["angle_offset"], kin_hz=10.0, env_hz=8.0, chunk_ms=10.0)
    nf2 = st2.nf
    ia2, env2, _, ms2 = run_stream(st2, sho, elb, wri, emg_stream, ratio, n, s // nf2, min(e // nf2, n // nf2 - 1))
    gd_ang2, gd_env2 = gd_sos_ms(st2.ang_lp, fs_m), gd_sos_ms(st2.lp, fs_e)
    lag_per2, lag_sum2, lag_flags2 = measure_lags(ia2, env2, ref_ia, ref_env, sl, fs_m, gd_ang2 + 5.0, gd_env2)
    comp2, totals2 = latency_budget(lag_sum2["Ia"], lag_sum2["env"], ms2, chunk_ms=10.0, burst_rate_hz=40.0, label=" - reduced-latency design")
    print("  reduced-latency design (10 ms chunks, 10 Hz angle low-pass, 8 Hz envelope run on the recording; 40 Hz burst rate in the budget):")
    print(f"     measured software delay: Ia {lag_sum2['Ia'][0]:.0f} / {lag_sum2['Ia'][1]:.0f} ms, EMG envelope "
          f"{lag_sum2['env'][0]:.0f} / {lag_sum2['env'][1]:.0f} ms; compute mean {ms2.mean():.3f} ms, p99 {np.percentile(ms2, 99):.3f} ms; "
          + ", ".join(f"{nm} Ia r = {lag_per2[nm]['Ia']['r']:.3f}" for nm in names))
    for f_ in lag_flags2:
        print("   NOTE:", f_)
    for path, (a_, b_) in totals2.items():
        print(f"     {path}: expected {a_:.0f} ms, worst case {b_:.0f} ms")

    # ---- stimulation protocol ----
    print("\n  proposed stimulation protocol (software only, placeholder values):")
    safety = controller_safety_test(calib)
    print("   calibration range of the Ia estimate (5th-95th percentile, maps to 0.5-0.9 x MRT): " + ", ".join(f"{k} {v[0]:.1f}-{v[1]:.1f} imp/s" for k, v in calib.items()))
    period = 1.0 / STIM["burst_rate_hz"]
    avg_rate = STIM["burst_rate_hz"] * STIM["pulses_per_burst"]
    pb_burst = float(p_block(STIM["burst_rate_hz"], burst=True))
    pb_tonic = float(p_block(avg_rate))
    print(f"   per muscle one channel; bursts of {STIM['pulses_per_burst']} pulses at {STIM['intra_burst_hz']:.0f} Hz, repeated at "
          f"{STIM['burst_rate_hz']:.0f} Hz (average {avg_rate:.0f} pulses/s); burst amplitude "
          f"{STIM['a_min']:.1f}-{STIM['a_max']:.1f} x MRT set by the Ia estimate")
    print(f"   simplified collision estimate (path {COLLISION['path_m']:.2f} m, {COLLISION['velocity_ms']:.0f} m/s, window 2 x path / velocity = "
          f"{2000 * COLLISION['path_m'] / COLLISION['velocity_ms']:.1f} ms): "
          f"bursts cancel about {100 * pb_burst:.0f} % of natural spikes, tonic stimulation at the same average pulse rate "
          f"({avg_rate:.0f} Hz) about {100 * pb_tonic:.0f} %")
    coll_rows = collision_table(avg_rate)
    print("   sensitivity to path length and conduction velocity (share cancelled, burst / tonic at the same average rate):")
    for k, v_ in coll_rows.items():
        print(f"     {k:58} path {v_['path_m']:.2f} m: {100 * v_['burst']:3.0f} % / {100 * v_['tonic']:3.0f} %")
    t_abs = off["t"]
    stim_out = {}
    for j, nm in enumerate(names):
        a_series = amp[s:e + 1, j]
        on, pu, pa = schedule_bursts(np.nan_to_num(a_series), fs_m)
        stim_out[nm] = dict(n_bursts=int(len(on)), n_pulses=int(len(pu)), mean_amp=float(np.nanmean(a_series)),
                            max_amp=float(np.nanmax(a_series)), burst_onsets=on, pulses=pu, amps=pa)
        print(f"   {nm:8} {len(on)} bursts, {len(pu)} pulses over {(e - s + 1) / fs_m:.1f} s, burst amplitude mean "
              f"{np.nanmean(a_series):.2f}, max {np.nanmax(a_series):.2f} x MRT")
    # signals for the report figures (report_figures.py): offline vs causal Ia, controller output, scheduled pulses
    np.savez(OUT_DIR / "streaming_signals.npz", t=off["t"], s=s, e=e, names=np.array(names),
             ia_stream=ia, ia_reduced=ia2, amp=amp, lag_ms=np.array([lag_per[nm]["Ia"]["used_ms"] for nm in names]),
             lag2_ms=np.array([lag_per2[nm]["Ia"]["used_ms"] for nm in names]),
             **{f"ref_ia_{nm}": ref_ia[nm] for nm in names},
             **{f"calib_{nm}": np.array(calib[nm]) for nm in names},
             **{f"pulses_{nm}": stim_out[nm]["pulses"] + off["t"][s] for nm in names},
             **{f"pamps_{nm}": stim_out[nm]["amps"] for nm in names})

    # ---- figures ----
    fig, axes = plt.subplots(3, 1, figsize=(11, 9))
    axes[0].plot(np.arange(len(ms)) * CHUNK_MS / 1000, ms, lw=0.6)
    axes[0].axhline(BUDGET_MS, color="r", ls="--", label=f"budget {BUDGET_MS:g} ms")
    axes[0].set_yscale("log"); axes[0].set_xlabel("Time since window start [s]"); axes[0].set_ylabel("ms per chunk")
    axes[0].legend(); axes[0].set_title("A. Compute time per 20 ms chunk: must stay below the chunk length (20 ms); only one part of the total latency", fontsize=9)
    w = slice(s + int(20 * fs_m), s + int(40 * fs_m))
    shift = int(round((fid[names[0]]["lag_ms"] or 0) / 1000 * fs_m))
    axes[1].plot(t_abs[w], off["afferent"][names[0]]["Ia"][w], label="offline (zero-phase)")
    axes[1].plot(t_abs[w], ia[w, 0], label="streaming (causal)")
    axes[1].plot(t_abs[w], np.roll(ia[:, 0], -shift)[w], "k:", lw=1, label=f"streaming shifted earlier by {fid[names[0]]['lag_ms'] or 0:.0f} ms")
    axes[1].set_ylabel(f"{names[0]} Ia [imp/s]"); axes[1].legend(fontsize=8); axes[1].set_xlabel("Time [s]")
    axes[1].set_title("B. Offline (zero-phase) vs streaming (causal) estimate: the gap is a delay of the causal filters, not an error", fontsize=9)
    # bottom panel: what the delay is made of (typical values of the implemented design, same numbers as the latency budget)
    palette = {}
    for ypos_, (path_, parts_) in enumerate(comp.items()):
        left_ = 0.0
        for k_, (a_, b_) in parts_.items():
            palette.setdefault(k_, f"C{len(palette) % 10}")
            axes[2].barh(ypos_, a_, left=left_, edgecolor="w", color=palette[k_], label=k_ if ypos_ == 0 or k_ not in list(comp.values())[0] else None)
            left_ += a_
        axes[2].text(left_ + 3, ypos_, f"{left_:.0f} ms", va="center", fontsize=8)
    axes[2].set_yticks(range(len(comp))); axes[2].set_yticklabels(list(comp.keys()), fontsize=7)
    axes[2].set_xlabel("Expected latency [ms]"); axes[2].legend(fontsize=6, ncol=2, loc="lower right")
    axes[2].set_title("C. Components of the end-to-end delay (expected case, same numbers as the latency budget)", fontsize=9)
    fig.tight_layout()
    save(fig, "step9_streaming.png")

    allc = {**comp, **comp2}
    allt = {**totals, **totals2}
    comp_names = list(dict.fromkeys(k for parts in allc.values() for k in parts))
    color = {k: plt.get_cmap("tab10")(i % 10) for i, k in enumerate(comp_names)}
    fig, ax = plt.subplots(1, 1, figsize=(11, 6.2))
    ypos = {p: i for i, p in enumerate(reversed(list(allc)))}
    done = set()
    for path, parts in allc.items():
        left = 0.0
        for k, (a, b) in parts.items():
            ax.barh(ypos[path], a, left=left, color=color[k], edgecolor="w", label=k if k not in done else None)
            done.add(k)
            if a > 14:
                ax.text(left + a / 2, ypos[path], f"{a:.0f}", ha="center", va="center", fontsize=7, color="w")
            left += a
        ax.plot([allt[path][1]], [ypos[path]], "k|", ms=18)
        ax.text(allt[path][1] + 4, ypos[path], f"expected {allt[path][0]:.0f} ms\nworst case {allt[path][1]:.0f} ms", fontsize=8, va="center")
    ax.axvline(LATENCY_TARGET_MS, color="r", ls="--", lw=1, label=f"assumed target {LATENCY_TARGET_MS:.0f} ms")
    ax.set_yticks(list(ypos.values())); ax.set_yticklabels(list(ypos.keys()), fontsize=8)
    ax.set_xlim(0, max(t[1] for t in allt.values()) * 1.25)
    ax.set_xlabel("Latency [ms]   (bars = expected case; black tick = worst case)")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.12))
    ax.set_title("Latency budget: implemented design and reduced-latency design (software delays measured on the recording)", fontsize=10)
    fig.text(0.01, 0.005,
             "Expected case: average timing - on average the data wait half a chunk and half a burst period; Vicon, Delsys and stimulator at the lower end of their assumed range; compute = mean.\n"
             "Worst case: a whole chunk and a whole burst period wait; upper end of the assumed hardware values; compute = 99th percentile. Estimator / envelope delay: measured (streaming vs offline), mean / largest muscle.\n"
             "Measured on the recording: compute, estimator delay, envelope delay. Assumed: Vicon, Delsys, stimulator. Reduced design: 10 ms chunks, 10 Hz angle, 8 Hz envelope run on the recording; 40 Hz bursts only in the budget.",
             fontsize=6.5, va="bottom")
    save(fig, "step9_latency_budget.png", rect=(0, 0.14, 1, 1))

    # ---- stimulation figure: amplitude mapping, example stimulus, burst vs tonic, cancellation estimate ----
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(11, 14))
    gs = GridSpec(4, 2, figure=fig, height_ratios=[1, 1, 1, 1])
    w5 = slice(s + int(24 * fs_m), s + int(29 * fs_m))                    # 5 s excerpt
    j0 = 0
    lo, hi = calib[names[j0]]
    # A: Ia -> amplitude
    axA = fig.add_subplot(gs[0, 0])
    xs = np.linspace(min(0, lo), max(hi * 1.15, hi + 1), 200)
    axA.plot(xs, STIM["a_min"] + (STIM["a_max"] - STIM["a_min"]) * np.clip((xs - lo) / (hi - lo), 0, 1), "k")
    axA.axvline(lo, color="grey", ls=":"); axA.axvline(hi, color="grey", ls=":")
    axA.text(lo, STIM["a_min"] - 0.06, "5th pct", fontsize=7, ha="center"); axA.text(hi, STIM["a_min"] - 0.06, "95th pct", fontsize=7, ha="center")
    axA.set_ylim(0.35, 1.0); axA.axhline(STIM["a_abs_max"], color="r", ls="--", lw=0.8)
    axA.set_xlabel(f"{names[j0]} Ia estimate [imp/s]"); axA.set_ylabel("Burst amplitude [x MRT]")
    axA.set_title("A. Ia estimate -> amplitude (linear, 0.5-0.9 x MRT; red: hard cap)", fontsize=9)
    # B: time series
    axB = fig.add_subplot(gs[0, 1])
    axB.plot(t_abs[w5], ia[w5, j0], color="C0"); axB.set_ylabel("Ia estimate [imp/s]", color="C0"); axB.set_xlabel("Time [s]")
    axB2 = axB.twinx(); axB2.plot(t_abs[w5], amp[w5, j0], color="C3"); axB2.set_ylabel("Amplitude [x MRT]", color="C3")
    axB.set_title(f"B. {names[j0]}: estimate and resulting amplitude (slew-limited)", fontsize=9)
    # C: example stimulus (burst), 200 ms
    fs_w = 100000.0
    pu, pa_ = stim_out[names[j0]]["pulses"] + t_abs[s], stim_out[names[j0]]["amps"]
    t_start = t_abs[s] + 26.0
    tt = np.arange(0, 0.2, 1 / fs_w)
    sel = (pu >= t_start - 0.01) & (pu < t_start + 0.21)
    yb = stim_waveform(pu[sel] - t_start, pa_[sel], tt, STIM["pulse_width_us"])
    axC = fig.add_subplot(gs[1, :])
    axC.plot(tt * 1000, yb, color="C3", lw=0.9)
    axC.set_xlabel("Time [ms]"); axC.set_ylabel("Pulse amplitude [x MRT]")
    axC.set_title(f"C. Example stimulus ({names[j0]}, 200 ms): bursts of {STIM['pulses_per_burst']} biphasic pulses, one burst every "
                  f"{1000 / STIM['burst_rate_hz']:.0f} ms ({STIM['burst_rate_hz']:.0f} bursts/s)", fontsize=9)
    # D: zoom on one burst
    axD = fig.add_subplot(gs[2, 0])
    if sel.any():
        i0 = np.where(sel)[0][0]
        tz0 = pu[i0] - 0.0005
        tz = np.arange(0, 0.012, 1 / fs_w)
        npl = STIM["pulses_per_burst"]
        yz = stim_waveform(pu[i0:i0 + npl] - tz0, pa_[i0:i0 + npl], tz, STIM["pulse_width_us"])
        axD.plot(tz * 1000, yz, color="C3")
        a0 = pa_[i0]
        axD.annotate("", xy=(0.5 + 1 / STIM["intra_burst_hz"] * 1000, a0 * 1.15), xytext=(0.5, a0 * 1.15), arrowprops=dict(arrowstyle="<->"))
        axD.text(0.5 + 0.5 / STIM["intra_burst_hz"] * 1000, a0 * 1.2, f"{1000 / STIM['intra_burst_hz']:.2f} ms\n= {STIM['intra_burst_hz']:.0f} Hz", ha="center", fontsize=7)
        pw = STIM["pulse_width_us"] / 1000
        axD.annotate("", xy=(0.5 + 2 * pw, -a0 * 1.2), xytext=(0.5, -a0 * 1.2), arrowprops=dict(arrowstyle="<->"))
        axD.text(0.5 + pw, -a0 * 1.55, f"{STIM['pulse_width_us']:.0f} us per phase\n(biphasic)", ha="center", fontsize=7)
        axD.set_ylim(-1.4 * a0 - 0.35, 1.5 * a0 + 0.1)
    axD.set_xlabel("Time [ms]"); axD.set_ylabel("Amplitude [x MRT]")
    axD.set_title("D. One burst enlarged (no carrier)", fontsize=9)
    # E: tonic at the same average rate
    axE = fig.add_subplot(gs[2, 1])
    tonic_t = np.arange(0, 0.2, 1 / (STIM["burst_rate_hz"] * STIM["pulses_per_burst"]))
    amp_mean = float(np.mean(pa_[sel])) if sel.any() else 0.7
    ye = stim_waveform(tonic_t, np.full(len(tonic_t), amp_mean), tt, STIM["pulse_width_us"])
    axE.plot(tt * 1000, ye, color="C0", lw=0.9)
    axE.set_xlabel("Time [ms]"); axE.set_ylabel("Amplitude [x MRT]"); axE.set_ylim(axC.get_ylim())
    axE.set_title("E. Tonic stimulation for comparison: single pulses, 100 Hz", fontsize=9)
    # F: cancelled share vs path length, G: vs rate
    axF = fig.add_subplot(gs[3, 0])
    Ls = np.linspace(0.05, 1.1, 200)
    for v_, ls_ in ((50.0, ":"), (70.0, "-"), (90.0, "--")):
        axF.plot(Ls, 100 * p_block(STIM["burst_rate_hz"], True, Ls, v_), "C1", ls=ls_, label=f"bursts, {v_:g} m/s")
        axF.plot(Ls, 100 * p_block(avg_rate, False, Ls, v_), "C0", ls=ls_, label=f"tonic, {v_:g} m/s")
    axF.axvline(COLLISION["path_m"], color="k", lw=0.8); axF.text(COLLISION["path_m"], 45, " upper arm\n (used)", fontsize=7)
    axF.axvline(COLLISION["lower_limb_path_m"], color="grey", lw=0.8); axF.text(COLLISION["lower_limb_path_m"], 45, "lower limb\n(assumed) ", fontsize=7, ha="right")
    axF.set_xlabel("Path from stimulation site to spinal cord [m]"); axF.set_ylabel("Natural spikes cancelled [%]")
    axF.legend(fontsize=6, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.12)); axF.set_title("F. Estimated cancellation depends on path length", fontsize=9)
    axG = fig.add_subplot(gs[3, 1])
    rates = np.linspace(1, 150, 300)
    axG.plot(rates, 100 * p_block(rates), label="tonic")
    axG.plot(rates, 100 * p_block(rates / STIM["pulses_per_burst"], burst=True), label=f"bursts of {STIM['pulses_per_burst']}")
    axG.plot([avg_rate], [100 * pb_tonic], "o", color="C0"); axG.plot([avg_rate], [100 * pb_burst], "o", color="C1")
    axG.set_xlabel("Average pulses per second"); axG.set_ylabel("Natural spikes cancelled [%]")
    axG.legend(fontsize=8); axG.set_title(f"G. Same average rate: bursts cancel less (path {COLLISION['path_m']:.2f} m, {COLLISION['velocity_ms']:.0f} m/s)", fontsize=9)
    save(fig, "step9_stimulation_protocol.png")

    out = dict(compute_ms=dict(mean=float(ms.mean()), p99=float(np.percentile(ms, 99)), max=float(ms.max()), budget=BUDGET_MS,
                               load_pct=float(100 * ms.mean() / BUDGET_MS), over_budget=int((ms > BUDGET_MS).sum()), n_chunks=len(ms)),
               group_delay_ms=dict(angle_lp=gd_ang, emg_envelope_lp=gd_env),
               measured_delay_ms=dict(implemented=dict(per_muscle=lag_per, mean_and_max=lag_sum, flags=lag_flags),
                                      reduced_design=dict(per_muscle=lag_per2, mean_and_max=lag_sum2, flags=lag_flags2,
                                                          compute_ms=dict(mean=float(ms2.mean()), p99=float(np.percentile(ms2, 99))))),
               latency_budget_ms={p: dict(parts={k: list(v) for k, v in c.items()}, total=list(totals[p])) for p, c in comp.items()},
               cutoff_tradeoff_ms=tradeoff, streaming_vs_offline_Ia=fid, controller_safety=safety,
               stimulation=dict(params=STIM, collision=COLLISION, p_block_burst=pb_burst, p_block_tonic_same_rate=pb_tonic, collision_table=coll_rows,
                                per_muscle={k: {a: b for a, b in v.items() if a not in ("burst_onsets", "pulses", "amps")} for k, v in stim_out.items()}),
               latency_reduced_design_ms={p: list(v) for p, v in totals2.items()},
               latency_reduced_design_parts_ms={p: {k: list(v) for k, v in c.items()} for p, c in comp2.items()},
               latency_assumptions=LATENCY_ASSUMED_MS)
    return out, ms


def verdict(runtime, stream, ms):
    print("\n=== Verdict: could this pipeline be used in a real-time system? ===")
    tot = stream["latency_budget_ms"]
    worst_all = max(v["total"][1] for v in tot.values())
    typ_all = max(v["total"][0] for v in tot.values())
    checks = [
        ("throughput: faster than real time", runtime["realtime_factor"] > 1,
         f"{runtime['realtime_factor']:.0f}x real time ({runtime['s_per_s']:.4f} s per s of data)"),
        ("compute per chunk inside the budget", np.percentile(ms, 99) < BUDGET_MS and ms.max() < BUDGET_MS,
         f"p99 {np.percentile(ms, 99):.2f} ms, max {ms.max():.2f} ms vs {BUDGET_MS:g} ms"),
        (f"end-to-end latency <= {LATENCY_TARGET_MS:.0f} ms (assumed target), slower of the two paths", worst_all <= LATENCY_TARGET_MS,
         f"expected {typ_all:.0f} ms, worst case {worst_all:.0f} ms"),
        ("causal output close to offline output (r >= 0.9)", all(v["r"] >= 0.9 for v in stream["streaming_vs_offline_Ia"].values()),
         ", ".join(f"{k} r = {v['r']:.2f}" for k, v in stream["streaming_vs_offline_Ia"].items())),
    ]
    out = []
    for label, ok, num in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {num}")
        out.append(dict(check=label, passed=bool(ok), value=num))
    print("  Reading: computation is not the limit. Latency is, and it is set by the acquisition systems, the causal filters,")
    print("  the buffering and the stimulator, so the target decides. Ways to reduce it (not implemented):")
    for line in ("faster/lower-order causal filters, or a Kalman or lead filter instead of a 4th-order low-pass",
                 "predict the angle ahead by the known delay (the movement is smooth and repetitive)",
                 "process every frame (10 ms) or every sample instead of 20 ms chunks",
                 "Vicon: stream with the low-latency mode over a wired link, and measure the real latency with the SDK",
                 "Delsys: compensate the fixed analog-output delay, or take the EMG over a digital interface",
                 "keep the EMG term out of the fast path, or use a shorter RMS window (it enters Ia only weakly)",
                 "stimulator: update the amplitude per burst, schedule bursts from the newest estimate, use a real-time command interface"):
        print("   -", line)
    print("  Caveats: desktop CPU only; markers labelled offline; EMG normalisation needs a calibration constant in")
    print("  real time (an MVC trial); the stimulation protocol is a software proposal, not validated.")
    return out


# =====================================================================
# Main
# =====================================================================
def main_steps_5_to_9():
    R = {}
    path = find_c3d()
    d = load_c3d(path)
    print(f"Loaded {path.name}: {d['pts'].shape[2] / d['fs_m']:.1f} s")
    chans = quiet(step3_find_channels, d)
    off = offline_pipeline(d, chans)
    t, angle, fs = off["t"], off["angle"], d["fs_m"]
    win = analysis_window(angle, fs)
    print(f"Analysis window: {t[win[0]]:.1f}-{t[win[1]]:.1f} s; elbow angle shifted by -{off['angle_offset']:.1f} deg "
          f"so that its minimum is 0; EMG normalised to the {NORM_PERCENTILE:g}th percentile of its envelope, "
          f"envelope low-pass {ENV_CUTOFF_HZ:g} Hz")
    R["analysis_window_s"] = [float(t[win[0]]), float(t[win[1]])]
    R["angle_offset_deg"] = off["angle_offset"]
    R["emg"] = dict(norm_percentile=NORM_PERCENTILE, envelope_cutoff_hz=ENV_CUTOFF_HZ, analog_delay_ms=EMG_ANALOG_DELAY_MS)
    R["constants"] = dict(MUSCLES=MUSCLES, GAIN=GAIN, BUDGET_MS=BUDGET_MS)
    omega = step4_angular_velocity(angle, t)

    R["step5"] = step5_check_and_plot(t, angle, off["kin"], omega)
    R["step6"] = step6_report_and_plot(t, off["afferent"], win)

    names = list(MUSCLES)
    emg = {n: np.nan_to_num(off["env100"][spec_muscle(s)]) for n, s in MUSCLES.items()}
    print("\n=== Step 6b: sensitivity to the placeholder constants ===")
    R["step6b"] = step6b_sensitivity(angle, fs, emg, names)
    cycles = detect_cycles(angle, fs, win)
    R["n_cycles_total"] = len(cycles)
    print(f"\nDetected {len(cycles)} movement cycles (angle minimum to minimum)")
    groups, R["movement_types"], lab, feat = classify_cycles(angle, cycles, fs)
    step7_plot_types(t, angle, cycles, lab, feat)
    R["alignment_quality"] = alignment_quality(angle, groups, fs)

    R["step7"] = {}
    print("\n=== Step 7a/7b: event-aligned cycle averages and comparison across muscles, per movement type ===")
    for gname, gcyc in groups.items():
        if len(gcyc) < 2:
            print(f"  {gname}: fewer than 2 cycles, skipped")
            continue
        curves, bounds, n_ph = aligned_curves(angle, off["kin"], emg, off["afferent"], gcyc)
        cyc_s = float(np.mean([(b - a) / fs for a, b in gcyc]))
        print(f"\n  {gname}: {len(gcyc)} cycles aligned on events; phase lengths (% of the cycle): " +
              ", ".join(f"{nm} {n}" for nm, n in zip(PHASE_NAMES, n_ph)))
        r = dict(n=len(gcyc), phase_pct=[int(x) for x in n_ph], cycle_s=cyc_s)
        # cross-cycle spread of the aligned curves: mean SD over the cycle as % of the range of the type's mean curve
        sp = lambda C: float(100 * C.std(0).mean() / np.ptp(C.mean(0)))
        r["cross_cycle_spread_pct"] = dict(angle=sp(curves["angle"]), **{f"{nm}_{k}": sp(curves[nm][k]) for nm in names for k in ("EMG", "Ia", "II")})
        print("    cross-cycle spread of the aligned curves (% of range of the mean curve): " +
              ", ".join(f"{k} {v:.0f}" for k, v in r["cross_cycle_spread_pct"].items()))
        step7a_cycle_averages(gname, curves, bounds, names, len(gcyc))
        r["compare_muscles"] = step7b_compare_muscles(gname, curves, bounds, names)
        r["timing"] = step7c_group_timing(gname, fs, emg, off["afferent"], gcyc, curves, bounds, cyc_s)
        R["step7"][gname] = r
    R["step7"]["ccf_whole_window"] = step7c_ccf_whole_window(fs, angle, emg, off["afferent"], win)
    print("\n  Reading: Ia follows muscle length and velocity, EMG follows activation, so their peaks sit at different phases of the")
    print("  movement. The phase offsets between them are not a transmission delay.")

    R["step8"] = time_pipeline(d, chans)
    R["step9"], ms = streaming_test(d, chans, off)
    R["verdict"] = verdict(R["step8"], R["step9"], ms)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results_steps5to9.json").write_text(json.dumps(R, indent=2, default=float), encoding="utf-8")
    print(f"\nDone. Figures and results_steps5to9.json are in {OUT_DIR}")

def main():
    main_steps_2_to_4()
    main_steps_5_to_9()


if __name__ == "__main__":
    main()
