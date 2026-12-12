"""
Calibration of the afferent estimates to the human firing range (separate analysis).

The gains in afferent_pipeline.py (GAIN) are placeholders and stay unchanged. This script scales the
Ia and II estimates the way Formento et al. (2018) scaled their spindle model for humans: one factor per fibre
type, chosen so that the rates "rarely exceed" 30 imp/s, the range reported for human spindle afferents during
slow movements. Here "rarely" = the 95th percentile over both muscles in the analysis window is 30 imp/s.

It also checks which results of the report depend on the absolute scale and which do not.
Run:  python human_range_calibration.py path/to/recording.c3d   (writes output/calibration_human_range.png and .json)
"""
import contextlib
import io
import json
import os

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

with contextlib.redirect_stdout(io.StringIO()):
    import afferent_pipeline as P

HUMAN_MAX_IPS = 30.0     # "rarely exceeding 30 imp/s" (human microneurography, as cited by Formento et al. 2018)
PCT = 95.0               # "rarely" = 95th percentile
SPINDLE_CAP_IPS = 50.0   # cap Formento et al. used in their human model during gait (for reference only)


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        d = P.load_c3d(P.find_c3d())
        chans = P.step3_find_channels(d)
        off = P.offline_pipeline(d, chans)
        angle, fs = off["angle"], d["fs_m"]
        win = P.analysis_window(angle, fs)
        cycles = P.detect_cycles(angle, fs, win)
        groups, *_ = P.classify_cycles(angle, cycles, fs)
        plt.close("all")
    s, e = win
    sl = slice(s, e + 1)
    names = list(P.MUSCLES)
    aff = off["afferent"]

    # one scale factor per fibre type, common to both muscles (as in Formento et al.)
    k = {f: HUMAN_MAX_IPS / np.percentile(np.concatenate([aff[m][f][sl] for m in names]), PCT) for f in ("Ia", "II")}
    scaled_gain = {g: v * (k["Ia"] if g.startswith("ia_") and g != "ia_vel_exp" else k["II"] if g.startswith("ii_") else 1.0)
                   for g, v in P.GAIN.items()}

    res = dict(criterion=f"{PCT:g}th percentile over both muscles = {HUMAN_MAX_IPS:g} imp/s", scale=k,
               gains_placeholder=P.GAIN, gains_scaled=scaled_gain, per_muscle={}, invariance={})
    print(f"Scale factors (so that the {PCT:g}th percentile is {HUMAN_MAX_IPS:g} imp/s): Ia x{k['Ia']:.3f}, II x{k['II']:.3f}\n")
    print(f"{'':16}{'placeholder gains':>40}{'scaled to human range':>40}")
    print(f"{'':16}{'min  mean   max  >30%':>40}{'min  mean   max  >30%':>40}")
    for m in names:
        res["per_muscle"][m] = {}
        for f in ("Ia", "II"):
            a = aff[m][f][sl]
            b = a * k[f]
            st = lambda x: dict(min=float(x.min()), mean=float(x.mean()), max=float(x.max()),
                                pct_above_30=float(100 * np.mean(x > HUMAN_MAX_IPS)))
            res["per_muscle"][m][f] = dict(placeholder=st(a), scaled=st(b))
            fa, fb = st(a), st(b)
            print(f"{m + ' ' + f:16}{fa['min']:>17.1f}{fa['mean']:6.1f}{fa['max']:6.1f}{fa['pct_above_30']:6.1f}"
                  f"{fb['min']:>23.1f}{fb['mean']:6.1f}{fb['max']:6.1f}{fb['pct_above_30']:6.1f}")

    # ---- which results depend on the absolute scale? ----
    inv = res["invariance"]
    # per-cycle biceps vs triceps Wilcoxon test (report, Table II text)
    for g, gc in groups.items():
        for f in ("Ia", "II"):
            mb = [aff["Biceps"][f][a:b + 1].mean() for a, b in gc]
            mt = [aff["Triceps"][f][a:b + 1].mean() for a, b in gc]
            p0 = wilcoxon(mb, mt).pvalue
            p1 = wilcoxon(np.array(mb) * k[f], np.array(mt) * k[f]).pvalue
            inv[f"Wilcoxon p, {g}, {f}"] = [float(p0), float(p1)]
    # correlation and timing with EMG (cross-correlation is scale-free)
    for m in names:
        em = np.nan_to_num(off["env100"][P.spec_muscle(P.MUSCLES[m])])[sl]
        a = aff[m]["Ia"][sl]
        inv[f"CCF lag Ia vs EMG, {m} [ms]"] = [P.ccf_summary(a, em, fs)["lag_ms"], P.ccf_summary(a * k["Ia"], em, fs)["lag_ms"]]
    # controller: amplitude mapping uses the 5th-95th percentile of each muscle's own estimate
    for m in names:
        a = aff[m]["Ia"][sl]
        amp = lambda x: 0.5 + 0.4 * np.clip((x - np.percentile(x, 5)) / (np.percentile(x, 95) - np.percentile(x, 5)), 0, 1)
        inv[f"max amplitude difference, {m} [x MRT]"] = float(np.max(np.abs(amp(a) - amp(a * k["Ia"]))))
    print("\nResults before / after scaling (identical = independent of the absolute scale):")
    for key, v in inv.items():
        print(f"  {key:42} {v}")

    # ---- figure ----
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 11})
    t = off["t"]
    w = slice(s + int(20 * fs), s + int(45 * fs))
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True)
    for col, m in enumerate(names):
        for row, f in enumerate(("Ia", "II")):
            ax = axes[row, col]
            ax.plot(t[w], aff[m][f][w], color="0.6", lw=1, label="placeholder gains")
            ax.plot(t[w], aff[m][f][w] * k[f], color="C0", lw=1.3, label="scaled to the human range")
            ax.axhline(HUMAN_MAX_IPS, color="C3", ls="--", lw=0.9, label="30 imp/s")
            ax.set_ylabel(f"{f} [imp/s]")
            ax.set_title(f"({'abcd'[row * 2 + col]}) {m} {f}, scale x{k[f]:.2f}", loc="left", fontsize=11)
            ax.grid(color="0.92")
            if row == 1:
                ax.set_xlabel("Time [s]")
    axes[0, 0].legend(fontsize=9, loc="upper right", frameon=False)
    fig.tight_layout()
    P.OUT_DIR.mkdir(exist_ok=True)
    fig.savefig(P.OUT_DIR / "calibration_human_range.png", dpi=200)
    (P.OUT_DIR / "calibration_human_range.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(f"\nWrote {P.OUT_DIR / 'calibration_human_range.png'} and calibration_human_range.json")


if __name__ == "__main__":
    main()
