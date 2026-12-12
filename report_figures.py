"""
Report versions of Figs. 2, 3, 5, 6 and 8 (no titles, panel letters, legends outside the data, nothing cut off).
Uses the functions of afferent_pipeline.py, so the numbers are the same as in results_steps5to9.json.
Run:  python report_figures.py path/to/recording.c3d   (writes output/report_fig2.png ... report_fig8.png)
"""
import contextlib
import io
import os

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    import afferent_pipeline as P

W = 13.0                    # figure width [in]; the report scales it to the text width
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 13,
                     "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})
OUT = P.OUT_DIR


def letter(ax, k):
    ax.text(0.008, 0.97, f"({'abcdefgh'[k]})", transform=ax.transAxes, va="top", ha="left",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))


def save(fig, name):
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print("wrote", name)


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        d = P.load_c3d(P.find_c3d())
        chans = P.step3_find_channels(d)
        off = P.offline_pipeline(d, chans)
        fs, t, angle = d["fs_m"], off["t"], off["angle"]
        win = P.analysis_window(angle, fs)
        cycles = P.detect_cycles(angle, fs, win)
        groups, _, lab, feat = P.classify_cycles(angle, cycles, fs)
        plt.close("all")
    s, e = win
    sl = slice(s, e + 1)
    t0, t1 = t[s], t[e]
    names = list(P.MUSCLES)
    emg = {n: np.nan_to_num(off["env100"][P.spec_muscle(sp)]) for n, sp in P.MUSCLES.items()}
    colors = {"Biceps": "C0", "Triceps": "C1"}

    # ---------- Fig. 2: EMG processing ----------
    emg_all = off["emg_all"]
    t_e = np.arange(len(next(iter(emg_all.values()))["raw"])) / d["fs_e"]
    fig, axes = plt.subplots(len(emg_all), 3, figsize=(W, 8.8), sharex=True)
    for r, (m, sg) in enumerate(emg_all.items()):
        axes[r, 0].plot(t_e, sg["raw"], lw=0.2, rasterized=True)
        axes[r, 1].plot(t_e, sg["band"], lw=0.2, rasterized=True)
        axes[r, 2].plot(t_e, sg["norm"], lw=0.8, color="C2")
        axes[r, 2].axhline(1, color="0.4", ls="--", lw=0.7)
        axes[r, 2].set_ylim(0, 1.05 * float(np.max(sg["norm"])))          # full range, nothing cut off
        axes[r, 0].set_ylabel(f"{m}\n[V]")
        for c in range(3):
            axes[r, c].axvspan(t0, t1, color="0.85", alpha=0.35, lw=0)
    for ax, ttl in zip(axes[0], ("Raw", "Band-passed 20–450 Hz", "Normalised envelope (95th percentile = 1)")):
        ax.set_title(ttl, fontsize=13)
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    fig.tight_layout()
    save(fig, "report_fig2.png")

    # ---------- Fig. 3: angle, velocity, envelopes (analysis window) ----------
    omega = P.step4_angular_velocity(angle, t)
    fig, axes = plt.subplots(4, 1, figsize=(W, 10.4), sharex=True)
    axes[0].plot(t[sl], angle[sl], "k"); axes[0].set_ylabel("Elbow flexion [deg]")
    axes[1].plot(t[sl], omega[sl], color="C3", lw=0.9); axes[1].axhline(0, color="0.5", lw=0.6)
    axes[1].set_ylabel("Angular velocity\n[deg/s]")
    for k, m in enumerate(names):
        ax = axes[2 + k]
        ax.plot(t[sl], emg[m][sl], color=colors[m], lw=0.9, label=f"{m} EMG envelope")
        ax.axhline(1, color="0.4", ls="--", lw=0.7)
        ax.set_ylim(0, 1.05 * float(np.max(emg[m][sl])))
        ax.set_ylabel(f"{m} EMG\n(95th pct = 1)")
        axr = ax.twinx(); axr.grid(False)
        axr.plot(t[sl], angle[sl], color="0.6", lw=0.8)
        axr.set_ylabel("Angle [deg]", color="0.45"); axr.tick_params(axis="y", colors="0.45")
    axes[-1].set_xlabel("Time [s]"); axes[-1].set_xlim(t0, t1)
    for k, ax in enumerate(axes):
        letter(ax, k)
    fig.tight_layout()
    save(fig, "report_fig3.png")

    # ---------- Fig. 5: Ia and II ----------
    fig, axes = plt.subplots(2, 1, figsize=(W, 7.8), sharex=True)
    for m in names:
        for k, f in enumerate(("Ia", "II")):
            axes[k].plot(t[sl], off["afferent"][m][f][sl], lw=0.9, color=colors[m], label=m)
    axes[0].set_ylabel("Ia [imp/s]"); axes[1].set_ylabel("II [imp/s]"); axes[1].set_xlabel("Time [s]")
    axes[1].set_xlim(t0, t1)
    for k, ax in enumerate(axes):
        letter(ax, k); ax.set_ylim(bottom=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "report_fig5.png")

    # ---------- Fig. 6: movement types ----------
    fig, axes = plt.subplots(1, 2, figsize=(W, 5.2))
    for (a, b), lb in zip(cycles, lab):
        axes[0].plot((np.arange(a, b + 1) - a) / fs, angle[a:b + 1], color=f"C{lb}", lw=1.2)
    axes[0].set_xlabel("Time since cycle start [s]"); axes[0].set_ylabel("Elbow flexion [deg]")
    for lb in (0, 1):
        axes[1].scatter(feat[lab == lb, 0], feat[lab == lb, 1], color=f"C{lb}", s=45, label=f"Type {lb + 1}")
    axes[1].set_xlabel("Peak flexion angle [deg]"); axes[1].set_ylabel("Peak angular velocity [deg/s]")
    axes[1].legend(loc="upper right")
    for k, ax in enumerate(axes):
        letter(ax, k)
    fig.tight_layout()
    save(fig, "report_fig6.png")

    # ---------- Fig. 8: cross-correlation over the window ----------
    fig, axes = plt.subplots(1, 2, figsize=(W, 4.8))
    for col, m in enumerate(names):
        em = emg[m][sl]
        for k, (lb, sg) in enumerate({"Ia vs EMG": off["afferent"][m]["Ia"][sl], "II vs EMG": off["afferent"][m]["II"][sl],
                                      "elbow angle vs EMG": angle[sl]}.items()):
            lag, r = P.ccf(sg, em, fs, P.CCF_MAX_LAG_S)
            axes[col].plot(lag, r, color=f"C{k}", label=lb)
        axes[col].axvline(0, color="0.5", lw=0.6)
        axes[col].set_xlabel("Lag of signal relative to EMG [ms] (positive = later)")
        axes[col].set_ylabel(f"{m}: cross-correlation r")
        letter(axes[col], col)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "report_fig8.png")

    streaming_figures()


def streaming_figures():
    """Causal vs offline Ia (the measured processing delay) and the stimulation protocol (not a 1:1 copy).
    Needs output/streaming_signals.npz, written by afferent_pipeline.py."""
    z = np.load(OUT / "streaming_signals.npz")
    t, s = z["t"], int(z["s"])
    names = [str(n) for n in z["names"]]
    j = names.index("Biceps")
    lag, lag2 = float(z["lag_ms"][j]), float(z["lag2_ms"][j])
    ref = z["ref_ia_Biceps"]
    sh = lambda x, ms: np.r_[x[int(round(ms / 10)):], np.full(int(round(ms / 10)), np.nan)]   # shift earlier, 10 ms frames

    # ---------- causal vs offline ----------
    w = slice(s + int(23 * 100), s + int(31 * 100))
    fig, axes = plt.subplots(2, 1, figsize=(W, 7.2), sharex=True)
    for ax, ia, lg, lab in ((axes[0], z["ia_stream"][:, j], lag, "implemented design (6 Hz angle, 3 Hz envelope, 20 ms updates)"),
                            (axes[1], z["ia_reduced"][:, j], lag2, "reduced design (10 Hz angle, 8 Hz envelope, 10 ms updates)")):
        ax.plot(t[w], ref[w], color="k", lw=1.6, label="offline, zero-phase")
        ax.plot(t[w], ia[w], color="C1", lw=1.3, label="causal (streaming)")
        ax.plot(t[w], sh(ia, lg)[w], color="C1", lw=1.0, ls=":", label="causal, shifted earlier by the measured delay")
        ax.set_ylabel("Biceps Ia [imp/s]")
        top = float(np.nanmax(np.r_[ref[w], ia[w]]))
        ax.set_ylim(0, top * 1.3)
        ax.text(0.045, 0.95, f"{lab}; measured delay {lg:.0f} ms", transform=ax.transAxes, ha="left", va="top", fontsize=12)
    axes[1].set_xlabel("Time [s]"); axes[1].set_xlim(t[w][0], t[w][-1])
    for k, ax in enumerate(axes):
        letter(ax, k)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "report_fig_causal.png")

    # ---------- stimulation: estimate -> amplitude, 1:1 copy vs proposed bursts ----------
    amp = z["amp"][:, j]
    ia = z["ia_stream"][:, j]
    w5 = slice(s + int(24 * 100), s + int(29 * 100))
    t0 = t[s] + 26.0                                    # 1 s excerpt for the pulse trains
    fig = plt.figure(figsize=(W, 8.4))
    gsp = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], width_ratios=[2.2, 1.0])
    axA = fig.add_subplot(gsp[0, :])
    axA.plot(t[w5], ia[w5], color="C0", lw=1.3)
    axA.set_ylabel("Biceps Ia estimate\n[imp/s]", color="C0"); axA.tick_params(axis="y", colors="C0")
    axA2 = axA.twinx(); axA2.grid(False)
    axA2.plot(t[w5], amp[w5], color="C3", lw=1.3)
    axA2.set_ylabel("Burst amplitude\n[× MRT]", color="C3"); axA2.tick_params(axis="y", colors="C3")
    axA2.set_ylim(0.45, 0.95)
    axA.axvspan(t0, t0 + 1, color="0.85", alpha=0.5, lw=0)
    axA.set_xlabel("Time [s]"); axA.set_xlim(t[w5][0], t[w5][-1])
    # (b) the stimulus in the grey 1 s excerpt: bursts at a fixed 20 bursts/s, height = amplitude from the estimate
    pu, pa = z["pulses_Biceps"], z["pamps_Biceps"]
    sel = (pu >= t0) & (pu < t0 + 1)
    axB = fig.add_subplot(gsp[1, 0])
    axB.vlines((pu[sel] - t0) * 1000, 0, pa[sel], color="C3", lw=1.0)
    axB.set_ylim(0, 1.0); axB.set_ylabel("Pulse amplitude [× MRT]")
    axB.set_xlabel("Time within the grey 1 s excerpt [ms]"); axB.set_xlim(0, 1000)
    axB.text(0.99, 0.97, "one burst every 50 ms, timing fixed", transform=axB.transAxes, ha="right", va="top", fontsize=12)
    # (c) one burst enlarged: 5 biphasic pulses at 600 Hz
    i0 = int(np.where(sel)[0][0])
    tz = np.arange(0, 0.009, 1e-5)
    yz = P.stim_waveform(pu[i0:i0 + 5] - pu[i0] + 0.0005, pa[i0:i0 + 5], tz, P.STIM["pulse_width_us"])
    axC = fig.add_subplot(gsp[1, 1])
    axC.plot(tz * 1000, yz, color="C3", lw=1.2)
    axC.axhline(0, color="0.5", lw=0.6)
    axC.set_ylim(-1.0, 1.0); axC.set_xlabel("Time [ms]"); axC.set_ylabel("Amplitude [× MRT]")
    axC.text(0.97, 0.97, "5 pulses, 600 Hz", transform=axC.transAxes, ha="right", va="top", fontsize=12)
    for k, ax in enumerate((axA, axB, axC)):
        letter(ax, k)
    fig.tight_layout()
    save(fig, "report_fig_stim.png")


if __name__ == "__main__":
    main()
