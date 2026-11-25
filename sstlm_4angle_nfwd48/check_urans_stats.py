import os
import numpy as np
from plot_urans_time_history import load_urans_history, URANS_CASES

CHORD = 0.15
U_INF = 15.0


def dominant_freq_hz(t: np.ndarray, y: np.ndarray):
    """Fast dominant frequency via uniform linear interpolation + rfft."""
    sig = y - np.mean(y)
    if np.std(sig) < 1e-12 or len(t) < 16:
        return 0.0, 0.0

    duration = float(t[-1] - t[0])
    if duration <= 0.0:
        return 0.0, 0.0

    fs = 2000.0
    n_uni = max(64, int(np.round(duration * fs)) + 1)
    t_uni = np.linspace(t[0], t[-1], n_uni)
    dt_uni = (t_uni[-1] - t_uni[0]) / (n_uni - 1)

    sig_uni = np.interp(t_uni, t, sig)
    window = np.hanning(n_uni)
    fft_freqs = np.fft.rfftfreq(n_uni, d=dt_uni)
    fft_power = np.abs(np.fft.rfft(sig_uni * window)) ** 2

    f_min = 1.0 / duration
    f_max = 500.0
    mask = (fft_freqs >= f_min) & (fft_freqs <= f_max)
    if not np.any(mask):
        return 0.0, 0.0

    freqs_sub = fft_freqs[mask]
    power_sub = fft_power[mask]
    best_f = float(freqs_sub[int(np.argmax(power_sub))])
    strouhal = best_f * CHORD / U_INF
    return best_f, strouhal


def main():
    root = os.getcwd()
    for item in URANS_CASES:
        case_name = item["case"]
        alpha = item["alpha"]
        case_dir = os.path.join(root, case_name)
        hist = load_urans_history(case_dir, alpha)
        if hist is None:
            print(f"[SKIP] {case_name}")
            continue

        t, cl, cd = hist["t"], hist["cl"], hist["cd"]
        # Use 0.05s cutoff when run exceeds 0.08s; otherwise second half of available run
        cutoff = 0.05 if t[-1] >= 0.08 else 0.5 * float(t[-1])
        mask = t >= cutoff
        ts, cls, cds = t[mask], cl[mask], cd[mask]

        f_cl, st_cl = dominant_freq_hz(ts, cls)
        f_cd, st_cd = dominant_freq_hz(ts, cds)

        print(f"=== {case_name} (alpha={alpha:.0f} deg, window=[{ts[0]:.4f}s, {ts[-1]:.4f}s], n={len(ts)}) ===")
        print(
            f"  Cl : mean={np.mean(cls):+.5f}, std={np.std(cls):.5f}, "
            f"p2p={np.ptp(cls):.5f} | dom_f={f_cl:.2f} Hz (St={st_cl:.4f})"
        )
        print(
            f"  Cd : mean={np.mean(cds):+.5f}, std={np.std(cds):.5f}, "
            f"p2p={np.ptp(cds):.5f} | dom_f={f_cd:.2f} Hz (St={st_cd:.4f})"
        )


if __name__ == "__main__":
    main()
