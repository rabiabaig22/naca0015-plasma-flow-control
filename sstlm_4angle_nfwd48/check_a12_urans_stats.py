import os
import numpy as np
from plot_urans_time_history import load_urans_history

CHORD = 0.15
U_INF = 15.0
CASE_DIR = os.path.join(os.getcwd(), "sstlm_a12_urans")
ALPHA = 12.0
TRANSIENT_CUTOFF = 0.05  # ~5 flow-through times (c / U_inf = 0.01s)


def dominant_freq_hz(t: np.ndarray, y: np.ndarray):
    """Fast dominant frequency via uniform linear interpolation + rfft."""
    sig = y - np.mean(y)
    if np.std(sig) < 1e-12 or len(t) < 16:
        return 0.0, 0.0

    duration = float(t[-1] - t[0])
    if duration <= 0.0:
        return 0.0, 0.0

    # Uniform grid at 2000 Hz (0.0005s spacing -> 801 points over 0.40s, Nyquist = 1000 Hz)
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


def summarize_slice(label: str, t: np.ndarray, cl: np.ndarray, cd: np.ndarray):
    f_cl, st_cl = dominant_freq_hz(t, cl)
    f_cd, st_cd = dominant_freq_hz(t, cd)
    print(f"--- {label} (t=[{t[0]:.4f}s, {t[-1]:.4f}s], n={len(t)}) ---")
    print(f"  Cl : mean={np.mean(cl):+.5f}, std={np.std(cl):.5f} | dom_f={f_cl:.2f} Hz (St={st_cl:.4f})")
    print(f"  Cd : mean={np.mean(cd):+.5f}, std={np.std(cd):.5f} | dom_f={f_cd:.2f} Hz (St={st_cd:.4f})")


def main():
    hist = load_urans_history(CASE_DIR, ALPHA)
    if hist is None:
        print("Could not load sstlm_a12_urans history.")
        return

    t, cl, cd = hist["t"], hist["cl"], hist["cd"]
    summarize_slice("Full history", t, cl, cd)

    post = t >= TRANSIENT_CUTOFF
    if np.any(post):
        summarize_slice(f"Post-transient (t >= {TRANSIENT_CUTOFF:.2f}s)", t[post], cl[post], cd[post])


if __name__ == "__main__":
    main()
