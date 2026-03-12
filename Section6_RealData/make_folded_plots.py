#!/usr/bin/env python3
"""
Make publication-style folded dynamic spectrum + profile figures
for a flatfielded and an original TAB FITS file.

Outputs: <basename>_folded_profile.png in plots_output/
"""

from pathlib import Path
import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from astropy.io import fits

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from common.real_data_paths import ff_fits_path, og_fits_path

# --- Constants ---
TSUB         = 60.0        # seconds per sub-integration in folded cube
NBIN_MIN     = 64          # minimum number of phase bins
ON_HALFWIDTH = 2           # +/- bins around peak for "on" window
Z_CHAN       = 6.0         # robust channel outlier threshold (MAD-z)
Z_IMP        = 7.0         # robust impulsive threshold (per-time)
POST_MAD_Z   = 7.7         # post-fold per-channel RMS pruning

# --- Configuration ---
# Default to packaged reduced files, falling back to the local project area.
FF_FILE = ff_fits_path("L600877_SAP001_B027_ff.fits")
OG_FILE = og_fits_path("L600877_SAP001_B027.fits")
DM      = 45.185         # pc cm^-3 (refined value matching old run)
PERIOD  = 23.533755      # s (precise ephemeris value)
OUT_DIR = Path("plots_output")

# --- Functions from folded_profile.py ---

def read_fits_oriented(path):
    """Return (time,chan) float32 array and header."""
    with fits.open(path, memmap=False) as hdul:
        hdr = hdul[0].header
        raw = hdul[0].data.astype(np.float32)
    # ensure (time, chan)
    data = raw if raw.shape[0] > raw.shape[1] else raw.T
    return data, hdr

def axes_from_header(data, hdr):
    """Return time axis (s), freq axis (MHz), and dt (s)."""
    nsamp, nchan = data.shape
    dt = float(hdr.get("CDELT1", 0.0))
    t0 = float(hdr.get("CRVAL1", 0.0))
    t  = t0 + np.arange(nsamp, dtype=float) * dt

    f0   = float(hdr.get("CRVAL2"))
    df   = float(hdr.get("CDELT2"))
    unit = str(hdr.get("CUNIT2", "MHz")).lower()
    # normalize to MHz if necessary
    if "hz" in unit and "mhz" not in unit:
        if f0 > 1e6:  f0 /= 1e6; df /= 1e6
        elif f0 > 1e3: f0 /= 1e3; df /= 1e3
    if f0 > 1e4:  # still looks like kHz
        f0 /= 1e3; df /= 1e3

    f = f0 + np.arange(nchan, dtype=float) * df
    return t, f, dt

def mad(a, axis=None):
    m = np.nanmedian(a, axis=axis)
    return np.nanmedian(np.abs(a - np.expand_dims(m, axis)), axis=axis)

def prefold_rfi_mask(I, z_chan=Z_CHAN, z_imp=Z_IMP):
    """
    Boolean mask (True=bad) for shape (time,chan):
      (1) flag channel outliers via time-median & MAD
      (2) flag impulsive samples per time slice (robust z across freq)
    """
    nsamp, nchan = I.shape
    mask = np.zeros_like(I, dtype=bool)

    # channel outliers
    ch_med = np.nanmedian(I, axis=0)
    ch_mad = mad(I, axis=0) + 1e-12
    ch_rz  = np.abs((ch_med - np.nanmedian(ch_med)) / (np.nanmedian(ch_mad)))
    bad_ch = ch_rz > z_chan
    if np.any(bad_ch):
        mask[:, bad_ch] = True

    # impulsive bursts (per time)
    It = I - np.nanmedian(I, axis=1, keepdims=True)
    t_mad = mad(It, axis=1) + 1e-12
    rz_imp = np.abs(It) / t_mad[:, None]
    mask |= (rz_imp > z_imp)
    return mask

def fold_with_mask(tsamp, freq_MHz, I, mask, period, dm_pc_cm3,
                   tsub=TSUB, nbin_min=NBIN_MIN):
    """
    Fast dedisperse+fold to (nsub, nchan, nbin) using integer-bin phase mapping.
    """
    nsamp, nchan = I.shape
    t = np.arange(nsamp, dtype=float) * tsamp

    # only full subintegrations
    tmax = t[-1] + tsamp
    nsub = int(np.floor(tmax / tsub))
    nmax = int(nsub * tsub / tsamp)

    # choose nbin as power of two just below P/dt, but >= nbin_min
    fbin = period / tsamp
    nbin = int(2 ** np.floor(np.log2(max(fbin, nbin_min))))
    nbin = max(nbin, nbin_min)

    # grids
    fm, tm = np.meshgrid(freq_MHz, t[:nmax], indexing="xy")
    ichan, _ = np.meshgrid(np.arange(nchan), t[:nmax], indexing="xy")

    # flatten
    ichan = ichan.ravel()
    tm    = tm.ravel()
    fm    = fm.ravel()
    z     = I[:nmax].ravel()
    bad   = mask[:nmax].ravel()

    # calculate dispersion
    fmax = np.max(freq_MHz)
    tdm  = (fm**(-2) - fmax**(-2)) * dm_pc_cm3 / 2.41e-4

    phase = np.mod((tm - tdm) / period, 1.0)
    ibin  = (nbin * phase).astype(int) % nbin
    isub  = (tm / tsub).astype(int)

    good = ~bad
    data_sum   = np.zeros((nsub, nchan, nbin), dtype=float)
    data_count = np.zeros((nsub, nchan, nbin), dtype=float)
    np.add.at(data_sum,   (isub[good], ichan[good], ibin[good]), z[good])
    np.add.at(data_count, (isub[good], ichan[good], ibin[good]), 1.0)
    zfold = data_sum / np.where(data_count == 0, 1.0, data_count)
    return zfold

def choose_on_off_bins(profile, halfwidth=ON_HALFWIDTH):
    nb = profile.size
    kmax = int(np.nanargmax(profile)) if np.isfinite(profile).any() else nb // 2
    on  = np.mod(np.arange(kmax - halfwidth, kmax + halfwidth + 1), nb)
    off = np.setdiff1d(np.arange(nb), on, assume_unique=False)
    return on, off

def profile_sn(prof, on_idx, off_idx):
    off_vals = np.asarray(prof[off_idx], float)
    on_vals  = np.asarray(prof[on_idx], float)
    if (off_vals.size < 5) or (not np.isfinite(off_vals).any()):
        return np.nan
    off_mean = np.nanmean(off_vals)
    off_std  = np.nanstd(off_vals, ddof=1)
    if not np.isfinite(off_std) or off_std == 0:
        return np.nan
    on_mean  = np.nanmean(on_vals)
    return (on_mean - off_mean) / off_std

def detrend_iterative_offpulse(zchan_phase, off_idx, n_iter=2):
    """
    Light-weight baseline flattening using off-pulse medians.
    Operates only on off-pulse to avoid biasing the on-pulse region.
    """
    Z = zchan_phase.copy()
    for _ in range(n_iter):
        ch_base = np.nanmedian(Z[:, off_idx], axis=1, keepdims=True)
        Z -= ch_base
        ph_base = np.nanmedian(Z[:, off_idx], axis=0, keepdims=False)
        Z[:, off_idx] -= ph_base
    return Z

def set_pub_style():
    mpl.rcParams.update({
        "text.usetex": False,
        "mathtext.fontset": "cm",
        "font.family": "serif",
        "font.serif": ["Computer Modern", "CMU Serif", "DejaVu Serif"],
        "figure.dpi": 180, "savefig.dpi": 300,
        "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
        "xtick.labelsize": 11, "ytick.labelsize": 11,
        "axes.linewidth": 1.1, "lines.linewidth": 1.6,
        "xtick.direction": "out", "ytick.direction": "out",
        "image.interpolation": "none",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })

def tidy(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax

def make_figure(fname, DM, PERIOD, outdir=None):
    """
    End-to-end: read FITS, mask, fold, prune channels, detrend, S/N, and plot.
    Returns S/N and number of good channels.
    """
    print(f"[PROCESS] Processing {fname}...")
    I, hdr       = read_fits_oriented(fname)
    t, freqs, dt = axes_from_header(I, hdr)

    # RFI mask before folding
    mask_prefold = prefold_rfi_mask(I, Z_CHAN, Z_IMP)

    # Fold to (nsub, nchan, nbin) and average over subintegrations
    zfold = fold_with_mask(dt, freqs, I, mask_prefold, PERIOD, DM, TSUB, NBIN_MIN)
    zprof = np.nanmean(zfold, axis=0)  # (nchan, nbin)

    # On/off windows from initial profile
    prof0 = np.nanmean(zprof, axis=0)
    on_bins, off_bins = choose_on_off_bins(prof0, ON_HALFWIDTH)

    # Post-fold channel pruning by off-pulse RMS
    off_rms = np.nanstd(zprof[:, off_bins], axis=1)
    med = np.nanmedian(off_rms); madv = np.nanmedian(np.abs(off_rms - med)) + 1e-12
    thr = med + POST_MAD_Z * madv
    good_ch = off_rms < thr

    zprof_clean = zprof.copy()
    zprof_clean[~good_ch, :] = np.nan

    # Flatten baseline
    zprof_detr = detrend_iterative_offpulse(zprof_clean, off_bins, n_iter=2)

    # Final profile + S/N
    prof = np.nanmean(zprof_detr, axis=0)
    sn   = profile_sn(prof, on_bins, off_bins)

    # Color scaling
    finite_vals = zprof_detr[np.isfinite(zprof_detr)]
    if finite_vals.size >= 10:
        vmin, vmax = np.nanpercentile(finite_vals, (5, 99))
    else:
        vmin, vmax = -1.0, 1.0

    # Masked array so NaNs are rendered softly
    Z = np.ma.masked_invalid(zprof_detr)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("0.85")  # soft grey for masked channels

    # Figure
    set_pub_style()
    fig = plt.figure(figsize=(10.4, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 4], width_ratios=[20, 1],
                          hspace=0.01, wspace=0.01)

    # Top: profile (with full box, no tidy)
    axp = fig.add_subplot(gs[0, 0])
    phase = np.linspace(0, 1, prof.size, endpoint=False)
    axp.plot(phase, prof)
    axp.set_xlim(0, 1)
    axp.set_xticks([])
    axp.set_ylabel("Profile")
    axp.ticklabel_format(axis="y", useMathText=True)
    # Keep all spines for profile plot (don't call tidy)

    title = (
        f"{Path(fname).name}  |  "
        f"DM={DM:.3f} " + r"$\mathrm{pc\ cm^{-3}}$" + ",  "
        f"P={PERIOD:.6f} " + r"$\mathrm{s}$" + f"  |  S/N={sn:.2f}"
    )
    axp.set_title(title, pad=4)

    # Bottom-left: dynspec
    axd = fig.add_subplot(gs[1, 0], sharex=axp)
    im = axd.imshow(
        Z, origin="lower", aspect="auto",
        extent=[0, 1, freqs.min(), freqs.max()],
        cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True
    )
    axd.set_xlabel("Pulse phase")
    axd.set_ylabel("Frequency (MHz)")
    tidy(axd)

    # Colorbar
    cax = fig.add_subplot(gs[1, 1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Intensity")
    cb.ax.tick_params(length=3, width=0.9, direction="out")

    # Save
    outdir = Path(outdir) if outdir else Path.cwd()
    outdir.mkdir(parents=True, exist_ok=True)
    stem = Path(fname).with_suffix("").name + "_folded_profile"
    png = outdir / f"{stem}.png"
    fig.savefig(png, dpi=300)
    plt.close(fig)
    print(f"[PLOT] Saved {png}")

    return sn, int(np.sum(good_ch)), good_ch.size, float(np.mean(mask_prefold))

def main():
    print("[INFO] Starting folded profile generation...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Check if files exist
    if not FF_FILE.exists():
        print(f"[ERROR] Flatfielded file not found: {FF_FILE}")
        return
    if not OG_FILE.exists():
        print(f"[ERROR] Original file not found: {OG_FILE}")
        return

    print("\n[Flatfielded]")
    sn_f, good_f, nchan_f, prefold_frac_f = make_figure(FF_FILE, DM, PERIOD, OUT_DIR)
    print(f"  S/N                : {sn_f:.2f}")
    print(f"  Good channels      : {good_f}/{nchan_f} ({100.0*good_f/nchan_f:.2f}%)")
    print(f"  Prefold masked frac: {prefold_frac_f:.3f}")

    print("\n[Original]")
    sn_o, good_o, nchan_o, prefold_frac_o = make_figure(OG_FILE, DM, PERIOD, OUT_DIR)
    print(f"  S/N                : {sn_o:.2f}")
    print(f"  Good channels      : {good_o}/{nchan_o} ({100.0*good_o/nchan_o:.2f}%)")
    print(f"  Prefold masked frac: {prefold_frac_o:.3f}")

    # Quick delta summary
    dg = good_f - good_o
    print("\n[Summary]")
    print(f"  Δ good channels (FF - OG): {dg}  ({(100.0*dg/nchan_o):+.2f} pp)")
    print(f"  Δ S/N (FF - OG): {sn_f - sn_o:+.2f}")
    print(f"  Figures saved in {OUT_DIR}")

if __name__ == "__main__":
    main()
