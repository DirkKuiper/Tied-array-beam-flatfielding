#!/usr/bin/env python3
"""
Generate beam layout plot for LOTAAS pointing containing PSR J0250+5854.
Shows normalized power across all tied-array beams.

Outputs: beam_power_j0250.png in plots_output/
"""

from pathlib import Path
import glob
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.io import fits

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from common.real_data_paths import og_fits_dir

# --- Constants ---
TSUB         = 60.0
NBIN_MIN     = 64
ON_HALFWIDTH = 2
Z_CHAN       = 6.0
Z_IMP        = 7.0
POST_MAD_Z   = 4.0  # More lenient for beam map

# --- Configuration ---
DATA_GLOB = str(og_fits_dir() / "L600877_SAP001_B*.fits")
PERIOD    = 23.53375458  # s
DM        = 45.185       # pc cm^-3
OUT_DIR   = Path("plots_output")

# Publication style
matplotlib.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["CMU Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

# --- Helper Functions (from make_folded_plots.py) ---

def read_fits_oriented(path):
    """Return (time,chan) float32 array and header."""
    with fits.open(path, memmap=False) as hdul:
        hdr = hdul[0].header
        raw = hdul[0].data.astype(np.float32)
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
    if "hz" in unit and "mhz" not in unit:
        if f0 > 1e6:  f0 /= 1e6; df /= 1e6
        elif f0 > 1e3: f0 /= 1e3; df /= 1e3
    if f0 > 1e4:
        f0 /= 1e3; df /= 1e3

    f = f0 + np.arange(nchan, dtype=float) * df
    return t, f, dt

def mad(a, axis=None):
    m = np.nanmedian(a, axis=axis)
    return np.nanmedian(np.abs(a - np.expand_dims(m, axis)), axis=axis)

def prefold_rfi_mask(I, z_chan=Z_CHAN, z_imp=Z_IMP):
    """Boolean mask (True=bad) for shape (time,chan)."""
    nsamp, nchan = I.shape
    mask = np.zeros_like(I, dtype=bool)

    ch_med = np.nanmedian(I, axis=0)
    ch_mad = mad(I, axis=0) + 1e-12
    ch_rz  = np.abs((ch_med - np.nanmedian(ch_med)) / (np.nanmedian(ch_mad)))
    bad_ch = ch_rz > z_chan
    if np.any(bad_ch):
        mask[:, bad_ch] = True

    It = I - np.nanmedian(I, axis=1, keepdims=True)
    t_mad = mad(It, axis=1) + 1e-12
    rz_imp = np.abs(It) / t_mad[:, None]
    mask |= (rz_imp > z_imp)
    return mask

def fold_with_mask(tsamp, freq_MHz, I, mask, period, dm_pc_cm3,
                   tsub=TSUB, nbin_min=NBIN_MIN):
    """Fast dedisperse+fold to (nsub, nchan, nbin)."""
    nsamp, nchan = I.shape
    t = np.arange(nsamp, dtype=float) * tsamp

    tmax = t[-1] + tsamp
    nsub = int(np.floor(tmax / tsub))
    nmax = int(nsub * tsub / tsamp)

    fbin = period / tsamp
    nbin = int(2 ** np.floor(np.log2(max(fbin, nbin_min))))
    nbin = max(nbin, nbin_min)

    fm, tm = np.meshgrid(freq_MHz, t[:nmax], indexing="xy")
    ichan, _ = np.meshgrid(np.arange(nchan), t[:nmax], indexing="xy")

    ichan = ichan.ravel()
    tm    = tm.ravel()
    fm    = fm.ravel()
    z     = I[:nmax].ravel()
    bad   = mask[:nmax].ravel()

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
    """Light-weight baseline flattening using off-pulse medians."""
    Z = zchan_phase.copy()
    for _ in range(n_iter):
        ch_base = np.nanmedian(Z[:, off_idx], axis=1, keepdims=True)
        Z -= ch_base
        ph_base = np.nanmedian(Z[:, off_idx], axis=0, keepdims=False)
        Z[:, off_idx] -= ph_base
    return Z

# --- Main S/N computation ---

def sn_for_file(path):
    """Compute folded S/N for one TAB FITS, plus its pointing (RA,Dec)."""
    with fits.open(path, memmap=False) as hdul:
        hdr = hdul[0].header
    
    ra_str  = hdr.get("RA")
    dec_str = hdr.get("DEC")
    sc = SkyCoord(ra_str, dec_str, unit=(u.hourangle, u.deg))
    RAdeg, DECdeg = sc.ra.deg, sc.dec.deg

    I, hdr = read_fits_oriented(path)
    t, freqs, dt = axes_from_header(I, hdr)

    mask_prefold = prefold_rfi_mask(I, Z_CHAN, Z_IMP)
    zfold = fold_with_mask(dt, freqs, I, mask_prefold, PERIOD, DM, TSUB, NBIN_MIN)

    zprof = np.nanmean(zfold, axis=0)
    prof  = np.nanmean(zprof, axis=0)
    on_bins, off_bins = choose_on_off_bins(prof, ON_HALFWIDTH)

    # Channel pruning
    off_rms = np.nanstd(zprof[:, off_bins], axis=1)
    med = np.nanmedian(off_rms); madv = np.nanmedian(np.abs(off_rms - med)) + 1e-12
    thr = med + POST_MAD_Z * madv
    good_ch = off_rms < thr
    zprof[~good_ch, :] = np.nan

    zprof_detr = detrend_iterative_offpulse(zprof, off_bins, n_iter=2)
    prof_detr  = np.nanmean(zprof_detr, axis=0)
    sn = profile_sn(prof_detr, on_bins, off_bins)

    return RAdeg, DECdeg, sn

def main():
    print("[INFO] Generating beam layout plot...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Collect all beams
    paths = sorted(glob.glob(DATA_GLOB))
    print(f"[INFO] Found {len(paths)} FITS files")
    
    RA, DEC, SNR = [], [], []
    for i, p in enumerate(paths):
        try:
            ra, dec, sn = sn_for_file(p)
            print(f"[{i+1}/{len(paths)}] {Path(p).name}: S/N={sn:.2f}, RA={ra:.4f}, Dec={dec:.4f}")
        except Exception as e:
            print(f"[{i+1}/{len(paths)}] {Path(p).name}: FAILED - {e}")
            ra, dec, sn = np.nan, np.nan, np.nan
        RA.append(ra); DEC.append(dec); SNR.append(sn)

    RA  = np.array(RA)
    DEC = np.array(DEC)
    SNR = np.array(SNR)

    # Normalize to max beam
    finite = np.isfinite(SNR)
    SNR_norm = SNR / np.nanmax(SNR)

    # Plot
    fig, ax = plt.subplots(figsize=(6, 5), dpi=180)

    # Scatter plot with normalized power (using SNR^2 for power)
    sc = ax.scatter(RA[finite], DEC[finite], c=SNR_norm[finite]**2,
                    cmap="magma", s=120, edgecolor="k", linewidths=0.6)

    # Mark the pulsar position (max S/N beam)
    imax = np.nanargmax(SNR_norm)
    ax.scatter(RA[imax], DEC[imax], marker="*", s=200, c="red",
               edgecolor="k", linewidths=1.0, label="PSR J0250+5854", zorder=10)

    # Failed beams
    if (~finite).any():
        ax.scatter(RA[~finite], DEC[~finite], c="lightgray", s=80, 
                   edgecolor="k", linewidths=0.6, alpha=0.5, label="No detection")

    ax.set_xlabel("RA (deg)")
    ax.set_ylabel("Dec (deg)")
    ax.set_title("Measured normalized power")
    ax.invert_xaxis()  # RA increases to the left
    
    cbar = fig.colorbar(sc, ax=ax, label="Normalized power")
    ax.legend(loc="best", frameon=False)
    
    fig.tight_layout()
    
    outfile = OUT_DIR / "beam_power_j0250.png"
    fig.savefig(outfile, dpi=300)
    plt.close(fig)
    
    print(f"\n[INFO] Saved beam layout plot to {outfile}")
    print(f"[INFO] Maximum S/N: {np.nanmax(SNR):.2f} at beam {np.nanargmax(SNR)}")

if __name__ == "__main__":
    main()
