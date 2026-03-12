#!/usr/bin/env python3
"""
Compute folded S/N for all TAB beams in LOTAAS pointing.
Saves results to beam_sn_data.npz for fast replotting.

This is the slow step (1-2 hours). Run once, then use plot_beam_layout.py
to adjust the visualization.
"""

from pathlib import Path
import glob
import sys
import numpy as np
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
POST_MAD_Z   = 4.0

# --- Configuration ---
DATA_GLOB = str(og_fits_dir() / "L600877_SAP001_B*.fits")
PERIOD    = 23.53375458  # s
DM        = 45.185       # pc cm^-3
OUT_FILE  = Path("plots_output/beam_sn_data.npz")

# --- Helper Functions ---

def read_fits_oriented(path):
    with fits.open(path, memmap=False) as hdul:
        hdr = hdul[0].header
        raw = hdul[0].data.astype(np.float32)
    data = raw if raw.shape[0] > raw.shape[1] else raw.T
    return data, hdr

def axes_from_header(data, hdr):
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

def fold_with_mask(tsamp, freq_MHz, I, mask, period, dm_pc_cm3, tsub=TSUB, nbin_min=NBIN_MIN):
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
    Z = zchan_phase.copy()
    for _ in range(n_iter):
        ch_base = np.nanmedian(Z[:, off_idx], axis=1, keepdims=True)
        Z -= ch_base
        ph_base = np.nanmedian(Z[:, off_idx], axis=0, keepdims=False)
        Z[:, off_idx] -= ph_base
    return Z

def sn_for_file(path):
    """Compute folded S/N and beam coordinates."""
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
    print("[INFO] Computing S/N for all beams...")
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    paths = sorted(glob.glob(DATA_GLOB))
    print(f"[INFO] Found {len(paths)} FITS files")
    
    RA, DEC, SNR, beam_ids = [], [], [], []
    for i, p in enumerate(paths):
        beam_id = Path(p).stem  # e.g., L600877_SAP001_B027
        try:
            ra, dec, sn = sn_for_file(p)
            print(f"[{i+1}/{len(paths)}] {beam_id}: S/N={sn:.2f}")
        except Exception as e:
            print(f"[{i+1}/{len(paths)}] {beam_id}: FAILED - {e}")
            ra, dec, sn = np.nan, np.nan, np.nan
        RA.append(ra)
        DEC.append(dec)
        SNR.append(sn)
        beam_ids.append(beam_id)

    # Save to npz
    np.savez(OUT_FILE,
             RA=np.array(RA),
             DEC=np.array(DEC),
             SNR=np.array(SNR),
             beam_ids=beam_ids,
             period=PERIOD,
             dm=DM)
    
    print(f"\n[INFO] Saved results to {OUT_FILE}")
    print(f"[INFO] Maximum S/N: {np.nanmax(SNR):.2f}")
    print(f"[INFO] Use plot_beam_layout.py to visualize")

if __name__ == "__main__":
    main()
