#!/usr/bin/env python3
"""
optimize_smoothing.py

Finds the optimal smoothing factors for null beam flatfielding.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
from scipy.fftpack import fftshift, fftfreq

# Import compute_weights from weights.py (assumed to be in the same directory)
try:
    from weights import compute_weights
except ImportError:
    # Fallback or assume running from parent dir
    import sys
    import sys
    import os
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../common')))
    from weights import compute_weights

# --- Constants from flatfield_nulls.py ---
TSAMP = 5.12e-6
ISUB = np.arange(201, 221)
NCHAN = 16
NSPEC = 128 * 8 * 6
NSPEC_OFFSET = 384 * 8 * 6
DM = 26.75
STATIONS = [
    "CS002HBA0","CS002HBA1","CS003HBA0","CS003HBA1",
    "CS004HBA0","CS004HBA1","CS005HBA0","CS005HBA1",
    "CS006HBA0","CS006HBA1","CS007HBA0","CS007HBA1",
]
LOC = EarthLocation(lon=6.86983 * u.deg, lat=52.9152 * u.deg, height=49.35 * u.m)
PCEN = SkyCoord(ra=53.247238, dec=54.791745, unit="deg", frame="icrs")
T_CENTER = Time("2025-09-19T07:56:00", format="isot", scale="utc") \
    + 0.5 * NSPEC * NCHAN * TSAMP * u.s + NSPEC_OFFSET * NCHAN * TSAMP * u.s

# 1D cut parameters
NX, NY = 501, 1
WIDTH = 20.0
RXG, RYG = np.meshgrid(np.linspace(-WIDTH, WIDTH, NX, endpoint=True),
                       np.linspace(0.0, 0.0, NY, endpoint=True))
RX = RXG.ravel()
PTAB = PCEN.spherical_offsets_by(RX * u.deg, RYG.ravel() * u.deg)


# --- Helper Functions ---

def build_freqs():
    freqsub = fftshift(fftfreq(NCHAN, d=TSAMP))
    freq_coarse = 100e6 + 195312.5 * ISUB
    return np.ravel(freq_coarse[:, None] + freqsub[None, :])

def dedisperse(px, freqs_hz):
    freqs_mhz = freqs_hz * 1e-6
    ref = freqs_mhz.max()
    delays_sec = DM * (freqs_mhz**(-2) - ref**(-2)) / 2.41e-4
    sample_dt = TSAMP * NCHAN
    shifts = np.rint(delays_sec / sample_dt).astype(int)
    px_dd = np.zeros_like(px)
    for ifreq, shift in enumerate(shifts):
        if shift > 0:
            px_dd[:, :-shift, ifreq] = px[:, shift:, ifreq]
        else:
            px_dd[:, :, ifreq] = px[:, :, ifreq]
    return px_dd

def beam_response_row(weights, idx):
    wi = weights[:, :, idx]
    dot = np.tensordot(wi.conj(), weights, axes=([0,1],[0,1]))
    row = np.abs(dot)**2
    return row / (row.max() + 1e-9)

def beam_dynamic(px, weights, beam_idx, freq_slice):
    if isinstance(freq_slice, int):
        freq_slice = slice(freq_slice, freq_slice+1)
    data = px[:, :, freq_slice]
    w = np.conj(weights[:, freq_slice, beam_idx])
    beam = np.sum(data * w[:, None, :], axis=0)
    return np.abs(beam)**2

def incoherent_dynamic(px, freq_slice):
    if isinstance(freq_slice, int):
        freq_slice = slice(freq_slice, freq_slice+1)
    data = px[:, :, freq_slice]
    return np.sum(np.abs(data)**2, axis=0)

def slice_indices(center, half_width, nspec):
    start = max(0, center - half_width)
    end = min(nspec, center + half_width)
    return np.arange(start, end)

def timeseries_with_snr(dynamic, on_slice, off_slice):
    ts = dynamic.mean(axis=1)
    peak_idx = on_slice[np.argmax(ts[on_slice])]
    on_vals = ts[peak_idx-10:peak_idx+10]
    on_median = np.median(on_vals)
    
    off_vals = ts[off_slice]
    off_median = np.median(off_vals)
    # Median Absolute Deviation
    mad = np.median(np.abs(off_vals - off_median))
    # Convert MAD to equivalent standard deviation for normal distribution
    sigma = 1.4826 * mad + 1e-9
    
    snr = (on_median - off_median) / sigma
    return ts, snr, peak_idx

def smooth_by_downsampling(data, time_factor, freq_factor):
    """
    Downsample data by block averaging, then upsample back to original shape.
    data: 2D array (Time, Freq)
    """
    nt, nf = data.shape
    
    # Trim to be divisible
    nt_new = (nt // time_factor) * time_factor
    nf_new = (nf // freq_factor) * freq_factor
    
    data_trimmed = data[:nt_new, :nf_new]
    
    # Downsample (mean)
    downsampled = data_trimmed.reshape(nt_new // time_factor, time_factor, 
                                       nf_new // freq_factor, freq_factor).mean(axis=(1, 3))
    
    # Upsample (repeat)
    upsampled = np.repeat(np.repeat(downsampled, time_factor, axis=0), freq_factor, axis=1)
    
    # Pad back to original size if needed
    if upsampled.shape != data.shape:
        result = np.zeros_like(data)
        result[:nt_new, :nf_new] = upsampled
        # Fill edges with nearest valid value
        if nt_new < nt:
            result[nt_new:, :nf_new] = upsampled[-1:, :]
        if nf_new < nf:
            result[:, nf_new:] = result[:, nf_new-1:nf_new]
        return result
        
    return upsampled


def main():
    if not os.path.exists("px.npy"):
        # Check parent dir if running from cs/
        if os.path.exists("../px.npy"):
            os.chdir("..")
        elif not os.path.exists("px.npy"):
             raise FileNotFoundError("px.npy not found")
             
    print("Loading data...")
    px = np.load("px.npy")
    freqs = build_freqs()
    weights = compute_weights(PCEN, PTAB, LOC, T_CENTER, freqs, STATIONS)
    px_dd = dedisperse(px, freqs)

    center_idx = np.argmin(RX**2)
    resp_row = beam_response_row(weights, center_idx)
    neighbors = np.argsort(resp_row)[1:11] # 10 neighbors

    # Peak finding setup
    bf = np.tensordot(px_dd, np.conj(weights[:, :, center_idx]), axes=([0, 2], [0, 1]))
    power = np.abs(bf)**2
    
    # Mask edges
    edge_margin = 200
    if power.size > 2 * edge_margin:
        power[:edge_margin] = 0
        power[-edge_margin:] = 0
        
    on_idx = int(np.argmax(power))
    off_idx = max(0, on_idx - 1500)
    on_slice = slice_indices(on_idx, 150, px_dd.shape[1])
    off_slice = slice_indices(off_idx, 150, px_dd.shape[1])
    freq_slice = slice(max(0, freqs.size - 32), freqs.size)

    print("Calculating base beams...")
    dyn_orig = beam_dynamic(px_dd, weights, center_idx, freq_slice)
    dyn_incoh = incoherent_dynamic(px_dd, freq_slice)
    
    null_beams = [beam_dynamic(px_dd, weights, nb, freq_slice) for nb in neighbors]
    dyn_null_avg_raw = np.mean(null_beams, axis=0)

    # Optimization Loop
    time_factors = [1, 2, 4, 8, 16, 32, 64]
    freq_factors = [1, 2, 4]
    
    results = [] # (tf, ff, snr_null, snr_incoh)

    print("Starting optimization loop...")
    for ff in freq_factors:
        for tf in time_factors:
            # Smooth both target and null beam
            dyn_null_avg = smooth_by_downsampling(dyn_null_avg_raw, time_factor=tf, freq_factor=ff)
            dyn_orig_smooth = smooth_by_downsampling(dyn_orig, time_factor=tf, freq_factor=ff)
            
            # Smooth incoherent beam for fair comparison
            dyn_incoh_smooth = smooth_by_downsampling(dyn_incoh, time_factor=tf, freq_factor=ff)
            
            # Null Flatfield (Division)
            # Safe division: avoid divide by zero and handle outliers
            divisor = dyn_null_avg.copy()
            divisor[divisor < 1e-9] = 1e-9 # Avoid zero division
            dyn_nullflat_div = dyn_orig_smooth / divisor
            dyn_nullflat_div = np.nan_to_num(dyn_nullflat_div, nan=0.0, posinf=0.0, neginf=0.0)
            
            _, snr_null, _ = timeseries_with_snr(dyn_nullflat_div, on_slice, off_slice)
            
            # Incoherent Flatfield (using smoothed incoherent reference)
            scale = np.mean(dyn_orig_smooth[off_slice]) / (np.mean(dyn_incoh_smooth[off_slice]) + 1e-9)
            dyn_incoh_flat = dyn_orig_smooth - dyn_incoh_smooth * scale
            _, snr_incoh, _ = timeseries_with_snr(dyn_incoh_flat, on_slice, off_slice)
            
            results.append((tf, ff, snr_null, snr_incoh))
            print(f"TF={tf}, FF={ff} -> Null S/N={snr_null:.2f}, Incoh S/N={snr_incoh:.2f}")

    # Plotting
    print("Plotting results...")
    plt.figure(figsize=(10, 6))
    
    colors = ['tab:blue', 'tab:orange', 'tab:green']
    for i, ff in enumerate(freq_factors):
        subset = [r for r in results if r[1] == ff]
        tfs = [r[0] for r in subset]
        snr_nulls = [r[2] for r in subset]
        snr_incohs = [r[3] for r in subset]
        
        plt.plot(tfs, snr_nulls, 'o-', color=colors[i], label=f'Null Flat (FF={ff})')
        plt.plot(tfs, snr_incohs, 'x--', color=colors[i], alpha=0.5, label=f'Incoh Flat (FF={ff})')

    plt.xlabel("Time Smoothing Factor")
    plt.ylabel("S/N")
    plt.title("S/N Optimization: Null vs Incoherent Flatfielding")
    plt.xscale('log', base=2)
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("optimization_results.png", dpi=150)
    print("Saved optimization_results.png")

if __name__ == "__main__":
    main()
