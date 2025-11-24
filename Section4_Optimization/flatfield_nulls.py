#!/usr/bin/env python3
"""
flatfield_nulls.py

Produces:
  1. 1D beam response cut showing where neighbouring TABs sit relative to the nulls.
  2. A five-panel dynamic spectrum figure with time-series overlays for:
       (a) Original beam of interest
       (b) Example neighbour located near a null
       (c) Incoherent beam
       (d) Null-flatfielded spectrum (original minus avg null neighbours)
       (e) Incoherent-flatfielded spectrum
"""

import os
import numpy as np
import matplotlib.pyplot as plt

import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
from scipy.fftpack import fftshift, fftfreq

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../common')))
from weights import compute_weights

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

# 1D cut
NX, NY = 501, 1
WIDTH = 20.0
RXG, RYG = np.meshgrid(np.linspace(-WIDTH, WIDTH, NX, endpoint=True),
                       np.linspace(0.0, 0.0, NY, endpoint=True))
RX = RXG.ravel()
PTAB = PCEN.spherical_offsets_by(RX * u.deg, RYG.ravel() * u.deg)
NBEAM = len(PTAB)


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


def plot_null_cut(response_row, neighbor_indices, outfile):
    plt.figure(figsize=(8,4))
    plt.plot(RX, response_row, '-', lw=1.2)
    plt.scatter(RX[neighbor_indices], response_row[neighbor_indices],
                color='r', s=35, label='Null-selected neighbours')
    plt.scatter(RX[np.argmin(RX**2)], response_row[np.argmin(RX**2)],
                color='k', s=40, label='Beam of interest')
    plt.axhline(np.mean(response_row), color='gray', ls='--', label='Incoh baseline')
    plt.xlabel("RA offset (deg)")
    plt.ylabel("Normalized response")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=180)
    plt.close()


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
        # Fill edges with nearest valid value (or just zeros/original, but nearest is safer for flatfield)
        if nt_new < nt:
            result[nt_new:, :nf_new] = upsampled[-1:, :]
        if nf_new < nf:
            result[:, nf_new:] = result[:, nf_new-1:nf_new]
        return result
        
    return upsampled


def plot_dynamic_panels(dynamics, labels, on_slice, off_slice, outfile, scales=None):
    n = len(dynamics)
    rows = 3
    cols = 2
    fig = plt.figure(figsize=(20, 15))
    outer = fig.add_gridspec(rows, cols, hspace=0.3, wspace=0.2)
    
    for i, (dyn, label) in enumerate(zip(dynamics, labels)):
        # Column-major order: 0,1,2 in col 0; 3,4,5 in col 1
        row = i % rows
        col = i // rows
        
        sub = outer[row, col].subgridspec(2, 1, height_ratios=[1, 6], hspace=0.05)
        ax_ts = fig.add_subplot(sub[0])
        ax_dyn = fig.add_subplot(sub[1])
        ts, snr, peak_idx = timeseries_with_snr(dyn, on_slice, off_slice)
        
        # Align timeseries with dynamic spectrum (which uses 0..N-1)
        t_axis = np.arange(ts.size)
        ax_ts.plot(t_axis, ts, color='tab:blue')
        ax_ts.set_xlim(0, ts.size)
        
        ax_ts.axhline(np.mean(ts[off_slice]), color='gray', ls='--')
        ax_ts.text(0.02, 0.7, f"S/N≈{snr:.2f}", transform=ax_ts.transAxes)
        ax_ts.axvline(peak_idx, color='k', ls=':')
        ax_ts.set_ylabel(label)
        
        # Determine vmin/vmax
        if scales and i < len(scales) and scales[i] is not None:
            vmin, vmax = scales[i]
        else:
            vmin, vmax = np.percentile(dyn, (1, 99))
            
        ax_dyn.imshow(dyn.T, aspect='auto', origin='lower', cmap='inferno',
                      vmin=vmin, vmax=vmax)
        ax_dyn.set_ylabel("Freq idx")
        
        # Only show x-labels on the bottom row of each column
        if row == rows - 1:
            ax_ts.set_xlabel("Time sample")
            ax_dyn.set_xlabel("Time sample")
        else:
            ax_ts.set_xticklabels([])
            ax_dyn.set_xticklabels([])
            
    fig.savefig(outfile, dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
        # A&A Style Settings
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "mathtext.fontset": "dejavuserif", # Closest to LaTeX without requiring external latex install
        # "text.usetex": True, # Uncomment if LaTeX is definitely installed in the container
    })
    if not os.path.exists("px.npy"):
        raise FileNotFoundError("px.npy not found")
    px = np.load("px.npy")
    freqs = build_freqs()
    weights = compute_weights(PCEN, PTAB, LOC, T_CENTER, freqs, STATIONS)
    px_dd = dedisperse(px, freqs)

    center_idx = np.argmin(RX**2)
    resp_row = beam_response_row(weights, center_idx)
    neighbors = np.argsort(resp_row)[1:11]

    # time slices
    # Use all channels for peak finding, not just the last one
    bf = np.tensordot(px_dd, np.conj(weights[:, :, center_idx]), axes=([0, 2], [0, 1]))
    power = np.abs(bf)**2
    
    # Mask edges to avoid artifacts (e.g. from dedispersion shifting)
    edge_margin = 200
    if power.size > 2 * edge_margin:
        power[:edge_margin] = 0
        power[-edge_margin:] = 0
        
    on_idx = int(np.argmax(power))
    off_idx = max(0, on_idx - 1500)
    on_slice = slice_indices(on_idx, 150, px_dd.shape[1])
    off_slice = slice_indices(off_idx, 150, px_dd.shape[1])
    freq_slice = slice(max(0, freqs.size - 32), freqs.size)

    plot_null_cut(resp_row, neighbors, "flatfield_null_response.png")

    dyn_orig = beam_dynamic(px_dd, weights, center_idx, freq_slice)
    dyn_nullbeam = beam_dynamic(px_dd, weights, neighbors[0], freq_slice)
    dyn_incoh = incoherent_dynamic(px_dd, freq_slice)
    
    # Calculate average null neighbor response
    # Note: Unlike processing separate .fil files, px_dd is a uniform array,
    # so no padding is required before averaging.
    null_beams = [beam_dynamic(px_dd, weights, nb, freq_slice) for nb in neighbors]
    dyn_null_avg_raw = np.mean(null_beams, axis=0)
    
    # Smoothing Factors
    REF_TIME_FACTOR = 64
    REF_FREQ_FACTOR = 4
    TARGET_TIME_FACTOR = 4
    TARGET_FREQ_FACTOR = 1

    # Smooth the null beam average (Reference)
    dyn_null_avg = smooth_by_downsampling(dyn_null_avg_raw, time_factor=REF_TIME_FACTOR, freq_factor=REF_FREQ_FACTOR)
    
    # Smooth the incoherent beam (Reference) - for fair comparison with Null
    dyn_incoh_smooth = smooth_by_downsampling(dyn_incoh, time_factor=REF_TIME_FACTOR, freq_factor=REF_FREQ_FACTOR)
    
    # Smooth the target beam (Signal)
    dyn_orig_smooth = smooth_by_downsampling(dyn_orig, time_factor=TARGET_TIME_FACTOR, freq_factor=TARGET_FREQ_FACTOR)
    
    # Flatfielding
    # Safe division: avoid divide by zero and handle outliers
    divisor = dyn_null_avg.copy()
    divisor[divisor < 1e-9] = 1e-9 # Avoid zero division
    dyn_nullflat_div = dyn_orig_smooth / divisor
    
    # Handle potential outliers in division result for better plotting
    # Replace NaNs/Infs if any
    dyn_nullflat_div = np.nan_to_num(dyn_nullflat_div, nan=0.0, posinf=0.0, neginf=0.0)
    
    dyn_nullflat_sub = dyn_orig_smooth - dyn_null_avg
    
    scale = np.mean(dyn_orig_smooth[off_slice]) / (np.mean(dyn_incoh_smooth[off_slice]) + 1e-9)
    dyn_incoh_flat = dyn_orig_smooth - dyn_incoh_smooth * scale   # Order: 
    # Col 1: Original, Null Neighbor (Average), Incoherent
    # Col 2: Null Flat (Div), Null Flat (Sub), Incoh Flat
    dynamics_list = [
        dyn_orig_smooth, dyn_null_avg, dyn_incoh_smooth,
        dyn_nullflat_div, dyn_nullflat_sub, dyn_incoh_flat
    ]
    labels_list = [
        "Original beam", "Average of 10 null beams", "Incoherent beam",
        "Null-flatfielded (Div)", "Null-flatfielded (Sub)", "Incoh-flatfielded"
    ]

    # Define common scales for fair comparison
    # Group 1: Raw Beams (Original, Null Avg, Incoherent) -> Use Original's scale
    vmin_raw, vmax_raw = np.percentile(dyn_orig_smooth, (1, 99))
    
    # Group 2: Subtracted Flatfields (Null Sub, Incoh Flat) -> Use Incoh Flat's scale (usually standard)
    vmin_sub, vmax_sub = np.percentile(dyn_incoh_flat, (1, 99))
    
    # Group 3: Division Flatfield -> Own scale
    vmin_div, vmax_div = np.percentile(dyn_nullflat_div, (1, 99))
    
    # Apply scales
    scales_list = [
        (vmin_raw, vmax_raw), (vmin_raw, vmax_raw), (vmin_raw, vmax_raw), # Col 1
        (vmin_div, vmax_div), (vmin_sub, vmax_sub), (vmin_sub, vmax_sub)  # Col 2
    ]

    plot_dynamic_panels(
        dynamics_list,
        labels_list,
        on_slice, off_slice, "flatfield_dynamic_panels.png",
        scales=scales_list
    )

    print("Saved flatfield_null_response.png and flatfield_dynamic_panels.png")


if __name__ == "__main__":
    main()
