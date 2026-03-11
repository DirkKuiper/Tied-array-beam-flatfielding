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
from pathlib import Path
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
from paths import get_data_path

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
FIGURES_DIR = Path(__file__).resolve().parents[1] / "Figures" / "verification"


def build_freqs():
    freqsub = fftshift(fftfreq(NCHAN, d=TSAMP))
    freq_coarse = 100e6 + 195312.5 * ISUB
    return np.ravel(freq_coarse[:, None] + freqsub[None, :])


def dedisperse(px, freqs_hz):
    """
    Dedisperse the data by shifting each frequency channel in time.
    px shape: (stations, time, freq)
    """
    freqs_mhz = freqs_hz * 1e-6
    ref = freqs_mhz.max()
    delays_sec = DM * (freqs_mhz**(-2) - ref**(-2)) / 2.41e-4
    sample_dt = TSAMP * NCHAN
    shifts = np.rint(delays_sec / sample_dt).astype(int)
    px_dd = np.zeros_like(px)
    
    for ifreq, shift in enumerate(shifts):
        # Shift along axis 1 (time axis), not axis 0 (station axis)
        # Negative shift moves data to earlier times (left), wrapping the beginning to the end
        px_dd[:, :, ifreq] = np.roll(px[:, :, ifreq], -shift, axis=1)
    return px_dd


def beam_response_row(weights, idx):
    wi = weights[:, :, idx]
    dot = np.tensordot(wi.conj(), weights, axes=([0,1],[0,1]))
    row = np.abs(dot)**2
    return row / (row.max() + 1e-9)


def beam_dynamic(px, py, weights, beam_idx, freq_slice):
    """Compute Stokes I dynamic spectrum for a beam."""
    if isinstance(freq_slice, int):
        freq_slice = slice(freq_slice, freq_slice+1)
    data_x = px[:, :, freq_slice]
    data_y = py[:, :, freq_slice]
    w = np.conj(weights[:, freq_slice, beam_idx])
    beam_x = np.sum(data_x * w[:, None, :], axis=0)
    beam_y = np.sum(data_y * w[:, None, :], axis=0)
    # Stokes I = |B_x|² + |B_y|²
    return np.abs(beam_x)**2 + np.abs(beam_y)**2


def incoherent_dynamic(px, py, freq_slice):
    """Compute Stokes I dynamic spectrum for incoherent sum."""
    if isinstance(freq_slice, int):
        freq_slice = slice(freq_slice, freq_slice+1)
    data_x = px[:, :, freq_slice]
    data_y = py[:, :, freq_slice]
    # Stokes I = Σ(|V_x|² + |V_y|²)
    return np.sum(np.abs(data_x)**2 + np.abs(data_y)**2, axis=0)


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
    incoh_level = 1.0 / len(STATIONS)
    plt.axhline(incoh_level, color='k', ls=':',
                label=rf'$1/N_a$ reference ({incoh_level:.3f})')
    plt.xlabel("RA offset (deg)")
    plt.ylabel("Normalized response")
    plt.legend(fontsize=11)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / outfile, dpi=300)
    plt.close()


def timeseries_with_snr(dynamic, on_slice, off_slice, fixed_peak_idx=None):
    ts = dynamic.mean(axis=1)
    
    if fixed_peak_idx is not None:
        peak_idx = fixed_peak_idx
    else:
        # Find peak within the on_slice window
        peak_idx = on_slice[np.argmax(ts[on_slice])]
        
    if fixed_peak_idx is not None:
        peak_val = ts[peak_idx]
    else:
        on_vals = ts[on_slice]
        peak_val = np.max(on_vals)  # Use max like map_regimes.py instead of median
    
    off_vals = ts[off_slice]
    off_median = np.median(off_vals)
    # Median Absolute Deviation
    mad = np.median(np.abs(off_vals - off_median))
    # Convert MAD to equivalent standard deviation for normal distribution
    sigma = 1.4826 * mad + 1e-9
    
    snr = (peak_val - off_median) / sigma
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


def plot_dynamic_panels(
    dynamics,
    titles,
    outfile,
    dt_ms,
    t0_ms,
    freqs_mhz,
    peak_idx,
    baseline_slice,
    snrs,
    scales=None,
):
    # 5 panels: 3 on top row, 2 centered on bottom row
    fig = plt.figure(figsize=(18, 10))

    # Define positions for 5 panels: 3 top, 2 bottom centered
    # Use a 2x6 grid to allow centering of bottom panels
    for i, (dyn, title) in enumerate(zip(dynamics, titles)):
        if i < 3:  # Top row
            # Each top panel spans 2 columns in a 6-column grid
            ax_container = plt.subplot2grid((2, 6), (0, i*2), colspan=2, fig=fig)
        else:  # Bottom row - centered
            # Bottom panels: start at column 1 and 3 (leaving space on sides)
            col_start = 1 + (i-3)*2
            ax_container = plt.subplot2grid((2, 6), (1, col_start), colspan=2, fig=fig)
        
        # Subgrid for Time Series (top) and Dynamic Spectrum (bottom)
        # Create axes manually within the container
        pos = ax_container.get_position()
        ax_ts = fig.add_axes([pos.x0, pos.y0 + pos.height*0.8, pos.width, pos.height*0.2])
        ax_dyn = fig.add_axes([pos.x0, pos.y0, pos.width, pos.height*0.78])
        ax_container.remove()  # Remove the container subplot
        
        ts = dyn.mean(axis=1)
        snr = snrs[i]
        t_axis = t0_ms + np.arange(ts.size) * dt_ms
        peak_time = t0_ms + peak_idx * dt_ms

        ax_ts.plot(t_axis, ts, color='tab:blue', lw=1)
        ax_ts.set_xlim(t_axis[0], t_axis[-1])
        
        # Reference lines
        baseline = np.mean(ts[baseline_slice])
        ax_ts.axhline(baseline, color='gray', ls='--', lw=0.8)
        ax_ts.axvline(peak_time, color='k', ls=':', lw=1)
        
        # Title with S/N only, centered
        full_title = f"{title} (S/N={snr:.1f})"
        ax_ts.set_title(full_title, fontsize=13, pad=8, loc='center', fontweight='normal')
        
        # Y-ticks for TS: remove them to reduce clutter
        ax_ts.set_yticks([])
        # Enable box (spines)
        ax_ts.spines['top'].set_visible(True)
        ax_ts.spines['right'].set_visible(True)
        ax_ts.spines['left'].set_visible(True)
        ax_ts.spines['bottom'].set_visible(True)
        ax_ts.set_xticks([]) # Share x-axis visually with image below

        # Dynamic Spectrum
        # Determine vmin/vmax
        if scales and i < len(scales) and scales[i] is not None:
            vmin, vmax = scales[i]
        else:
            vmin, vmax = np.percentile(dyn, (1, 99))

        extent = [
            t0_ms,
            t0_ms + dyn.shape[0] * dt_ms,
            freqs_mhz.min(),
            freqs_mhz.max(),
        ]
        im = ax_dyn.imshow(
            dyn.T,
            aspect='auto',
            origin='lower',
            cmap='inferno',
            vmin=vmin,
            vmax=vmax,
            extent=extent,
        )
        
        # Labels
        if i == 0 or i == 3:  # Leftmost panels in each row
            ax_dyn.set_ylabel("Frequency (MHz)", fontsize=12)
        else:
            ax_dyn.set_yticklabels([])
        
        
        # X-labels on all panels
        ax_dyn.set_xlabel("Time (ms)", fontsize=12)
        ax_dyn.tick_params(labelsize=11)
            
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / outfile, dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
        # A&A Style Settings
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "mathtext.fontset": "dejavuserif", # Closest to LaTeX without requiring external latex install
        # "text.usetex": True, # Uncomment if LaTeX is definitely installed in the container
    })
    px_file = get_data_path("px.npy")
    py_file = get_data_path("py.npy")
    if not os.path.exists(px_file):
        raise FileNotFoundError(f"{px_file} not found")
    if not os.path.exists(py_file):
        raise FileNotFoundError(f"{py_file} not found")
    px = np.load(px_file)
    py = np.load(py_file)
    freqs = build_freqs()
    weights = compute_weights(PCEN, PTAB, LOC, T_CENTER, freqs, STATIONS)
    px_dd = dedisperse(px, freqs)
    py_dd = dedisperse(py, freqs)

    center_idx = np.argmin(RX**2)
    resp_row = beam_response_row(weights, center_idx)
    neighbors = np.argsort(resp_row)[1:49]  # Use 48 beams for testing (N=48)

    # Define frequency slice first - use same range for peak finding and plotting
    freq_slice = slice(max(0, freqs.size - 32), freqs.size)

    # time slices
    # Use the same frequency channels for peak finding as we'll use for plotting
    bf = np.tensordot(px_dd[:, :, freq_slice], np.conj(weights[:, freq_slice, center_idx]), axes=([0, 2], [0, 1]))
    power = np.abs(bf)**2
    
    # Mask edges to avoid artifacts (e.g. from dedispersion shifting)
    edge_margin = 200
    if power.size > 2 * edge_margin:
        power[:edge_margin] = 0
        power[-edge_margin:] = 0
        
    on_idx = int(np.argmax(power))
    # Set off-pulse region to be between pulse and RFI (roughly 7-17 ms region)
    # Pulse ~5ms, RFI ~18ms. Start 2ms after pulse peak.
    off_idx = on_idx + 60  
    on_slice = slice_indices(on_idx, 10, px_dd.shape[1])  # Match map_regimes.py narrow window
    off_slice = slice_indices(off_idx, 300, px_dd.shape[1])  # 10ms window

    plot_null_cut(resp_row, neighbors, "flatfield_null_response.png")

    dyn_orig = beam_dynamic(px_dd, py_dd, weights, center_idx, freq_slice)
    dyn_nullbeam = beam_dynamic(px_dd, py_dd, weights, neighbors[0], freq_slice)
    dyn_incoh = incoherent_dynamic(px_dd, py_dd, freq_slice)
    
    # Calculate average null neighbor response
    # Note: Unlike processing separate .fil files, px_dd is a uniform array,
    # so no padding    # Null beams: Average the neighbors
    null_beams = [beam_dynamic(px_dd, py_dd, weights, nb, freq_slice) for nb in neighbors]
    dyn_null_avg_raw = np.mean(null_beams, axis=0)
    
    print(f"flatfield_nulls: Using {len(neighbors)} null beam(s): {neighbors}")
    
    # Smoothing Factors - SET TO N=1, T=1 FOR TESTING
    REF_TIME_FACTOR = 16  # T=1 (no smoothing)
    REF_FREQ_FACTOR = 1  # No freq smoothing
    TARGET_TIME_FACTOR = 4  # Fixed - matches what map_regimes.py always uses
    TARGET_FREQ_FACTOR = 1

    # Smooth the null beam average (Reference)
    dyn_null_avg = smooth_by_downsampling(dyn_null_avg_raw, time_factor=REF_TIME_FACTOR, freq_factor=REF_FREQ_FACTOR)
    
    # Smooth the incoherent beam (Reference) - heavily smoothed for use as flatfield reference
    dyn_incoh_smooth = smooth_by_downsampling(dyn_incoh, time_factor=REF_TIME_FACTOR, freq_factor=REF_FREQ_FACTOR)
    
    # Also create a fairly-smoothed incoherent beam for display (same smoothing as target)
    dyn_incoh_display = smooth_by_downsampling(dyn_incoh, time_factor=TARGET_TIME_FACTOR, freq_factor=TARGET_FREQ_FACTOR)
    
    # Smooth the target beam (Signal)
    dyn_orig_smooth = smooth_by_downsampling(dyn_orig, time_factor=TARGET_TIME_FACTOR, freq_factor=TARGET_FREQ_FACTOR)
    
    print(f"flatfield_nulls: Target peak (raw): {np.max(np.mean(dyn_orig_smooth, axis=1)):.3f}")
    
    # Flatfielding
    # Safe division: avoid divide by zero and handle outliers
    divisor = dyn_null_avg.copy()
    divisor[divisor < 1e-9] = 1e-9 # Avoid zero division
    dyn_nullflat_div = dyn_orig_smooth / divisor
    # NOTE: Not normalizing baseline - testing if this matches regime map better
    
    # Handle potential outliers in division result for better plotting
    # Replace NaNs/Infs if any
    dyn_nullflat_div = np.nan_to_num(dyn_nullflat_div, nan=0.0, posinf=0.0, neginf=0.0)
    
    dyn_nullflat_sub = dyn_orig_smooth - dyn_null_avg
    
    scale = np.mean(dyn_orig_smooth[off_slice]) / (np.mean(dyn_incoh_smooth[off_slice]) + 1e-9)
    dyn_incoh_flat = dyn_orig_smooth - dyn_incoh_smooth * scale
    
    # 5 panels: Top row (3): Original, Null Avg, Incoherent
    #           Bottom row (2): Null Flatfield (Div), Incoherent Flatfield
    dynamics_list = [
        dyn_orig_smooth, dyn_null_avg, dyn_incoh_display,  # Top row
        dyn_nullflat_div, dyn_incoh_flat  # Bottom row (centered)
    ]
    labels_list = [
        "Original tied-array target beam",
        "Smoothed average of 48 null beams",
        "Smoothed incoherent reference beam",
        "Target beam after null division",
        "Target beam after incoherent subtraction",
    ]

    # Define common scales for fair comparison
    # Group 1: Raw Beams (Original, Null Avg, Incoherent) -> Use Original's scale
    vmin_raw, vmax_raw = np.percentile(dyn_orig_smooth, (1, 99))
    
    # Group 2: Division Flatfield -> Needs its own scale (values around 1.0)
    vmin_div, vmax_div = np.percentile(dyn_nullflat_div, (1, 99))
    
    # Group 3: Subtraction Flatfield -> Use its own scale
    vmin_sub, vmax_sub = np.percentile(dyn_incoh_flat, (1, 99))
    
    # Apply scales
    scales_list = [
        (vmin_raw, vmax_raw), (vmin_raw, vmax_raw), (vmin_raw, vmax_raw),  # Top row
        (vmin_div, vmax_div), (vmin_sub, vmax_sub)  # Bottom row: each gets its own scale
    ]

    # Use the full displayed segment for plotting so the figure retains the
    # original visual context, but keep the corrected physical time axis.
    snr_values = [
        timeseries_with_snr(dyn, on_slice, off_slice, fixed_peak_idx=on_idx)[1]
        for dyn in dynamics_list
    ]

    sample_dt_ms = TSAMP * NCHAN * 1000.0
    extent_full = [
        0.0,
        dyn_orig_smooth.shape[0] * sample_dt_ms,
        (freqs[freq_slice] / 1e6).min(),
        (freqs[freq_slice] / 1e6).max(),
    ]
    dynamics_plot = dynamics_list
    freqs_plot_mhz = freqs[freq_slice] / 1e6

    plot_dynamic_panels(
        dynamics_plot,
        labels_list,
        "flatfield_dynamic_panels.png",
        dt_ms=sample_dt_ms,
        t0_ms=0.0,
        freqs_mhz=freqs_plot_mhz,
        peak_idx=on_idx,
        baseline_slice=off_slice,
        snrs=snr_values,
        scales=scales_list,
    )

    print("Saved flatfield_null_response.png and flatfield_dynamic_panels.png")

    # --- NEW: Compare Subtraction vs Division ---
    # Plot Null-Subtraction vs Null-Division side-by-side
    fig_comp, axs_comp = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # 1. Division
    ts_div, snr_div, _ = timeseries_with_snr(dyn_nullflat_div, on_slice, off_slice)
    vmin_div, vmax_div = np.percentile(dyn_nullflat_div, (1, 99))
    
    im_div = axs_comp[0].imshow(dyn_nullflat_div.T, aspect='auto', origin='lower', cmap='inferno',
                                vmin=vmin_div, vmax=vmax_div, extent=extent_full)
    axs_comp[0].set_ylabel("Frequency (MHz)")
    axs_comp[0].set_title(f"Division Flatfielding (S/N={snr_div:.1f}) | $I_{{on}} / I_{{off}}$")
    fig_comp.colorbar(im_div, ax=axs_comp[0], label="Ratio")
    
    # 2. Subtraction
    ts_sub, snr_sub, _ = timeseries_with_snr(dyn_nullflat_sub, on_slice, off_slice)
    vmin_sub, vmax_sub = np.percentile(dyn_nullflat_sub, (1, 99))
    
    im_sub = axs_comp[1].imshow(dyn_nullflat_sub.T, aspect='auto', origin='lower', cmap='inferno',
                                vmin=vmin_sub, vmax=vmax_sub, extent=extent_full)
    axs_comp[1].set_ylabel("Frequency (MHz)")
    axs_comp[1].set_xlabel("Time (ms)")
    axs_comp[1].set_title(f"Subtraction Flatfielding (S/N={snr_sub:.1f}) | $I_{{on}} - I_{{off}}$")
    fig_comp.colorbar(im_sub, ax=axs_comp[1], label="Counts")
    
    plt.tight_layout()
    plt.savefig("null_sub_vs_div.png", dpi=300)
    print("Saved null_sub_vs_div.png")

    # --- NEW: Variance/Std Proof ---
    # Plot Standard Deviation vs Frequency for the Off-pulse region
    # This proves Division = Homoscedastic (Flat noise), Subtraction = Heteroscedastic (Bandpass noise)
    
    # Extract off-pulse data (Time, Freq)
    # Using off_slice which is a list of indices
    off_data_div = dyn_nullflat_div[off_slice, :]
    off_data_sub = dyn_nullflat_sub[off_slice, :]
    off_data_orig = dyn_orig_smooth[off_slice, :]
    
    # Compute STD along time axis
    std_div = np.std(off_data_div, axis=0)
    std_sub = np.std(off_data_sub, axis=0)
    std_orig = np.std(off_data_orig, axis=0)
    
    # Plot
    fig_var, ax_var = plt.subplots(figsize=(8, 5))
    
    # Slice frequencies to match the data (which used freq_slice)
    freqs_plot = freqs[freq_slice]
    
    # Normalize curves to mean 1 for shape comparison? 
    # Or just plot raw to show Division is flat.
    # Division STD should be around 1/sqrt(N) * Isys... actually it's dimensionless ratio std.
    # Subtraction STD will be in counts.
    # Let's plot normalized by mean STD to compare SHAPES.
    
    ax_var.plot(freqs_plot/1e6, std_div / np.mean(std_div), label='Division (Flatfielded)', color='tab:blue', lw=2)
    ax_var.plot(freqs_plot/1e6, std_sub / np.mean(std_sub), label='Subtraction', color='tab:orange', ls='--')
    ax_var.plot(freqs_plot/1e6, std_orig / np.mean(std_orig), label='Original Bandpass Shape', color='k', alpha=0.3, lw=4, zorder=0)
    
    ax_var.set_xlabel("Frequency (MHz)")
    ax_var.set_ylabel("Normalized Noise RMS (Std Dev)")
    ax_var.set_title("Noise Uniformity: Division vs Subtraction")
    ax_var.legend()
    ax_var.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("flatfield_variance_proof.png", dpi=300)
    print("Saved flatfield_variance_proof.png")


if __name__ == "__main__":
    main()
