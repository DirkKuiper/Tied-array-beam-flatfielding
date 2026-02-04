#!/usr/bin/env python3
"""
Compute and plot Power Spectral Density (PSD) for zero-DM time series
of Flatfielded vs. Original data to demonstrate red noise reduction.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy import signal

# --- Constants ---
FF_FILE = Path("/project/euflash/Data/flatfielding/ff_fits/L600877_SAP001_B027_ff.fits")
OG_FILE = Path("/project/euflash/Data/flatfielding/og_fits/L600877_SAP001_B027.fits")
OUT_DIR = Path("plots_output")

# A&A-style settings
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
})

def read_fits_timeseries(path):
    """Read FITS and return zero-DM time series (averaged over freq) and dt."""
    with fits.open(path, memmap=False) as hdul:
        hdr = hdul[0].header
        raw = hdul[0].data.astype(np.float32)
        
    # Ensure (time, chan) shape
    # If raw is (nchan, ntime), transpose it
    if raw.shape[0] < raw.shape[1]:
        raw = raw.T
    
    # Time resolution
    dt = float(hdr.get("CDELT1", 0.0))
    if dt == 0:
        raise ValueError("CDELT1 not found in header")

    # Collapse frequency axis to get zero-DM time series
    # Using median to be robust against outliers, or mean?
    # Mean is standard for "zero-DM" if we assume RFI is manageable or we want to show it.
    # Let's use mean to capture all power.
    ts = np.nanmean(raw, axis=1)
    
    return ts, dt

def compute_psd(ts, dt):
    """Compute Welch PSD."""
    fs = 1.0 / dt
    # nperseg defines the frequency resolution.
    # Longer segments = finer frequency resolution but more variance.
    freqs, psd = signal.welch(ts, fs, nperseg=8192)
    return freqs, psd

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("Reading files...")
    ts_ff, dt_ff = read_fits_timeseries(FF_FILE)
    ts_og, dt_og = read_fits_timeseries(OG_FILE)
    
    print(f"Time resolution: {dt_ff*1e3:.3f} ms")
    
    # Normalize and offset: z /= mean(z); z -= 1
    # This ensures both are fractional modulation centered at 0.
    zraw = ts_og.copy()
    zff = ts_ff.copy()
    
    zraw_mean = np.nanmean(zraw)
    zff_mean = np.nanmean(zff)
    
    zraw /= zraw_mean
    zraw -= 1.0
    
    zff /= zff_mean
    zff -= 1.0
    
    # Take real FFTs
    print("Computing FFTs...")
    ftzraw = np.fft.rfft(zraw)
    ftzff = np.fft.rfft(zff)
    
    # Fourier frequencies
    nsamp = len(zraw)
    f = np.fft.rfftfreq(nsamp, dt_ff)
    
    # Time vector
    t = np.arange(nsamp) * dt_ff

    print("Plotting...")
    fig, ax = plt.subplots(figsize=(7, 5))
    
    # Plot FFT Power
    ax.plot(f, np.abs(ftzraw), label="Original", color="tab:gray", alpha=0.8, lw=0.5)
    ax.plot(f, np.abs(ftzff), label="Flatfielded", color="tab:blue", alpha=0.8, lw=0.5)
    
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power") 
    ax.legend(frameon=False)
    ax.set_ylim(1e-3, 1e6)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.set_title("Zero-DM Power Spectrum")
    
    plt.tight_layout()
    outfile = OUT_DIR / "rednoise_comparison.png"
    plt.savefig(outfile, dpi=300)
    print(f"Saved {outfile}")

if __name__ == "__main__":
    main()
