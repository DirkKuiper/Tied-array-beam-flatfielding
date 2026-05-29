#!/usr/bin/env python3
"""
Plot comparison of Original vs Flatfielded Dynamic Spectra.
Downsamples time to make plotting manageable.
"""

from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from common.real_data_paths import ff_fits_path, og_fits_path

# --- Constants ---
FF_FILE = ff_fits_path("L600877_SAP001_B027_ff.fits")
OG_FILE = og_fits_path("L600877_SAP001_B027.fits")
OUT_DIR = Path("plots_output")
DS_FACTOR = 100  # Downsample time by this factor

# A&A-style settings
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

def read_and_downsample(path, factor):
    with fits.open(path, memmap=False) as hdul:
        hdr = hdul[0].header
        # Shape (Time, Freq) based on previous check: (457728, 648)
        # We want to read it all? It's float32 ~ 1.2GB. That's fine for memory.
        data = hdul[0].data.astype(np.float32)
    
    # Check shape
    if data.shape[0] < data.shape[1]:
        data = data.T # ensure (time, freq) matches expected (457k, 648)
        
    # Downsample time axis
    # Reshape to (nt/factor, factor, nfreq) and mean
    nt, nf = data.shape
    new_nt = nt // factor
    
    data = data[:new_nt*factor, :]
    data = data.reshape(new_nt, factor, nf).mean(axis=1)
    
    # Axes
    dt = float(hdr.get("CDELT1", 0.0)) * factor
    df = float(hdr.get("CDELT2"))
    f0 = float(hdr.get("CRVAL2"))
    
    # Normalize freq to MHz if needed (heuristic)
    if f0 > 1e6: f0 /= 1e6; df /= 1e6
    
    freqs = f0 + np.arange(nf) * df
    times = np.arange(new_nt) * dt
    
    return data, times, freqs

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Reading and downsampling by {DS_FACTOR}...")
    d_og, t_og, f_og = read_and_downsample(OG_FILE, DS_FACTOR)
    d_ff, t_ff, f_ff = read_and_downsample(FF_FILE, DS_FACTOR)
    
    print("Plotting...")
    fig, axs = plt.subplots(1, 2, figsize=(12, 6), sharey=True, sharex=True)
    
    # Plot Original
    # Use percentiles for contrast
    vmin, vmax = np.nanpercentile(d_og, [1, 99])
    
    im0 = axs[0].imshow(d_og.T, aspect='auto', origin='lower',
                        extent=[t_og[0], t_og[-1], f_og[0], f_og[-1]],
                        vmin=vmin, vmax=vmax, cmap='viridis')
    axs[0].set_title("Original Data")
    axs[0].set_xlabel("Time (s)")
    axs[0].set_ylabel("Frequency (MHz)")
    fig.colorbar(im0, ax=axs[0], label="Counts")
    
    # Plot Flatfielded
    # Flatfielded should be around 1.0 ideally? Or maybe normalized to mean.
    # We'll check range.
    vmin_ff, vmax_ff = np.nanpercentile(d_ff, [1, 99])
    
    im1 = axs[1].imshow(d_ff.T, aspect='auto', origin='lower',
                        extent=[t_ff[0], t_ff[-1], f_ff[0], f_ff[-1]],
                        vmin=vmin_ff, vmax=vmax_ff, cmap='viridis')
    axs[1].set_title("Flatfielded Data")
    axs[1].set_xlabel("Time (s)")
    
    # If flatfielded is normalized, unit is Ratio/SNR
    fig.colorbar(im1, ax=axs[1], label="Intensity")
    
    print(f"Original Range: {vmin:.2f} - {vmax:.2f}")
    print(f"Flatfielded Range: {vmin_ff:.2f} - {vmax_ff:.2f}")

    plt.tight_layout()
    outfile = OUT_DIR / "dynspec_comparison.png"
    plt.savefig(outfile, dpi=150)
    print(f"Saved {outfile}")

if __name__ == "__main__":
    main()
