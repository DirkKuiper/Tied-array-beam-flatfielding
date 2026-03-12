#!/usr/bin/env python3
"""
Script to generate plots for Section 6 (Real Data) of the paper.
"""

from pathlib import Path
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from common.real_data_paths import sps_ff_dir, sps_og_dir

# Publication-ish serif look without LaTeX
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

# Where PRESTO outputs live
DIR_FF = sps_ff_dir()
DIR_OG = sps_og_dir()

# Controls for binning / visuals
DM_BIN   = 0.2     # pc cm^-3
SNR_BINS = np.arange(0, 25.5, 0.5)
HEXGRID  = 140     # hexbin density grid
SAVE_DIR = Path("plots_output")

def load_singlepulse_dir(d, verbose=True):
    """
    Reads all *.singlepulse files in folder d using numpy for speed.
    Supports lines like:
      A) SNR  time  sample  downfact  DM
      B) DM   SNR   time    sample    downfact
    Returns array (N,4): [SNR, time, DM, downfact].
    """
    d = Path(d)
    if not d.exists():
        print(f"[WARNING] Directory {d} does not exist. Returning empty array.")
        return np.empty((0,4), float)

    # Get list of files
    files = sorted(d.glob("*.singlepulse"))
    if not files:
        if verbose: print(f"[LOAD] No .singlepulse files found in {d}")
        return np.empty((0,4), float)

    # Pre-allocate list for arrays
    arrays = []
    
    for sp in files:
        try:
            # Load data, skipping comments
            # ndmin=2 ensures we always get 2D array even if one line
            data = np.loadtxt(sp, comments='#', ndmin=2)
            
            if data.size == 0:
                continue
                
            # Check shape
            if data.shape[1] < 5:
                continue

            # Detect format based on first row (assuming consistency within file)
            # A) SNR(0) time(1) sample(2) downfact(3) DM(4)
            # B) DM(0)  SNR(1)  time(2)   sample(3)   downfact(4)
            
            a0, a1 = data[0, 0], data[0, 1]
            
            # Heuristic from original script:
            # is_dm_first = (0 <= a1 < 1e4) and (abs(a0) < 1e5)
            # But wait, original script logic:
            # is_dm_first = (0 <= a1 < 1e4) and (abs(a0) < 1e5)
            # If DM is first (a0), it's usually < 10000. SNR (a1) is also usually < 10000.
            # If SNR is first (a0), it's < 10000. Time (a1) can be large.
            # Let's stick to the exact logic if possible, or simplify.
            # Original: is_dm_first = (0 <= a1 < 1e4) and (abs(a0) < 1e5)
            # This checks if 2nd col is "small positive" (SNR-like) and 1st col is "not huge" (DM-like)
            
            # Let's apply to the whole array or just assume based on first row for speed
            is_dm_first = (0 <= a1 < 1e4) and (abs(a0) < 1e5)
            
            if is_dm_first:
                # Format B: DM, SNR, time, sample, downfact
                # We want: SNR, time, DM, downfact
                # Cols: 1, 2, 0, 4
                selected = data[:, [1, 2, 0, 4]]
            else:
                # Format A: SNR, time, sample, downfact, DM
                # We want: SNR, time, DM, downfact
                # Cols: 0, 1, 4, 3
                selected = data[:, [0, 1, 4, 3]]
                
            arrays.append(selected)
            
        except Exception:
            continue

    if arrays:
        final_arr = np.concatenate(arrays, axis=0)
    else:
        final_arr = np.empty((0,4), float)

    if verbose:
        print(f"[LOAD] {d} : {final_arr.shape[0]} events")
    return final_arr

def dm_bins_for(arr, dm_bin=0.2):
    if arr.size == 0:
        return np.array([0.0, 1.0])
    dmin = np.floor(arr[:,2].min() / dm_bin) * dm_bin
    dmax = np.ceil (arr[:,2].max() / dm_bin) * dm_bin
    if dmax <= dmin:
        dmin, dmax = 0.0, 1.0
    return np.arange(dmin, dmax + dm_bin, dm_bin)

def cumulative_snr_vs_dm(arr, dm_bins):
    """Sum SNR per DM bin, then cumulative sum; return (centers, cumSNR)."""
    if arr.size == 0:
        return np.array([]), np.array([])
    dm = arr[:,2]; snr = arr[:,0]
    sums, _ = np.histogram(dm, bins=dm_bins, weights=snr)
    centers = 0.5*(dm_bins[:-1] + dm_bins[1:])
    cum = np.cumsum(sums)
    return centers, cum

def plot_snr_hist(arr, title, outname):
    fig, ax = plt.subplots(figsize=(6,4), dpi=160)
    if arr.size:
        ax.hist(arr[:,0], bins=SNR_BINS, histtype="step", linewidth=1.6)
    ax.set_xlabel("S/N")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(SAVE_DIR / outname, dpi=300)
    plt.close(fig)
    print(f"[PLOT] Saved {outname}")

def plot_overview(arr_ff, arr_og):
    """
    Generates the final overview plot (3x2 grid) comparing Original vs Flatfielded data.
    """
    print("[PLOT] Generating overview plot...")
    
    # --- Config specific to this plot ---
    DM0, DM_BAND = 45.2, 0.5
    DM_MIN, DM_MAX = 10.0, 100.0
    DM_BIN, SNR_MIN = 0.2, 5.0
    HEXSIZE, CMAP = 140, "plasma_r"

    # Update rcParams for this plot (though already set globally, good to ensure)
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "legend.frameon": False,
    })

    ARR_L = {"Original": arr_og, "Flatfielded": arr_ff}

    dm_bins = np.arange(DM_MIN, DM_MAX + DM_BIN, DM_BIN)
    dm_cent = 0.5 * (dm_bins[:-1] + dm_bins[1:])
    
    # Lambda functions for masks
    dm_mask = lambda dm: (dm >= DM_MIN) & (dm <= DM_MAX)
    snr_mask = lambda snr: (snr >= SNR_MIN)

    def per_dm_counts(arr):
        if arr.size == 0:
            return np.zeros(dm_cent.size, int)
        m = dm_mask(arr[:,2])
        return np.histogram(arr[m,2], bins=dm_bins)[0]

    counts = {label: per_dm_counts(arr) for label, arr in ARR_L.items()}

    # --- Figure ---
    fig, axs = plt.subplots(3, 2, figsize=(9.0, 7.0), dpi=180, constrained_layout=True)
    axs[0,0].set_title("Original", pad=4, fontweight="bold")
    axs[0,1].set_title("Flatfielded", pad=4, fontweight="bold")

    # --- Row 1: S/N histograms ---
    for j, label in enumerate(("Original", "Flatfielded")):
        ax, arr = axs[0, j], ARR_L[label]
        if arr.size:
            # Filter by SNR_MIN for this plot
            snr = arr[:,0][arr[:,0] >= SNR_MIN]
            if snr.size > 0:
                bins = np.arange(SNR_MIN, np.ceil(np.nanmax(snr))+0.5, 0.5)
                ax.hist(snr, bins=bins, histtype="step", lw=1.4)
                ax.set_yscale("log")
                ax.set_xlim(SNR_MIN, bins[-1])
        ax.set_xlabel("S/N")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.2, which="both", ls=":")

    # --- Row 2: counts vs DM ---
    for j, label in enumerate(("Original", "Flatfielded")):
        ax = axs[1, j]
        y = counts[label]
        ax.step(dm_cent, y, where="mid", lw=1.6)
        ax.plot(dm_cent, y, ".", ms=2.0)
        ax.set_xlim(DM_MIN, DM_MAX)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("DM (pc cm$^{-3}$)")
        ax.set_ylabel("Count")
        ax.axvspan(DM0 - DM_BAND, DM0 + DM_BAND, color="0.88", alpha=0.6, zorder=0)
        ax.axvline(DM0, color="0.25", ls="--", lw=1.0, zorder=10)
        ax.grid(alpha=0.25, ls=":", zorder=0)

    # --- Row 3: DM–time hexbins ---
    hbims = []
    
    # Pre-calculate vmin/vmax for shared colorbar using LogNorm logic
    # We need to find the global min (>=1) and max count across both datasets
    global_min_cnt = np.inf
    global_max_cnt = -np.inf

    for label in ("Original", "Flatfielded"):
        arr = ARR_L[label]
        if arr.size:
            m = dm_mask(arr[:,2]) & snr_mask(arr[:,0])
            if np.any(m):
                # We use a temporary hexbin to get the counts, or just trust matplotlib's autoscaling later
                # But to share colorbar properly with LogNorm, we should ideally know the range.
                # Let's let matplotlib handle the normalization object sharing if possible,
                # or just collect all counts.
                # Actually, hexbin doesn't return counts easily without plotting.
                # We will plot first, then adjust clim.
                pass

    for j, label in enumerate(("Original", "Flatfielded")):
        ax, arr = axs[2, j], ARR_L[label]
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("DM (pc cm$^{-3}$)")
        ax.set_ylim(DM_MIN, DM_MAX)
        
        if arr.size:
            m = dm_mask(arr[:,2]) & snr_mask(arr[:,0])
            if np.any(m):
                # Use LogNorm for actual counts on colorbar
                hb = ax.hexbin(arr[m,1], arr[m,2], gridsize=HEXSIZE, cmap=CMAP, mincnt=1, 
                               norm=matplotlib.colors.LogNorm(), rasterized=True)
                hbims.append(hb)
                
        ax.axhline(DM0, color="0.25", ls="--", lw=1.0, alpha=0.6, zorder=10)
        ax.grid(alpha=0.15, ls=":", zorder=0)

    # --- Unified colorbar ---
    if hbims:
        # Get global min/max from the hexbin objects
        # hb.get_array() returns the counts in each bin
        vmin = np.min([hb.get_array().min() for hb in hbims])
        vmax = np.max([hb.get_array().max() for hb in hbims])
        
        # Apply shared limits
        for hb in hbims:
            hb.set_clim(vmin=vmin, vmax=vmax)
            
        cbar = fig.colorbar(hbims[-1], ax=axs[2,:], orientation="horizontal", fraction=0.07, pad=0.12)
        cbar.set_label(r"$N$ (Count)")

    outname = "overview_plot.png"
    fig.savefig(SAVE_DIR / outname, dpi=300)
    plt.close(fig)
    print(f"[PLOT] Saved {outname}")

def main():
    # Ensure save directory exists
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Saving plots to {SAVE_DIR.resolve()}")

    print("Loading data...")
    # Load data
    arr_ff = load_singlepulse_dir(DIR_FF)
    arr_og = load_singlepulse_dir(DIR_OG)
    
    print("Generating plots...")
    # Generate individual S/N histograms
    plot_snr_hist(arr_ff, "S/N histogram — FF", "snr_hist_ff.png")
    plot_snr_hist(arr_og, "S/N histogram — OG", "snr_hist_og.png")
    
    # Generate overview plot
    plot_overview(arr_ff, arr_og)

    print("Done.")

if __name__ == "__main__":
    main()
