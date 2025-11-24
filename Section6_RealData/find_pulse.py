#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
from scipy.fftpack import fft, fftshift, fftfreq
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../common')))
from weights import compute_weights
import os

# --- 1. Helper Function: Coherent Dedispersion (FDD) ---
# Copied from your main script for consistency
def fdd(I_t_nu, tsamp, nu_mhz, dm):
    # I_t_nu shape: nsamp, nchan
    # We process 2D array here (Time x Freq)
    nsamp, nchan = I_t_nu.shape
    I_f_nu = np.fft.rfft(I_t_nu, axis=0)
    f = np.fft.rfftfreq(nsamp, tsamp)  # Hz
    
    # Cold plasma delay
    # We need to be careful with dimensions for broadcasting
    # nu_mhz is shape (nchan,)
    tdm = dm * (nu_mhz**(-2) - np.max(nu_mhz)**(-2)) / 2.41e-4
    
    # phasor shape: (nf, nchan)
    phasor = np.exp(2j * np.pi * f[:, None] * tdm[None, :])
    
    I_t_nu_fdd = np.abs(np.fft.irfft(I_f_nu * phasor, axis=0))
    return I_t_nu_fdd

def get_frequency_array(nchan, tsamp):
    freqsub = fftshift(fftfreq(nchan, d=tsamp)) 
    isub = np.arange(201, 221)
    freq_coarse = 100e6 + 195312.5 * isub
    freqs = np.ravel(freq_coarse[:, None] + freqsub[None, :])
    return freqs

if __name__ == "__main__":
    # --- Settings ---
    tsamp = 5.12e-6
    nchan = 16
    DM = 26.75 # The Dispersion Measure of your target
    
    # Load Data
    print("Loading data...")
    if not os.path.exists("px.npy"): raise FileNotFoundError("px.npy missing")
    px = np.load("px.npy")
    py = np.load("py.npy")
    nant, nspec, nfreq = px.shape
    
    # Load Weights (Center Beam Only)
    # We assume weights are roughly constant across this block for detection
    print("Computing beam weights...")
    loc = EarthLocation(lon=6.86983 * u.deg, lat=52.9152 * u.deg, height=49.35 * u.m)
    pcen = SkyCoord(ra=53.247238, dec=54.791745, unit="deg", frame="icrs")
    nspec_offset = 384 * 8 * 6
    t = Time("2025-09-19T07:56:00", format="isot", scale="utc") \
        + 0.5 * nspec * nchan * tsamp * u.s + nspec_offset * nchan * tsamp * u.s
    freqs = get_frequency_array(nchan, tsamp)
    ptab = pcen.spherical_offsets_by([0]*u.deg, [0]*u.deg)
    
    stations = ["CS002HBA0","CS002HBA1","CS003HBA0","CS003HBA1",
                "CS004HBA0","CS004HBA1","CS005HBA0","CS005HBA1",
                "CS006HBA0","CS006HBA1","CS007HBA0","CS007HBA1"]
    
    w = compute_weights(pcen, ptab, loc, t, freqs, stations) # (nant, nfreq, 1)
    w = w[:, :, 0] # Drop beam dim -> (nant, nfreq)

    # --- 2. Form the Coherent Beam (BF) ---
    print("Forming beam...")
    # We sum voltage * conjugate(weight)
    # Broadcasting: px (nant, nspec, nfreq) * w (nant, 1, nfreq)
    bf_x = np.sum(px * w[:, None, :].conj(), axis=0) # -> (nspec, nfreq)
    bf_y = np.sum(py * w[:, None, :].conj(), axis=0)
    
    # Compute Intensity (Stokes I)
    stokes_I = (np.abs(bf_x)**2 + np.abs(bf_y)**2)
    
    # --- 3. Dedisperse ---
    print(f"Dedispersing with DM={DM}...")
    freqs_mhz = freqs * 1e-6
    
    # NOTE: Dedispersion is computationally heavy on full res. 
    # We usually time-scrunch first, but for verification let's try full res
    # or scrunch slightly if memory is an issue.
    
    # Let's run FDD on the intensity data
    # stokes_I is (nspec, nfreq)
    dedispersed_I = fdd(stokes_I, tsamp * nchan, freqs_mhz, DM)
    
    # Collapse frequency to get Time Series
    time_series = np.mean(dedispersed_I, axis=1)
    
    # --- 4. Find the Peak ---
    peak_idx = np.argmax(time_series)
    peak_snr = (time_series[peak_idx] - np.median(time_series)) / np.std(time_series)
    
    print(f"Found Peak at Index: {peak_idx}")
    print(f"Peak S/N: {peak_snr:.2f}")
    
    # --- 5. Visualization ---
    plt.figure(figsize=(12, 8))
    
    # Plot 1: Time Series
    plt.subplot(2, 1, 1)
    plt.plot(time_series, color='k', lw=0.8)
    plt.axvline(peak_idx, color='r', linestyle='--', label=f'Peak @ {peak_idx}')
    plt.title(f"Dedispersed Time Series (DM={DM})")
    plt.ylabel("Intensity")
    plt.legend()
    plt.xlim(0, nspec)
    
    # Plot 2: Waterfall (Dynamic Spectrum) around the peak
    plt.subplot(2, 1, 2)
    
    # We zoom in: +/- 200 samples around peak
    start = max(0, peak_idx - 200)
    end = min(nspec, peak_idx + 200)
    
    # We plot the NON-dedispersed data to see the sweep, OR the dedispersed data to see the line.
    # Let's plot the Dedispersed data -> Should be a vertical line
    waterfall = dedispersed_I[start:end, :].T # Transpose so Time is X axis
    
    # Simple normalization for plotting
    waterfall = (waterfall - np.mean(waterfall)) / np.std(waterfall)
    
    plt.imshow(waterfall, aspect='auto', origin='lower', 
               extent=[start, end, freqs_mhz.min(), freqs_mhz.max()],
               cmap='inferno', vmin=-1, vmax=5)
    
    plt.title("Dedispersed Dynamic Spectrum (Waterfall)")
    plt.xlabel("Time Sample")
    plt.ylabel("Frequency (MHz)")
    
    plt.tight_layout()
    plt.savefig("verification_signal.png")
    print("Saved verification_signal.png")