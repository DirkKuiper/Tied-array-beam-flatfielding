#!/usr/bin/env python3
import os
import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
from scipy.fftpack import fft, fftshift, fftfreq

# Import your existing weight function
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../common')))
from weights import compute_weights

def get_frequency_array(nchan, tsamp, freq_center_hz):
    """Reconstruct the exact fine-channel frequency array used in the main script."""
    freqsub = fftshift(fftfreq(nchan, d=tsamp)) 
    # Frequencies for the whole block (assuming we process the same subbands)
    # Note: We need the specific freqs corresponding to the saved px.npy
    # Based on your script:
    isub = np.arange(201, 221)
    freq_coarse = 100e6 + 195312.5 * isub
    freqs = np.ravel(freq_coarse[:, None] + freqsub[None, :])
    return freqs

def plot_phasor_spray(px, w, beam_idx, time_idx, freq_idx, title_prefix):
    """
    Plots the complex voltages of all antennas on a polar plot.
    """
    # Get data: Shape (nant, nspec, nfreq) -> select time and freq -> (nant,)
    raw_voltages = px[:, time_idx, freq_idx]
    
    # Get weights: Shape (nant, nfreq, nbeam) -> select freq and beam -> (nant,)
    weights = w[:, freq_idx, beam_idx]
    
    # Apply steering: The phase correction is the conjugate of the weight
    steered_voltages = raw_voltages * np.conj(weights)
    
    # Calculate the Beam Sum (Vector sum)
    beam_sum = np.sum(steered_voltages)
    
    fig = plt.figure(figsize=(6, 6))
    ax = plt.subplot(111, projection='polar')
    
    # Plot individual antennas
    for i in range(len(steered_voltages)):
        r = np.abs(steered_voltages[i])
        theta = np.angle(steered_voltages[i])
        ax.plot([0, theta], [0, r], '-o', alpha=0.5, label=f'Ant {i}' if i < 3 else None)
        
    # Plot the Resultant Vector (The Beam)
    r_sum = np.abs(beam_sum)
    theta_sum = np.angle(beam_sum)
    ax.plot([0, theta_sum], [0, r_sum], 'k-', lw=3, label='Beam Sum')
    
    ax.set_title(f"{title_prefix}\nTime: {time_idx}, FreqIdx: {freq_idx}", va='bottom')
    ax.grid(True, alpha=0.3)
    
    # If vectors are aligned, the sum (black line) will be long.
    # If random, the sum will be short relative to the number of antennas.
    return fig

def plot_phase_diff_hist(px, w, beam_idx, time_indices, freq_idx):
    """
    Plots histogram of phase differences between Antenna 0 and Antenna 1.
    If random, this should be flat (uniform).
    """
    # Select two antennas
    a0, a1 = 0, 3 # Picking 0 and 3 arbitrarily
    
    # Get time series
    v0 = px[a0, time_indices, freq_idx]
    v1 = px[a1, time_indices, freq_idx]
    
    w0 = w[a0, freq_idx, beam_idx]
    w1 = w[a1, freq_idx, beam_idx]
    
    # Steer them (remove geometric delay)
    s0 = v0 * np.conj(w0)
    s1 = v1 * np.conj(w1)
    
    # Phase difference: Angle of (s0 * conj(s1))
    phase_diff = np.angle(s0 * np.conj(s1))
    
    fig, ax = plt.subplots(figsize=(8, 5))
    n, bins, patches = ax.hist(phase_diff, bins=40, range=(-np.pi, np.pi), 
                               density=True, color='skyblue', edgecolor='black', alpha=0.7)
    
    # Plot ideal uniform line
    ax.axhline(1/(2*np.pi), color='r', linestyle='--', lw=2, label='Ideal Random')
    
    ax.set_xlabel("Phase Difference (radians)")
    ax.set_ylabel("Probability Density")
    ax.set_title(f"Phase Difference Distribution (Ant {a0} vs {a1})\nOff-Source Window")
    ax.legend()
    ax.set_xlim(-np.pi, np.pi)
    
    return fig

if __name__ == "__main__":
    # --- 1. Load Data ---
    if not os.path.exists("px.npy"):
        print("Error: px.npy not found. Please run your main script first to generate it.")
        exit()
        
    print("Loading data...")
    px = np.load("px.npy") # Shape: (nant, nspec, nfreq)
    # We only need X polarization (px) to test phase behavior
    
    nant, nspec, nfreq = px.shape
    print(f"Loaded dimensions: Ants={nant}, Time={nspec}, Freq={nfreq}")

    # --- 2. Setup Geometry & Weights (Copied from main script) ---
    print("Computing weights (for Center Beam only)...")
    
    # Settings
    tsamp = 5.12e-6
    nchan = 16
    loc = EarthLocation(lon=6.86983 * u.deg, lat=52.9152 * u.deg, height=49.35 * u.m)
    pcen = SkyCoord(ra=53.247238, dec=54.791745, unit="deg", frame="icrs")
    
    # Time (Must match main script exactly)
    nspec_offset = 384 * 8 * 6
    t = Time("2025-09-19T07:56:00", format="isot", scale="utc") \
        + 0.5 * nspec * nchan * tsamp * u.s + nspec_offset * nchan * tsamp * u.s
        
    stations = ["CS002HBA0","CS002HBA1","CS003HBA0","CS003HBA1",
                "CS004HBA0","CS004HBA1","CS005HBA0","CS005HBA1",
                "CS006HBA0","CS006HBA1","CS007HBA0","CS007HBA1"]

    # Frequencies
    freqs = get_frequency_array(nchan, tsamp, 0) # Reconstruct freq array

    # Define ONLY the center beam (0,0 offset) to save time
    # In your grid, the center beam was at index 250 (nx=501)
    # But here we just calculate weights for one direction: (0,0)
    ptab = pcen.spherical_offsets_by([0]*u.deg, [0]*u.deg) 
    
    # Compute weights
    # w shape will be (nant, nfreq, 1) because ptab has length 1
    w = compute_weights(pcen, ptab, loc, t, freqs, stations) 

    # --- 3. Define Windows ---
    # Based on your main script:
    # nspec_s = nspec // 6 (scrunched). 
    # On window: indices 130 to 180 in scrunched time.
    # To get raw indices, we multiply by 6.
    
    t_raw_on  = 155 * 6   # Approx center of pulse
    t_raw_off = 50 * 6    # clearly off pulse
    
    # For histogram, take a slice
    off_slice = np.arange(10*6, 100*6) 

    # Pick a frequency channel in the middle
    f_idx = nfreq // 2

    # --- 4. Generate Plots ---
    
    # A. Phasor Spray: ON SOURCE
    print("Plotting On-Source Phasors...")
    fig1 = plot_phasor_spray(px, w, 0, t_raw_on, f_idx, "ON SOURCE (Constructive)")
    fig1.savefig("phasor_on.png", dpi=150)
    plt.close(fig1)

    # B. Phasor Spray: OFF SOURCE
    print("Plotting Off-Source Phasors...")
    fig2 = plot_phasor_spray(px, w, 0, t_raw_off, f_idx, "OFF SOURCE (Random/Destructive)")
    fig2.savefig("phasor_off.png", dpi=150)
    plt.close(fig2)
    
    # C. Histogram
    print("Plotting Phase Histogram...")
    fig3 = plot_phase_diff_hist(px, w, 0, off_slice, f_idx)
    fig3.savefig("phasor_hist.png", dpi=150)
    plt.close(fig3)