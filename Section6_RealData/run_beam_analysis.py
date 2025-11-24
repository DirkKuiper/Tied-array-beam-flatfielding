#!/usr/bin/env python3
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation, AltAz

from scipy.fftpack import fft, fftshift, fftfreq
import lofarantpos.db

# Import your existing weights function
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../common')))
from weights import compute_weights

# ==========================================
# 1. HELPER FUNCTIONS
# ==========================================

def channelize_block(froot, beamid, nspec, nsub, nchan, nspec_offset=0):
    nsamp_offset = nspec_offset * nchan * nsub * 4  # bytes
    nsamp = nspec * nchan * nsub

    cxr = np.fromfile(f"{froot}_B{beamid:03d}_S0_P000_bf.raw", dtype="float32",
                      offset=nsamp_offset, count=nsamp).reshape(-1, nsub)
    cxi = np.fromfile(f"{froot}_B{beamid:03d}_S1_P000_bf.raw", dtype="float32",
                      offset=nsamp_offset, count=nsamp).reshape(-1, nsub)
    cyr = np.fromfile(f"{froot}_B{beamid:03d}_S2_P000_bf.raw", dtype="float32",
                      offset=nsamp_offset, count=nsamp).reshape(-1, nsub)
    cyi = np.fromfile(f"{froot}_B{beamid:03d}_S3_P000_bf.raw", dtype="float32",
                      offset=nsamp_offset, count=nsamp).reshape(-1, nsub)

    cx = cxr + 1j * cxi
    cy = cyr + 1j * cyi

    # FFT across the fine channel axis length nchan then FFT shift to baseband ordering
    px = fftshift(fft(cx.reshape(nspec, nchan, -1), axis=1), axes=1).reshape(nspec, -1, order="F")
    py = fftshift(fft(cy.reshape(nspec, nchan, -1), axis=1), axes=1).reshape(nspec, -1, order="F")
    return px.astype(np.complex64), py.astype(np.complex64)

def fdd(I_t_nu, tsamp, nu_mhz, dm):
    # I_t_nu shape nsamp nchan nbeam_block
    nsamp = I_t_nu.shape[0]
    I_f_nu = np.fft.rfft(I_t_nu, axis=0)
    f = np.fft.rfftfreq(nsamp, tsamp)  # Hz
    
    # Cold plasma delay: align to highest frequency (delay=0 at max freq)
    tdm = dm * (nu_mhz**(-2) - np.max(nu_mhz)**(-2)) / 2.41e-4 
    
    # Broadcast dimensions correctly depending on input shape
    if I_t_nu.ndim == 3:
        phasor = np.exp(2j * np.pi * f[:, None, None] * tdm[None, :, None])
    else:
        phasor = np.exp(2j * np.pi * f[:, None] * tdm[None, :])
        
    I_t_nu_fdd = np.abs(np.fft.irfft(I_f_nu * phasor, axis=0))
    return I_t_nu_fdd

def simulate_incoherent_cut(pcen, ptab, loc, t, freq_samples_hz, stations):
    freq_samples = np.atleast_1d(freq_samples_hz).astype(np.float64)
    if freq_samples.ndim != 1:
        freq_samples = freq_samples.ravel()

    db = lofarantpos.db.LofarAntennaDatabase()
    acen = pcen.transform_to(AltAz(obstime=t, location=loc))
    atab = ptab.transform_to(AltAz(obstime=t, location=loc))

    lcen = np.sin(acen.az.rad) * np.cos(acen.alt.rad)
    mcen = np.cos(acen.az.rad) * np.cos(acen.alt.rad)
    ncen = np.sqrt(1 - lcen**2 - mcen**2) - 1.0

    ltab = np.sin(atab.az.rad) * np.cos(atab.alt.rad)
    mtab = np.cos(atab.az.rad) * np.cos(atab.alt.rad)
    ntab = np.sqrt(1 - ltab**2 - mtab**2) - 1.0

    dl, dm, dn = ltab - lcen, mtab - mcen, ntab - ncen
    nbeam = len(ptab)
    incoh = np.zeros(nbeam, dtype=np.float64)
    c = 299_792_458.0

    for st in stations:
        dip = db.hba_dipole_pqr(st)
        if dip is None or len(dip) == 0: continue
        p_d, q_d, r_d = np.asarray(dip, dtype=np.float64).T

        station_power = np.zeros(nbeam, dtype=np.float64)
        for fhz in freq_samples:
            scale = fhz / c
            u, v, w = p_d * scale, q_d * scale, r_d * scale
            phase = 2j * np.pi * (u[:, None] * dl[None, :] + v[:, None] * dm[None, :] + w[:, None] * dn[None, :])
            resp = np.exp(phase).sum(axis=0)
            station_power += np.abs(resp)**2
        station_power /= len(freq_samples)
        incoh += station_power
    return incoh

# ==========================================
# 2. DIAGNOSTIC PLOTTING FUNCTIONS
# ==========================================

def plot_diagnostics(px, w, ts_dedisp, waterfall, peak_idx, off_mask, freqs_mhz):
    """
    Generates 3 verification plots:
    1. Pulse Profile & Waterfall (Confirm detection)
    2. Phasor Plots (Confirm Coherence vs Randomness)
    3. Phase Histogram (Confirm Flatfielding Assumption)
    """
    print("\n--- Generaring Diagnostic Plots ---")
    
    # --- Plot 1: Pulse Profile & Waterfall ---
    fig = plt.figure(figsize=(10, 8))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1, 2])
    
    # Time Series
    ax0 = plt.subplot(gs[0])
    ax0.plot(ts_dedisp, 'k-', lw=0.8)
    ax0.axvline(peak_idx, color='r', ls='--', label=f'Peak @ {peak_idx}')
    ax0.set_title("1. Center Beam Detection (Dedispersed)")
    ax0.set_ylabel("Intensity")
    ax0.legend()
    
    # Waterfall (Zoomed around peak)
    ax1 = plt.subplot(gs[1])
    win = 300 # samples
    s, e = max(0, peak_idx - win), min(len(ts_dedisp), peak_idx + win)
    # Normalize waterfall
    wf_view = waterfall[s:e, :].T
    wf_view = (wf_view - np.mean(wf_view))/np.std(wf_view)
    
    ax1.imshow(wf_view, aspect='auto', origin='lower', cmap='inferno',
               extent=[s, e, freqs_mhz.min(), freqs_mhz.max()], vmin=-1, vmax=5)
    ax1.set_xlabel("Time Sample")
    ax1.set_ylabel("Frequency (MHz)")
    ax1.set_title("Dynamic Spectrum (Waterfall)")
    
    plt.tight_layout()
    plt.savefig("diag_1_detection.png")
    print("Saved diag_1_detection.png")
    plt.close()

    # --- Plot 2: Phasors (On vs Off) ---
    # Critical: For On-Source, use Highest Freq Channel to avoid dispersion delay!
    f_idx_high = -1 
    f_idx_mid  = px.shape[2] // 2
    
    # Get Voltages
    v_on = px[:, peak_idx, f_idx_high]
    w_on = w[:, f_idx_high, 0] # Center beam weights
    s_on = v_on * np.conj(w_on) # Steered
    
    # Off source (pick a time from the mask)
    off_idx = np.where(off_mask)[0][100] 
    v_off = px[:, off_idx, f_idx_mid]
    w_off = w[:, f_idx_mid, 0]
    s_off = v_off * np.conj(w_off)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, subplot_kw={'projection': 'polar'}, figsize=(10, 5))
    
    # On Source
    sum_on = np.sum(s_on)
    for i in range(len(s_on)):
        ax1.plot([0, np.angle(s_on[i])], [0, np.abs(s_on[i])], '-o', alpha=0.5)
    ax1.plot([0, np.angle(sum_on)], [0, np.abs(sum_on)], 'k-', lw=3, label='Sum')
    ax1.set_title(f"ON SOURCE (Time {peak_idx})\nHigh Freq (No Delay)")
    
    # Off Source
    sum_off = np.sum(s_off)
    for i in range(len(s_off)):
        ax2.plot([0, np.angle(s_off[i])], [0, np.abs(s_off[i])], '-o', alpha=0.5)
    ax2.plot([0, np.angle(sum_off)], [0, np.abs(sum_off)], 'k-', lw=3, label='Sum')
    ax2.set_title(f"OFF SOURCE (Time {off_idx})\nShould be random")
    
    plt.tight_layout()
    plt.savefig("diag_2_phasors.png")
    print("Saved diag_2_phasors.png")
    plt.close()
    
    # --- Plot 3: Phase Histogram (Flatfield Test) ---
    # Compare Ant 0 and Ant 3
    a0, a1 = 0, 3
    # Extract whole off-window for statistics
    off_indices = np.where(off_mask)[0]
    # Limit to 2000 samples to keep it fast
    if len(off_indices) > 2000: off_indices = off_indices[:2000]
    
    v0 = px[a0, off_indices, f_idx_mid] * np.conj(w[a0, f_idx_mid, 0])
    v1 = px[a1, off_indices, f_idx_mid] * np.conj(w[a1, f_idx_mid, 0])
    phase_diff = np.angle(v0 * np.conj(v1))
    
    plt.figure(figsize=(6, 4))
    plt.hist(phase_diff, bins=40, range=(-np.pi, np.pi), density=True, 
             color='skyblue', edgecolor='black', alpha=0.7)
    plt.axhline(1/(2*np.pi), color='r', ls='--', lw=2, label='Ideal Random')
    plt.xlabel("Phase Difference (rad)")
    plt.ylabel("Probability")
    plt.title(f"Noise Phase Distribution (Ant {a0} vs {a1})")
    plt.legend()
    plt.tight_layout()
    plt.savefig("diag_3_phase_hist.png")
    print("Saved diag_3_phase_hist.png")
    plt.close()


# ==========================================
# 3. MAIN SCRIPT
# ==========================================

if __name__ == "__main__":
    # --- Observation Settings ---
    tsamp = 5.12e-6
    isub = np.arange(201, 221)               
    freq = 100e6 + 195312.5 * isub           
    nchan, nsub, nant = 16, 20, 12
    nspec_offset = 384 * 8 * 6
    nspec = 128 * 8 * 6 # 6144 samples
    
    BEAM_BLOCK = 64
    DM = 26.75 # Target DM
    
    loc = EarthLocation(lon=6.86983 * u.deg, lat=52.9152 * u.deg, height=49.35 * u.m)
    pcen = SkyCoord(ra=53.247238, dec=54.791745, unit="deg", frame="icrs")
    t = Time("2025-09-19T07:56:00", format="isot", scale="utc") \
        + 0.5 * nspec * nchan * tsamp * u.s + nspec_offset * nchan * tsamp * u.s

    # --- Beam Grid ---
    nx, ny = 501, 1
    width = 20.0
    rxg, ryg = np.meshgrid(np.linspace(-width, width, nx), np.linspace(0,0,ny))
    rx, ry = rxg.ravel(), ryg.ravel()
    ptab = pcen.spherical_offsets_by(rx * u.deg, ry * u.deg)
    nbeam = len(ptab)
    center_beam_idx = int(np.argmin(rx**2 + ry**2))

    stations = ["CS002HBA0","CS002HBA1","CS003HBA0","CS003HBA1",
                "CS004HBA0","CS004HBA1","CS005HBA0","CS005HBA1",
                "CS006HBA0","CS006HBA1","CS007HBA0","CS007HBA1"]

    # --- Load Data ---
    print("Reading station data...")
    if not os.path.exists("px.npy"):
        px = np.zeros((nant, nspec, nsub * nchan), dtype="complex64")
        py = np.zeros((nant, nspec, nsub * nchan), dtype="complex64")
        for iant in range(nant):
            px[iant], py[iant] = channelize_block("L2054541_SAP000", iant, nspec, nsub, nchan, nspec_offset)
        np.save("px", px)
        np.save("py", py)
    else:
        px = np.load("px.npy")
        py = np.load("py.npy")

    nspec, nfreq = px.shape[1], px.shape[2]

    # Fine channel freqs
    freqsub = fftshift(fftfreq(nchan, d=tsamp))
    freqs = np.ravel(freq[:, None] + freqsub[None, :])
    freqs_mhz = freqs * 1e-6

    # --- Pre-compute Incoherent (Station) Beam Shape ---
    print("Simulating incoherent beam shape...")
    freq_samples = np.linspace(freqs.min(), freqs.max(), 5)
    incoh_sim = simulate_incoherent_cut(pcen, ptab, loc, t, freq_samples, stations)
    incoh_sim_norm = incoh_sim / (incoh_sim[center_beam_idx] + 1e-12)

    # --- Compute Weights ---
    print("Computing weights...")
    w = compute_weights(pcen, ptab, loc, t, freqs, stations)

    # =========================================================
    # STEP 1: PULSE DETECTION & DIAGNOSTICS (Center Beam Only)
    # =========================================================
    print("\n--- Step 1: Analyzing Center Beam ---")
    
    # Form center beam manually for inspection
    w_cen = w[:, :, center_beam_idx] # (nant, nfreq)
    
    # Beamform X and Y
    bf_x_cen = np.sum(px * w_cen[:, None, :].conj(), axis=0) # (nspec, nfreq)
    bf_y_cen = np.sum(py * w_cen[:, None, :].conj(), axis=0)
    s0_cen = (np.abs(bf_x_cen)**2 + np.abs(bf_y_cen)**2)
    
    # Dedisperse full resolution to find peak
    s0_cen_dd = fdd(s0_cen, tsamp * nchan, freqs_mhz, DM)
    ts_cen = np.mean(s0_cen_dd, axis=1)
    
    # Find Peak
    peak_idx = np.argmax(ts_cen)
    peak_snr = (ts_cen[peak_idx] - np.median(ts_cen)) / np.std(ts_cen)
    print(f"Found Pulse Peak at Index: {peak_idx} (S/N: {peak_snr:.1f})")
    
    # Define dynamic windows based on peak
    # Width of pulse window (in full res samples)
    win_width = 50 
    on_mask = np.abs(np.arange(nspec) - peak_idx) < win_width
    off_mask = ~on_mask
    
    # Run Diagnostics (Waterfall, Phasors, Histograms)
    # We pass the computed weights reshaped to allow slicing
    # Reshape w for the function: (nant, nfreq, 1) -> (nant, nfreq, 1)
    w_diag = w[:, :, center_beam_idx:center_beam_idx+1] 
    plot_diagnostics(px, w_diag, ts_cen, s0_cen_dd, peak_idx, off_mask, freqs_mhz)
    
    # =========================================================
    # STEP 2: FULL BEAMFORMING LOOP
    # =========================================================
    print("\n--- Step 2: Processing All Beams (Science Cut) ---")
    print(f"Using Pulse Window: {peak_idx} +/- {win_width} samples")
    
    coh_power_abs_all = np.zeros(nbeam, dtype=np.float64)
    
    # Scrunched settings for loop (matching original logic, but updated window)
    nbin = 6
    nspec_s = nspec // nbin
    
    # Convert high-res mask to scrunched mask for the loop
    # Reshape boolean mask to (nspec_s, nbin) and check if ANY sample in bin is ON
    on_mask_s = on_mask.reshape(nspec_s, nbin).any(axis=1)
    off_mask_s = ~on_mask_s

    bad_chans = set([97, 98, 99, 100, 101, 102, 103, 295, 296])

    for b0 in range(0, nbeam, BEAM_BLOCK):
        b1 = min(b0 + BEAM_BLOCK, nbeam)
        nb = b1 - b0
        
        # Accumulators
        bf_x = np.zeros((nspec, nfreq, nb), dtype=np.complex64)
        bf_y = np.zeros((nspec, nfreq, nb), dtype=np.complex64)

        w_blk = w[:, :, b0:b1]
        for i in range(nant):
            bf_x += px[i][:, :, None] * w_blk[i][None, :, :].conj()
            bf_y += py[i][:, :, None] * w_blk[i][None, :, :].conj()

        # Stokes I
        s0_blk = (bf_x.real**2 + bf_x.imag**2) + (bf_y.real**2 + bf_y.imag**2)
        del bf_x, bf_y

        # Time scrunch
        s0_blk = s0_blk.reshape(nspec_s, nbin, nfreq, nb).mean(axis=1)

        # Dedisperse (Time x Freq x Beam)
        s0_blk = fdd(s0_blk, tsamp * nchan * nbin, freqs_mhz, DM)

        # Channel Masking
        if bad_chans:
            good = np.ones(nfreq, dtype=bool)
            for ic in bad_chans:
                if 0 <= ic < nfreq: good[ic] = False
            s0_blk[:, ~good, :] = 0.0

        # Average over frequency -> (Time x Beam)
        ts_blk = s0_blk.mean(axis=1)

        # Calculate On - Off Power
        on_mean  = ts_blk[on_mask_s, :].mean(axis=0)
        off_mean = ts_blk[off_mask_s, :].mean(axis=0)
        
        coh_power_abs_all[b0:b1] = (on_mean - off_mean).astype(np.float64)
        
        print(f"  processed beams {b0}..{b1-1}")

    # =========================================================
    # STEP 3: FINAL PLOTS
    # =========================================================
    
    # Normalize the Coherent Beam cut for shape comparison
    coh_norm = coh_power_abs_all / (coh_power_abs_all[center_beam_idx] + 1e-12)

    plt.figure(figsize=(10, 5))
    plt.plot(rx, coh_norm, 'b-', lw=2, label='Coherent Beam (Observed)')
    plt.plot(rx, incoh_sim_norm, 'r--', lw=2, label='Station Beam (Simulated)')
    plt.axvline(0.0, color='k', ls=':', alpha=0.5)
    plt.xlabel("RA Offset (deg)")
    plt.ylabel("Normalized Power")
    plt.title("Beam Cut Comparison (Normalized)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig('result_normalized.png', dpi=180)
    plt.close()
    
    plt.figure(figsize=(10, 5))
    plt.plot(rx, coh_power_abs_all, 'b-', lw=2, label='Absolute Power (On-Off)')
    plt.xlabel("RA Offset (deg)")
    plt.ylabel("Absolute Power (Arbitrary Units)")
    plt.title("Beam Cut (Absolute)")
    plt.grid(alpha=0.3)
    plt.savefig('result_absolute.png', dpi=180)
    plt.close()

    print("\n=== PROCESSING COMPLETE ===")
    print("1. Check 'diag_1_detection.png': Ensure peak is visible and waterfall is vertical.")
    print("2. Check 'diag_2_phasors.png': Left plot should be a straight line (constructive).")
    print("3. Check 'diag_3_phase_hist.png': Should be flat (random noise).")
    print("4. Check 'result_normalized.png': Blue line should follow Red line shape if noise is sky-dominated.")