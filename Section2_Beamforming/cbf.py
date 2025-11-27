#!/usr/bin/env python3
import os
import numpy as np
import matplotlib.pyplot as plt

import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation, AltAz

from scipy.fftpack import fft, fftshift, fftfreq

import lofarantpos.db

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../common')))
from weights import compute_weights
from paths import get_data_path

#  helpers 

def channelize_block(froot, beamid, nspec, nsub, nchan, nspec_offset=0):
    nsamp_offset = nspec_offset * nchan * nsub * 4  # bytes
    nsamp = nspec * nchan * nsub

    # Construct full paths for raw files using get_data_path
    f_b_s0 = get_data_path(f"{froot}_B{beamid:03d}_S0_P000_bf.raw")
    f_b_s1 = get_data_path(f"{froot}_B{beamid:03d}_S1_P000_bf.raw")
    f_b_s2 = get_data_path(f"{froot}_B{beamid:03d}_S2_P000_bf.raw")
    f_b_s3 = get_data_path(f"{froot}_B{beamid:03d}_S3_P000_bf.raw")

    cxr = np.fromfile(f_b_s0, dtype="float32",
                      offset=nsamp_offset, count=nsamp).reshape(-1, nsub)
    cxi = np.fromfile(f_b_s1, dtype="float32",
                      offset=nsamp_offset, count=nsamp).reshape(-1, nsub)
    cyr = np.fromfile(f_b_s2, dtype="float32",
                      offset=nsamp_offset, count=nsamp).reshape(-1, nsub)
    cyi = np.fromfile(f_b_s3, dtype="float32",
                      offset=nsamp_offset, count=nsamp).reshape(-1, nsub)

    cx = cxr + 1j * cxi
    cy = cyr + 1j * cyi

    # FFT across the fine channel axis length nchan then FFT shift to baseband ordering
    px = fftshift(fft(cx.reshape(nspec, nchan, -1), axis=1), axes=1).reshape(nspec, -1, order="F")
    py = fftshift(fft(cy.reshape(nspec, nchan, -1), axis=1), axes=1).reshape(nspec, -1, order="F")
    return px.astype(np.complex64), py.astype(np.complex64)

def fdd(I_t_nu, tsamp, nu_mhz, dm):
    # I_t_nu shape nsamp nchan nbeam_block
    nsamp, nchan, nbeam = I_t_nu.shape
    I_f_nu = np.fft.rfft(I_t_nu, axis=0)
    f = np.fft.rfftfreq(nsamp, tsamp)  # Hz
    # cold plasma delay using 2.41e-4 s per MHz squared form
    tdm = dm * (nu_mhz**(-2) - np.max(nu_mhz)**(-2)) / 2.41e-4  # seconds
    phasor = np.exp(2j * np.pi * f[:, None, None] * tdm[None, :, None])
    I_t_nu_fdd = np.abs(np.fft.irfft(I_f_nu * phasor, axis=0))
    return I_t_nu_fdd

def simulate_incoherent_cut(pcen, ptab, loc, t, freq_samples_hz, stations):
    """
    Build an incoherent beam profile (Σ |E_station|^2) across the beam grid using the same
    boresight and pointing geometry as the data beam-cut.
    """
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

    dl = ltab - lcen
    dm = mtab - mcen
    dn = ntab - ncen

    nbeam = len(ptab)
    incoh = np.zeros(nbeam, dtype=np.float64)
    c = 299_792_458.0

    for st in stations:
        dip = db.hba_dipole_pqr(st)
        if dip is None or len(dip) == 0:
            continue
        p_d, q_d, r_d = np.asarray(dip, dtype=np.float64).T

        station_power = np.zeros(nbeam, dtype=np.float64)
        for fhz in freq_samples:
            scale = fhz / c
            u = p_d * scale
            v = q_d * scale
            w = r_d * scale
            phase = 2j * np.pi * (u[:, None] * dl[None, :] +
                                  v[:, None] * dm[None, :] +
                                  w[:, None] * dn[None, :])
            resp = np.exp(phase).sum(axis=0)
            station_power += np.abs(resp)**2

        station_power /= len(freq_samples)
        incoh += station_power

    return incoh

if __name__ == "__main__":
    #  Observation settings 
    tsamp = 5.12e-6
    isub = np.arange(201, 221)               # 20 subbands
    freq = 100e6 + 195312.5 * isub           # subband centers Hz

    # Processing settings
    nchan = 16
    nspec_offset = 384 * 8 * 6
    nspec = 128 * 8 * 6                       # 6144
    nsub = 20
    nant = 12

    # Stream settings
    BEAM_BLOCK = 64                            # process this many beams at once
    SAVE_FULL_S0 = False                       # set True to memmap and save full dynamic cube

    # Location and pointing 
    loc = EarthLocation(lon=6.86983 * u.deg, lat=52.9152 * u.deg, height=49.35 * u.m)
    pcen = SkyCoord(ra=53.247238, dec=54.791745, unit="deg", frame="icrs")

    # Center time of this block
    t = Time("2025-09-19T07:56:00", format="isot", scale="utc") \
        + 0.5 * nspec * nchan * tsamp * u.s + nspec_offset * nchan * tsamp * u.s

    # Beam grid 
    nx, ny = 501, 1          # 1D cut with 501 points across RA
    width = 20.0             # span from minus 20 to plus 20 deg in RA
    rxg, ryg = np.meshgrid(np.linspace(-width, width, nx, endpoint=True),
                        np.linspace(0.0, 0.0, ny, endpoint=True))  # Dec fixed at 0
    rx, ry = rxg.ravel(), ryg.ravel()
    ptab = pcen.spherical_offsets_by(rx * u.deg, ry * u.deg)
    nbeam = len(ptab)

    center_beam = int(np.argmin(rx**2 + ry**2))

    #  Stations 
    stations = ["CS002HBA0","CS002HBA1",
                "CS003HBA0","CS003HBA1",
                "CS004HBA0","CS004HBA1",
                "CS005HBA0","CS005HBA1",
                "CS006HBA0","CS006HBA1",
                "CS007HBA0","CS007HBA1"]

    # Load or build per station spectra 
    print("Reading station channelized spectra...")
    px_file = get_data_path("px.npy")
    py_file = get_data_path("py.npy")
    
    if not os.path.exists(px_file):
        px = np.zeros((nant, nspec, nsub * nchan), dtype="complex64")
        py = np.zeros((nant, nspec, nsub * nchan), dtype="complex64")
        for iant in range(nant):
            px[iant], py[iant] = channelize_block("L2054541_SAP000", iant, nspec, nsub, nchan, nspec_offset)
        np.save(px_file, px)
        np.save(py_file, py)
    else:
        px = np.load(px_file)   # nant nspec nfreq
        py = np.load(py_file)

    nspec, nfreq = px.shape[1], px.shape[2]

    # Fine channel frequencies 
    freqsub = fftshift(fftfreq(nchan, d=tsamp))            # Hz offsets within subband
    freqs = np.ravel(freq[:, None] + freqsub[None, :])     # Hz length nfreq
    freqs_mhz = freqs * 1e-6

    # Simulated incoherent beam profile sampled on same grid (for comparison plots)
    freq_samples = np.linspace(freqs.min(), freqs.max(), 5)
    incoh_sim = simulate_incoherent_cut(pcen, ptab, loc, t, freq_samples, stations)
    incoh_sim_norm = incoh_sim / (incoh_sim[center_beam] + 1e-12)

    #  Weights 
    print("Computing weights...")
    w = compute_weights(pcen, ptab, loc, t, freqs, stations)  # nant nfreq nbeam complex64

    #  Optional memmap for full dynamic cube 
    if SAVE_FULL_S0:
        s0_mem = np.memmap('s0.dat', dtype='float32', mode='w+', shape=(nspec // 6, nfreq, nbeam))
    else:
        s0_mem = None

    # Streaming beamforming 
    print("Streaming beamforming in blocks...")
    nbin = 6
    nspec_s = nspec // nbin

    # channel mask
    bad_chans = set([97, 98, 99, 100, 101, 102, 103, 295, 296])

    # Incoherent absolute response computed once
    print("Computing incoherent absolute response...")
    station_power = np.zeros((nspec, nfreq), dtype=np.float32)
    for i in range(nant):
        station_power += (px[i].real**2 + px[i].imag**2) + (py[i].real**2 + py[i].imag**2)

    station_power_scrunched   = station_power.reshape(nspec_s, nbin, nfreq).mean(axis=1)
    station_power_dedispersed = fdd(station_power_scrunched[:, :, None],
                                    tsamp * nchan * nbin,
                                    freqs_mhz, 26.75)[:, :, 0]

    if bad_chans:
        good = np.ones(nfreq, dtype=bool)
        for ic in bad_chans:
            if 0 <= ic < nfreq:
                good[ic] = False
        station_power_dedispersed[:, ~good] = 0.0

    ts_incoh = station_power_dedispersed.mean(axis=1)

    time_idx  = np.arange(nspec_s)
    on_win    = (time_idx > 130) & (time_idx < 180)
    off_win   = ~on_win

    incoh_power_abs = ts_incoh[on_win].mean() - ts_incoh[off_win].mean()
    print(f"Incoherent on minus off power ≈ {incoh_power_abs:.6g}")

    # arrays for outputs
    s0max_all = np.zeros(nbeam, dtype=np.float32)
    coh_power_abs_all = np.zeros(nbeam, dtype=np.float64)

    # Loop over beam blocks
    for b0 in range(0, nbeam, BEAM_BLOCK):
        b1 = min(b0 + BEAM_BLOCK, nbeam)
        nb = b1 - b0

        # Accumulators nspec nfreq nb then discard after reduction
        bf_x = np.zeros((nspec, nfreq, nb), dtype=np.complex64)
        bf_y = np.zeros((nspec, nfreq, nb), dtype=np.complex64)

        # Sum over antennas
        w_blk = w[:, :, b0:b1]  # nant nfreq nb
        for i in range(nant):
            bf_x += px[i][:, :, None] * w_blk[i][None, :, :].conj()
            bf_y += py[i][:, :, None] * w_blk[i][None, :, :].conj()

        # Stokes I
        s0_blk = (bf_x.real**2 + bf_x.imag**2) + (bf_y.real**2 + bf_y.imag**2)
        del bf_x, bf_y

        # Time scrunch
        s0_blk = s0_blk.reshape(nspec_s, nbin, nfreq, nb).mean(axis=1)

        # Dedisperse
        s0_blk = fdd(s0_blk, tsamp * nchan * nbin, freqs_mhz, 26.75)

        # Mask and average in frequency to time series per beam
        if bad_chans:
            good = np.ones(nfreq, dtype=bool)
            for ic in bad_chans:
                if 0 <= ic < nfreq:
                    good[ic] = False
            s0_blk[:, ~good, :] = 0.0

        ts_blk = s0_blk.mean(axis=1)  # nspec_s nb

        # Off pulse normalization and max S/N selection
        time_idx = np.arange(nspec_s)
        c = (time_idx > 130) & (time_idx < 180)
        off = ~c

        # Absolute on minus off power per beam
        on_mean_coh  = ts_blk[c,  :].mean(axis=0)
        off_mean_coh = ts_blk[off, :].mean(axis=0)
        power_abs    = on_mean_coh - off_mean_coh
        coh_power_abs_all[b0:b1] = power_abs.astype(np.float64)

        # Existing z score path retained
        s0mean = ts_blk[off, :].mean(axis=0)
        s0std  = ts_blk[off, :].std(axis=0) + 1e-6
        z      = (ts_blk - s0mean[None, :]) / s0std[None, :]
        s0max_all[b0:b1] = z.max(axis=0).astype(np.float32)

        if s0_mem is not None:
            s0_mem[:, :, b0:b1] = s0_blk.astype(np.float32)

        del s0_blk, ts_blk

        print(f"  processed beams {b0}..{b1-1}")

    if s0_mem is not None:
        s0_mem.flush()
        np.save("s0_shape.npy", np.array([nspec_s, nfreq, nbeam], dtype=np.int64))

    # Normalized S/N cut as before
    norm = s0max_all[center_beam] + 1e-12
    P_norm = s0max_all / norm

    plt.figure(figsize=(9,4))
    plt.plot(rx, P_norm, '-', lw=1.5, label='Coherent beam (data)')
    plt.plot(rx, incoh_sim_norm, '--', lw=1.5, label='Simulated incoherent sum')
    plt.axvline(0.0, color='k', ls=':', alpha=0.6)
    plt.xlabel("RA offset (deg)   Dec offset equals 0 deg")
    plt.ylabel("Normalized response relative to center")
    plt.title("1D Beam Cut dedispersed")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('beam_cut_1D_normalized.png', dpi=180)
    plt.close()

    # Absolute power comparison coherent vs simulated incoherent
    rx_deg = rx
    coh_power = coh_power_abs_all
    incoh_sim_abs = incoh_sim

    plt.figure(figsize=(9,4))
    plt.plot(rx_deg, coh_power, '-', lw=1.5, label='Coherent beam (data)')
    plt.plot(rx_deg, incoh_sim_abs, '--', lw=1.5, label='Simulated incoherent sum')
    plt.axvline(0.0, color='k', ls=':', alpha=0.6)
    plt.title("1D Beam Cut (absolute on–off power)")
    plt.xlabel("Right Ascension offset (degrees)")
    plt.ylabel("On–off averaged power (arbitrary units)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('beam_cut_1D_absolute.png', dpi=180)
    plt.close()

    print("Done. Saved beam_cut_1D_normalized.png beam_cut_1D_absolute.png")
