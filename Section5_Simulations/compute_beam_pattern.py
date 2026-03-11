#!/usr/bin/env python3
"""
compute_beam_pattern.py

Self-contained script to generate the boresight-centred diagnostics used
as Fig. 6 (coh_maps.png): weighted coherence R_w, normalized power P_norm,
and the primary-beam envelope sum a_i for one LOTAAS-like SAP.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, AltAz, EarthLocation

import lofarantpos.db
from lofarantpos.geo import localnorth_to_etrs

# A&A-ish style to match other paper plots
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

# ----------------------------- Constants -----------------------------
LOC = EarthLocation(lon=6.86983 * u.deg, lat=52.9152 * u.deg, height=49.35 * u.m)
FREQ_HZ = 150e6
WIDTH_DEG = 5.0           # half-width of the l,m grid
NPIX = 512                # keep memory reasonable for a quick standalone run

# LOTAAS SAP1 beam layout (embedded from L600877.yaml)
BEAMS = [
    {"beam_id": "B000", "ra": "02:51:03", "dec": "61:14:11"},
    {"beam_id": "B001", "ra": "02:59:18", "dec": "60:58:03"},
    {"beam_id": "B002", "ra": "03:05:02", "dec": "60:14:01"},
    {"beam_id": "B003", "ra": "03:06:43", "dec": "59:13:51"},
    {"beam_id": "B004", "ra": "03:04:14", "dec": "58:13:41"},
    {"beam_id": "B005", "ra": "02:58:30", "dec": "57:29:39"},
    {"beam_id": "B006", "ra": "02:51:03", "dec": "57:13:31"},
    {"beam_id": "B007", "ra": "02:43:35", "dec": "57:29:39"},
    {"beam_id": "B008", "ra": "02:37:51", "dec": "58:13:41"},
    {"beam_id": "B009", "ra": "02:35:22", "dec": "59:13:51"},
    {"beam_id": "B010", "ra": "02:37:03", "dec": "60:14:01"},
    {"beam_id": "B011", "ra": "02:48:19", "dec": "60:21:35"},
    {"beam_id": "B012", "ra": "02:51:03", "dec": "59:13:51"},  # central TAB
    {"beam_id": "B013", "ra": "02:51:03", "dec": "59:13:51"},
    {"beam_id": "B014", "ra": "02:51:03", "dec": "59:28:34"},
    {"beam_id": "B015", "ra": "02:52:43", "dec": "59:21:12"},
    {"beam_id": "B016", "ra": "02:52:42", "dec": "59:06:30"},
    {"beam_id": "B017", "ra": "02:51:03", "dec": "58:59:08"},
    {"beam_id": "B018", "ra": "02:49:23", "dec": "59:06:30"},
    {"beam_id": "B019", "ra": "02:49:23", "dec": "59:21:12"},
    {"beam_id": "B020", "ra": "02:51:03", "dec": "59:43:17"},
    {"beam_id": "B021", "ra": "02:52:43", "dec": "59:35:55"},
    {"beam_id": "B022", "ra": "02:54:23", "dec": "59:28:34"},
    {"beam_id": "B023", "ra": "02:54:22", "dec": "59:13:51"},
    {"beam_id": "B024", "ra": "02:54:20", "dec": "58:59:08"},
    {"beam_id": "B025", "ra": "02:52:41", "dec": "58:51:47"},
    {"beam_id": "B026", "ra": "02:51:03", "dec": "58:44:25"},
    {"beam_id": "B027", "ra": "02:49:24", "dec": "58:51:47"},
    {"beam_id": "B028", "ra": "02:47:45", "dec": "58:59:08"},
    {"beam_id": "B029", "ra": "02:47:43", "dec": "59:13:51"},
    {"beam_id": "B030", "ra": "02:47:42", "dec": "59:28:34"},
    {"beam_id": "B031", "ra": "02:49:22", "dec": "59:35:55"},
    {"beam_id": "B032", "ra": "02:51:03", "dec": "59:57:59"},
    {"beam_id": "B033", "ra": "02:52:44", "dec": "59:50:38"},
    {"beam_id": "B034", "ra": "02:54:25", "dec": "59:43:17"},
    {"beam_id": "B035", "ra": "02:56:05", "dec": "59:35:55"},
    {"beam_id": "B036", "ra": "02:56:03", "dec": "59:21:12"},
    {"beam_id": "B037", "ra": "02:56:00", "dec": "59:06:30"},
    {"beam_id": "B038", "ra": "02:55:58", "dec": "58:51:47"},
    {"beam_id": "B039", "ra": "02:54:19", "dec": "58:44:25"},
    {"beam_id": "B040", "ra": "02:52:40", "dec": "58:37:04"},
    {"beam_id": "B041", "ra": "02:51:03", "dec": "58:29:43"},
    {"beam_id": "B042", "ra": "02:49:25", "dec": "58:37:04"},
    {"beam_id": "B043", "ra": "02:47:46", "dec": "58:44:25"},
    {"beam_id": "B044", "ra": "02:46:07", "dec": "58:51:47"},
    {"beam_id": "B045", "ra": "02:46:05", "dec": "59:06:30"},
    {"beam_id": "B046", "ra": "02:46:03", "dec": "59:21:12"},
    {"beam_id": "B047", "ra": "02:46:00", "dec": "59:35:55"},
    {"beam_id": "B048", "ra": "02:47:40", "dec": "59:43:17"},
    {"beam_id": "B049", "ra": "02:49:21", "dec": "59:50:38"},
    {"beam_id": "B050", "ra": "02:51:03", "dec": "60:12:42"},
    {"beam_id": "B051", "ra": "02:52:45", "dec": "60:05:21"},
    {"beam_id": "B052", "ra": "02:54:26", "dec": "59:57:59"},
    {"beam_id": "B053", "ra": "02:56:07", "dec": "59:50:38"},
    {"beam_id": "B054", "ra": "02:57:47", "dec": "59:43:17"},
    {"beam_id": "B055", "ra": "02:57:44", "dec": "59:28:34"},
    {"beam_id": "B056", "ra": "02:57:41", "dec": "59:13:51"},
    {"beam_id": "B057", "ra": "02:57:38", "dec": "58:59:08"},
    {"beam_id": "B058", "ra": "02:57:35", "dec": "58:44:25"},
    {"beam_id": "B059", "ra": "02:55:56", "dec": "58:37:04"},
    {"beam_id": "B060", "ra": "02:54:18", "dec": "58:29:43"},
    {"beam_id": "B061", "ra": "02:52:40", "dec": "58:22:21"},
    {"beam_id": "B062", "ra": "02:51:03", "dec": "58:15:00"},
    {"beam_id": "B063", "ra": "02:49:25", "dec": "58:22:21"},
    {"beam_id": "B064", "ra": "02:47:48", "dec": "58:29:43"},
    {"beam_id": "B065", "ra": "02:46:09", "dec": "58:37:04"},
    {"beam_id": "B066", "ra": "02:44:30", "dec": "58:44:25"},
    {"beam_id": "B067", "ra": "02:44:27", "dec": "58:59:08"},
    {"beam_id": "B068", "ra": "02:44:24", "dec": "59:13:51"},
    {"beam_id": "B069", "ra": "02:44:21", "dec": "59:28:34"},
    {"beam_id": "B070", "ra": "02:44:18", "dec": "59:43:17"},
    {"beam_id": "B071", "ra": "02:45:58", "dec": "59:50:38"},
    {"beam_id": "B072", "ra": "02:47:39", "dec": "59:57:59"},
    {"beam_id": "B073", "ra": "02:49:20", "dec": "60:05:21"},
]
TSTART = Time("2017-07-30T04:59:00", format="isot", scale="utc")

# ----------------------------- Helpers -----------------------------
def project(l0, b0, dl, db):
    """Rotate offsets (dl,db) about (l0,b0) on the sphere."""
    radius = np.hypot(dl, db) * np.pi / 180.0
    position_angle = np.arctan2(dl, db)
    r = np.array([np.cos(radius),
                  np.sin(position_angle) * np.sin(radius),
                  np.cos(position_angle) * np.sin(radius)])
    cl, sl = np.cos(np.deg2rad(l0)), np.sin(np.deg2rad(l0))
    Rl = np.array([[cl, -sl, 0],
                   [sl,  cl, 0],
                   [0,   0,  1]])
    cb, sb = np.cos(np.deg2rad(b0)), np.sin(np.deg2rad(b0))
    Rb = np.array([[cb, 0, -sb],
                   [0,  1,  0],
                   [sb, 0,  cb]])
    r = Rb.dot(r)
    r = Rl.dot(r)
    l = np.arctan2(r[1], r[0])
    b = np.arcsin(r[2])
    return np.rad2deg(l), np.rad2deg(b)

def voltage_beam(lgrid, mgrid, lbeam, mbeam, p, q, r, freq_hz, weights):
    """Compute complex voltage pattern for one beam on the (l,m) grid."""
    ngrid = np.sqrt(1.0 - lgrid**2 - mgrid**2) - 1.0
    nbeam = np.sqrt(1.0 - lbeam**2 - mbeam**2) - 1.0
    c = 299_792_458.0
    u, v, w = np.array([p, q, r]) * freq_hz / c
    phase = 2j * np.pi * (u[:, None, None] * (lgrid - lbeam) +
                          v[:, None, None] * (mgrid - mbeam) +
                          w[:, None, None] * (ngrid - nbeam))
    return np.sum(weights * np.exp(phase), axis=0)

def imshow_pixel_center(idx, shape, extent):
    """Return the rendered pixel center used by imshow for array index idx."""
    i, j = idx
    ny, nx = shape
    left, right, bottom, top = extent
    x = left + (j + 0.5) * (right - left) / nx
    y = bottom + (i + 0.5) * (top - bottom) / ny
    return x, y

# ----------------------------- Main -----------------------------
def main():
    # Beam positions and central TAB
    ptab = SkyCoord([b["ra"] for b in BEAMS],
                    [b["dec"] for b in BEAMS],
                    unit=("hourangle", "deg"), frame="icrs")
    centre = ptab[12]  # chosen boresight / central TAB

    # Build l,m grid about the centre
    ra0, dec0 = centre.ra.deg, centre.dec.deg
    rx, ry = np.meshgrid(np.linspace(WIDTH_DEG, -WIDTH_DEG, NPIX),
                         np.linspace(-WIDTH_DEG, WIDTH_DEG, NPIX))
    ragrid, decgrid = project(ra0, dec0, rx.ravel(), ry.ravel())
    pgrid = SkyCoord(ra=ragrid, dec=decgrid, unit="deg", frame="icrs")
    agrid = pgrid.transform_to(AltAz(obstime=TSTART, location=LOC)).reshape(NPIX, NPIX)
    lgrid = np.sin(agrid.az.rad) * np.cos(agrid.alt.rad)
    mgrid = np.cos(agrid.az.rad) * np.cos(agrid.alt.rad)

    a0 = centre.transform_to(AltAz(obstime=TSTART, location=LOC))
    l0 = float(np.sin(a0.az.rad) * np.cos(a0.alt.rad))
    m0 = float(np.cos(a0.az.rad) * np.cos(a0.alt.rad))

    # Station beams (12 HBA halves)
    db = lofarantpos.db.LofarAntennaDatabase()
    stations = [
        "CS002HBA0","CS002HBA1","CS003HBA0","CS003HBA1",
        "CS004HBA0","CS004HBA1","CS005HBA0","CS005HBA1",
        "CS006HBA0","CS006HBA1","CS007HBA0","CS007HBA1",
    ]
    station_beams = np.zeros((len(stations), NPIX, NPIX), dtype=np.complex64)
    for i, st in enumerate(stations):
        p_d, q_d, r_d = db.hba_dipole_pqr(st).T
        station_beams[i] = voltage_beam(lgrid, mgrid, l0, m0, p_d, q_d, r_d, FREQ_HZ, weights=1.0)

    # Tied-array coherent sum
    centre_pc = db.phase_centres["CS002LBA"]
    etrs_to_xyz = localnorth_to_etrs(centre_pc).T
    etrs_delta = np.array([db.phase_centres[s] for s in stations]) - centre_pc
    p_stat, q_stat, r_stat = (etrs_to_xyz @ etrs_delta.T)
    S_map = voltage_beam(lgrid, mgrid, l0, m0, p_stat, q_stat, r_stat, FREQ_HZ, weights=station_beams)

    # Diagnostics
    eps = 1e-30
    # A_i ≡ |V_i(l0,m0)| per station (absorbed into station_beams amplitudes)
    A1 = np.sum(np.abs(station_beams), axis=0)              # Σ A_i
    Rw = np.abs(S_map) / (A1 + eps)                         # R_w = |b| / Σ A_i
    P_norm = (np.abs(S_map)**2) / (A1**2 + eps)             # P_norm = |b|^2 / (Σ A_i)^2
    envelope = A1 / (A1.max() + eps)                        # normalized Σ A_i map

    # Plot
    extent = [mgrid.min(), mgrid.max(), lgrid.min(), lgrid.max()]
    origin = "lower"
    peak_rw = np.unravel_index(np.argmax(Rw), Rw.shape)
    peak_p = np.unravel_index(np.argmax(P_norm), P_norm.shape)
    peak_env = np.unravel_index(np.argmax(envelope), envelope.shape)
    peak_rw_xy = imshow_pixel_center(peak_rw, Rw.shape, extent)
    peak_p_xy = imshow_pixel_center(peak_p, P_norm.shape, extent)
    peak_env_xy = imshow_pixel_center(peak_env, envelope.shape, extent)

    fig, axs = plt.subplots(1, 3, figsize=(11, 4), dpi=200)
    im0 = axs[0].imshow(Rw, extent=extent, origin=origin, cmap="viridis", vmin=0, vmax=1)
    axs[0].plot(peak_rw_xy[0], peak_rw_xy[1], marker="o", ms=10, mfc="none", mec="white", mew=2, linestyle="none")
    axs[0].set_title(r"$R_w(\ell,m) = |b_k| / \sum_i A_i$")
    axs[0].set_xlabel("m"); axs[0].set_ylabel("l")
    c0 = fig.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)
    c0.set_label(r"$R_w$")

    im1 = axs[1].imshow(P_norm, extent=extent, origin=origin, cmap="magma", vmin=0, vmax=1)
    axs[1].plot(peak_p_xy[0], peak_p_xy[1], marker="o", ms=10, mfc="none", mec="white", mew=2, linestyle="none")
    axs[1].set_title(r"$P_{\rm norm}(\ell,m) = |b_k|^2 / (\sum_i A_i)^2$")
    axs[1].set_xlabel("m"); axs[1].set_ylabel("l")
    c1 = fig.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)
    c1.set_label(r"$P_{\rm norm}$")

    im2 = axs[2].imshow(envelope, extent=extent, origin=origin, cmap="cividis", vmin=0, vmax=1)
    axs[2].plot(peak_env_xy[0], peak_env_xy[1], marker="o", ms=10, mfc="none", mec="white", mew=2, linestyle="none")
    axs[2].set_title(r"Station envelope $\sum_i A_i$ (normalized)")
    axs[2].set_xlabel("m"); axs[2].set_ylabel("l")
    c2 = fig.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.04)
    c2.set_label(r"$\sum A_i / \max(\sum A_i)$")

    fig.tight_layout()

    # Save to the expected figure path
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    outdir = os.path.join(repo_root, "Figures", "simulations")
    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, "coh_maps.png")
    fig.savefig(outfile, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {outfile}")

if __name__ == "__main__":
    main()
