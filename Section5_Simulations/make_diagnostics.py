#!/usr/bin/env python3
"""
make_diagnostics.py — generates flatfielding diagnostics and two prediction modes:
  (a) Pure forward prediction from geometry-only phase residuals (P_pred_geom)
  (b) Measurement-based rewrite using R_w (P_pred_Rw) — shown for reference

Outputs:
  - triad_beam###_npixXXXX.png             (Rw, P_meas, sum a_i)
  - triad_pred_beam###_npixXXXX.png        (P_meas, P_pred_geom, delta)
  - radial_beam###_npixXXXX.png            (profiles: P_meas vs P_pred_geom)
"""

import os
import sys
import yaml
import math
import argparse
import numpy as np
import matplotlib.pyplot as plt

import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, AltAz, EarthLocation
from astropy.io import fits

import lofarantpos.db
from lofarantpos.geo import localnorth_to_etrs

# A&A Style Settings (matching other paper plots)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 12,
    "text.usetex": False  # Use mathtext instead of latex for speed/compatibility
})

# ------------------------- Helpers -------------------------
def project(l0, b0, dl, db):
    radius = np.sqrt(dl * dl + db * db) * np.pi / 180.0
    position_angle = np.arctan2(dl, db)
    r = np.array([np.cos(radius),
                  np.sin(position_angle) * np.sin(radius),
                  np.cos(position_angle) * np.sin(radius)])
    cl, sl = np.cos(l0 * np.pi / 180.0), np.sin(l0 * np.pi / 180.0)
    Rl = np.array([[cl, -sl, 0],
                   [sl,  cl, 0],
                   [0,   0,  1]])
    cb, sb = np.cos(b0 * np.pi / 180.0), np.sin(b0 * np.pi / 180.0)
    Rb = np.array([[cb, 0, -sb],
                   [0,  1,  0],
                   [sb, 0,  cb]])
    r = Rb.dot(r); r = Rl.dot(r)
    l = np.arctan2(r[1], r[0]); b = np.arcsin(r[2])
    return l * 180.0 / np.pi, b * 180.0 / np.pi

def read_config(fname):
    with open(fname, "r") as fp:
        d = yaml.load(fp, Loader=yaml.FullLoader)
    t = Time(d["tstart"], format="isot", scale="utc")
    sra   = [dt["ra"] for dt in d["beams"]]
    sdec  = [dt["dec"] for dt in d["beams"]]
    beamids = [dt["beam_id"] for dt in d["beams"]]
    p = SkyCoord(ra=sra, dec=sdec, unit=("hourangle", "deg"), frame="icrs")
    return t, p, beamids

def voltage_beam(lgrid, mgrid, lbeam, mbeam, p, q, r, freq, weights):
    ngrid = np.sqrt(1 - lgrid**2 - mgrid**2) - 1.0
    nbeam = np.sqrt(1 - lbeam**2 - mbeam**2) - 1.0
    c = 299792458.0
    u, v, w = np.array([p, q, r]) * freq / c
    prod = 2j * np.pi * (u[:, None, None] * (lgrid - lbeam) +
                         v[:, None, None] * (mgrid - mbeam) +
                         w[:, None, None] * (ngrid - nbeam))
    return np.sum(weights * np.exp(prod), axis=0)

def nearest_pixel_to_direction(lk, mk, lgrid, mgrid):
    d2 = (lgrid - lk)**2 + (mgrid - mk)**2
    return np.unravel_index(np.argmin(d2), d2.shape)

def radial_profile(img, center, nbins=60):
    iyc, ixc = center
    yy, xx = np.indices(img.shape)
    r = np.sqrt((yy - iyc)**2 + (xx - ixc)**2)
    edges = np.linspace(0, r.max(), nbins + 1)
    which = np.digitize(r.ravel(), edges) - 1
    prof = np.array([img.ravel()[which == i].mean() for i in range(nbins)])
    rc = 0.5 * (edges[:-1] + edges[1:])
    return rc, prof

# ------------------------- Main -------------------------
def main():
    ap = argparse.ArgumentParser(description="Flatfielding diagnostics with two prediction modes")
    ap.add_argument("--config", required=True)
    ap.add_argument("--beam-index", type=int, default=0)
    ap.add_argument("--freq", type=float, default=150e6)
    ap.add_argument("--npix", type=int, default=1024)
    ap.add_argument("--width-deg", type=float, default=5.0)
    ap.add_argument("--outdir", default="figs")
    ap.add_argument("--cache", default="./flatfield-cache")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.cache,  exist_ok=True)

    # Location and config
    loc = EarthLocation(lon=6.86983 * u.deg, lat=52.9152 * u.deg, height=49.35 * u.m)
    t, ptab, beamids = read_config(args.config)
    assert 0 <= args.beam_index < len(beamids)
    pref = ptab[args.beam_index]

    # Build sky grid centered on chosen beam
    ra0, dec0 = pref.ra.deg, pref.dec.deg
    npix = args.npix
    wx = wy = args.width_deg
    tag = f"grid_ra{ra0:.6f}_dec{dec0:.6f}_npix{npix}_w{wx}"
    lgrid_f = os.path.join(args.cache, f"lgrid_{tag}.npy")
    mgrid_f = os.path.join(args.cache, f"mgrid_{tag}.npy")

    if (not args.no_cache) and os.path.exists(lgrid_f) and os.path.exists(mgrid_f):
        lgrid = np.load(lgrid_f); mgrid = np.load(mgrid_f)
    else:
        rx, ry = np.meshgrid(np.linspace(wx, -wx, npix),
                             np.linspace(-wy,  wy, npix))
        ragrid, decgrid = project(ra0, dec0, rx.ravel(), ry.ravel())
        pgrid = SkyCoord(ra=ragrid, dec=decgrid, unit="deg", frame="icrs")
        agrid = pgrid.transform_to(AltAz(obstime=t, location=loc)).reshape(npix, npix)
        lgrid = np.sin(agrid.az.rad) * np.cos(agrid.alt.rad)
        mgrid = np.cos(agrid.az.rad) * np.cos(agrid.alt.rad)
        if not args.no_cache:
            np.save(lgrid_f, lgrid); np.save(mgrid_f, mgrid)

    a0 = pref.transform_to(AltAz(obstime=t, location=loc))
    l0 = float(np.sin(a0.az.rad) * np.cos(a0.alt.rad))
    m0 = float(np.cos(a0.az.rad) * np.cos(a0.alt.rad))
    ngrid = np.sqrt(1 - lgrid**2 - mgrid**2) - 1.0
    n0    = float(np.sqrt(1 - l0**2 - m0**2) - 1.0)

    # Stations and per-station beams
    db = lofarantpos.db.LofarAntennaDatabase()
    stations = [
        "CS002HBA0","CS002HBA1","CS003HBA0","CS003HBA1",
        "CS004HBA0","CS004HBA1","CS005HBA0","CS005HBA1",
        "CS006HBA0","CS006HBA1","CS007HBA0","CS007HBA1",
    ]
    station_beams = np.zeros((len(stations), npix, npix), dtype=np.complex128)
    for i, st in enumerate(stations):
        p_d, q_d, r_d = db.hba_dipole_pqr(st).T
        station_beams[i] = voltage_beam(lgrid, mgrid, l0, m0, p_d, q_d, r_d, args.freq, weights=1.0)

    # Tied-array coherent sum (measurement)
    centre = db.phase_centres["CS002LBA"]
    etrs_to_xyz = localnorth_to_etrs(centre).T
    etrs_delta = np.array([db.phase_centres[s] for s in stations]) - centre
    p_stat, q_stat, r_stat = (etrs_to_xyz @ etrs_delta.T)  # meters

    S_map = voltage_beam(lgrid, mgrid, l0, m0, p_stat, q_stat, r_stat, args.freq, weights=station_beams)

    # Amplitude stats
    eps = 1e-30
    A1   = np.sum(np.abs(station_beams), axis=0)        # Σ a_i
    A2   = np.sum(np.abs(station_beams)**2, axis=0)     # Σ a_i^2
    Neff = (A1**2) / (A2 + eps)

    # Measured maps and “Rw rewrite”
    Rw     = np.abs(S_map) / (A1 + eps)
    P_meas = (np.abs(S_map)**2) / (A1**2 + eps)
    P_pred_Rw = 1.0/Neff + (1.0 - 1.0/Neff) * (Rw**2)   # reference rewrite

    # ---------------- NEW: Pure forward prediction from geometry-only phases ----------------
    # residual geometric phases for each station (no station-beam intrinsic phase)
    c = 299_792_458.0
    uu = p_stat * args.freq / c
    vv = q_stat * args.freq / c
    ww = r_stat * args.freq / c

    dl = lgrid - l0
    dm = mgrid - m0
    dn = ngrid - n0

    phase_res = 2.0j * np.pi * (uu[:, None, None] * dl +
                                vv[:, None, None] * dm +
                                ww[:, None, None] * dn)

    # Use *amplitude* weights a_i(l,m)=|E_i(l,m)|, but DO NOT include station-beam phases
    a = np.abs(station_beams)                            # (Nstat, npix, npix)
    num = np.sum(a * np.exp(phase_res), axis=0)          # Σ a_i e^{jδ_i}
    mu_w = num / (A1 + eps)                              # weighted mean phasor
    C_geom = np.abs(mu_w)**2                             # amplitude-weighted phase concentration

    P_pred_geom = 1.0/Neff + (1.0 - 1.0/Neff) * C_geom
    # ---------------------------------------------------------------------------------------

    # Plots
    iyc, ixc = nearest_pixel_to_direction(l0, m0, lgrid, mgrid)
    extent = [mgrid.min(), mgrid.max(), lgrid.min(), lgrid.max()]
    origin = "lower"

    # (1) Original tri-panel
    fig1, axs = plt.subplots(1, 3, figsize=(14, 4.2), dpi=150)
    im0 = axs[0].imshow(Rw, extent=extent, origin=origin, cmap="viridis", vmin=0, vmax=1)
    axs[0].plot(mgrid[iyc, ixc], lgrid[iyc, ixc], "w+", ms=10, mew=2)
    axs[0].set_title(r"Weighted coherence $R_w$"); axs[0].set_xlabel("m"); axs[0].set_ylabel("l")
    fig1.colorbar(im0, ax=axs[0], shrink=0.8)
    im1 = axs[1].imshow(P_meas, extent=extent, origin=origin, cmap="magma", vmin=0, vmax=1)
    axs[1].plot(mgrid[iyc, ixc], lgrid[iyc, ixc], "w+", ms=10, mew=2)
    axs[1].set_title(r"Normalized power $|S|^2/(\sum a_i)^2$"); axs[1].set_xlabel("m")
    fig1.colorbar(im1, ax=axs[1], shrink=0.8)
    im2 = axs[2].imshow(A1 / (A1.max() + eps), extent=extent, origin=origin, cmap="cividis", vmin=0, vmax=1)
    axs[2].plot(mgrid[iyc, ixc], lgrid[iyc, ixc], "w+", ms=10, mew=2)
    axs[2].set_title(r"Station amplitude sum $\sum a_i$ (norm.)"); axs[2].set_xlabel("m")
    fig1.colorbar(im2, ax=axs[2], shrink=0.8)
    fig1.tight_layout()
    f1 = os.path.join(args.outdir, f"triad_beam{args.beam_index:03d}_npix{npix}.png")
    fig1.savefig(f1, bbox_inches="tight", dpi=200); plt.close(fig1)

    # (2) NEW: Prediction comparison tri-panel
    delta = P_meas - P_pred_geom
    vminp, vmaxp = 0.0, 1.0
    fig3, axs3 = plt.subplots(1, 3, figsize=(14, 4.2), dpi=150)
    i0 = axs3[0].imshow(P_meas, extent=extent, origin=origin, cmap="magma", vmin=vminp, vmax=vmaxp)
    axs3[0].plot(mgrid[iyc, ixc], lgrid[iyc, ixc], "w+", ms=10, mew=2)
    axs3[0].set_title(r"$P_{\rm meas}$"); axs3[0].set_xlabel("m"); axs3[0].set_ylabel("l")
    fig3.colorbar(i0, ax=axs3[0], shrink=0.8)
    i1 = axs3[1].imshow(P_pred_geom, extent=extent, origin=origin, cmap="magma", vmin=vminp, vmax=vmaxp)
    axs3[1].plot(mgrid[iyc, ixc], lgrid[iyc, ixc], "w+", ms=10, mew=2)
    axs3[1].set_title(r"$P_{\rm pred,geom}$"); axs3[1].set_xlabel("m")
    fig3.colorbar(i1, ax=axs3[1], shrink=0.8)
    i2 = axs3[2].imshow(delta, extent=extent, origin=origin, cmap="coolwarm")
    axs3[2].plot(mgrid[iyc, ixc], lgrid[iyc, ixc], "k+", ms=10, mew=2)
    axs3[2].set_title(r"$P_{\rm meas}-P_{\rm pred,geom}$"); axs3[2].set_xlabel("m")
    fig3.colorbar(i2, ax=axs3[2], shrink=0.8)
    fig3.tight_layout()
    f3 = os.path.join(args.outdir, f"triad_pred_beam{args.beam_index:03d}_npix{npix}.png")
    fig3.savefig(f3, bbox_inches="tight", dpi=200); plt.close(fig3)

    # (3) Radial profiles: P_meas vs P_pred_geom (+ residual)
    rc,  Pm_prof   = radial_profile(P_meas,      (iyc, ixc))
    _,   Ppg_prof  = radial_profile(P_pred_geom, (iyc, ixc))
    _,   d_prof    = radial_profile(delta,       (iyc, ixc))

    Neff_global = ((A1**2) / (A2 + eps)).ravel()
    invNeff_mean = 1.0 / (Neff_global.mean() + eps)

    fig2, ax = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    ax[0].plot(rc, Pm_prof, label=r"$P_{\rm meas}$")
    ax[0].plot(rc, Ppg_prof, "--", label=r"$P_{\rm pred,geom}$")
    ax[0].axhline(invNeff_mean, color="gray", ls=":", lw=1, label=r"$\langle 1/N_{\rm eff}\rangle$")
    ax[0].set_ylim(0, 1.05); ax[0].set_xlabel("pixel radius"); ax[0].set_ylabel("Power (normalized)")
    ax[0].set_title(f"Normalized power vs offset (beam {args.beam_index})"); ax[0].legend()

    ax[1].plot(rc, d_prof, label="Residual: meas − pred")
    ax[1].axhline(0, color="gray", lw=1)
    ax[1].set_xlabel("pixel radius"); ax[1].set_ylabel("Δ power")
    ax[1].set_title("Prediction residual"); ax[1].legend()

    fig2.tight_layout()
    f2 = os.path.join(args.outdir, f"radial_beam{args.beam_index:03d}_npix{npix}.png")
    fig2.savefig(f2, bbox_inches="tight", dpi=200); plt.close(fig2)

    print(f"[ok] Wrote:\n  {f1}\n  {f3}\n  {f2}")

if __name__ == "__main__":
    main()