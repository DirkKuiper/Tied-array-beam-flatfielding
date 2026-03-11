#!/usr/bin/env python3
"""
beam_layout.py

Self-contained script to plot weighted coherence R_w and normalized power |b_k|^2/(Σ A_i)^2
at the 74 TAB positions of a LOTAAS-like SAP (L600877), centred on PSR J0250+5854.
Outputs:
  - Figures/simulations/beam_layout.png
  - Figures/simulations/phase_concentration_offsets.png
"""

import os
import numpy as np
import matplotlib.pyplot as plt

import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, AltAz, EarthLocation

import lofarantpos.db
from lofarantpos.geo import localnorth_to_etrs

# A&A-style settings to match other paper plots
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

# Constants
LOC = EarthLocation(lon=6.86983 * u.deg, lat=52.9152 * u.deg, height=49.35 * u.m)
FREQ_HZ = 150e6
TSTART = Time("2017-07-30T04:59:00", format="isot", scale="utc")
J0250 = SkyCoord(ra="02:50:00", dec="58:54:00", unit=("hourangle", "deg"), frame="icrs")

# Embedded LOTAAS SAP1 layout (L600877)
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
    {"beam_id": "B012", "ra": "02:51:03", "dec": "59:13:51"},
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


def voltage_beam(lgrid, mgrid, lbeam, mbeam, p, q, r, freq_hz, weights):
    """Complex voltage beam on (l,m) grid."""
    ngrid = np.sqrt(1.0 - lgrid**2 - mgrid**2) - 1.0
    nbeam = np.sqrt(1.0 - lbeam**2 - mbeam**2) - 1.0
    c = 299_792_458.0
    u, v, w = np.array([p, q, r]) * freq_hz / c
    phase = 2j * np.pi * (u * (lgrid - lbeam) + v * (mgrid - mbeam) + w * (ngrid - nbeam))
    return np.sum(weights * np.exp(phase), axis=0)


def main():
    # Beam centres
    ptab = SkyCoord([b["ra"] for b in BEAMS], [b["dec"] for b in BEAMS],
                    unit=("hourangle", "deg"), frame="icrs")

    # Boresight direction for station beams (use J0250 for this plot)
    a0 = J0250.transform_to(AltAz(obstime=TSTART, location=LOC))
    l0 = float(np.sin(a0.az.rad) * np.cos(a0.alt.rad))
    m0 = float(np.cos(a0.az.rad) * np.cos(a0.alt.rad))
    n0 = float(np.sqrt(1.0 - l0**2 - m0**2) - 1.0)

    # Stations and per-station voltage at boresight
    db = lofarantpos.db.LofarAntennaDatabase()
    stations = [
        "CS002HBA0","CS002HBA1","CS003HBA0","CS003HBA1",
        "CS004HBA0","CS004HBA1","CS005HBA0","CS005HBA1",
        "CS006HBA0","CS006HBA1","CS007HBA0","CS007HBA1",
    ]
    A_i = []
    for st in stations:
        p_d, q_d, r_d = db.hba_dipole_pqr(st).T
        Vi = voltage_beam(l0, m0, l0, m0, p_d, q_d, r_d, FREQ_HZ, weights=1.0)
        A_i.append(np.abs(Vi))  # A_i = |V_i(l0,m0)|
    A_i = np.array(A_i)  # shape (N_a,)
    N_A = len(A_i)
    A1 = A_i.sum() + 1e-30

    # Station positions for phase residuals
    centre_pc = db.phase_centres["CS002LBA"]
    etrs_to_xyz = localnorth_to_etrs(centre_pc).T
    etrs_delta = np.array([db.phase_centres[s] for s in stations]) - centre_pc
    p_stat, q_stat, r_stat = (etrs_to_xyz @ etrs_delta.T)  # meters
    c = 299_792_458.0
    u = p_stat * FREQ_HZ / c
    v = q_stat * FREQ_HZ / c
    w = r_stat * FREQ_HZ / c

    def lm_from_coord(sc):
        aa = sc.transform_to(AltAz(obstime=TSTART, location=LOC))
        l = float(np.sin(aa.az.rad) * np.cos(aa.alt.rad))
        m = float(np.cos(aa.az.rad) * np.cos(aa.alt.rad))
        n = float(np.sqrt(1.0 - l**2 - m**2) - 1.0)
        return l, m, n

    def beam_metrics(sc):
        """δ_{ik} = 2π [u_i(l0-lk)+v_i(m0-mk)+w_i(n0-nk)]; R_w=|b_k|/ΣA_i; P_norm=R_w^2."""
        lk, mk, nk = lm_from_coord(sc)
        dphi = 2 * np.pi * (u * (l0 - lk) + v * (m0 - mk) + w * (n0 - nk))
        b_k = np.sum(A_i * np.exp(1j * dphi))
        Rw = np.abs(b_k) / A1
        Pn = (np.abs(b_k) ** 2) / (A1 ** 2)
        return Rw, Pn

    RA, DEC, Rw_all, Pnorm_all = [], [], [], []
    for sc in ptab:
        Rw, Pn = beam_metrics(sc)
        RA.append(sc.ra.deg)
        DEC.append(sc.dec.deg)
        Rw_all.append(Rw)
        Pnorm_all.append(Pn)

    RA = np.array(RA)
    DEC = np.array(DEC)
    Rw_all = np.array(Rw_all)
    Pnorm_all = np.array(Pnorm_all)

    # Phase concentration vs offset (geometry-only)
    offsets = []
    Rvals = []
    for sc in ptab:
        lk, mk, nk = lm_from_coord(sc)
        dphi = 2 * np.pi * (u * (l0 - lk) + v * (m0 - mk) + w * (n0 - nk))
        Rk = np.abs(np.mean(np.exp(1j * dphi)))  # (1/N_a) |Σ e^{jδ_ik}|
        offsets.append(sc.separation(J0250).radian)
        Rvals.append(Rk)
    offsets = np.array(offsets)
    Rvals = np.array(Rvals)

    # Plot: coherence and normalized power
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5), dpi=300)

    sc0 = axs[0].scatter(RA, DEC, c=Rw_all, cmap="viridis", s=80, edgecolor="k")
    axs[0].scatter(J0250.ra.deg, J0250.dec.deg, marker="*", s=40, c="red", label="PSR J0250")
    axs[0].set_xlabel("RA (deg)"); axs[0].set_ylabel("Dec (deg)")
    axs[0].set_title(r"$R_w(\ell,m) = |b_k| / \sum_i A_i$")
    c0 = fig.colorbar(sc0, ax=axs[0], fraction=0.046, pad=0.04)
    c0.set_label(r"$R_w$")
    axs[0].legend()

    sc1 = axs[1].scatter(RA, DEC, c=Pnorm_all, cmap="magma", s=80, edgecolor="k")
    axs[1].scatter(J0250.ra.deg, J0250.dec.deg, marker="*", s=40, c="red", label="PSR J0250")
    axs[1].set_xlabel("RA (deg)"); axs[1].set_ylabel("Dec (deg)")
    axs[1].set_title(r"$P_{\rm norm}(\ell,m) = |b_k|^2 / (\sum_i A_i)^2$")
    c1 = fig.colorbar(sc1, ax=axs[1], fraction=0.046, pad=0.04)
    c1.set_label(r"$P_{\rm norm}$")
    axs[1].legend()

    fig.tight_layout()

    # Save
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    outdir = os.path.join(repo_root, "Figures", "simulations")
    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, "beam_layout.png")
    fig.savefig(outfile, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {outfile}")

    # Plot: phase concentration vs. offset
    fig2, ax2 = plt.subplots(figsize=(6, 4), dpi=300)
    ax2.scatter(offsets, Rvals, s=40, c="C0", edgecolors="0.3", zorder=2)

    # Label a subset: closest to boresight, top-3 by R, and every 8th beam for context
    beam_ids = [b["beam_id"] for b in BEAMS]
    key_indices = {int(np.argmin(offsets))}
    key_indices.update(list(np.argsort(Rvals)[::-1][:3]))
    key_indices.update(range(0, len(beam_ids), 8))
    for idx in sorted(key_indices):
        ax2.text(offsets[idx], Rvals[idx], beam_ids[idx], fontsize=8,
                 ha="center", va="bottom", zorder=3)

    # Incoherent-floor reference line
    R_floor = 1.0 / np.sqrt(N_A)
    ax2.axhline(R_floor, color="gray", ls="--", lw=1.2, label=r"$1/\sqrt{N_a}$")

    ax2.set_xlabel("Offset from PSR J0250+5854 (rad)")
    ax2.set_ylabel(r"$R_k = \frac{1}{N_a}\left|\sum_i e^{j\delta_{ik}}\right|$")
    ax2.legend(loc="upper right", frameon=True, fontsize=9)

    fig2.tight_layout()
    outfile2 = os.path.join(outdir, "phase_concentration_offsets.png")
    fig2.savefig(outfile2, bbox_inches="tight", dpi=300)
    plt.close(fig2)
    print(f"Saved {outfile2}")

    # Plot: Correlation check (Rw vs Pnorm)
    fig3, ax3 = plt.subplots(figsize=(6, 5), dpi=300)
    
    # Rw vs Pnorm (should be y = x^2 exactly)
    ax3.scatter(Rw_all, Pnorm_all, c='k', alpha=0.5, label='Simulated Beams')
    
    # Analytic curve y = x^2
    x = np.linspace(0, 1, 100)
    ax3.plot(x, x**2, 'r--', label=r'$P = R_w^2$')
    
    ax3.set_xlabel(r"Weighted Coherence $R_w$")
    ax3.set_ylabel(r"Normalized Power $P_{\rm norm}$")
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_title("Coherence vs Power Correlation")

    fig3.tight_layout()
    outfile3 = os.path.join(outdir, "coherence_power_correlation.png")
    fig3.savefig(outfile3, bbox_inches="tight")
    plt.close(fig3)
    print(f"Saved {outfile3}")


if __name__ == "__main__":
    main()
