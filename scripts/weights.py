#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt

import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, AltAz, EarthLocation
from astropy.io import fits

import lofarantpos.db
from lofarantpos.geo import localnorth_to_etrs, geographic_array_from_xyz, xyz_from_geographic

def project(l0, b0, dl, db):
    # Radius and position angle
    radius = np.sqrt(dl * dl + db * db) * np.pi / 180
    position_angle = np.arctan2(dl, db)
    
    # To vector
    r = np.array([np.cos(radius), 
                  np.sin(position_angle) * np.sin(radius),
                  np.cos(position_angle) * np.sin(radius)])

    # Rotation matrices
    cl, sl = np.cos(l0 * np.pi / 180), np.sin(l0 * np.pi / 180)
    Rl = np.array([[cl, -sl, 0],
                    [sl, cl, 0],
                    [0, 0, 1]])
    cb, sb = np.cos(b0 * np.pi / 180), np.sin(b0 * np.pi / 180)
    Rb = np.array([[cb, 0, -sb],
                     [0, 1, 0],
                     [sb, 0, cb]])

    # Apply rotations
    r = Rb.dot(r)
    r = Rl.dot(r)

    # Back to angles
    l = np.arctan2(r[1], r[0]) 
    b = np.arcsin(r[2]) 

    return l * 180 / np.pi, b * 180 / np.pi


def compute_weights(pcen, ptab, loc, t, freq, stations):
    # Convert positions to AltAz
    acen = pcen.transform_to(AltAz(obstime=t, location=loc))
    atab = ptab.transform_to(AltAz(obstime=t, location=loc))

    # Convert to lmn
    lcen, mcen = np.sin(acen.az.rad) * np.cos(acen.alt.rad), np.cos(acen.az.rad) * np.cos(acen.alt.rad)
    ltab, mtab = np.sin(atab.az.rad) * np.cos(atab.alt.rad), np.cos(atab.az.rad) * np.cos(atab.alt.rad)
    ncen = np.sqrt(1 - lcen**2 - mcen**2) -1
    ntab = np.sqrt(1 - ltab**2 - mtab**2) -1
    
    # Antenna positions
    db = lofarantpos.db.LofarAntennaDatabase()

    # Phase centre
    centre = db.phase_centres["CS002LBA"]
    etrs_to_xyz = localnorth_to_etrs(centre).T

    # Compute pqr
    etrs_delta = np.array([db.phase_centres[station] for station in stations]) - centre
    p, q, r = (etrs_to_xyz @ etrs_delta.T)

    # Speed of light (in m/s)
    c = 299792458.0

    # lmn-uvw product
    uu, vv, ww = np.array([p, q, r])[:, :, np.newaxis] * freq[np.newaxis, np.newaxis, :] / c
    w = np.exp(2j * np.pi * (uu[:, :, np.newaxis] * (ltab - lcen)[np.newaxis, np.newaxis, :] +
                             vv[:, :, np.newaxis] * (mtab - mcen)[np.newaxis, np.newaxis, :] +
                             ww[:, :, np.newaxis] * (ntab - ncen)[np.newaxis, np.newaxis, :]))

    return w
    
if __name__ == "__main__":
    # Location
    loc = EarthLocation(lon=6.86983 * u.deg,
                        lat=52.9152 * u.deg,
                        height=49.35 * u.m)

    # Boresight
    pcen = SkyCoord(ra=53.247238, dec=54.791745, unit="deg", frame="icrs")

    # Time
    t = Time("2025-09-19T07:56:00", format="isot", scale="utc")

    # Frequencies
    freq = 100e6 + 195312.5 * np.arange(201, 221)

    # Beam offsets (deg)
    rx, ry = np.array([0, 0, 0, -0.25]), np.array([-5.5, 0.0, 0.5, 0.])
    
    # Additional tab
    ptab = pcen.spherical_offsets_by(rx * u.deg, ry * u.deg)

    # Input stations
    stations = ["CS002HBA0", "CS002HBA1",
                "CS003HBA0", "CS003HBA1",
                "CS004HBA0", "CS004HBA1",
                "CS005HBA0", "CS005HBA1",
                "CS006HBA0", "CS006HBA1",
                "CS007HBA0", "CS007HBA1"]

    
    w = compute_weights(pcen, ptab, loc, t, freq, stations)

    nant, nchan, ntab = w.shape
    
    fig, axes = plt.subplots(2, 2)

    for i, ax in enumerate(axes.ravel()):
        ax.imshow(np.angle(w[:, :, i]), vmin=-np.pi, vmax=np.pi)

    plt.show()