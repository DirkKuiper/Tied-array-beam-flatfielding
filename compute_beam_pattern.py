#!/usr/bin/env python3
import yaml
import tqdm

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



def read_config(fname):
    with open(fname, "r") as fp:
        d = yaml.load(fp, Loader=yaml.FullLoader)

    t = Time(d["tstart"], format="isot", scale="utc")

    sra = [dt["ra"] for dt in d["beams"]]
    sdec = [dt["dec"] for dt in d["beams"]]
    beamids = [dt["beam_id"] for dt in d["beams"]]
    
    p = SkyCoord(ra=sra, dec=sdec, unit=("hourangle", "deg"), frame="icrs")

    return t, p, beamids
    
def voltage_beam(lgrid, mgrid, lbeam, mbeam, p, q, r, freq, weights):
    # n-coordinates
    ngrid = np.sqrt(1 - lgrid**2 - mgrid**2) - 1
    nbeam = np.sqrt(1 - lbeam**2 - mbeam**2) - 1

    # Speed of light (in m/s)
    c = 299792458.0

    # lmn-uvw product
    u, v, w = np.array([p, q, r]) * freq / c
    prod = 2j * np.pi * (u[:, np.newaxis, np.newaxis] * (lgrid - lbeam) +
                         v[:, np.newaxis, np.newaxis] * (mgrid - mbeam) +
                         w[:, np.newaxis, np.newaxis] * (ngrid - nbeam))
    return np.sum(weights * np.exp(prod), axis=0)

if __name__ == "__main__":
    fname = "L652970.yaml"

    # Read beam positions and observation time
    t, ptab, beamids = read_config(fname)
    nbeam = len(beamids)
    print(nbeam)
    # Reference position
    p0 = ptab[12]


    # Location
    loc = EarthLocation(lon=6.86983 * u.deg,
                        lat=52.9152 * u.deg,
                        height=49.35 * u.m)

    
    # Generate grid
    wx, wy = 5, 5
    npix = 1024
    
    rx, ry = np.meshgrid(np.linspace(wx, -wx, npix),
                         np.linspace(-wy, wy, npix))
    ra0, dec0 = p0.ra.degree, p0.dec.degree
    ragrid, decgrid = project(ra0, dec0, rx.ravel(), ry.ravel())
    pgrid = SkyCoord(ra=ragrid, dec=decgrid, unit="deg", frame="icrs")
    agrid = pgrid.transform_to(AltAz(obstime=t, location=loc)).reshape(npix, npix)
    lgrid, mgrid = np.sin(agrid.az.rad) * np.cos(agrid.alt.rad), np.cos(agrid.az.rad) * np.cos(agrid.alt.rad)

    # Boresight
    a0 = p0.transform_to(AltAz(obstime=t, location=loc))
    l0, m0 = np.sin(a0.az.rad) * np.cos(a0.alt.rad), np.cos(a0.az.rad) * np.cos(a0.alt.rad)

    # Antenna positions
    db = lofarantpos.db.LofarAntennaDatabase()

    # Frequency (in Hz)
    freq = 150e6

    # Phase centre
    centre = db.phase_centres["CS002LBA"]
    etrs_to_xyz = localnorth_to_etrs(centre).T

    stations = ["CS002HBA0", "CS002HBA1",
                "CS003HBA0", "CS003HBA1",
                "CS004HBA0", "CS004HBA1",
                "CS005HBA0", "CS005HBA1",
                "CS006HBA0", "CS006HBA1",
                "CS007HBA0", "CS007HBA1"]
    
    # Compute station beams
    station_beams = np.zeros((len(stations), npix, npix), dtype=np.complex128)
    for i, station in enumerate(tqdm.tqdm(stations)):
        # Get antenna positions
        p, q, r = db.hba_dipole_pqr(station).T

        # Compute beam
        station_beams[i] = voltage_beam(lgrid, mgrid, l0, m0, p, q, r, freq, 1.0)

    fits.PrimaryHDU(data=np.real(station_beams).astype("float32")).writeto("station_beams_real.fits", overwrite=True)
    fits.PrimaryHDU(data=np.imag(station_beams).astype("float32")).writeto("station_beams_imag.fits", overwrite=True)
        
    # Compute tied-array beams
    atab = ptab.transform_to(AltAz(obstime=t, location=loc))
    ltab, mtab = np.sin(atab.az.rad) * np.cos(atab.alt.rad), np.cos(atab.az.rad) * np.cos(atab.alt.rad)

    # Get station positions with respect to CS002LBA
    centre = db.phase_centres["CS002LBA"]
    etrs_to_xyz = localnorth_to_etrs(centre).T
    etrs_delta = np.array([db.phase_centres[station] for station in stations]) - centre
    p, q, r = (etrs_to_xyz @ etrs_delta.T)

    tabs = np.zeros((nbeam, npix, npix), dtype=np.complex128)
    for i in tqdm.tqdm(range(nbeam)):
        tabs[i] = voltage_beam(lgrid, mgrid, ltab[i], mtab[i], p, q, r, freq, station_beams)

    fits.PrimaryHDU(data=np.real(tabs).astype("float32")).writeto("tied_array_beams_real.fits", overwrite=True)
    fits.PrimaryHDU(data=np.imag(tabs).astype("float32")).writeto("tied_array_beams_imag.fits", overwrite=True)
        
