#!/usr/bin/env python3
import os
import sys
import glob
import re
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.coordinates import SkyCoord
import astropy.units as u

try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x, **k): return x  # no-op fallback


# -------------------- utils --------------------
def extract_beam_id(path: str) -> int:
    m = re.search(r"(?:_BEAM|_B)(\d{1,3})", os.path.basename(path))
    if not m:
        raise ValueError(f"Beam id not found in {path}")
    return int(m.group(1))

def find_psrfits_files(sap_dir):
    pats = [
        os.path.join(sap_dir, "*.fits"),
        os.path.join(sap_dir, "L*_SAP*_B*.fits"),
        os.path.join(sap_dir, "*_B*.fits"),
    ]
    files = []
    for p in pats:
        files.extend(glob.glob(p))
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f"No PSRFITS files under {sap_dir}")
    return files

def load_matrix_nc(path):
    """Return (data_nc, hdr0, time_first) where data_nc is (nchan, nsamp)."""
    with fits.open(path, memmap=True) as hdul:
        if "SUBINT" in hdul:
            # Not expected for your current set; keep simple PRIMARY-only path
            raise RuntimeError(f"{path} has SUBINT table; this tool expects 2D PRIMARY.")
        hdr0 = hdul[0].header
        raw = hdul[0].data.astype(np.float32)              # (ntime, nchan) or (nchan, ntime)
        time_first = (raw.shape[0] == hdr0.get("NAXIS1", raw.shape[0]))
        data_tc = raw if raw.shape[0] < raw.shape[1] else raw.T  # (time, chan)
        data_nc = data_tc.T                                      # (chan, time)
    return data_nc, hdr0, time_first

def write_primary_2d(path_out, data_nc, hdr0, time_first):
    # data_nc: (nchan, nsamp)
    data_tc = data_nc.T
    arr = data_tc if time_first else data_nc  # preserve original axis order

    h = hdr0.copy()
    # ASCII-only history string (use '-' not '–')
    msg = "Flatfielded: divided by mean of central beams (13-73)."
    try:
        h.add_history(msg)
    except Exception:
        # Fallback if HISTORY card creation complains
        h["HISTORY"] = msg

    fits.PrimaryHDU(data=arr.astype(np.float32), header=h).writeto(path_out, overwrite=True)

def get_sigproc_axes_from_header(hdr0, nchan):
    """Optional: extracts freq/time axis metadata if needed downstream."""
    tsamp = float(hdr0.get("CDELT1", 0.0))
    f0    = float(hdr0.get("CRVAL2", 0.0))
    df    = float(hdr0.get("CDELT2", 0.0))
    unit  = str(hdr0.get("CUNIT2", "MHz")).lower()
    if "hz" in unit and "mhz" not in unit:
        if f0 > 1e6:  f0/=1e6; df/=1e6
        elif f0 > 1e3: f0/=1e3; df/=1e3
    if f0 > 1e4:
        f0/=1e3; df/=1e3
    fch1 = f0 + df * (nchan - 1)
    foff = -abs(df)
    return tsamp, fch1, foff

# -------------------- core --------------------
def compute_flatfield(files):
    central = set(range(13, 74))
    m, k = None, 0
    for f in tqdm(files, desc="Accumulating central beams 13–73"):
        try:
            bid = extract_beam_id(f)
        except Exception:
            continue
        if bid in central:
            d, _, _ = load_matrix_nc(f)  # (nchan, nsamp)
            if m is None:
                m = np.zeros_like(d, dtype=np.float32)
            m += d
            k += 1
    if k == 0:
        raise RuntimeError("No central beams (13–73) found.")
    m /= float(k)
    eps = np.float32(1e-6 * np.nanmedian(np.abs(m)) + 1e-12)
    m[m == 0.0] = eps
    return m

def apply_flatfield(files, mean_nc):
    for f in tqdm(files, desc="Flatfielding and writing FITS"):
        d_nc, hdr0, time_first = load_matrix_nc(f)  # (nchan, nsamp)
        if d_nc.shape != mean_nc.shape:
            raise RuntimeError(f"Shape mismatch {d_nc.shape} vs {mean_nc.shape} for {f}")
        corr_nc = d_nc / mean_nc
        out = f.replace(".fits", "_ff.fits")
        write_primary_2d(out, corr_nc, hdr0, time_first)

# -------------------- main --------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python flatfield_fits.py <SAP directory>")
        sys.exit(1)
    sap_dir = sys.argv[1]
    files = find_psrfits_files(sap_dir)
    print(f"Found {len(files)} PSRFITS files")
    mean_nc = compute_flatfield(files)
    apply_flatfield(files, mean_nc)
    print("Done.")

if __name__ == "__main__":
    main()