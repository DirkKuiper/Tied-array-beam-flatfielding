#!/usr/bin/env python3
import os
import sys
import glob
import re
import numpy as np
from astropy.io import fits

try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x, **k): return x

# ---------- utils ----------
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
    """Return (data_nc, hdr0, time_first); data_nc is (nchan, nsamp)."""
    with fits.open(path, memmap=True) as hdul:
        if "SUBINT" in hdul:
            raise RuntimeError(f"{path} has SUBINT table; expected 2D PRIMARY.")
        hdr0 = hdul[0].header
        raw = hdul[0].data.astype(np.float32)  # (time,chan) or (chan,time)
        time_first = (raw.shape[0] == hdr0.get("NAXIS1", raw.shape[0]))
        data_tc = raw if raw.shape[0] < raw.shape[1] else raw.T  # (time,chan)
        data_nc = data_tc.T                                      # (chan,time)
    return data_nc, hdr0, time_first

def write_primary_2d(path_out, data_nc, hdr0, time_first):
    data_tc = data_nc.T
    arr = data_tc if time_first else data_nc
    h = hdr0.copy()
    msg = "Flatfielded (leave-one-out): mean of central beams (13-73) excluding target beam."
    try:
        h.add_history(msg)
    except Exception:
        h["HISTORY"] = msg
    fits.PrimaryHDU(data=arr.astype(np.float32), header=h).writeto(path_out, overwrite=True)

# ---------- leave-one-out core ----------
def build_central_sum(files, central_set):
    sum_nc, count = None, 0
    shapes = {}
    for f in tqdm(files, desc="Pass 1: reading central beams"):
        try:
            bid = extract_beam_id(f)
        except Exception:
            continue
        d_nc, _, _ = load_matrix_nc(f)
        shapes[f] = d_nc.shape
        if bid in central_set:
            if sum_nc is None:
                sum_nc = np.zeros_like(d_nc, dtype=np.float32)
            sum_nc += d_nc
            count += 1
    if sum_nc is None or count == 0:
        raise RuntimeError("No central beams (13-73) found.")
    return sum_nc, count, shapes

def apply_flatfield_loo(files, sum_nc, count, central_set, shapes):
    eps = None
    for f in tqdm(files, desc="Pass 2: leave-one-out flatfielding"):
        d_nc, hdr0, time_first = load_matrix_nc(f)
        if d_nc.shape != shapes.get(f, d_nc.shape):
            raise RuntimeError(f"Shape mismatch for {f}: {d_nc.shape}")

        bid = extract_beam_id(f)
        if bid in central_set:
            denom_count = count - 1
            if denom_count <= 0:
                raise RuntimeError("Not enough central beams to exclude target.")
            mean_nc = (sum_nc - d_nc) / float(denom_count)
        else:
            mean_nc = sum_nc / float(count)

        if eps is None:
            med = np.nanmedian(np.abs(mean_nc))
            eps = np.float32(1e-6 * med + 1e-12)
        mean_nc_safe = np.where(mean_nc == 0.0, eps, mean_nc)

        corr_nc = d_nc / mean_nc_safe
        out = f.replace(".fits", "_ff_loo.fits")
        write_primary_2d(out, corr_nc, hdr0, time_first)

# ---------- main ----------
def main():
    if len(sys.argv) < 2:
        print("Usage: python -m flatfielding.flatfield_fits_loo <SAP directory>")
        sys.exit(1)

    sap_dir = sys.argv[1]
    files = find_psrfits_files(sap_dir)
    print(f"Found {len(files)} PSRFITS files")

    central_set = set(range(13, 74))
    sum_nc, count, shapes = build_central_sum(files, central_set)
    apply_flatfield_loo(files, sum_nc, count, central_set, shapes)
    print("Done.")

if __name__ == "__main__":
    main()