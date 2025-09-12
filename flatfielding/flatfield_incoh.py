#!/usr/bin/env python3
import os, sys, glob, re
import numpy as np
from astropy.io import fits

try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x, **k): return x

# -------------------- utils --------------------
def extract_beam_id(path: str) -> int:
    m = re.search(r"(?:_BEAM|_B)(\d{1,3})", os.path.basename(path))
    if not m: raise ValueError(f"Beam id not found in {path}")
    return int(m.group(1))

def find_psrfits_files(sap_dir):
    pats = [os.path.join(sap_dir, "*.fits"),
            os.path.join(sap_dir, "L*_SAP*_B*.fits"),
            os.path.join(sap_dir, "*_B*.fits")]
    files = []
    for p in pats: files.extend(glob.glob(p))
    files = sorted(set(files))
    if not files: raise FileNotFoundError(f"No PSRFITS files under {sap_dir}")
    return files

def load_matrix_nc(path):
    """Return (data_nc, hdr0, time_first) with data_nc shape (nchan, nsamp)."""
    with fits.open(path, memmap=True) as hdul:
        if "SUBINT" in hdul:
            raise RuntimeError(f"{path} has SUBINT table; expects 2D PRIMARY.")
        hdr0 = hdul[0].header
        raw = hdul[0].data.astype(np.float32)  # (ntime, nchan) or (nchan, ntime)
        time_first = (raw.shape[0] == hdr0.get("NAXIS1", raw.shape[0]))
        data_tc = raw if raw.shape[0] < raw.shape[1] else raw.T  # (time, chan)
        data_nc = data_tc.T                                      # (chan, time)
    return data_nc, hdr0, time_first

def write_primary_2d(path_out, data_nc, hdr0, time_first, history_msg):
    data_tc = data_nc.T
    arr = data_tc if time_first else data_nc
    h = hdr0.copy()
    msg = history_msg.encode("ascii", "ignore").decode("ascii")
    try: h.add_history(msg)
    except Exception: h["HISTORY"] = msg
    fits.PrimaryHDU(data=arr.astype(np.float32), header=h).writeto(path_out, overwrite=True)

# -------------------- incoherent-beam flatfielding --------------------
def find_incoh_file(files, incoh_id=12):
    cands = [f for f in files if extract_beam_id(f) == incoh_id]
    if not cands:
        raise FileNotFoundError(f"Incoherent beam (id={incoh_id}) file not found.")
    if len(cands) > 1:
        # Pick the one that matches the same SAP prefix length-wise; else use first
        cands = sorted(cands)
    return cands[0]

def build_incoh_reference(files, incoh_id=12):
    p_incoh = find_incoh_file(files, incoh_id=incoh_id)
    ref_nc, ref_hdr, ref_time_first = load_matrix_nc(p_incoh)
    eps = np.float32(1e-6 * np.nanmedian(np.abs(ref_nc)) + 1e-12)
    ref_nc = np.where(ref_nc == 0.0, eps, ref_nc)
    return p_incoh, ref_nc, ref_hdr, ref_time_first

def apply_incoh_flatfield(files, ref_path, ref_nc, ref_hdr, ref_time_first, incoh_id=12):
    for f in tqdm(files, desc=f"Dividing by incoherent beam (B{incoh_id:03d})"):
        bid = extract_beam_id(f)
        d_nc, hdr0, time_first = load_matrix_nc(f)
        if d_nc.shape != ref_nc.shape:
            raise RuntimeError(f"Shape mismatch {d_nc.shape} vs {ref_nc.shape} for {f}")
        corr_nc = d_nc / ref_nc
        out = f.replace(".fits", "_icoh.fits")
        hist = f"Flatfielded: divided by incoherent beam B{incoh_id:03d} ({os.path.basename(ref_path)})."
        write_primary_2d(out, corr_nc, hdr0, time_first, hist)

# -------------------- main --------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python incoh_flatfield_fits.py <SAP directory> [incoh_beam_id]")
        sys.exit(1)
    sap_dir = sys.argv[1]
    incoh_id = int(sys.argv[2]) if len(sys.argv) > 2 else 12

    files = find_psrfits_files(sap_dir)
    print(f"Found {len(files)} PSRFITS files")

    ref_path, ref_nc, ref_hdr, ref_time_first = build_incoh_reference(files, incoh_id=incoh_id)
    print(f"Using incoherent beam file: {ref_path}")

    apply_incoh_flatfield(files, ref_path, ref_nc, ref_hdr, ref_time_first, incoh_id=incoh_id)
    print("Done.")

if __name__ == "__main__":
    main()