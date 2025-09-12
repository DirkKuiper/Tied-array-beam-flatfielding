#!/usr/bin/env python3
import os, sys, glob, re, argparse
import numpy as np
from astropy.io import fits

try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x, **k): return x

# ---------- helpers ----------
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
        raw = hdul[0].data.astype(np.float32)                   # (ntime, nchan) or (nchan, ntime)
        time_first = (raw.shape[0] == hdr0.get("NAXIS1", raw.shape[0]))
        data_tc = raw if raw.shape[0] < raw.shape[1] else raw.T # (time, chan)
        data_nc = data_tc.T                                      # (chan, time)
    return data_nc, hdr0, time_first

def write_primary_2d(path_out, data_nc, hdr0, time_first, history_msg):
    data_tc = data_nc.T
    arr = data_tc if time_first else data_nc
    h = hdr0.copy()
    msg = history_msg.encode("ascii", "ignore").decode("ascii")
    try: h.add_history(msg)
    except Exception: h["HISTORY"] = msg
    os.makedirs(os.path.dirname(path_out), exist_ok=True)
    fits.PrimaryHDU(data=arr.astype(np.float32), header=h).writeto(path_out, overwrite=True)

def find_incoh_file(files, incoh_id=12):
    cands = [f for f in files if extract_beam_id(f) == incoh_id]
    if not cands:
        raise FileNotFoundError(f"Incoherent beam (id={incoh_id}) file not found.")
    return sorted(cands)[0]

def build_incoh_reference(files, incoh_id=12):
    p_incoh = find_incoh_file(files, incoh_id=incoh_id)
    ref_nc, ref_hdr, ref_time_first = load_matrix_nc(p_incoh)
    return p_incoh, ref_nc, ref_hdr, ref_time_first

def global_scale_factor(target_nc, ref_nc, method="median", eps=1e-12):
    if method == "median":
        num = float(np.nanmedian(target_nc))
        den = float(np.nanmedian(ref_nc)) + eps
        return num / den
    raise ValueError(f"Unknown scale method: {method}")

# ---------- main operation ----------
def apply_incoh_cal(files, ref_path, ref_nc, mode, scale, scale_method,
                    incoh_id, out_dir):
    eps = 1e-12
    for f in tqdm(files, desc=f"Incoh {mode} (B{incoh_id:03d}) + scaling={scale}"):
        d_nc, hdr0, time_first = load_matrix_nc(f)
        if d_nc.shape != ref_nc.shape:
            raise RuntimeError(f"Shape mismatch {d_nc.shape} vs {ref_nc.shape} for {f}")

        g = global_scale_factor(d_nc, ref_nc, method=scale_method) if scale else 1.0
        Bhat = g * ref_nc

        if mode == "sub":
            out_nc = d_nc - Bhat
            suffix = "_icohsub.fits"
        else:  # "div"
            out_nc = d_nc / (Bhat + eps)
            suffix = "_icohdiv.fits"

        base = os.path.basename(f).replace(".fits", suffix)
        out_path = os.path.join(out_dir, base)
        hist = (f"Incoherent-beam {mode}; ref=B{incoh_id:03d} "
                f"file={os.path.basename(ref_path)}; scale={scale} (g={g:.6g}, {scale_method}).")
        write_primary_2d(out_path, out_nc, hdr0, time_first, hist)

# ---------- CLI ----------
def parse_args():
    ap = argparse.ArgumentParser(description="Calibrate beams by subtracting/dividing a scaled incoherent beam.")
    ap.add_argument("sap_dir", help="Directory with PSRFITS files")
    ap.add_argument("--out-dir", required=True, help="Output directory for calibrated FITS")
    ap.add_argument("--incoh-id", type=int, default=12, help="Beam id of incoherent beam (default: 12)")
    ap.add_argument("--mode", choices=["sub", "div"], default="sub", help="Use subtraction or division (default: sub)")
    ap.add_argument("--no-scale", action="store_true", help="Disable global scaling (default: scale enabled)")
    ap.add_argument("--scale-method", default="median", help="Scaling method (default: median)")
    return ap.parse_args()

def main():
    args = parse_args()
    files = find_psrfits_files(args.sap_dir)
    print(f"Found {len}(files) PSRFITS files".format(len=len(files)))
    os.makedirs(args.out_dir, exist_ok=True)

    ref_path, ref_nc, _, _ = build_incoh_reference(files, incoh_id=args.incoh_id)
    print(f"Using incoherent beam file: {ref_path}")

    apply_incoh_cal(files, ref_path, ref_nc, mode=args.mode,
                    scale=(not args.no_scale),
                    scale_method=args.scale_method,
                    incoh_id=args.incoh_id,
                    out_dir=args.out_dir)
    print("Done.")

if __name__ == "__main__":
    main()