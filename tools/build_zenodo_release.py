#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DIST_ROOT = REPO_ROOT / "dist"
DEFAULT_OUTPUT = DIST_ROOT / "flatfielding-paper-zenodo"
EXTERNAL_REAL_DATA_ROOT = Path("/project/euflash/Data/flatfielding")

STATIC_FILES = [
    "README.md",
    "LICENSE",
    "requirements.txt",
    "latex/main.tex",
    "zenodo/README.md",
]

SOURCE_GLOBS = [
    "common/*.py",
    "Section2_Beamforming/*.py",
    "Section4_Optimization/*.py",
    "Section5_Simulations/*.py",
    "Section6_RealData/*.py",
    "Section6_RealData/flatfielding/*.py",
]

PAPER_FIGURES = [
    "Figures/beamforming/coh_to_incoh.png",
    "Figures/verification/flatfield_null_response.png",
    "Figures/verification/flatfield_dynamic_panels.png",
    "Figures/verification/statistics_histogram.png",
    "Figures/verification/flatfield_regime_map.png",
    "Figures/simulations/coh_maps.png",
    "Figures/simulations/beam_scatter.png",
    "Figures/simulations/phase_concentration_offsets.png",
    "Figures/real_data/beam_power_j0250.png",
    "Figures/real_data/overview.png",
    "Figures/real_data/rednoise_comparison.png",
    "Figures/real_data/folded_ff.png",
    "Figures/real_data/folded_og.png",
    "Figures/real_data/folded_profile_comparison.png",
]

REDUCED_PRODUCTS = [
    ("Section2_Beamforming/px.npy", "data/px.npy"),
    ("data/py.npy", "data/py.npy"),
    ("plots_output/beam_sn_data.npz", "plots_output/beam_sn_data.npz"),
]

EXTERNAL_FILES = [
    (
        EXTERNAL_REAL_DATA_ROOT / "og_fits" / "L600877_SAP001_B027.fits",
        Path("data/real_data/og_fits/L600877_SAP001_B027.fits"),
    ),
    (
        EXTERNAL_REAL_DATA_ROOT / "ff_fits" / "L600877_SAP001_B027_ff.fits",
        Path("data/real_data/ff_fits/L600877_SAP001_B027_ff.fits"),
    ),
]

EXTERNAL_GLOBS = [
    (
        EXTERNAL_REAL_DATA_ROOT / "sps" / "og",
        "*.singlepulse",
        Path("data/real_data/sps/og"),
    ),
    (
        EXTERNAL_REAL_DATA_ROOT / "sps" / "ff",
        "*.singlepulse",
        Path("data/real_data/sps/ff"),
    ),
]


def copy_file(src: Path, dest: Path) -> int:
    if not src.exists():
        raise FileNotFoundError(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src.resolve() if src.is_symlink() else src, dest)
    return dest.stat().st_size


def iter_source_files():
    seen: set[Path] = set()
    for rel in STATIC_FILES + PAPER_FIGURES:
        path = REPO_ROOT / rel
        if path not in seen:
            seen.add(path)
            yield path, Path(rel)

    for pattern in SOURCE_GLOBS:
        for path in sorted(REPO_ROOT.glob(pattern)):
            if path.is_file() and path not in seen:
                seen.add(path)
                yield path, path.relative_to(REPO_ROOT)

    for src_rel, dest_rel in REDUCED_PRODUCTS:
        path = REPO_ROOT / src_rel
        yield path, Path(dest_rel)

    for src, dest in EXTERNAL_FILES:
        yield src, dest

    for root, pattern, dest_root in EXTERNAL_GLOBS:
        for src in sorted(root.glob(pattern)):
            yield src, dest_root / src.name


def write_manifest(output_root: Path, files: list[tuple[Path, int]]) -> None:
    manifest = output_root / "MANIFEST.txt"
    total_bytes = sum(size for _, size in files)
    with manifest.open("w", encoding="ascii") as fh:
        fh.write("Flatfielding paper Zenodo staging manifest\n")
        fh.write(f"Total files: {len(files)}\n")
        fh.write(f"Total bytes: {total_bytes}\n\n")
        for rel, size in sorted(files):
            fh.write(f"{size:>12}  {rel.as_posix()}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a clean Zenodo staging directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination directory for the staged release",
    )
    args = parser.parse_args()

    output_root = args.output.resolve()
    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    copied: list[tuple[Path, int]] = []
    for src, dest_rel in iter_source_files():
        size = copy_file(src, output_root / dest_rel)
        copied.append((dest_rel, size))

    write_manifest(output_root, copied)

    print(f"Staged {len(copied)} files in {output_root}")
    print(f"Manifest written to {output_root / 'MANIFEST.txt'}")


if __name__ == "__main__":
    main()
