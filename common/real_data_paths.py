from pathlib import Path
import os


REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGED_REAL_DATA_ROOT = REPO_ROOT / "data" / "real_data"
ZENODO_STAGING_REAL_DATA_ROOT = REPO_ROOT / "dist" / "flatfielding-paper-zenodo" / "data" / "real_data"
PROJECT_REAL_DATA_ROOT = Path("/project/euflash/Data/flatfielding")


def _candidate_roots():
    env_root = os.environ.get("PAPER_PLOTS_REAL_DATA_DIR")
    if env_root:
        yield Path(env_root)
    yield PACKAGED_REAL_DATA_ROOT
    yield ZENODO_STAGING_REAL_DATA_ROOT
    yield PROJECT_REAL_DATA_ROOT


def real_data_root():
    for root in _candidate_roots():
        if root.exists():
            return root
    return PACKAGED_REAL_DATA_ROOT


def ff_fits_dir():
    override = os.environ.get("PAPER_PLOTS_FF_FITS_DIR")
    return Path(override) if override else real_data_root() / "ff_fits"


def og_fits_dir():
    override = os.environ.get("PAPER_PLOTS_OG_FITS_DIR")
    return Path(override) if override else real_data_root() / "og_fits"


def sps_ff_dir():
    override = os.environ.get("PAPER_PLOTS_SPS_FF_DIR")
    return Path(override) if override else real_data_root() / "sps" / "ff"


def sps_og_dir():
    override = os.environ.get("PAPER_PLOTS_SPS_OG_DIR")
    return Path(override) if override else real_data_root() / "sps" / "og"


def ff_fits_path(name):
    return ff_fits_dir() / name


def og_fits_path(name):
    return og_fits_dir() / name
