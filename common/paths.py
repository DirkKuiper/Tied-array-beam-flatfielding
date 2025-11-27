import os

# Default data directory is 'data' at the repository root
# Users can override this by setting the PAPER_PLOTS_DATA_DIR environment variable
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, 'data')

DATA_DIR = os.environ.get('PAPER_PLOTS_DATA_DIR', DEFAULT_DATA_DIR)

def get_data_path(filename):
    """Returns the full path to a data file."""
    return os.path.join(DATA_DIR, filename)
