# Flatfielding Paper Plots

This repository contains the code used to generate the plots for the paper.

## Directory Structure

- `scripts/`: Contains the Python scripts for generating figures, including utility scripts like `weights.py`.

## Dependencies

- numpy
- matplotlib
- scipy
- h5py
- astropy

## Data

The scripts assume the presence of data files (FITS, H5, RAW, NPY) in the working directory. These files are not included in this repository due to their size. You may need to symlink them or adjust the paths in the scripts.

## Script to Figure Mapping

| Script Name | Figure(s) Generated | Description |
| :--- | :--- | :--- |
| `demonstrate_gain_correction.py` | `gain_correction_demo.png` | Demonstrates the effect of gain correction. |
| `visualize_signal_contamination.py` | `signal_contamination.png` | Visualizes signal contamination in incoherent beams. |
| `run_beam_analysis.py` | `diag_1_detection.png`, `diag_2_phasors.png`, `diag_3_phase_hist.png`, `result_normalized.png`, `result_absolute.png` | Main analysis script for beam detection and diagnostics. |
| `make_diagnostics.py` | `diag_*.png` | Generates diagnostic plots for beamforming. |
| `verify_random_phase.py` | `phasor_on.png`, `phasor_off.png`, `phasor_hist.png` | Verifies random phase behavior. |
| `find_pulse.py` | `verification_signal.png` | Finds and verifies the pulse signal. |
| `process_and_verify.py` | `diag_4_assumption_proof.png` | Verifies assumptions made in the analysis. |
| `optimize_smoothing.py` | `optimization_results.png` | Optimizes smoothing parameters. |
| `verify_coherence.py` | `coherence_power_on.png`, `coherence_power_off.png` | Verifies coherence properties. |
| `verify_correlation.py` | `beam_noise_reduction.png`, `beam_correlation_matrix.png`, `smoothing_comparison.png` | Verifies beam correlation and noise reduction. |
| `cbf.py` | `beam_cut_1D_normalized.png`, `beam_cut_1D_absolute.png` | Coherent Beamforming analysis. |
| `visualize_statistics.py` | `statistics_histogram.png` | Visualizes statistical distributions. |
| `map_regimes.py` | `flatfield_regime_map.png` | Maps the regimes of flatfielding performance. |
| `flatfield_nulls.py` | `flatfield_null_response.png` | Analyzes null beam flatfielding response. |
| `verify_phasors.py` | `phasor_*.png` | Detailed phasor verification. |

## Usage

To run a script, navigate to the `scripts` directory and execute it with Python:

```bash
cd scripts
python visualize_statistics.py
```

Ensure that the required data files are accessible.
