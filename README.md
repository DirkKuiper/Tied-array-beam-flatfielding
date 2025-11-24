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

## Repository Structure

The repository is organized by the sections of the paper:

- **`Section2_Beamforming/`**: Scripts related to beamforming theory and initial simulations (Fig 1).
- **`Section4_Optimization/`**: Scripts for optimizing the flatfielding parameters using raw voltage data (Figs 2-5).
- **`Section5_Simulations/`**: Code for simulating beam patterns and coherence maps (Figs 6-8).
- **`Section6_RealData/`**: Verification on real LOTAAS data and signal contamination analysis (Figs 9-10, etc.).
- **`common/`**: Shared utility scripts (e.g., `weights.py`).
- **`requirements.txt`**: Python dependencies.

## Data

The scripts assume the presence of data files (FITS, H5, RAW, NPY) in the working directory. These files are not included in this repository due to their size. You may need to symlink them or adjust the paths in the scripts.

## Script to Figure Mapping

| Script Location | Script Name | Figure(s) | Description |
| :--- | :--- | :--- | :--- |
| `Section2_Beamforming/` | `coh_incoh_curve.py` | `coh_to_incoh.png` | Plots the transition from coherent to incoherent array gain. |
| `Section2_Beamforming/` | `cbf.py` | `beam_cut_1D_normalized.png`, `beam_cut_1D_absolute.png` | Coherent Beamforming analysis. |
| `Section4_Optimization/` | `flatfield_nulls.py` | `flatfield_null_response.png`, `flatfield_dynamic_panels.png` | Analyzes null beam flatfielding response. |
| `Section4_Optimization/` | `visualize_statistics.py` | `statistics_histogram.png` | Visualizes statistical distributions. |
| `Section4_Optimization/` | `map_regimes.py` | `flatfield_regime_map.png` | Maps the regimes of flatfielding performance. |
| `Section4_Optimization/` | `optimize_smoothing.py` | `optimization_results.png` | Optimizes smoothing parameters. |
| `Section4_Optimization/` | `make_diagnostics.py` | `diag_*.png` | Generates diagnostic plots for beamforming. |
| `Section5_Simulations/` | `compute_beam_pattern.py` | `coh_maps.png`, `beam_scatter.png`, `phase_concentration.png` | Simulates beam patterns and coherence maps. |
| `Section6_RealData/` | `demonstrate_gain_correction.py` | `gain_correction_demo.png` | Demonstrates the effect of gain correction. |
| `Section6_RealData/` | `visualize_signal_contamination.py` | `signal_contamination.png` | Visualizes signal contamination in incoherent beams. |
| `Section6_RealData/` | `run_beam_analysis.py` | `diag_1_detection.png`, `diag_2_phasors.png`, `diag_3_phase_hist.png`, `result_normalized.png`, `result_absolute.png` | Main analysis script for beam detection and diagnostics. |
| `Section6_RealData/` | `verify_random_phase.py` | `phasor_on.png`, `phasor_off.png`, `phasor_hist.png` | Verifies random phase behavior. |
| `Section6_RealData/` | `find_pulse.py` | `verification_signal.png` | Finds and verifies the pulse signal. |
| `Section6_RealData/` | `process_and_verify.py` | `diag_4_assumption_proof.png` | Verifies assumptions made in the analysis. |
| `Section6_RealData/` | `verify_coherence.py` | `coherence_power_on.png`, `coherence_power_off.png` | Verifies coherence properties. |
| `Section6_RealData/` | `verify_correlation.py` | `beam_noise_reduction.png`, `beam_correlation_matrix.png`, `smoothing_comparison.png` | Verifies beam correlation and noise reduction. |
| `Section6_RealData/` | `verify_phasors.py` | `phasor_*.png` | Detailed phasor verification. |
| `Section6_RealData/flatfielding/` | `flatfielding/` | `beam_power_j0250.png`, `overview.png`, `folded_*.png` | Package for processing real data (flatfielding, folding). |

## Usage

To run a script, navigate to the `scripts` directory and execute it with Python:

```bash
cd scripts
python visualize_statistics.py
```

Ensure that the required data files are accessible.
