# Zenodo Upload Checklist

Before uploading the staged release:

1. Run:
   ```bash
   python tools/build_zenodo_release.py
   ```
2. Check the staging directory:
   ```bash
   dist/flatfielding-paper-zenodo/
   ```
3. Confirm these files exist:
   - `README.md`
   - `LICENSE`
   - `requirements.txt`
   - `Figures/...` for all manuscript figures
   - `data/px.npy`
   - `data/py.npy`
   - `data/real_data/og_fits/L600877_SAP001_B027.fits`
   - `data/real_data/ff_fits/L600877_SAP001_B027_ff.fits`
   - `data/real_data/sps/og/*.singlepulse`
   - `data/real_data/sps/ff/*.singlepulse`
   - `plots_output/beam_sn_data.npz`
4. Fill the Zenodo metadata fields manually:
   - title
   - authors
   - affiliations
   - description
   - keywords
   - license
   - related identifiers for the paper and GitHub repo
5. Reserve the DOI in Zenodo.
6. Insert the DOI into the `Data availability` section of the paper.
7. Tag or record the exact Git commit used for the upload.

Recommended Zenodo description:

> Reproducibility package for the beam-flatfielding paper. This archive
> contains the figure-generation scripts, frozen manuscript figures, reduced
> beamforming products, reduced real-data FITS files, and PRESTO single-pulse
> outputs required to reproduce the main figures and results.

Recommended related identifiers:

- the paper DOI, once assigned
- the GitHub repository URL
- the exact release tag or commit SHA
