# Zenodo Release Notes

This directory documents the minimal reproducibility package for the
beam-flatfielding paper.

## Recommended Release Strategy

Use this branch only to prepare the upload package. Keep `main` focused on the
analysis code and manuscript workflow.

The intended workflow is:

```bash
git switch zenodo-release-prep
python tools/build_zenodo_release.py
```

That produces a clean staging tree in:

```text
dist/flatfielding-paper-zenodo/
```

Upload the contents of that staging directory to Zenodo, not the raw working
repository.

## What Goes Into the Zenodo Package

- source code needed for the paper figures
- frozen figure files included by the manuscript
- reduced `.npy` and `.npz` intermediates
- reduced real-data FITS files for the J0250 red-noise and folding figures
- PRESTO `.singlepulse` outputs used for the overview comparison
- manuscript source as context
- release notes and upload checklist

## What Stays Out

- raw beamformed `.raw` files
- the large `Section6_RealData/stokes/` FITS set
- duplicate local plotting outputs
- logs, caches, and `__pycache__`
- the full `og_fits` / `ff_fits` collections for every TAB

The minimal staged package is designed to stay small enough for Zenodo while
still reproducing the figures included in the paper.

## Included Reduced Real-Data Inputs

The release builder copies these external reduced inputs into the staging tree:

- `L600877_SAP001_B027.fits`
- `L600877_SAP001_B027_ff.fits`
- all PRESTO `.singlepulse` files from:
  - `sps/og/`
  - `sps/ff/`

The beam-layout figure uses the already-derived
`plots_output/beam_sn_data.npz`, so the full `L600877_SAP001_B*.fits` set does
not need to be uploaded.

If you want to recompute `beam_sn_data.npz` from scratch, that requires the full
`og_fits/` collection and is intentionally left out of the minimal Zenodo
package.
