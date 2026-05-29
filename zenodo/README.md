# Zenodo Contents

This upload contains the files needed to reproduce the figures in the paper
without shipping the full local working tree.

Included:

- the Python scripts used for the paper figures
- the frozen figure files included by the manuscript
- reduced `.npy` and `.npz` products used by the beamforming and verification
  scripts
- the reduced B027 original and flatfielded FITS files used for the J0250
  red-noise and folded-profile figures
- the PRESTO `.singlepulse` outputs used for the overview comparison
- the manuscript source file

Not included:

- raw beamformed `.raw` files
- the large `Section6_RealData/stokes/` FITS set
- duplicate local plotting outputs
- caches, logs, and `__pycache__`
- the full `og_fits/` and `ff_fits/` collections for all TABs

The beam-layout figure is reproduced from the derived file
`plots_output/beam_sn_data.npz`, so the full set of TAB FITS files is not
needed for this upload.
