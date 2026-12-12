# Source images and reference vectors

The nine original image archives are unchanged, as pinned by solver/sources.json.
Credit: Imperial College Consortium on Pore-scale Imaging and Modelling,
*Micro-CT image of sandstone and extracted networks* (2014), Figshare, version 1.
Each dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Rock | Image DOI |
| --- | --- |
| S1 | [10.6084/m9.figshare.1189274.v1](https://doi.org/10.6084/m9.figshare.1189274.v1) |
| S2 | [10.6084/m9.figshare.1189275.v1](https://doi.org/10.6084/m9.figshare.1189275.v1) |
| S3 | [10.6084/m9.figshare.1189276.v1](https://doi.org/10.6084/m9.figshare.1189276.v1) |
| S4 | [10.6084/m9.figshare.1189280.v1](https://doi.org/10.6084/m9.figshare.1189280.v1) |
| S5 | [10.6084/m9.figshare.1189281.v1](https://doi.org/10.6084/m9.figshare.1189281.v1) |
| S6 | [10.6084/m9.figshare.1189282.v1](https://doi.org/10.6084/m9.figshare.1189282.v1) |
| S7 | [10.6084/m9.figshare.1189284.v1](https://doi.org/10.6084/m9.figshare.1189284.v1) |
| S8 | [10.6084/m9.figshare.1189285.v1](https://doi.org/10.6084/m9.figshare.1189285.v1) |
| S9 | [10.6084/m9.figshare.1189286.v1](https://doi.org/10.6084/m9.figshare.1189286.v1) |

Dong and Blunt (2009), [Pore-network extraction from micro-computerized-tomography images](https://doi.org/10.1103/PhysRevE.80.036307).

The study crops the central 192³ voxels of each segmented image. It assigns conductivities 1 and 100 to pore and solid and averages by volume. The conductivity arrays, calculated outputs and solution vectors are derived research data. These assignments do not measure physical properties of sandstone.

The nine original archives in the optional input bundle retain their original bytes and filenames S1.7z through S9.7z. The license above applies to the source data. The 27 reference solutions come from an earlier independent same-grid SciPy CG calculation. Every receipt in data/references/ is preserved byte for byte. Internal paths to auxiliary adjoints in those receipts document the reference calculation. The current study requires only the included primal vectors, the archived receipts and the images. Its online adjoints are computed anew.
