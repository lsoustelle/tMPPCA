# (Tensor) MP-PCA

MP-PCA denoiser for MRI data compatible with the tensor method [2] — Python package with a fast C++/Eigen backend.

---

## Installation

```bash
git clone https://github.com/lsoustelle/tmppca.git && cd tmppca
conda env create -f environment.yml
conda activate tmppca
pip install .
```

---

## Usage

### Command line (bash)
See ``denoise-tmppca --help`` for all options.

#### Magnitude data
```bash
# 4D or 5D NIfTI, 5x5x5 window, brain mask, outputs noise-variance map
denoise-tmppca data.nii.gz \
               data_den.nii.gz \
               --window 5,5,5 \
               --mask mask.nii.gz \
               --sigma2 sigma2.nii.gz

# several 4D NIfTIs -- runs regular MP-PCA
denoise-tmppca echoes1.nii,echoes2.nii \
               echoes1_den.nii,echoes2_den.nii \
               --window 5,5,5 \
               --mask mask.nii.gz

# single-slice data (Z = 1), MP upper-bound noise criterion
denoise-tmppca slice.nii.gz \
               slice_den.nii.gz \
               --window 5,5 \
               --noise_estimator upper_bound
```
Avoid non-linearly combined magnitude inputs (e.g. sum-of-square).

#### Complex data (magnitude + phase)

Providing phase images enables denoising in the complex domain, which removes the Rician noise floor issue (complex data is zero-mean Gaussian) and also outputs denoised phase images. Inputs must be coil-combined with identical combination weights across all volumes (e.g., adaptive combine).

```bash
# SPGR multi-gradient-echo, VFA (4 flip angles × 6 echoes, echoes fastest), phase range [-4096, 4095],
# linear phase unwinding along the echoes (equally spaced echoes)
denoise-tmppca mge_mag.nii.gz \
               mge_mag_den.nii.gz \
               --phase_in mge_phase.nii.gz \
               --phase_in_scaling 4096 \
               --phase_out mge_phase_den.nii.gz \
               --phase_out_scaling 4096 \
               --unwind linear --n_echoes 6 --window 5,5,5 --mask mask.nii.gz

# Several MGE inputs with different echo-train lengths 
# (e.g. qMT protocol: 3-echo MT-weighted + 6-echo several VFA), 
# denoised together (--n_echoes is omitted), phase already in radians
denoise-tmppca mt_mag.nii,vfa1_mag.nii,vfa2_mag.nii \
               mt_mag_den.nii,vfa1_mag_den.nii,vfa2_mag_den.nii \
               --phase_in mt_pha.nii,vfa1_pha.nii,vfa2_pha.nii \
               --phase_out mt_pha_den.nii,vfa1_pha_den.nii,vfa2_pha_den.nii \
               --unwind linear --window 5,5,5 --mask mask.nii.gz

# Phase-cycled bSSFP (phase cycles along the 4th dimension), phase range [-4096, 4095]
denoise-tmppca bssfp_mag.nii.gz \
               bssfp_mag_den.nii.gz \
               --phase_in bssfp_phase.nii.gz \
               --phase_in_scaling 4096 \
               --phase_out bssfp_phase_den.nii.gz \
               --phase_out_scaling 4096 \
               --window 5,5,5 --mask mask.nii.gz

# Parallel imaging (work-in-progress): g-factor map (data / g before denoising, x g after)
denoise-tmppca mag.nii.gz mag_den.nii.gz \
               --phase_in phase.nii.gz \
               --phase_in_scaling 4096 \
               --gfactor g.nii.gz \
               --window 5,5,5
```

- `--phase_in_scaling S`: phase in radians = value×π/S. Default: radians.
- `--unwind linear` (multi-echo GRE only, equally spaced echoes ordered fastest). For each echo train, the phase step between consecutive echoes is estimated as Δφ = angle(Σₖ yₖ₊₁·yₖ*), after Gaussian smoothing of that product (`--unwind_smooth`, default 2 voxels, minimum 1; a voxel-wise estimate absorbs noise and is not advised). Echo k is multiplied by e^(−ikΔφ) before MP-PCA and by e^(+ikΔφ) after, so magnitude and phase are both returned. No TEs needed, **but the TEs of each echo train must be equally spaced**. Phase wrapping is irrelevant (k is an integer). Δφ is estimated per echo train, so trains may differ in length or spacing. `--n_echoes` is required for a single 4D input, optional for several inputs (default: each input is one echo train, its length is given by its number of volumes). Do not use this option for non-equally-spaced MGE, bSSFP or other non-echo series.
- `--sigma2` of complex data is E|n|² (twice the per-channel variance).
- `--gfactor`: **not tested yet** on real data.

### Python

```python
from tmppca import tmppca_cpp
from tmppca.nifti_io import load_nifti, save_nifti

data, img = load_nifti('data.nii.gz') # (Nx, Ny, Nz, N) or (Nx, Ny, Nz, N1, N2)
mask, _   = load_nifti('mask.nii.gz', min_ndim=3, max_ndim=3)

denoised, sigma2, P, snr_gain = tmppca_cpp.denoise_tmppca(data,
                                                          window      = [5, 5, 5],
                                                          mask        = mask > 0,
                                                          num_threads = 8)

save_nifti(denoised, img, 'data_denoised.nii.gz') # float32, header of the input
save_nifti(sigma2,   img, 'data_sigma2.nii.gz')
```

#### Standard 4D data (regular MP-PCA)

Concatenate all contrasts along the last axis, then pass them together:

```python
# data shape 4D -> 3D+Constrasts (Nx, Ny, Nz, N-contrast)
denoised, *_ = tmppca_cpp.denoise_tmppca(data, window=[5, 5, 5])
```

#### Multi-modal 5D data (tensor MP-PCA)

For genuinely multi-dimensional measurement structures (e.g., window-voxels × TE × contrast; a.k.a., 3 "modes"), reshape your data accordingly (array shapes 3D+Contrast-1+Constrast-2).
Example:

```python
# 4D data (Nx, Ny, Nz, N-TE × N-contrast) -> reshape 5D (Nx, Ny, Nz, N-TE, N-contrast)
Nx, Ny, Nz  = data.shape[:3]
n_contrasts = 3
n_TE        = 6
data_5d     = data.reshape(Nx, Ny, Nz, n_TE, n_contrasts, order='F') # volumes stacked TE first (all TEs of contrast-1, then contrast-2, ...)

denoised_5d, *_ = tmppca_cpp.denoise_tmppca(data_5d, window=[5, 5, 5])
denoised    = denoised_5d.reshape(Nx, Ny, Nz, -1, order='F')   # back to the 4D volume order (if necessary)
```

`order='F'` splits the volume axis with its fastest-varying index first (here TE). Each tensor mode must be one physical dimension: with numpy's default `order='C'`, the two new axes would mix TEs and contrasts, and the tensor denoising would operate on a meaningless regrouping of the volumes.

#### Single-slice data

2D acquisitions are supported with a singleton Z axis, `(Nx, Ny, 1, ...)`, and a window `[wx, wy, 1]`.
```python
# 4D data (Nx, Ny, Nz, N-TE*N-contrast), volumes stacked TE first (all TEs of contrast 1, then contrast 2, ...)
# -> 5D (Nx, Ny, Nz, N-TE, N-contrast)
Nx, Ny  = data.shape[:2]
denoised, *_ = denoise_tmppca(data, window=[5, 5, 1])
```

---

## Noise estimators

The noise level $\sigma^2$ and the number of signal components $P$ are estimated for each matrix (patch, or tensor-mode unfolding) of size $M' \times N'$, with $M' = \min$ and $N' = \max$ of its dimensions and $\lambda_1 \geq \dots \geq \lambda_{M'}$ its squared singular values. Both estimators share the noise variance of the $M'-p$ smallest eigenvalues, using the MP distribution with $p$ subtracted from both dimensions (eq. 4 in [2]):

$$\sigma_1^2(p) = \frac{1}{(M'-p)(N'-p)} \sum_{i=p+1}^{M'} \lambda_i$$

They differ in the stopping criterion, selected with `noise_estimator`:

- **`symmetric`** (default): crossing between the mean-based estimate $\sigma_1^2(p)$ and a width-based estimate from the span of the remaining eigenvalues (eqs. 10–11 in [1]), with the MP bulk width $\lambda_+ - \lambda_- = 4\sigma^2\sqrt{(M'-p)(N'-p)}$, i.e. with $p$ subtracted from $N'$ as well, following eq. 19 in [4], and consistently with $\sigma_1^2$ [2] (symmetric in $M'$ and $N'$):

  $$\sigma_2^2(p) = \frac{\lambda_{p+1} - \lambda_{M'}}{4\sqrt{(M'-p)(N'-p)}}, \qquad P = \min\{p : \sigma_2^2(p) < \sigma_1^2(p)\}, \qquad \sigma^2 = \sigma_1^2(P)$$

- **`upper_bound`**: self-consistency with the upper bound $\lambda_+$ of the unmodified MP distribution, as in [2] (Sec. 2): signal components are removed from the estimate until all remaining eigenvalues lie below the predicted bound,

  $$P = \min\{p : \lambda_{p+1} < \sigma_1^2(p)\,(\sqrt{N'} + \sqrt{M'})^2\}, \qquad \sigma^2 = \sigma_1^2(P)$$

With `joint_noise_est=True`, the estimates of all tensor modes are pooled [2]. Degenerate patches (e.g. zero noise estimate in constant background) are left unchanged.

---

## Input parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `window` | — | Patch size per spatial dimension, e.g. `[5,5,5]` |
| `mask` | `None` | Binary brain mask |
| `stride` | `[1,1,1]` | Step size per spatial dimension (1 = full overlap of patches; higher is faster but coarsest) |
| `optim_shrinkage` | `True` | Gavish-Donoho optimal singular-value shrinkage |
| `joint_noise_est` | `True` | Pool noise estimates across all tensor modes |
| `noise_estimator` | `'symmetric'` | Noise-estimation criterion: `'symmetric'` [1, 2, 4] or `'upper_bound'` [2] |
| `num_threads` | `0` | OpenMP thread count (0 = all cores) |
| `center_only` | `False` | `True`: only restore the central voxel upon each patch denoising; `False`: each voxel is denoised N=Nx×Ny×Nz (window size) times & averaged |
| `mode_grouping` | auto | Controls how patch dimensions are grouped into tensor modes for the multi-level SVD. By default all spatial dims form one group and each measurement dim gets its own group (e.g. a 5D array with `window=[5,5,5]` gives `[[0,1,2],[3],[4]]`). Only set this explicitly for non-standard groupings such as fusing a spatial dimension with a measurement dimension. |

## Outputs

| Output |  Description |
|-----------|---------|
| `denoised` | Denoised image matrix |
| `sigma2`  | Noise variance map |
| `P` | Number of signal components (rank) retained after thresholding, per voxel |
| `snr_gain` | Theoretical factor by which the voxel-wise SNR improves after denoising |


## References: 
1. Veraart J, Novikov D, Christiaens D, Ades-aron B, Sijbers J, Fieremans E, *Denoising of diffusion MRI using random matrix theory*, NeuroImage 2016; 394-406. [doi:10.1016/j.neuroimage.2016.08.016](https://doi.org/10.1016/j.neuroimage.2016.08.016)
2. Olesen JL, Ianus, A, Østergaard, L, Shemesh, N, Jespersen SN, *Tensor denoising of multidimensional MRI data*, Magn Reson Med. 2022; 1-13. [doi:10.1002/mrm.29478](https://doi.org/10.1002/mrm.29478)
3. Fernandes F, Olesen JL, Jespersen SN, Shemesh N, *MP-PCA denoising of fMRI time-series data can lead to artificial activation “spreading”*, NeuroImage 2023; 120118 [doi:10.1016/j.neuroimage.2023.120118](https://doi.org/10.1016/j.neuroimage.2023.120118)
4. Cordero-Grande L, Christiaens D, Hutter J, Price AN, Hajnal JV, *Complex diffusion-weighted image estimation via matrix recovery under general noise models*, NeuroImage 2019; 200:391-404. [doi:10.1016/j.neuroimage.2019.06.039](https://doi.org/10.1016/j.neuroimage.2019.06.039)
