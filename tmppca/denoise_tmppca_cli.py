import warnings
import sys
import os
import time
import argparse; from argparse import RawTextHelpFormatter
import subprocess

import numpy
import nibabel

try:
    from tmppca import tmppca_cpp
except ImportError as e:
    raise ImportError(
        'Could not import tmppca_cpp extension. '
        'Please rebuild the package: pip install .'
    ) from e
from tmppca.nifti_io import load_nifti, save_nifti, load_nifti_list, split_and_save
from tmppca.phase_utils import phase_to_radians, radians_to_phase, linear_unwinding

def main():
    ## parse arguments
    text_description = "Sliding-window (tensor) MP-PCA for multi-dimensional MRI data denoising.\n \
        Implements the MP-PCA algorithm with symmetric noise estimator [1,2,4].\n \
        The denoiser operates on 4D (X,Y,Z,N; regular MP-PCA) or 5D (X,Y,Z,echoes,contrasts; tensor MP-PCA) data.\n \
        Single-slice (2D) acquisitions are supported with Z=1 (X,Y,1,N or X,Y,1,echoes,contrasts).\n \
        The number of dimensions is read from the NIfTI dim array (dim[5]>1 -> 5D).\n \
        Several 4D inputs (comma-separated, same spatial grid) are concatenated along the 4th dimension,\n \
        denoised together (regular MP-PCA), and split back into one output per input.\n \
        With --phase_in, magnitude and phase are combined into a complex image and denoised in the\n \
        complex domain (no noise floor); the output is the denoised magnitude (and phase with --phase_out).\n \
        \nReferences: \
            \n\t [1] Veraart et al., Denoising of diffusion MRI using random matrix theory, NeuroImage 2016. \
            \n\t [2] Olesen et al., Tensor denoising of multidimensional MRI data, Magn Reson Med. 2022. \
            \n\t [3] Fernandes et al., MP-PCA denoising of fMRI time-series data can lead to artificial activation “spreading”, NeuroImage 2023. \
            \n\t [4] Cordero-Grande et al., Complex diffusion-weighted image estimation via matrix recovery under general noise models, NeuroImage 2019. \
        \nPart of the code inspired from Olesen et al. [2] Matlab implementation."
    
    parser = argparse.ArgumentParser(description=text_description, formatter_class=RawTextHelpFormatter)
    parser.add_argument('input',        help="Input NIfTI path (4D or 5D image), or several comma-separated\n"
                                             "4D image paths (e.g. a.nii,b.nii), concatenated along the 4th dimension")
    parser.add_argument('output',       help="Output denoised NIfTI path, or one comma-separated path per input")
    parser.add_argument('--window',     required=True, nargs="?",
                                        help="Patch window size (comma-separated), must match spatial dims of input.\n"
                                             "  - For 3D & 2D-multi-slice spatial data: 3 values (e.g. 5,5,5)\n"
                                             "  - For single-slice data (Z=1): 2 values (e.g. 5,5)")
    parser.add_argument('--sigma2',     nargs="?", help="Output sigma² map NIfTI path (optional; a single map for all inputs).\n"
                                             "Real data: variance of the noise. Complex data: E|n|², i.e. the sum of\n"
                                             "the real- and imaginary-part variances (twice the per-part variance)")
    parser.add_argument('--snr_gain',   nargs="?", help="Output SNR gain map NIfTI path (optional; a single map for all inputs)")
    parser.add_argument('--mask',       nargs="?", help="Input binary brain mask NIfTI path")
    parser.add_argument('--num_threads', nargs="?", type=int, default=0,
                                        help="Number of OpenMP threads (default: 0 = all cores).")

    ## complex data (magnitude + phase)
    parser.add_argument('--phase_in',   nargs="?", default=None,
                                        help="Input phase NIfTI path (same shape as the input magnitude), or one\n"
                                             "comma-separated path per input. Enables complex MP-PCA.\n"
                                             "The phase must come from a linear complex coil combination\n"
                                             "(e.g. adaptive combine), not from a sum-of-squares image.")
    parser.add_argument('--phase_in_scaling', nargs="?", type=float, default=None,
                                        help="Native range S of the input phase: phase_rad = value * pi / S.\n"
                                             "  e.g. Siemens phase images (range [-4096, 4095]): --phase_in_scaling 4096\n"
                                             "  (default: phase already in radians).")
    parser.add_argument('--phase_out',  nargs="?", default=None,
                                        help="Output denoised phase NIfTI path, or one comma-separated path per input\n"
                                             "(requires --phase_in)")
    parser.add_argument('--phase_out_scaling', nargs="?", type=float, default=None,
                                        help="Scalar S, range of the output phase: value = phase_rad * S / pi, in [-S, S)\n"
                                             "  (e.g. 4096 to return to the Siemens range; default: radians)")
    parser.add_argument('--unwind',     choices=['none', 'linear'], default='none',
                                        help="Phase unwinding before complex MP-PCA (requires --phase_in):\n"
                                             "  none   : no unwinding (default; fine when the phase difference between\n"
                                             "           volumes does not vary across the patch);\n"
                                             "  linear : multi-gradient-echo data; removes the phase evolution\n"
                                             "           k*dphi(r) along each echo train (equally spaced echoes)\n"
                                             "           and restores it after denoising.")
    parser.add_argument('--n_echoes',   nargs="?", type=int, default=None,
                                        help="Number of echoes per echo train for --unwind linear (volumes ordered\n"
                                             "echo-fastest, N = n_echoes x n_trains):\n"
                                             "  - single 4D input: required (the echo-train length cannot be inferred\n"
                                             "    from a concatenation);\n"
                                             "  - several 4D inputs: optional; by default each input is one echo train,\n"
                                             "    its length given by the input's number of volumes (e.g. a 3-echo and a\n"
                                             "    6-echo input). If given, the value applies to every input;\n"
                                             "  - 5D data: dim[4] (default).")
    parser.add_argument('--unwind_smooth', nargs="?", default='2',
                                        help="Gaussian smoothing (sigma, voxels) of the phase step estimate for\n"
                                             "--unwind linear: one value, or one per spatial axis (e.g. 2,2,1 for thicker slices)\n"
                                             "(default: 2; min. >= 1).")
    parser.add_argument('--gfactor',    nargs="?", default=None,
                                        help="Input 3D g-factor (or relative noise) map NIfTI path. The data are divided\n"
                                             "by this map before denoising (uniform noise level) and multiplied back\n"
                                             "afterwards; the sigma2 map is returned in the original units.\n"
                                             "NOT TESTED YET on real g-factor maps.")

    ## denoising parameters
    parser.add_argument('--stride',     nargs="?", default=None,
                                        help="Sliding window stride (comma-separated, one value per spatial dim).\n"
                                             "Stride > 1 trades denoising quality for speed.\n"
                                             "  e.g. --stride 2,2,2  (default: 1,1,1)")
    parser.add_argument('--center_only', action='store_true',
                                        help="Denoise only the centre voxel of each patch (faster, less\n"
                                             "smoothing across overlapping patches; equivalent to no averaging).")
    parser.add_argument('--no_shrinkage', action='store_true',
                                        help="Disable Gavish-Donoho optimal singular value shrinkage\n"
                                             "(plain hard-threshold instead; not recommended).")
    parser.add_argument('--no_joint_noise', action='store_true',
                                        help="Disable joint noise estimation across tensor modes.\n"
                                             "Only meaningful for 5D data (nd >= 3); ignored otherwise.")
    parser.add_argument('--noise_estimator', choices=['symmetric', 'upper_bound'], default='symmetric',
                                        help="Noise-estimation criterion:\n"
                                             "  symmetric  : width/energy sigma2 crossover criterion [1, 2, 4] (default)\n"
                                             "  upper_bound: MP upper-bound criterion [2]")
    parser.add_argument('--mode_grouping', nargs="?", default=None,
                                        help="Tensor mode grouping for 5D data (semicolon-separated groups of\n"
                                             "comma-separated 0-based axis indices); ignored with multiple inputs.\n"
                                             "Auto-derived from window and data ndim if not provided.\n"
                                             "  e.g. for 5D (X,Y,Z,echoes,contrasts) with window=[5,5,5]:\n"
                                             "  --mode_grouping '0,1,2;3;4' (do not omit the quotes!)\n"
                                             "  -> [[0,1,2],[3],[4]]")

    args = parser.parse_args()

    #### parse & cast arguments
    input_niipaths  = [p.strip() for p in args.input.split(',')]
    output_niipaths = [p.strip() for p in args.output.split(',')]
    multi_input     = len(input_niipaths) > 1
    if len(output_niipaths) != len(input_niipaths):
        parser.error('Number of outputs ({}) does not match number of inputs ({}).'
                     .format(len(output_niipaths), len(input_niipaths)))
    sigma2_niipath  = args.sigma2
    snrgain_niipath = args.snr_gain
    mask_niipath    = args.mask
    num_threads     = args.num_threads if args.num_threads is not None else 0
    num_threads     = get_physCPU_number() if num_threads > get_physCPU_number() else num_threads
    optim_shrinkage = not args.no_shrinkage
    joint_noise_est = not args.no_joint_noise
    center_only     = args.center_only
    noise_estimator = args.noise_estimator

    #### complex / phase / g-factor arguments
    phase_in_paths  = [p.strip() for p in args.phase_in.split(',')]  if args.phase_in  is not None else None
    phase_out_paths = [p.strip() for p in args.phase_out.split(',')] if args.phase_out is not None else None
    is_complex      = phase_in_paths is not None
    if phase_in_paths is not None and len(phase_in_paths) != len(input_niipaths):
        parser.error('Number of --phase_in paths ({}) does not match number of inputs ({}).'
                     .format(len(phase_in_paths), len(input_niipaths)))
    if phase_out_paths is not None:
        if not is_complex:
            parser.error('--phase_out requires --phase_in.')
        if len(phase_out_paths) != len(input_niipaths):
            parser.error('Number of --phase_out paths ({}) does not match number of inputs ({}).'
                         .format(len(phase_out_paths), len(input_niipaths)))
    if args.phase_in_scaling is not None and not is_complex:
        parser.error('--phase_in_scaling requires --phase_in.')
    if args.phase_out_scaling is not None and phase_out_paths is None:
        parser.error('--phase_out_scaling requires --phase_out.')
    if args.unwind != 'none' and not is_complex:
        parser.error('--unwind requires --phase_in.')
    if args.n_echoes is not None and args.unwind == 'none':
        parser.error('--n_echoes is only used with --unwind linear.')
    n_echoes_arg = args.n_echoes
    if n_echoes_arg is not None and n_echoes_arg < 2:
        parser.error('--n_echoes must be >= 2.')
    try:
        unwind_smooth = [float(v) for v in args.unwind_smooth.split(',')]
    except ValueError:
        parser.error('--unwind_smooth must be one number or 3 comma-separated numbers (e.g. 2,2,1).')
    if len(unwind_smooth) not in (1, 3) or min(unwind_smooth) < 1:
        parser.error('--unwind_smooth must be one value or 3 values, all >= 1 voxel '
                     '(a voxel-wise phase step absorbs noise and biases MP-PCA).')
    unwind_smooth = unwind_smooth[0] if len(unwind_smooth) == 1 else unwind_smooth

    #### parse window
    try:
        window = [int(w) for w in args.window.split(',')]
    except ValueError:
        parser.error('--window must be a comma-separated list of integers (e.g. 5,5,5)')
    nw = len(window)

    #### parse stride
    stride = None
    if args.stride is not None:
        try:
            stride = [int(s) for s in args.stride.split(',')]
        except ValueError:
            parser.error('--stride must be a comma-separated list of integers (e.g. 2,2,2)')

    #### parse mode_grouping
    mode_grouping = None
    if args.mode_grouping is not None and multi_input:
        print('--mode_grouping ignored with multiple inputs.')
    elif args.mode_grouping is not None:
        try:
            mode_grouping = [[int(i) for i in grp.split(',')]
                             for grp in args.mode_grouping.split(';')]
        except ValueError:
            parser.error('--mode_grouping must be semicolon-separated groups of comma-separated integers (e.g. ''0,1,2;3;4'')')

    ####
    print('')
    print('--------------------------------------------------')
    print('---- Checking entries for (t)MP-PCA denoising ----')
    print('--------------------------------------------------')

    #### Load input(s) (robust to stale dim[0]; Z kept even if Z == 1)
    for path in input_niipaths:
        if not os.path.isfile(path):
            parser.error('Input file not found: {}'.format(path))
    try:
        if multi_input:
            input_data, splits, input_NIIs = load_nifti_list(input_niipaths)
            for path, n in zip(input_niipaths, splits):
                print('Input image: {} ({} volumes)'.format(path, n))
            print('  concatenated along the 4th dimension\n')
        else:
            print('Input image: {}'.format(input_niipaths[0]))
            input_data, input_NII = load_nifti(input_niipaths[0])
            input_NIIs = [input_NII]
    except ValueError as e:
        parser.error(str(e) + (' Multiple inputs must be 4D images on the same grid.' if multi_input else ''))

    #### Load phase(s) and build the complex image
    if is_complex:
        for path in phase_in_paths:
            if not os.path.isfile(path):
                parser.error('Phase file not found: {}'.format(path))
        try:
            if multi_input:
                phase_data, phase_splits, _ = load_nifti_list(phase_in_paths)
                if phase_splits != splits:
                    parser.error('Phase volumes per input {} differ from magnitude {}.'.format(phase_splits, splits))
            else:
                phase_data, _ = load_nifti(phase_in_paths[0])
        except ValueError as e:
            parser.error(str(e))
        if phase_data.shape != input_data.shape:
            parser.error('Phase shape {} does not match magnitude shape {}.'.format(phase_data.shape, input_data.shape))
        try:
            phase_data = phase_to_radians(phase_data, args.phase_in_scaling)
        except ValueError as e:
            parser.error(str(e))
        if numpy.nanmin(input_data) < 0:
            parser.error('The magnitude input has negative values; with --phase_in it must be a magnitude image.')
        if multi_input:
            for path, n in zip(phase_in_paths, phase_splits):
                print('Phase image: {} ({} volumes)'.format(path, n))
        else:
            print('Phase image: {}'.format(phase_in_paths[0]))
        print('  scaling\t -> {}\n'.format('radians' if args.phase_in_scaling is None
                                         else 'value * pi / {:g}'.format(args.phase_in_scaling)))
        input_data = input_data*numpy.exp(1j*phase_data)
        del phase_data

    input_shape = input_data.shape
    nd          = input_data.ndim
    print('  shape\t\t -> {}'.format(input_shape))
    print('  ndim\t\t -> {}{}'.format(nd, ' (tensor MP-PCA)' if nd == 5 else ' (MP-PCA)'))

    ## spatial dims are always the first 3 axes (X, Y, Z); Z may be 1
    spatial_shape = input_shape[:3]
    single_slice  = (spatial_shape[2] == 1)
    if single_slice:
        print('  single-slice\t -> yes (Z=1): 2D patches')

    #### Check window vs spatial dims
    if nw not in (2, 3):
        parser.error('--window must have 2 or 3 values (found {}).'.format(nw))
    if nw == 2:
        if not single_slice:
            parser.error('A 2-value window is only valid for single-slice data (Z=1); '
                         'input spatial shape is {}.'.format(spatial_shape))
        window = window + [1]
    elif single_slice and window[2] != 1:
        print('  note\t\t -> window Z value {} set to 1 (single-slice data)'.format(window[2]))
        window[2] = 1

    ## each window dimension must be odd and must not exceed image extent
    for i, w in enumerate(window):
        if w < 1:
            parser.error('--window values must be >= 1 (found {} at position {}).'.format(w, i))
        if w % 2 == 0:
            parser.error('--window values must be odd integers (found even value {} at position {}).'.format(w, i))
        if w > spatial_shape[i]:
            parser.error('--window value {} at position {} exceeds image dimension {} (image size: {}).'.format(w, i, i, input_shape[i]))

    #### Check stride vs window
    if stride is not None:
        if len(stride) == 2 and nw == 2:
            stride = stride + [1]
        if len(stride) != 3:
            parser.error('--stride must have the same number of values as --window '
                         '(expected {}, found {}).'.format(nw, len(stride)))
        if single_slice:
            stride[2] = 1
        for i, s in enumerate(stride):
            if s < 1:
                parser.error('--stride values must be >= 1 (found {} at position {}).'.format(s, i))
            if s > window[i]:
                parser.error('--stride value {} at position {} exceeds window size {} - '
                             'this would leave unvisited voxels.'.format(s, i, window[i]))

    #### Check mode_grouping vs data ndim
    ## indices refer to the patch axes (X, Y, Z, M1[, M2]); with a 2-value window
    ## they refer to (X, Y, M1[, M2]) and are remapped to include Z.
    if mode_grouping is not None:
        if nw == 2:
            mode_grouping = [[i if i < 2 else i + 1 for i in grp] for grp in mode_grouping]
            for grp in mode_grouping:
                if 0 in grp or 1 in grp:
                    grp.append(2)
                    break
        all_indices = [idx for grp in mode_grouping for idx in grp]
        ## all indices must be in [0, nd-1]
        for idx in all_indices:
            if idx < 0 or idx >= nd:
                parser.error('--mode_grouping index {} out of range '
                             '(valid range: 0 to {}).'.format(idx, nd - 1))
        ## no duplicates
        if len(all_indices) != len(set(all_indices)):
            parser.error('--mode_grouping contains duplicate axis indices.')
        ## spatial dims (0..2) must all appear
        missing = set(range(3)) - set(all_indices)
        if missing:
            parser.error('--mode_grouping is missing spatial axis indices: {}'.format(sorted(missing)))
    else:
        if nd == 5:
            ## auto-derive and inform user
            mode_grouping_info = [[0, 1, 2]] + [[k] for k in range(3, nd)]
            print('mode_grouping auto-derived -> {} '
                  '(use --mode_grouping to override).'.format(mode_grouping_info))
            print('')

    ## MP-PCA well-posed if n_win<n_meas
    n_win   = int(numpy.prod(window))
    print('  patch tensor\t -> {} spatial voxels x {} measurements'.format(
        n_win, ' x '.join(str(d) for d in input_shape[3:])))
    print('  data type\t -> {}'.format('complex (magnitude + phase)' if is_complex else 'real (magnitude)'))

    #### Check echo-train layout for the linear unwinding
    echo_trains = None                                  # length of each echo train, in volume order
    if args.unwind == 'linear':
        n_vol = int(numpy.prod(input_shape[3:]))
        if nd == 5:
            if n_echoes_arg is not None and n_echoes_arg != input_shape[3]:
                parser.error('For 5D data, --n_echoes must equal dim[4] = {}.'.format(input_shape[3]))
            echo_trains = [input_shape[3]]*input_shape[4]
        elif multi_input:
            if n_echoes_arg is None:                    # default: each input is one echo train
                per_input = list(splits)
            else:
                per_input = [n_echoes_arg]*len(splits)
            echo_trains = []
            for path, n, ne in zip(input_niipaths, splits, per_input):
                if n % ne:
                    parser.error('{}: {} volumes is not a multiple of {} echoes.'.format(path, n, ne))
                echo_trains += [ne]*(n // ne)
        else:
            if n_echoes_arg is None:
                parser.error('--unwind linear on a single 4D input requires --n_echoes.')
            if n_vol % n_echoes_arg:
                parser.error('The number of volumes ({}) is not a multiple of --n_echoes ({}).'.format(n_vol, n_echoes_arg))
            echo_trains = [n_echoes_arg]*(n_vol // n_echoes_arg)
        lengths = sorted(set(echo_trains))
        print('  unwinding\t -> linear, {} echo trains ({}), smoothing sigma {} voxels'.format(
            len(echo_trains), ', '.join('{} x {} echoes'.format(echo_trains.count(L), L) for L in lengths), unwind_smooth))
        if 1 in lengths:
            print('  \t\t    single-volume inputs are not unwound (no echo train)')

    #### Load g-factor map
    gfactor = None
    if args.gfactor is not None:
        if not os.path.isfile(args.gfactor):
            parser.error('g-factor file not found: {}'.format(args.gfactor))
        g_img   = nibabel.load(args.gfactor)
        gfactor = numpy.asarray(g_img.get_fdata(), dtype=numpy.float64)
        if gfactor.size != int(numpy.prod(spatial_shape)) or gfactor.shape[:2] != tuple(spatial_shape[:2]):
            parser.error('g-factor spatial shape {} does not match input spatial shape {}.'
                         .format(gfactor.shape, spatial_shape))
        gfactor = gfactor.reshape(spatial_shape, order='F')
        bad = ~numpy.isfinite(gfactor) | (gfactor <= 0)
        if bad.any():
            print('  g-factor\t -> {} voxels <= 0 or not finite set to 1'.format(int(bad.sum())))
            gfactor[bad] = 1.0
        print('g-factor map: {} (range {:.3g} - {:.3g})'.format(args.gfactor, gfactor.min(), gfactor.max()))

    #### Load mask
    mask_data = None
    if mask_niipath is not None:
        if not os.path.isfile(mask_niipath):
            parser.error('Mask file not found: {}'.format(mask_niipath))
        print('\nMask image: {}'.format(mask_niipath))
        mask_NII  = nibabel.load(mask_niipath)
        mask_data = mask_NII.get_fdata()
        ## mask must match spatial dims of input (a 2D mask is accepted for single-slice data)
        if mask_data.size != int(numpy.prod(spatial_shape)) or \
           mask_data.shape[:2] != tuple(spatial_shape[:2]):
            parser.error('Mask spatial shape {} does not match input spatial shape {}.'
                         .format(mask_data.shape, spatial_shape))
        mask_data = numpy.asfortranarray(mask_data.reshape(spatial_shape, order='F') > 0)
        print('  shape\t\t -> {}'.format(mask_data.shape))
        print('  nonzero voxels -> {}'.format(int(mask_data.sum())))
        print('')

    #### Check output path(s) are writable
    for path in output_niipaths + (phase_out_paths or []):
        out_dir = os.path.dirname(os.path.abspath(path))
        if not os.path.isdir(out_dir):
            parser.error('Output directory does not exist: {}'.format(out_dir))

    ####
    print('--------------------------------------------------')
    print('---- Denoising parameters ------------------------')
    print('--------------------------------------------------')
    print('  Window size\t\t: {}'.format(window))
    print('  Stride size\t\t: {}'.format(stride if stride is not None else [1]*3))
    print('  Center only\t\t: {}'.format(center_only))
    print('  Optimal shrinkage\t: {}'.format(optim_shrinkage))
    print('  Joint noise estim.\t: {}'.format(joint_noise_est))
    print('  Noise estimator\t: {}'.format(noise_estimator))
    if mode_grouping is not None:
        print('  Mode grouping\t\t: {}'.format(mode_grouping))
    print('  Number of threads\t: {}'.format(num_threads if num_threads > 0 else "all cores"))
    print('')

    ####
    print('--------------------------------------------------')
    if nd == 4:
        print('---- Running MP-PCA ------------------------------')
    else:
        print('---- Running Tensor MP-PCA -----------------------')
    print('--------------------------------------------------')
    start_time = time.time()
    w    = numpy.array(window, dtype=numpy.int32)
    mg   = mode_grouping if mode_grouping is not None else []
    st   = stride        if stride        is not None else []
    gexp = None
    if gfactor is not None:
        gexp = gfactor.reshape(spatial_shape + (1,)*(nd - 3))
        input_data = input_data/gexp
    unwind_factor = None
    if args.unwind == 'linear':
        unwind_factor, _ = linear_unwinding(input_data, echo_trains, unwind_smooth)
        input_data = input_data*unwind_factor
    denoised, sigma2_map, _, snr_gain_map = tmppca_cpp.denoise_tmppca(
        numpy.asfortranarray(input_data), w, mg, mask_data, st,
        center_only, optim_shrinkage, joint_noise_est, num_threads, noise_estimator)
    if unwind_factor is not None:
        denoised = denoised*numpy.conj(unwind_factor)
        del unwind_factor
    if gexp is not None:
        denoised   = denoised*gexp
        sigma2_map = sigma2_map*gfactor**2
    if is_complex:
        denoised_phase = numpy.angle(denoised)
        denoised       = numpy.abs(denoised)
    print('---- Done in {:.3f} seconds ----'.format(time.time() - start_time))
    print('')

    ####
    if multi_input:
        split_and_save(denoised, splits, input_NIIs, output_niipaths)
    else:
        save_nifti(denoised, input_NIIs[0], output_niipaths[0])
    if phase_out_paths is not None:
        denoised_phase = radians_to_phase(denoised_phase, args.phase_out_scaling)
        if multi_input:
            split_and_save(denoised_phase, splits, input_NIIs, phase_out_paths)
        else:
            save_nifti(denoised_phase, input_NIIs[0], phase_out_paths[0])
    if sigma2_niipath  is not None:
        save_nifti(sigma2_map,   input_NIIs[0], sigma2_niipath)
    if snrgain_niipath is not None:
        save_nifti(snr_gain_map, input_NIIs[0], snrgain_niipath)
    print('')

###################################################################
############## Get CPU info
################################################################### 
def get_physCPU_number():
    # from joblib source code (commit d5c8274)
    # https://github.com/joblib/joblib/blob/master/joblib/externals/loky/backend/context.py#L220-L246
    if sys.platform == "linux":
        cpu_info = subprocess.run(
            "lscpu --parse=core".split(" "), capture_output=True)
        cpu_info = cpu_info.stdout.decode("utf-8").splitlines()
        cpu_info = {line for line in cpu_info if not line.startswith("#")}
        cpu_count_physical = len(cpu_info)
    elif sys.platform == "win32":
        cpu_info = subprocess.run(
            "wmic CPU Get NumberOfCores /Format:csv".split(" "),
            capture_output=True)
        cpu_info = cpu_info.stdout.decode('utf-8').splitlines()
        cpu_info = [l.split(",")[1] for l in cpu_info
                    if (l and l != "Node,NumberOfCores")]
        cpu_count_physical = sum(map(int, cpu_info))
    elif sys.platform == "darwin":
        cpu_info = subprocess.run(
            "sysctl -n hw.physicalcpu".split(" "), capture_output=True)
        cpu_info = cpu_info.stdout.decode('utf-8')
        cpu_count_physical = int(cpu_info)
    else:
        raise NotImplementedError(
            "unsupported platform: {}".format(sys.platform))
    if cpu_count_physical < 1:
            raise ValueError(
                "found {} physical cores < 1".format(cpu_count_physical))
    return cpu_count_physical

#### main
if __name__ == "__main__":
    sys.exit(main())