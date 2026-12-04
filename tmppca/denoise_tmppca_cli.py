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

def main():
    ## parse arguments
    text_description = "Sliding-window (tensor) MP-PCA for multi-dimensional MRI data denoising.\n \
        Implements the MP-PCA algorithm with symmetric noise estimator [1, 2, 4].\n \
        The denoiser operates on 4D (X,Y,Z,N; regular MP-PCA) or 5D (X,Y,Z,echoes,contrasts; tensor MP-PCA) data.\n \
        Single-slice (2D) acquisitions are supported with Z=1 (X,Y,1,N or X,Y,1,echoes,contrasts).\n \
        The number of dimensions is read from the NIfTI dim array (dim[5]>1 -> 5D).\n \
        Several 4D inputs (comma-separated, same spatial grid) are concatenated along the 4th dimension,\n \
        denoised together (regular MP-PCA), and split back into one output per input.\n \
        \nReferences: \
            \n\t [1] Veraart J et al., Denoising of diffusion MRI using random matrix theory, NeuroImage 2016. \
            \n\t [2] Olesen JL et al., Tensor denoising of multidimensional MRI data, Magn Reson Med. 2022. \
            \n\t [3] Fernandes F et al., MP-PCA denoising of fMRI time-series data can lead to artificial activation “spreading”, NeuroImage 2023. \
            \n\t [4] Cordero-Grande L et al., Complex diffusion-weighted image estimation via matrix recovery under general noise models, NeuroImage 2019. \
        \nPlease cite: Olesen JL et al., Magn Reson Med 2022. doi:10.1002/mrm.29478"
    
    parser = argparse.ArgumentParser(description=text_description, formatter_class=RawTextHelpFormatter)
    parser.add_argument('input',        help="Input NIfTI path (4D or 5D image), or several comma-separated\n"
                                             "4D image paths (e.g. a.nii,b.nii), concatenated along the 4th dimension")
    parser.add_argument('output',       help="Output denoised NIfTI path, or one comma-separated path per input")
    parser.add_argument('--window',     required=True, nargs="?",
                                        help="Patch window size (comma-separated), must match spatial dims of input.\n"
                                             "  - For 3D & 2D-multi-slice spatial data: 3 values (e.g. 5,5,5)\n"
                                             "  - For single-slice data (Z=1): 2 values (e.g. 5,5)")
    parser.add_argument('--sigma2',     nargs="?", help="Output sigma² map NIfTI path (optional; a single map for all inputs)")
    parser.add_argument('--snr_gain',   nargs="?", help="Output SNR gain map NIfTI path (optional; a single map for all inputs)")
    parser.add_argument('--mask',       nargs="?", help="Input binary brain mask NIfTI path")
    parser.add_argument('--num_threads', nargs="?", type=int, default=0,
                                        help="Number of OpenMP threads (default: 0 = all cores).")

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
                                             "  symmetric   : width/energy sigma2 crossover criterion [1, 2, 4] (default)\n"
                                             "  upper_bound : MP upper-bound criterion [2]")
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
    if set(map(os.path.abspath, output_niipaths)) & set(map(os.path.abspath, input_niipaths)):
        parser.error('An output path is identical to an input path.')
    sigma2_niipath  = args.sigma2
    snrgain_niipath = args.snr_gain
    mask_niipath    = args.mask
    num_threads     = args.num_threads if args.num_threads is not None else 0
    num_threads     = get_physCPU_number() if num_threads > get_physCPU_number() else num_threads
    optim_shrinkage = not args.no_shrinkage
    joint_noise_est = not args.no_joint_noise
    center_only     = args.center_only
    noise_estimator = args.noise_estimator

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
            print('  concatenated along the 4th dimension')
        else:
            print('Input image: {}'.format(input_niipaths[0]))
            input_data, input_NII = load_nifti(input_niipaths[0])
            input_NIIs = [input_NII]
    except ValueError as e:
        parser.error(str(e) + (' Multiple inputs must be 4D images on the same grid.' if multi_input else ''))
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

    #### Load mask
    mask_data = None
    if mask_niipath is not None:
        if not os.path.isfile(mask_niipath):
            parser.error('Mask file not found: {}'.format(mask_niipath))
        print('Mask image: {}'.format(mask_niipath))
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
    for path in output_niipaths:
        out_dir = os.path.dirname(os.path.abspath(path))
        if not os.path.isdir(out_dir):
            parser.error('Output directory does not exist: {}'.format(out_dir))

    ####
    print('--------------------------------------------------')
    print('---- (t)MP-PCA denoising parameters --------------')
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
    print('---- Running (t)MP-PCA denoising -----------------')
    print('--------------------------------------------------')
    start_time = time.time()
    w    = numpy.array(window, dtype=numpy.int32)
    mg   = mode_grouping if mode_grouping is not None else []
    st   = stride        if stride        is not None else []
    denoised, sigma2_map, _, snr_gain_map = tmppca_cpp.denoise_tmppca(
        numpy.asfortranarray(input_data), w, mg, mask_data, st,
        center_only, optim_shrinkage, joint_noise_est, num_threads, noise_estimator)
    print('---- Done in {:.3f} seconds ----'.format(time.time() - start_time))
    print('')

    ####
    if multi_input:
        split_and_save(denoised, splits, input_NIIs, output_niipaths)
    else:
        save_nifti(denoised, input_NIIs[0], output_niipaths[0])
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