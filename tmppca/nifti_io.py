# NIfTI I/O helpers for (t)MP-PCA denoising.
# Compensate for potential errors when re-writing NIfTIs directly into 5D 
# while potentially omitting to update some header info (typically dim[0] -- nibabel-sensitive)

import warnings
import numpy
import nibabel

def load_nifti(path, min_ndim=4, max_ndim=5, dtype=numpy.float64):
    """Load a 4D/5D NIfTI image robustly.

    Returns
    -------
    data : ndarray, shape (X, Y, Z, M1[, M2]) -- Z kept even when Z == 1
    img  : nibabel image whose header ``dim`` is consistent with ``data``
           (use it as a template when saving results)
    """
    img = nibabel.load(path)
    hdr = img.header.copy()
    dim = [int(d) for d in hdr['dim']]

    # true dimensionality = last axis whose size is > 1, at least min_ndim
    last_non_singleton = max([i for i in range(1, 8) if dim[i] > 1], default=1)
    ndim = max(last_non_singleton, min_ndim)
    if ndim > max_ndim:
        raise ValueError('{}: image has {} dimensions (dim={}); at most {} supported.'
                         .format(path, ndim, dim[1:8], max_ndim))

    if ndim != dim[0]:
        if ndim > dim[0]:
            warnings.warn('{}: header dim[0]={} but dim={} -> reading as {}D.'
                          .format(path, dim[0], dim[1:8], ndim))
        hdr['dim'][0] = ndim
        for i in range(ndim + 1, 8):
            hdr['dim'][i] = 1
        
        hdr.set_data_offset(img.dataobj.offset)
        proxy = nibabel.arrayproxy.ArrayProxy(img.dataobj.file_like, hdr)
        data = numpy.asarray(proxy, dtype=dtype)
        img = nibabel.Nifti1Image(data, img.affine, hdr) if isinstance(img, nibabel.Nifti1Image) \
            else nibabel.Nifti2Image(data, img.affine, hdr)
    else:
        data = numpy.asarray(img.get_fdata(dtype=dtype))

    if data.ndim < min_ndim:
        raise ValueError('{}: expected at least {}D data, got shape {}.'
                         .format(path, min_ndim, data.shape))
    return data, img

def save_nifti(data, template_img, path, dtype=numpy.float32):
    """Save ``data`` with the affine/header of ``template_img``.
    The header ``dim`` is updated from ``data.shape`` by nibabel."""
    hdr = template_img.header.copy()
    hdr.set_data_dtype(dtype)
    out = type(template_img)(numpy.asarray(data, dtype=dtype), template_img.affine, hdr)
    nibabel.save(out, path)
