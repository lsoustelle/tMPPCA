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

def load_nifti_list(paths, dtype=numpy.float64, atol=1e-4):
    """Load several 4D NIfTI images on the same spatial grid and concatenate
    them along the 4th axis (the number of volumes may differ).

    Returns
    -------
    data   : ndarray, shape (X, Y, Z, N1 + N2 + ...)
    splits : list of the number of volumes of each image [N1, N2, ...]
    imgs   : list of nibabel images (templates for ``split_and_save``)
    """
    datas, imgs = [], []
    for path in paths:
        d, img = load_nifti(path, min_ndim=4, max_ndim=4, dtype=dtype)
        if datas:
            if d.shape[:3] != datas[0].shape[:3]:
                raise ValueError('{}: spatial shape {} differs from {} ({}).'
                                 .format(path, d.shape[:3], paths[0], datas[0].shape[:3]))
            if not numpy.allclose(img.affine, imgs[0].affine, atol=atol):
                raise ValueError('{}: affine differs from {}.'.format(path, paths[0]))
        datas.append(d)
        imgs.append(img)
    return numpy.concatenate(datas, axis=3), [d.shape[3] for d in datas], imgs

def split_and_save(data, splits, imgs, paths, dtype=numpy.float32):
    """Split ``data`` along the 4th axis into blocks of ``splits`` volumes and
    save each block with the header of its own input image."""
    blocks = numpy.split(data, numpy.cumsum(splits)[:-1], axis=3)
    for block, img, path in zip(blocks, imgs, paths):
        save_nifti(block, img, path, dtype=dtype)
