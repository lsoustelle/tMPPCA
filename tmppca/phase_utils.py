# Phase handling for complex MP-PCA: phase scaling and linear phase unwinding.
import numpy
from scipy import ndimage

def phase_to_radians(phase, scaling=None):
    # Convert a phase image to radians.
    # scaling None : the phase is expected in radians, in [-pi, pi].
    # scaling S    : phase_rad = value * pi / S, for a native range [-S, S).
    #                e.g. Siemens phase DICOMs (after dcm2niix): S = 4096.
    if scaling is None:
        pmax = float(numpy.nanmax(numpy.abs(phase)))
        if pmax > numpy.pi + 1e-3:
            raise ValueError('phase values up to {:.4g} are not in radians; give the native range with '
                             '--phase_in_scaling (e.g. 4096 for Siemens phase images).'.format(pmax))
        return phase
    if scaling <= 0:
        raise ValueError('--phase_in_scaling must be > 0.')
    pmin, pmax = float(numpy.nanmin(phase)), float(numpy.nanmax(phase))
    if pmin < -scaling*1.001 or pmax > scaling*1.001:
        raise ValueError('phase values [{:.4g}, {:.4g}] exceed the range [-{}, {}] given by --phase_in_scaling.'
                         .format(pmin, pmax, scaling, scaling))
    return phase*(numpy.pi/scaling)


def radians_to_phase(phi, scaling=None):
    # Inverse of phase_to_radians: radians (scaling None) or value = phi * S / pi in [-S, S).
    # S is a scalar (e.g. 4096 restores the Siemens range [-4096, 4095]). phi = +pi maps to -S
    # (same angle), so the output never reaches +S.
    if scaling is None:
        return phi
    if scaling <= 0:
        raise ValueError('--phase_out_scaling must be > 0.')
    v = (phi*(scaling/numpy.pi)).astype(numpy.float32) # float32 = output type; wrap after rounding
    return numpy.where(v >= scaling, v - 2*scaling, v)


def linear_unwinding(data, echo_trains, smooth=2.0):
    # Linear phase unwinding along the echoes (multi-gradient-echo data).
    # data        : complex array (X,Y,Z,N), or (X,Y,Z,n_echoes,n_trains) (5D), volumes ordered echo-fastest.
    # echo_trains : number of echoes per train (int, N = n_echoes x n_trains), or the list of train lengths in
    #               volume order (sum = N), e.g. [3, 6] for a 3-echo input followed by a 6-echo input.
    #               A train of length 1 (single volume) is left unchanged.
    # smooth      : Gaussian sigma (voxels) applied to the lag-1 product before taking its angle: a scalar or
    #               one value per spatial axis, each >= 1. A voxel-wise estimate is not allowed: it is computed
    #               from the same noisy data it is applied to, absorbs part of the noise and biases MP-PCA
    #               (higher P, underestimated sigma2).
    # In each echo train g, the phase step between consecutive echoes is
    #     dphi_g(r) = angle( sum_k y_{k+1}(r) conj(y_k(r)) )     (= 2 x pi x df(r) x dTE_g, wrapped)
    # and the factor exp(-i k dphi_g) (k = 0 .. n_g-1) removes the linear phase evolution. dphi is estimated
    # per train, so trains may differ in length and echo spacing. The echo times are not needed (equal
    # spacing within a train is assumed), and wrapping of dphi is irrelevant because k is an integer.
    # Returns the factor (same shape as data) and the list of dphi maps (X,Y,Z), one per train (None for
    # single-volume trains).
    shape = data.shape
    y = data.reshape(shape[:3] + (-1,), order='F')
    n_vol = y.shape[3]
    if numpy.isscalar(echo_trains):
        if n_vol % int(echo_trains):
            raise ValueError('linear_unwinding: {} volumes is not a multiple of {} echoes.'.format(n_vol, echo_trains))
        echo_trains = [int(echo_trains)]*(n_vol // int(echo_trains))
    echo_trains = [int(n) for n in echo_trains]
    if sum(echo_trains) != n_vol or min(echo_trains) < 1:
        raise ValueError('linear_unwinding: echo train lengths {} do not add up to {} volumes.'.format(echo_trains, n_vol))
    sig = [float(smooth)]*3 if numpy.isscalar(smooth) else [float(v) for v in smooth]
    if len(sig) != 3 or min(sig) < 1:
        raise ValueError('linear_unwinding: smooth must be >= 1 voxel along each axis (voxel-wise is not allowed).')
    if shape[2] == 1:
        sig[2] = 0.0 # 2D data: no smoothing across slices
    factor = numpy.ones(y.shape, dtype=numpy.complex128)
    dphis, v0 = [], 0
    for n in echo_trains:
        if n == 1:
            dphis.append(None); v0 += 1; continue
        t = y[..., v0:v0 + n]
        c = (t[..., 1:]*numpy.conj(t[..., :-1])).sum(3) # (X,Y,Z)
        c = ndimage.gaussian_filter(c.real, sig) + 1j*ndimage.gaussian_filter(c.imag, sig)
        dphi = numpy.angle(c)
        factor[..., v0:v0 + n] = numpy.exp(-1j*numpy.arange(n)*dphi[..., None])
        dphis.append(dphi); v0 += n
    return factor.reshape(shape, order='F'), dphis
