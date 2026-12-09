# -*- coding: utf-8 -*-
"""
Fill selected missing-value regions in gridded data.
"""

__all__ = [
    'inpaintn'
]


# === IMPORTS =======================================================

import numpy as np
import scipy

from .smoothn import smoothn


# === FUNCTIONS =====================================================

def inpaintn(
    data: np.ndarray | np.ma.MaskedArray,
    s: float | int | None = None,
    structure: np.ndarray | None = None,
    max_size: int | None = None,
    robust: bool = False,
    **kwargs
):
    """
    Fill missing values by fitting a smooth surface with :func:`smoothn`.

    Missing values are grouped into connected components. By default, every
    missing value is eligible for filling; set ``max_size`` to fill only
    components no larger than the requested size. Values outside the selected
    components are preserved.

    Parameters
    ----------
    data : numpy.ndarray or numpy.ma.MaskedArray
        Gridded input data. For an ordinary array, ``NaN`` and infinite values
        are treated as missing. For a masked array, its existing mask defines
        the missing values.
    s : float or None, optional
        Smoothing parameter passed to :func:`smoothn`. If ``None``, it is
        selected by generalized cross-validation (GCV). The default is
        ``None``.
    structure : numpy.ndarray, optional
        Structuring element used to identify connected missing-value regions;
        see :func:`scipy.ndimage.label`. If omitted, a full neighborhood of
        size 3 in each dimension is used.
    max_size : int or None, optional
        Largest connected missing-value component to fill. ``None``, ``0``,
        and ``-1`` fill all missing values; a positive value fills only
        components containing at most that many elements. The default is
        ``None``.
    robust : bool, optional
        If true, use robust iterations to reduce the influence of outliers.
        The default is ``False``.
    **kwargs
        Additional keyword arguments forwarded to :func:`smoothn`, such as
        ``tolz``, ``max_iter``, ``workers``, and ``return_s``.

    Returns
    -------
    numpy.ma.MaskedArray or tuple of (numpy.ma.MaskedArray, float)
        A copy of the input with selected missing values filled. Any
        unselected masked regions remain masked. If ``return_s=True`` is
        passed in ``kwargs``, also return the smoothing parameter selected or
        used by :func:`smoothn`.

    Notes
    -----
    When missing values require nearest-neighbor initialization, the current
    implementation supports one-, two-, and three-dimensional data.

    Examples
    --------
    Fill all missing values and estimate the smoothing parameter::

        filled, smoothing = inpaintn(data, return_s=True)

    Fill only missing regions containing at most 20 elements::

        partly_filled = inpaintn(data, max_size=20, robust=True)
    """
    data = np.ma.masked_invalid(data)

    # copy array to avoid modifications
    z = data.copy()

    # fill complete array
    if max_size in [None, 0, -1]:
        mask_clean = data.mask

    # fill small holes with max_size
    elif max_size > 0:

        if structure is None:
            structure = np.ones(tuple([3] * data.ndim), dtype=np.int16)
        labeled, n_labels = scipy.ndimage.label(data.mask, structure=structure)

        sizes = scipy.ndimage.sum_labels(np.ones_like(data), labeled, index=range(n_labels + 1))
        mask_size = sizes <= max_size
        mask_clean = mask_size[labeled]

    # raise otherwise
    else:
        raise ValueError(f'max_size should be either 0 or a positive int, found {max_size}')

    # update z and return
    if kwargs.get('return_s', False):
        z0, s = smoothn(data, s=s, robust=robust, **kwargs)
        z[mask_clean] = z0[mask_clean]
        return z, s
    else:
        z[mask_clean] = smoothn(data, s=s, robust=robust, **kwargs)[mask_clean]
        return z
