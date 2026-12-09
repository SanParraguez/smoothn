# -*- coding: utf-8 -*-
"""
Smooth and predict incomplete gridded data.
"""

__all__ = [
    'smoothn'
]

# === IMPORTS =======================================================

import numpy as np
from scipy.fft import dctn, idctn
from scipy.optimize import minimize
from scipy.ndimage.morphology import distance_transform_edt


# === FUNCTIONS =====================================================

def smoothn(y, s=None, tolz=1e-3, z0=None, w=None, di=None,
            robust=False, max_iter=1000, robust_iter=3, workers=1,
            return_s=False):
    """
    Smooth gridded data and predict values at missing locations.

    The fit uses a discrete cosine transform and penalized least squares. The
    smoothing parameter can be supplied directly or selected by minimizing
    the generalized cross-validation (GCV) score. Optional robust iterations
    reduce the influence of outliers.

    Parameters
    ----------
    y : numpy.ndarray or numpy.ma.MaskedArray
        One- or higher-dimensional gridded observations. For an ordinary
        array, ``NaN`` and infinite values are treated as missing; for a
        masked array, its existing mask is used.
    s : float or None, optional
        Non-negative smoothing parameter. If ``None``, choose it by
        minimizing the GCV score. The default is ``None``.
    tolz : float, optional
        Relative change tolerance for the iterative fit. Iteration stops when
        the change in the estimate is below this value. The default is
        ``1e-3``.
    z0 : numpy.ndarray or None, optional
        Initial estimate of the smoothed data, used when weighted fitting is
        needed. If omitted, the implementation initializes from the observed
        values using nearest-neighbor estimates. The default is ``None``.
        When weighted fitting is active, passing a multi-element array
        currently raises an ambiguous truth-value error; leave this unset to
        use the built-in initializer.
    w : numpy.ndarray, optional
        Non-negative confidence weights with the same shape as ``y``. Larger
        values give observations more influence. If omitted, observed values
        receive equal weight and missing values receive zero weight.
    di : numpy.ndarray, optional
        Writable numeric array of shape ``(y.ndim,)`` containing one grid
        spacing per dimension. If omitted, unit spacing is used. The supplied
        array is normalized by its largest value in place.
    robust : bool, optional
        If true, perform robust iterations to reduce the influence of
        outliers. The default is ``False``.
    max_iter : int, optional
        Maximum number of fitting iterations per robust iteration. The
        default is ``1000``.
    robust_iter : int, optional
        Maximum number of robust reweighting iterations. The total number of
        fitting iterations can be up to ``max_iter * robust_iter``. The
        default is ``3``.
    workers : int, optional
        Number of workers passed to SciPy's multidimensional discrete cosine
        transforms. The default is ``1``.
    return_s : bool, optional
        If true, return the smoothing parameter along with the fitted data.
        This is useful when reusing or tuning the selected value. The default
        is ``False``.

    Returns
    -------
    numpy.ndarray or tuple of (numpy.ndarray, float)
        Smoothed data with the same shape as ``y``; missing locations are
        predicted by the fitted surface. If ``return_s=True``, return a tuple
        containing the estimate and the smoothing parameter.

    Notes
    -----
    The nearest-neighbor initializer used for missing data currently supports
    one-, two-, and three-dimensional arrays. Set ``s`` explicitly to reuse a
    smoothing parameter selected for comparable data.

    Examples
    --------
    Smooth data containing missing values and return the selected parameter::

        estimate, smoothing = smoothn(data, robust=True, return_s=True)

    Reuse a fixed smoothing parameter::

        estimate = smoothn(data, s=smoothing)

    References
    ----------
    Garcia, D. (2010). Robust smoothing of gridded data in one and higher
    dimensions with missing values. *Computational Statistics & Data Analysis*,
    54, 1167–1178. https://doi.org/10.1016/j.csda.2009.09.020
    """
    # Create MaskedArray in case it contains (NaN, Inf)
    y = to_masked(y)

    # Define dimensions
    n = y.size
    d = y.ndim
    shape = y.shape
    nf = y.count()

    # Create spacing vector
    if di is None:
        di = np.ones(d)
    di /= np.max(di)

    # Create weights matrix
    if w is None:
        w = np.ones(shape)
    w = w/np.max(w) * ~y.mask
    if np.any(w < 0):
        raise ValueError('All weights must be >=0')

    # Define if it has a weight matrix and if the smoothing factor needs to be calculated
    isweight = np.any(w < 1)
    isauto = s is None

    # Create Lambda tensor (see reference) and calculate Gamma if S is given
    lamb = create_lambda(y, di)
    if not isauto:
        gamm = 1 / (1 + s * lamb ** 2)
        s_lim = None
    else:
        # Set limit values for S to be calculated
        gamm = None
        h_lim = np.array([1-1e-5, 1e-5])
        s_lim = (((1 + np.sqrt(1 + 8 * h_lim ** (2 / d))) / (4 * h_lim ** (2 / d))) ** 2 - 1) / 16

    # ===== Initial values for iteration =====
    w_tot = w.copy()
    # Initial condition for z if is weighted
    if isweight:
        # Initialize z
        if z0:
            z = z0.copy()
        else:
            z = initz(y)
    else:
        z = np.zeros(shape)

    z0 = z

    y_fill = y.filled(0.0)  # Assign arbitrary value to missing data

    # ===== START ITERATIONS =====

    for i in range(robust_iter):

        aow = np.sum(w_tot)/n
        miss = np.inf

        for k in range(max_iter):

            if miss < tolz:
                break

            # Calculate discrete cosine transform
            xdc = w_tot * (y_fill - z) + z
            dcty = dctn(xdc, norm='ortho', workers=workers)

            # Estimate value of s
            if isauto:
                s = minimize(gcv_score, x0=np.array(1.0),
                             args=(y, w_tot, n, nf, dcty, lamb, aow), bounds=[s_lim]).x
                gamm = 1 / (1 + s * lamb ** 2)

            # Calculate inverse discrete cosine transform
            z = idctn(gamm * dcty, norm='ortho', workers=workers)

            # Check jump, if it's less than tolerance iterations are terminated
            res = z0-z
            miss = isweight * np.sqrt(np.sum(res ** 2)) / np.sqrt(np.sum(z ** 2))
            z0 = z

        if robust:
            u = studentized_residuals(y_fill, z, ~y.mask, s)
            w_tot = w * biweight(u)
            isweight = True
        else:
            break

    return z if not return_s else (z, s)


# ===================================================================

def gcv_score(s, y, w_tot, n, nf, dcty, lamb, aow=None):
    """
    Calculate the generalized cross-validation score for a candidate ``s``.

    This helper evaluates the residual error and effective degrees of freedom
    for the current weighted fit. It is used by :func:`smoothn` to select the
    smoothing parameter automatically.

    Parameters
    ----------
    s : float
        Candidate smoothing parameter.
    y : np.ma.MaskedArray
        The input data as a masked array.
    w_tot : np.ndarray
        Weights used for the current fit.
    n : int
        Total number of elements in the input array.
    nf : int
        Number of observed, finite elements.
    dcty : np.ndarray
        Discrete cosine transform of the current weighted estimate.
    lamb : np.ndarray
        Eigenvalue tensor for the smoothing operator.
    aow : float
        Mean weight in the input data.

    Returns
    -------
    float
        GCV score for the candidate smoothing parameter.
    """
    gamm = 1 / (1 + s * lamb ** 2)

    if aow > 0.9:
        a = dcty * (gamm - 1)
        rss = np.sum(a ** 2)
    else:
        y_hat = idctn(dcty * gamm, norm='ortho')
        dy = y.compressed() - y_hat[~y.mask]
        rss = np.sum((np.sqrt(w_tot[~y.mask]) * dy) ** 2)

    trh = gamm.sum()
    gcv = rss / nf / (1 - trh / n) ** 2
    return gcv


# ===================================================================

def to_masked(y):
    """
    Return ``y`` as a masked array, masking invalid values if needed.

    Parameters
    ----------
    y : ndarray
        Input data. Existing masked arrays are returned unchanged.

    Returns
    -------
    ma.MaskedArray
        Masked input array. For an ordinary array, ``NaN`` and infinite
        values are masked.
    """
    if not np.ma.isMaskedArray(y):
        y = np.ma.masked_invalid(y)
    return y


# ====================================================================

def create_lambda(y, dx):
    """
    Build the eigenvalue tensor for the penalized least-squares operator.

    Parameters
    ----------
    y : np.ndarray
        Input array; its shape defines the number of points per dimension.
    dx : tuple of float
        Relative grid spacing for each dimension.

    Returns
    -------
    np.ndarray
        Eigenvalue tensor with the same shape as ``y``.

    References
    ----------
    * Per Christian Hansen, "Rank-Deficient and Discrete Ill-Posed Problems: Numerical Aspects of Linear Inversion",
    SIAM, 1998.
    """
    d = y.ndim
    lamb = np.zeros(y.shape)
    for i in range(d):
        siz0 = np.ones(d, dtype=int)
        siz0[i] = y.shape[i]
        lamb += (2 - 2 * np.cos(np.pi * np.arange(y.shape[i]).reshape(siz0) / y.shape[i])) / dx[i] ** 2
    return lamb


# ===================================================================

def initz(y):
    """
    Initialize missing observations by copying the nearest observed value.

    Parameters
    ----------
    y : np.ma.MaskedArray
        Input masked array. When it contains missing values, it must be
        one-, two-, or three-dimensional.

    Returns
    -------
    np.ndarray
        Initial estimate with the same shape as ``y``.
    """
    if np.any(y.mask):
        _, li = distance_transform_edt(y.mask, return_indices=True)
        z0 = np.zeros(y.shape)
        z0[~y.mask] = y[~y.mask]
        if y.ndim == 1:
            z0[y.mask] = y[li[0][y.mask]]
        elif y.ndim == 2:
            z0[y.mask] = y[li[0][y.mask], li[1][y.mask]]
        elif y.ndim == 3:
            z0[y.mask] = y[li[0][y.mask], li[1][y.mask], li[2][y.mask]]
        else:
            raise NotImplementedError(f"Algorithm not implemented for {y.ndim}-dimensional data")
    else:
        z0 = y
    return z0


# ===================================================================

def studentized_residuals(y, z, mask, s):
    """
    Calculate robustly scaled residuals for the current smooth estimate.

    Residuals are scaled by the median absolute deviation and an estimate of
    the diagonal of the smoother's hat matrix.

    Parameters
    ----------
    y : np.ndarray
        Input data with missing values filled for the fit.
    z : np.ndarray
        Current smoothed estimate.
    mask : np.ndarray
        Boolean array selecting observed values (true for observations).
    s : float
        Smoothing parameter used to estimate the hat-matrix diagonal.

    Returns
    -------
    np.ndarray
        Studentized residual array with the same shape as ``y``.
    """
    r = y - z

    # Calculate the median absolute deviation
    mad = np.median(np.abs(r[mask] - np.median(r[mask])))

    # Calculate the hat matrix
    n = r.ndim
    a = np.sqrt(1 + 16 * s)
    h = (np.sqrt(1 + a) / (np.sqrt(2) * a)) ** n

    # Calculate the Studentized residuals
    u = r / (1.4826 * mad * np.sqrt(1 - h))

    return u


# ===================================================================

def biweight(u, c=4.685):
    """
    Return Tukey bisquare weights for standardized residuals.

    Parameters
    ----------
    u : np.ndarray
        Studentized residuals.
    c : float, optional
        Cutoff beyond which residuals receive zero weight. The default is
        ``4.685``.

    Returns
    -------
    np.ndarray
        Weights with the same shape as ``u``; each lies between zero and one.
    """
    subset = np.less(np.abs(u), c)
    bw = (1 - (u / c) ** 2) ** 2 * subset

    return bw
