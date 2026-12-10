"""
Smooth and predict incomplete gridded data.
"""

__all__ = [
    'smoothn'
]

# === IMPORTS =======================================================

import numpy as np
import scipy


# === FUNCTIONS =====================================================

def smoothn(
    y: np.ndarray | np.ma.MaskedArray,
    s: int | float | None = None,
    tolz: int | float = 1e-3,
    z0: np.ndarray | None = None,
    w: np.ndarray | None = None,
    di: np.ndarray | None = None,
    robust: bool = False,
    max_iter: int = 100,
    robust_iter: int = 3,
    workers: int = 1,
    return_s: bool = False
):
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
        values using nearest-neighbor estimates followed by coarse smoothing.
        The default is ``None``.
    w : numpy.ndarray, optional
        Finite, non-negative confidence weights with the same shape as ``y``.
        Larger values give observations more influence. If omitted, observed
        values receive equal weight and missing values receive zero weight.
    di : numpy.ndarray, optional
        Numeric array of shape ``(y.ndim, )`` containing one positive grid
        spacing per dimension. If omitted, unit spacing is used. A normalized
        copy is used internally; the supplied array is not modified.
    robust : bool, optional
        If true, perform robust iterations to reduce the influence of
        outliers. The default is ``False``.
    max_iter : int, optional
        Maximum number of fitting iterations per robust iteration. The
        default is ``100``, matching the MATLAB implementation.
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
    y = np.ma.masked_invalid(y)

    n = y.size
    shape = y.shape
    nf = y.count()

    if n == 0:
        raise ValueError('Input data must not be empty')
    if nf == 0:
        raise ValueError('Input data must contain at least one finite observation')
    if max_iter < 1 or robust_iter < 1:
        raise ValueError('max_iter and robust_iter must be positive')
    if max_iter % int(max_iter) != 0:
        raise ValueError('max_iter must be integer')

    if s is not None:
        if np.ndim(s) != 0 or not np.isfinite(s) or s < 0:
            raise ValueError('s must be a finite non-negative scalar')
        s = float(s)

    max_iter = int(max_iter)
    isauto = s is None
    s = 0.0 if s is None else s

    if n == 1:
        z = np.asarray(y.filled(0.0), dtype=float)
        return z if not return_s else (z, s)

    # Create spacing vector
    d = y.ndim
    if di is None:
        di = np.ones(d, dtype=float)
    else:
        di = np.asarray(di, dtype=float).copy()
        if di.shape != (d,) or np.any(~np.isfinite(di)) or np.any(di <= 0):
            raise ValueError(f'di must contain {d} finite positive spacings')
    di /= np.max(di)

    # Create weights matrix
    if w is None:
        w = np.ones(shape, dtype=float)
    else:
        w = np.asarray(w, dtype=float)
        if w.shape != shape:
            raise ValueError('w must have the same shape as y')
        w = w.copy()
    w *= ~y.mask
    if np.any(~np.isfinite(w)) or np.any(w < 0):
        raise ValueError('All weights must be finite and non-negative')
    max_weight = np.max(w)
    if max_weight <= 0:
        raise ValueError('At least one observed value must have a positive weight')
    w /= max_weight

    isweight = np.any(w < 1)

    # Create Lambda tensor (see reference) and calculate Gamma if `s` is provided
    lamb = create_lambda(y, di)
    if isauto:
        active_dimensions = sum(size > 1 for size in shape)
        h_lim = np.array([0.99, 1e-6])
        h_power = h_lim ** (2 / active_dimensions)
        s_lim = (((1 + np.sqrt(1 + 8 * h_power)) / (4 * h_power)) ** 2 - 1) / 16
        gamm = None
    else:
        s_lim = -1
        gamm = 1 / (1 + s * lamb ** 2)

    w_tot = w.copy()
    if isweight:
        if z0 is None:
            z = initz(y)
        else:
            z = np.asarray(z0, dtype=float)
            if z.shape != shape or np.any(~np.isfinite(z)):
                raise ValueError('z0 must be a finite array with the same shape as y')
            z = z.copy()
    else:
        z = np.zeros(shape, dtype=float)

    relaxation = 1.75 if isweight else 1.0
    y_fill = y.filled(0.0)  # Assign arbitrary value to missing data

    # --- Start robust iterations ---
    for _ in range(robust_iter):
        aow = np.sum(w_tot) / n
        previous = z.copy()
        miss = np.inf

        for iteration in range(1, max_iter + 1):

            if miss < tolz:
                break

            # Calculate discrete cosine transform
            xdc = w_tot * (y_fill - z) + z
            dcty = scipy.fft.dctn(xdc, norm='ortho', workers=workers)

            # Estimate value of s (only if iteration is a power of 2)
            if isauto and (iteration & (iteration - 1)) == 0:
                log_bounds = np.log10(s_lim)
                optimum = scipy.optimize.minimize_scalar(
                    lambda log_s: gcv_score(
                        10 ** log_s, y, w_tot, n, nf, dcty, lamb, aow, workers=workers
                    ),
                    bounds=(log_bounds[0], log_bounds[1]), method='bounded',
                    options={'xatol': 0.1})
                s = float(10 ** optimum.x)
                gamm = 1 / (1 + s * lamb ** 2)

            # Calculate inverse discrete cosine transform
            smoothed = scipy.fft.idctn(gamm * dcty, norm='ortho', workers=workers)
            z = relaxation * smoothed + (1 - relaxation) * z

            change = np.linalg.norm(previous - z)
            estimate_norm = np.linalg.norm(z)
            miss = change / estimate_norm if estimate_norm else change
            previous = z.copy()

        if not robust:
            break

        observed = ~np.ma.getmaskarray(y)
        u = studentized_residuals(y_fill, z, observed, s, di=di)
        robust_weights = biweight(u)
        updated_weights = w * robust_weights
        if not np.any(updated_weights):
            break
        w_tot = updated_weights

    return z if not return_s else (z, s)


# ===================================================================

def gcv_score(
    s: int | float,
    y: np.ma.MaskedArray,
    w_tot: np.ndarray,
    n: int,
    nf: int,
    dcty: np.ndarray,
    lamb: np.ndarray,
    aow: int | float = 1.0,
    workers: int = 1
):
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
    workers : int
        Number of workers passed to SciPy's multidimensional discrete cosine
        transforms. The default is ``1``.

    Returns
    -------
    float
        GCV score for the candidate smoothing parameter.
    """
    gamm = 1 / (1 + s * lamb ** 2)

    if aow > 0.9:
        a = dcty * (gamm - 1)
        rss: float = np.sum(a ** 2)
    else:
        y_hat = scipy.fft.idctn(dcty * gamm, norm='ortho', workers=workers)
        dy = y.compressed() - y_hat[~y.mask]
        rss: float = np.sum((np.sqrt(w_tot[~y.mask]) * dy) ** 2)

    trh = gamm.sum()
    gcv = rss / nf / (1 - trh / n) ** 2
    return gcv


# ====================================================================

def create_lambda(y: np.ndarray, dx: tuple | np.ndarray) -> np.ndarray:
    """
    Build the eigenvalue tensor for the penalized least-squares operator.

    Parameters
    ----------
    y : np.ndarray
        Input array; its shape defines the number of points per dimension.
    dx : tuple | np.ndarray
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

def initz(y: np.ma.MaskedArray) -> np.ndarray:
    """
    Initialize missing observations using nearest neighbors and coarse smoothing.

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
        _, li = scipy.ndimage.distance_transform_edt(y.mask, return_indices=True)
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
        z0 = np.asarray(y.filled(0.0), dtype=float)

    coefficients = scipy.fft.dctn(z0, norm='ortho')
    for axis, size in enumerate(y.shape):
        retained = int(np.ceil(size / 10))
        selection = [slice(None)] * y.ndim
        selection[axis] = slice(retained, None)
        coefficients[tuple(selection)] = 0
    return scipy.fft.idctn(coefficients, norm='ortho')


# ===================================================================

def studentized_residuals(
    y: np.ndarray,
    z: np.ndarray,
    mask: np.ndarray,
    s: int | float,
    di: np.ndarray | None = None
) -> np.ndarray:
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
    di : np.ndarray or None, optional
        Normalized grid spacing for each dimension. If omitted, unit spacing
        is used.

    Returns
    -------
    np.ndarray
        Studentized residual array with the same shape as ``y``.
    """
    r = y - z

    # Calculate the median absolute deviation
    mad = np.median(np.abs(r[mask] - np.median(r[mask])))

    # Calculate the hat matrix
    if di is None:
        di = np.ones(r.ndim)
    h = 1.0
    for axis, size in enumerate(r.shape):
        if size == 1:
            continue
        a = np.sqrt(1 + 16 * s / di[axis] ** 4)
        h *= np.sqrt(1 + a) / (np.sqrt(2) * a)

    # Calculate the Studentized residuals
    with np.errstate(divide='ignore', invalid='ignore'):
        u = r / (1.4826 * mad * np.sqrt(1 - h))

    return u


# ===================================================================

def biweight(u: np.ndarray, c: int | float = 4.685) -> np.ndarray:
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
    with np.errstate(over='ignore', invalid='ignore'):
        subset = np.less(np.abs(u), c)
        bw = (1 - (u / c) ** 2) ** 2 * subset
    return np.nan_to_num(bw, nan=0.0, posinf=0.0, neginf=0.0)
