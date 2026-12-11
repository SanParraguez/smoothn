# SMOOTHN: A robust smoothing and gap filling algorithm

Smooth noisy data on regular grids, estimate missing values, and reduce the
influence of outliers. `smoothn` is a Python implementation of D. García's
algorithm, using discrete cosine transforms.

<p align="center">
  <img src="img/example_smoothn.png" alt="A noisy signal smoothed with smoothn" style="max-width: 100%; max-height: 256px; width: auto; height: auto;" />
</p>

<p align="center"><em>Example: robust smoothing of a noisy signal.</em></p>

## Install

Python 3.11 or newer is required.
The package can be installed using either `pip` or `conda`.

```bash
python -m pip install smoothn

conda install -f requirements.txt
conda develop -u .
```

## Quick start

```python
import numpy as np
from smoothn import inpaintn, smoothn

data = np.array([1.0, 1.2, np.nan, 2.0, 2.1])

# Fit the data and keep the automatically selected smoothing factor.
estimate, smoothing = smoothn(data, robust=True, return_s=True)

# Fill missing regions containing at most 10 connected elements.
partially_filled = inpaintn(data, max_size=10)
```

For a regular NumPy array, `NaN` and infinite values count as missing; for a masked array, its mask does.
`smoothn` returns estimates at all missing locations.
By default, it selects the smoothing factor using generalized cross-validation (GCV); pass a value for `s` to choose it yourself.
Set `robust=True` to reduce the influence of finite outliers.

`inpaintn` returns a masked array.
Its `max_size` argument limits filling by connected-region size: `None` fills every gap, while a positive number fills only regions no larger than that many elements.
Other missing regions stay masked.

See the `smoothn` and `inpaintn` docstrings for the full parameter lists and examples.
The nearest-neighbor initializer for missing data currently supports one-, two-, and three-dimensional arrays.

## Examples

The examples showcase curves, surfaces, 3-D data, and vector fields, including data with gaps and outliers.
They are adapted from the [original MATLAB documentation](https://www.biomecardio.com/matlab/smoothn_doc.html).

Run all examples with `python examples.py`, or choose one of the seven examples with a number, for example `python examples.py 1`. They need the packages in `requirements-dev.txt`.

## References

1. García, D. (2010). Robust smoothing of gridded data in one and higher dimensions with missing values. *Computational Statistics & Data Analysis*, 54, 1167–1178. [doi:10.1016/j.csda.2009.09.020](https://doi.org/10.1016/j.csda.2009.09.020).
2. Wang, G., Garcia, D., Liu, Y., de Jeu, R., and Dolman, A. J. (2012). A three-dimensional gap filling method for large geophysical datasets: Application to global satellite soil moisture observations. *Environmental Modelling & Software*, 30, 139–142. [doi:10.1016/j.envsoft.2011.10.015](https://doi.org/10.1016/j.envsoft.2011.10.015).

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
