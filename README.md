# Robust smoothing and gap filling

`smoothn` is a Python implementation of the algorithm described by García
(2010). It smooths one- and higher-dimensional gridded data using a discrete
cosine transform, handles missing observations, and can use robust iterations
to reduce the influence of outliers.

## Quick start

```python
import numpy as np
from smoothn import inpaintn, smoothn

data = np.array([1.0, 1.2, np.nan, 2.0, 2.1])

# Smooth the data and retrieve the automatically selected smoothing factor.
estimate, smoothing = smoothn(data, robust=True, return_s=True)

# Fill missing regions containing at most 10 connected elements.
partially_filled = inpaintn(data, max_size=10)
```

For an ordinary NumPy array, `NaN` and infinite values are treated as missing.
For a masked array, its mask marks missing observations. `smoothn` predicts all
missing values; `inpaintn` can limit filling to small connected missing
regions. With `s=None` (the default), the smoothing factor is chosen using
generalized cross-validation (GCV). Set `robust=True` to reduce the influence
of outliers that are present as finite observations.

## API

- `smoothn(y, ...)` returns the smoothed array. Set `return_s=True` to also
  receive the selected smoothing factor.
- `inpaintn(data, ...)` returns a copy with selected missing regions filled.
  Its `max_size` argument limits filling by connected-component size; the
  remaining missing regions stay masked.

See the function docstrings for the full parameter descriptions, defaults,
return values, and examples. The nearest-neighbor initializer used for missing
data currently supports one-, two-, and three-dimensional arrays.

## References

1. García, D. (2010). Robust smoothing of gridded data in one and higher
   dimensions with missing values. *Computational Statistics & Data Analysis*,
   54, 1167–1178. [doi:10.1016/j.csda.2009.09.020](https://doi.org/10.1016/j.csda.2009.09.020).
2. Wang, G., Garcia, D., Liu, Y., de Jeu, R., and Dolman, A. J. (2012). A
   three-dimensional gap filling method for large geophysical datasets:
   Application to global satellite soil moisture observations. *Environmental
   Modelling & Software*, 30, 139–142.
   [doi:10.1016/j.envsoft.2011.10.015](https://doi.org/10.1016/j.envsoft.2011.10.015).
