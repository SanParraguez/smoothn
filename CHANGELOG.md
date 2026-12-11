# Changelog

## [1.0.0] - 2026-12-11

First release of the Python `smoothn` package.

### Added

- `smoothn` for smoothing one- and higher-dimensional gridded data with discrete cosine transforms, including automatic smoothing-parameter selection by generalized cross-validation.
- Missing-value estimation for NaN, infinite, and masked observations, with optional robust fitting to reduce the influence of outliers.
- `inpaintn` for filling missing regions, with an option to limit filling by connected-region size.
- Controls for grid spacing, observation weights, initialization, iteration limits, and FFT workers; optionally return the smoothing parameter used.
- Package installation through `pip`, with support for Python 3.11 and newer.
- Runnable examples and usage documentation.

### Compare releases

- [Unreleased](https://codeberg.org/sanparra/smoothn/compare/v1.0...HEAD)
- [v1.0](https://codeberg.org/sanparra/smoothn/compare/b3371df...v1.0)