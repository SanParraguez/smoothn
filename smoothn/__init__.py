# -*- coding: utf-8 -*-
"""
=======================================================
===                   SMOOTHN                       ===
=======================================================

Smooth and fill incomplete gridded data using discrete cosine transforms.

The package exposes :func:`smoothn` for smoothing and :func:`inpaintn` for
filling selected missing-value regions. Both functions support robust
estimation; see their docstrings for parameters and return values.

References
----------
Garcia, D. (2010). Robust smoothing of gridded data in one and higher
dimensions with missing values. *Computational Statistics & Data Analysis*,
54, 1167–1178. https://doi.org/10.1016/j.csda.2009.09.020

Wang, G., Garcia, D., Liu, Y., de Jeu, R., and Dolman, A. J. (2012). A
three-dimensional gap filling method for large geophysical datasets:
Application to global satellite soil moisture observations. *Environmental
Modelling & Software*, 30, 139–142.
https://doi.org/10.1016/j.envsoft.2011.10.015
"""

__name__ = 'smoothn'
__version__ = '1.0.0'
__release__ = '2026-12-11'

__all__ = [
    'smoothn',
    'inpaintn'
]

# === IMPORTS =======================================================

from .smoothn import smoothn
from .inpaintn import inpaintn
