"""Compare the compiled reference fixture against PySAL at each site."""
import subprocess
import sys

import numpy as np
from esda.getisord import G_Local
from libpysal.weights import W

x = np.array([0., 1., 1., 2., 5.])
values = np.array([2., 3., 7., 4., 9.])
output = subprocess.check_output([sys.argv[1]], text=True)
rows = np.array([line.split() for line in output.splitlines()], dtype=float)
assert rows.shape == (15, 4)
for radius in (0., 1., 5.):
    neighbors = {i: np.flatnonzero(abs(x - xi) <= radius).tolist()
                 for i, xi in enumerate(x)}
    weights = W(neighbors, silence_warnings=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        reference = G_Local(values, weights, transform="B", star=True, permutations=0)
    result = rows[rows[:, 0] == radius]
    np.testing.assert_array_equal(result[:, 1], np.arange(len(x)))
    np.testing.assert_array_equal(result[:, 2], weights.sparse.sum(axis=1).A1)
    np.testing.assert_allclose(result[:, 3], reference.Zs, rtol=0, atol=1e-12,
                               equal_nan=True)
print("Passed 15 site-by-site count and Gi* score comparisons.")
