# hex-getis-ord

A C++17 implementation of the analytic Getis–Ord Gi* z-score for binary, fixed-radius spatial weights. The scoring layer is header-only and has no runtime dependencies.

Compute the population moments once with `hex_getis_ord::population`. For each site, a spatial backend supplies the number of observations within the closed planar radius and the sum of their centered values (subtract the returned global mean from each observation). Include the focal site once and count distinct observations at coincident coordinates. Pass the count and centered sum to `hex_getis_ord::z_score`. Constant observations and neighborhoods covering every site produce NaN because the variance is zero.

Hexcore is the intended spatial-index dependency. This initial release defines the scoring interface. The native Hexcore adapter, Metal backend and A100 CUDA backend are pending integration.

## Verify against PySAL

From the repository root, compile the direct-distance test fixture and run the Python oracle in an environment with NumPy, esda and libpysal installed.

```sh
c++ -std=c++17 -O2 -Iinclude tests/reference.cpp -o /tmp/hex-getis-ord-reference
python tests/check_pysal.py /tmp/hex-getis-ord-reference
```

The test compares counts and analytic z-scores for every site at three radii, including exact distance ties, duplicate coordinates and full coverage. It uses binary weights, self-inclusion and zero permutations.

[Getis and Ord (1992)](https://doi.org/10.1111/j.1538-4632.1992.tb00261.x) · [MIT license](LICENSE)
