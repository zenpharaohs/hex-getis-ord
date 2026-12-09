# hex-getis-ord

A C++17 implementation of the analytic Getis–Ord Gi* z-score for binary, fixed-radius spatial weights. The scoring layer is header-only and has no runtime dependencies.

Compute the population moments once with `hex_getis_ord::population`. For each site, a spatial backend supplies the number of observations within the closed planar radius and the sum of their centered values (subtract the returned global mean from each observation). Include the focal site once and count distinct observations at coincident coordinates. Pass the count and centered sum to `hex_getis_ord::z_score`. Constant observations and neighborhoods covering every site produce NaN because the variance is zero.

The macOS backend uses Hexcore's packed radius index for bulk construction, Metal or CPU traversal, near-cutoff checks and scalar aggregation. Gi* owns global moments, centering and z-score normalization. Integer mode passes the original counts to Hexcore and centers the exact local sum afterward. The index is reusable across radii. Python is used only for verification.

## Build and check the Metal backend

On a Mac with the Xcode command-line tools, run these commands from the repository root. The fixture uses compensated summation and the default device. Pass `--host` after the fixture path on the last line to exercise the native CPU verification backend.

```sh
git submodule update --init
mkdir -p build
bash metal/build_native.sh "$PWD/build/libgistar.dylib"
c++ -std=c++17 -Imetal tests/native_fixture.cpp -Lbuild -lgistar -Wl,-rpath,@loader_path -o build/native-fixture
python tests/check_pysal.py build/native-fixture
```

## Verify against PySAL

From the repository root, compile the direct-distance test fixture and run the Python oracle in an environment with NumPy, esda and libpysal installed.

```sh
c++ -std=c++17 -O2 -Iinclude tests/reference.cpp -o /tmp/hex-getis-ord-reference
python tests/check_pysal.py /tmp/hex-getis-ord-reference
```

The test compares counts and analytic z-scores for every site at three radii, including exact distance ties, duplicate coordinates and full coverage. It uses binary weights, self-inclusion and zero permutations.

[Getis and Ord (1992)](https://doi.org/10.1111/j.1538-4632.1992.tb00261.x) · [MIT license](LICENSE)
