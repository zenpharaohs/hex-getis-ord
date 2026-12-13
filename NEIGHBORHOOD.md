# Neighborhood sums: the layer beneath Gi*

`gi_score` fuses two things: an exact fixed-radius neighborhood query, and the
Gi* normalization. The neighborhood ABI in `metal/gistar.h` exposes the first on
its own, so variants of the statistic need no new traversal code.

For sites at planar coordinates `xy` (n, 2) carrying C payload channels
(channel-major, `payload[c*n + j]`), a query at radius r returns, for every site i,

* `counts[i]` = k_i = #{ j : |x_j - x_i| <= r }, the closed ball, including i itself
  and any coincident observations;
* `sums[c*n + i]` = S_c,i = sum of `payload[c*n + j]` over those j.

Membership is exact: FP64 near-cutoff checks, identical across channels and on
every backend (one thread, all cores, Metal, CUDA). Precision of the sums follows
the build `mode`: 0 FP32, 1 compensated FP32 (about 1e-13 relative in the tests),
2 exact nonnegative integers. Explicit, automatic and stream contexts all work,
with the same backend selection as Gi*.

```c
GiNeighborhood *h = gi_neighborhood_build(ctx, xy, payload, n, channels,
                                          cell_spacing, workers, mode, NULL);
gi_neighborhood_query(h, radius, counts, sums, NULL);   /* repeat for any radii */
gi_neighborhood_free(h);
```

`gi_neighborhood_moments` gives each channel's population mean and standard
deviation (divisor n), and `gi_neighborhood_set_expected_queries` passes a reuse
hint to the selector.

## Statistics from the sums

With binary weights over N_i (k_i sites, i included) and z = x - xbar,
m2 = mean(z^2):

| Statistic | Channels | Formula |
| --- | --- | --- |
| Gi* | x | (S_i - k_i xbar) / (s sqrt(k_i (n - k_i) / (n - 1))) |
| Local Moran (i excluded) | z | z_i (S_i - z_i) / m2 |
| Local Geary | z, z^2 | (k_i z_i^2 - 2 z_i S1_i + S2_i) / m2; the self term is zero |
| Pooled neighborhood rate | numerator, denominator | S1_i / S2_i, e.g. resistant / tested |

Centre values before forming differences such as local Geary's: the native sums
are accurate, but k z^2 - 2 z S1 + S2 cancels when values share a large offset.
For counts (resistant, tested), use integer mode: the sums, and so the pooled
rates, are exact.

`python/gistar.py` is a ctypes binding with these four statistics; each is a few
lines of NumPy on the returned sums. `tests/test_neighborhood_python.py` checks
them against brute-force O(n^2) computations, and `tests/check_neighborhood.cpp`
checks the native ABI in all modes and context kinds (`--gpu` adds Metal/CUDA).

## Queries at other points

`gi_neighborhood_query_points` (Python: `Neighborhood.query_points`) returns the
same counts and raw channel sums around arbitrary points instead of around the
sites. Index each layer once, then ask about it from anywhere: modern road
sums around Roman junctions, or resistance counts around sewer outfalls,
without merging the layers into one site set. Nothing is excluded, so a point
on a site counts that site, and querying at the sites reproduces
`gi_neighborhood_query`. It uses Hexcore's `hx_radius_query_points`. In
automatic contexts point queries currently use the host index, or a resident
GPU index for batches of 20,000 points or more; they are not yet part of the
selector's timing model.

## Cost

Each channel is currently a separate index and traversal, so a C-channel query
costs about C Gi* queries. A multi-channel kernel in Hexcore would remove that
factor without changing this ABI. Inference (permutation nulls, BH/BY) is the
caller's choice of null and is not part of this layer.
