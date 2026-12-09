"""Dependency-free analytic count/score check for native-fixture."""
import math
import subprocess
import sys

rows = subprocess.check_output(sys.argv[1:], text=True).splitlines()
assert len(rows) == 15
values = [2., 3., 7., 4., 9.]
x = [0., 1., 1., 2., 5.]
mean = sum(values)/5
sd = math.sqrt(sum((v-mean)**2 for v in values)/5)
for line in rows:
    radius, i, count, z = map(float, line.split())
    i = int(i)
    neighbors = [j for j in range(5) if abs(x[j]-x[i]) <= radius]
    assert count == len(neighbors)
    if count == 5:
        assert math.isnan(z)
    else:
        expected = sum(values[j]-mean for j in neighbors)/(sd*math.sqrt(count*(5-count)/4))
        assert abs(z-expected) < 1e-12
print('15 analytic count and Gi* score comparisons passed.')
