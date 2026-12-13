#!/bin/bash
# Download the example's inputs into data/ and check them against data/SHA256SUMS.
# OS Open Roads and OS Open Rivers: Ordnance Survey, Open Government Licence v3.0.
# Itiner-e (static version 2024): Zenodo record 17122148, CC BY 4.0.
set -eu
cd "$(dirname "$0")/data"
get() { [[ -s "$2" ]] || curl -fL --retry 3 -C - -o "$2" "$1"; }
get "https://api.os.uk/downloads/v1/products/OpenRoads/downloads?area=GB&format=GeoPackage&redirect" oproad_gpkg_gb.zip
get "https://api.os.uk/downloads/v1/products/OpenRivers/downloads?area=GB&format=GeoPackage&redirect" oprvrs_gpkg_gb.zip
for e in shp shx dbf prj cpg; do
  get "https://zenodo.org/records/17122148/files/itinere_roads.$e?download=1" itinere_roads.$e
done
get "https://zenodo.org/records/17122148/files/itinere_roads.gpkg?download=1" itinere_roads.gpkg
get "https://zenodo.org/records/17122148/files/itinere_roads.geojson?download=1" itinere_roads.geojson
shasum -a 256 -c SHA256SUMS
[[ -f Data/oproad_gb.gpkg ]] || unzip -o -q oproad_gpkg_gb.zip
[[ -f rivers/Data/oprvrs_gb.gpkg ]] || unzip -o -q oprvrs_gpkg_gb.zip -d rivers
echo "Inputs ready in $(pwd)"
