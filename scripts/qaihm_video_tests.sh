#!/usr/bin/env bash
# Run qai_hub_models' own test.py for the three video classifiers, stock and through VideoResNetAs2d.
# Needs FFmpeg (the tests decode the bundled clip with torchcodec).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv-qaihm/bin/python
PKG=$($PY -c "import os, qai_hub_models; print(os.path.dirname(qai_hub_models.__file__))")
TESTS="$PKG/models/resnet_2plus1d/test.py $PKG/models/resnet_mixed/test.py $PKG/models/resnet_3d/test.py"
export PYTHONPATH=.
echo "stock:"
$PY -m pytest -q -p no:cacheprovider -W ignore $TESTS
echo "VideoResNetAs2d:"
$PY -m pytest -q -p no:cacheprovider -W ignore -p edgebench.hub.qaihm_rank4_plugin $TESTS
