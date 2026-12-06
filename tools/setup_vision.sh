#!/usr/bin/env bash
# Run from the course laptop with python3, pip and its CUDA-enabled torch install.
set -eu
cd "$(dirname "$0")/.."
python3 -m venv --without-pip --system-site-packages .venv-vision
.venv-vision/bin/python -m pip install --disable-pip-version-check \
  'torchvision==0.29.1' 'transformers==4.48.3' 'ultralytics==8.3.150' \
  'numpy>=1.23.3,<1.26' 'opencv-python==4.8.1.78' 'setuptools<80'
.venv-vision/bin/python tools/fetch_vision_weights.py
