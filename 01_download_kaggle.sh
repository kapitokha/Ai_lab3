#!/bin/zsh
# Download raw shelf images from Kaggle on macOS.
# Run this from the project root: zsh scripts/01_download_kaggle.sh

set -e

mkdir -p data/raw

# Dataset selected for this lab:
# https://www.kaggle.com/datasets/unidpro/grocery-shelves
# It contains many grocery shelf photos, which are suitable for multi-object detection.

kaggle datasets download -d unidpro/grocery-shelves -p data/raw --unzip

echo "Downloaded and unzipped into data/raw"
echo "Next: inspect images, select about 80-120 useful shelf images, then run 02_prepare_images.py"
