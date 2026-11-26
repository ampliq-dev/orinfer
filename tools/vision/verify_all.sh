#!/bin/bash
# All vision verification cases of the vision branch for one weights file (run on the Jetson from the repo root):
#   FILE=ad|ud [ENC=native|mtmd] tools/vision/verify_all.sh
# Writes to /data/orinfer-main-ref/vision/$FILE/; each model-loading run takes a gpu-run model slot itself.
set -e
I=/data/orinfer-vision-ref/img
tools/vision/verify.sh shapes 64 "Describe this image in detail." $I/shapes.png
tools/vision/verify.sh photo 64 "Describe this image in detail." $I/test-1.jpeg
tools/vision/verify.sh terminal 64 "What does this screenshot show? Quote the error message exactly." $I/terminal.png
tools/vision/verify.sh two 64 "Compare these two images." $I/test-1.jpeg $I/chart.png
tools/vision/verify.sh earth 64 "What is in this photo?" $I/dl/The_Earth_seen_from_Apollo_17.jpg
