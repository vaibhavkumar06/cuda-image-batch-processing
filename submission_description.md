# Project description

This project implements GPU image enhancement for a batch of 120 images. Each image is transferred to an NVIDIA GPU, where a CUDA kernel converts pixels to grayscale and applies a contrast adjustment. The CUDA Driver API loads and runs embedded PTX through Python, so the project does not require nvcc or a CUDA Python package.

The demo dataset consists of 120 generated 256x256 RGB images. The saved execution log records a successful run on an NVIDIA GeForce GTX 1650, and the evidence contact sheet shows representative inputs and processed outputs. A CSV lists the GPU processing time for each image.
