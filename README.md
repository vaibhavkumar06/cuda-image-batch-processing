# CUDA Image Batch Processing

This project processes a batch of RGB images on an NVIDIA GPU. A CUDA kernel converts each pixel to grayscale, applies a contrast adjustment, and writes the enhanced pixel. The program uses the CUDA Driver API through Python ctypes; the NVIDIA driver compiles the embedded PTX at runtime.

## Requirements

- Windows with an NVIDIA CUDA-capable GPU and a working NVIDIA driver
- Python 3.10 or newer
- NumPy and Pillow

Install Python dependencies with `python -m pip install -r requirements.txt`.

## Run

Generate 120 deterministic sample images and process them:

```powershell
python cuda_image_batch.py --generate-demo
```

Process your own PNG/JPEG images:

```powershell
python cuda_image_batch.py --input path\to\images --output path\to\results
```

The default input folder is `data/input`; the default output folder is `data/output`. The output directory contains one enhanced image per input, `run_log.csv` with per-image GPU processing times, `execution_log.txt` with the run summary, and `execution_evidence.png`, a contact sheet comparing inputs with GPU outputs.

## GPU implementation

Each CUDA thread handles one RGB pixel. It computes integer-weighted luminance, applies a 1.5x contrast adjustment with a small offset, clamps the result to 8-bit range, and writes it to all three output channels. The host program copies each image to device memory, launches the kernel, synchronizes, and copies the result back.

## Sample execution

The included sample run processed 120 images at 256x256 on an NVIDIA GeForce GTX 1650. See `outputs/execution_log.txt`, `outputs/run_log.csv`, and `outputs/execution_evidence.png`.
