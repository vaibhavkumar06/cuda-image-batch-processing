#!/usr/bin/env python3
"""Batch RGB contrast and grayscale processing with a CUDA Driver API kernel.

Uses the installed NVIDIA driver directly: nvcc and CUDA Python wheels are not
required. PTX is compiled by the NVIDIA driver when the program starts.
"""
from __future__ import annotations

import argparse
import ctypes as C
import csv
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PTX = r"""
.version 8.0
.target sm_75
.address_size 64
.visible .entry enhance_rgb(
    .param .u64 input_ptr, .param .u64 output_ptr, .param .u32 pixel_count
) {
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [input_ptr];
    ld.param.u64 %rd2, [output_ptr];
    ld.param.u32 %r1, [pixel_count];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;
    mul.wide.u32 %rd3, %r5, 3;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.u8 %r6, [%rd4];
    ld.global.u8 %r7, [%rd4+1];
    ld.global.u8 %r8, [%rd4+2];
    mul.lo.u32 %r9, %r6, 77;
    mad.lo.u32 %r9, %r7, 150, %r9;
    mad.lo.u32 %r9, %r8, 29, %r9;
    shr.u32 %r9, %r9, 8;
    mul.lo.u32 %r10, %r9, 3;
    shr.u32 %r10, %r10, 1;
    sub.s32 %r10, %r10, 32;
    max.s32 %r10, %r10, 0;
    min.u32 %r10, %r10, 255;
    mul.wide.u32 %rd5, %r5, 3;
    add.u64 %rd6, %rd2, %rd5;
    st.global.u8 [%rd6], %r10;
    st.global.u8 [%rd6+1], %r10;
    st.global.u8 [%rd6+2], %r10;
DONE:
    ret;
}
"""


class CudaDriver:
    """Small ctypes wrapper for NVIDIA's CUDA Driver API."""

    def __init__(self) -> None:
        self.lib = C.WinDLL("nvcuda.dll")
        signatures = {
            "cuInit": [C.c_uint],
            "cuDeviceGet": [C.POINTER(C.c_int), C.c_int],
            "cuDeviceGetName": [C.c_void_p, C.c_int, C.c_int],
            "cuCtxCreate_v2": [C.POINTER(C.c_void_p), C.c_uint, C.c_int],
            "cuCtxDestroy_v2": [C.c_void_p],
            "cuModuleLoadData": [C.POINTER(C.c_void_p), C.c_void_p],
            "cuModuleUnload": [C.c_void_p],
            "cuModuleGetFunction": [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p],
            "cuMemAlloc_v2": [C.POINTER(C.c_uint64), C.c_size_t],
            "cuMemFree_v2": [C.c_uint64],
            "cuMemcpyHtoD_v2": [C.c_uint64, C.c_void_p, C.c_size_t],
            "cuMemcpyDtoH_v2": [C.c_void_p, C.c_uint64, C.c_size_t],
            "cuLaunchKernel": [C.c_void_p, C.c_uint, C.c_uint, C.c_uint,
                               C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_void_p,
                               C.POINTER(C.c_void_p), C.POINTER(C.c_void_p)],
            "cuCtxSynchronize": [],
        }
        for name, argtypes in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = argtypes, C.c_int
        self.check(self.lib.cuInit(0), "cuInit")
        device = C.c_int()
        self.check(self.lib.cuDeviceGet(C.byref(device), 0), "cuDeviceGet")
        self.device = device.value
        name = C.create_string_buffer(256)
        self.check(self.lib.cuDeviceGetName(name, len(name), self.device), "cuDeviceGetName")
        self.name = name.value.decode(errors="replace")
        self.context = C.c_void_p()
        self.check(self.lib.cuCtxCreate_v2(C.byref(self.context), 0, self.device), "cuCtxCreate")
        self.module = C.c_void_p()
        self.ptx_buffer = C.create_string_buffer(PTX.encode("ascii") + b"\0")
        self.check(self.lib.cuModuleLoadData(C.byref(self.module), C.cast(self.ptx_buffer, C.c_void_p)), "cuModuleLoadData")
        self.function = C.c_void_p()
        self.check(self.lib.cuModuleGetFunction(C.byref(self.function), self.module, b"enhance_rgb"), "cuModuleGetFunction")

    @staticmethod
    def check(code: int, operation: str) -> None:
        if code:
            raise RuntimeError(f"CUDA driver call {operation} failed with error {code}")

    def process(self, rgb: np.ndarray) -> np.ndarray:
        src = np.ascontiguousarray(rgb, dtype=np.uint8)
        count, size = src.shape[0] * src.shape[1], src.nbytes
        d_src, d_dst = C.c_uint64(), C.c_uint64()
        self.check(self.lib.cuMemAlloc_v2(C.byref(d_src), size), "cuMemAlloc(input)")
        self.check(self.lib.cuMemAlloc_v2(C.byref(d_dst), size), "cuMemAlloc(output)")
        try:
            self.check(self.lib.cuMemcpyHtoD_v2(d_src.value, src.ctypes.data_as(C.c_void_p), size), "cuMemcpyHtoD")
            count_arg = C.c_uint(count)
            args = (C.c_void_p * 3)(C.cast(C.byref(d_src), C.c_void_p),
                                    C.cast(C.byref(d_dst), C.c_void_p),
                                    C.cast(C.byref(count_arg), C.c_void_p))
            blocks = (count + 255) // 256
            self.check(self.lib.cuLaunchKernel(self.function, blocks, 1, 1, 256, 1, 1, 0, None, args, None), "cuLaunchKernel")
            self.check(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")
            out = np.empty_like(src)
            self.check(self.lib.cuMemcpyDtoH_v2(out.ctypes.data_as(C.c_void_p), d_dst.value, size), "cuMemcpyDtoH")
            return out
        finally:
            self.lib.cuMemFree_v2(d_src.value)
            self.lib.cuMemFree_v2(d_dst.value)

    def close(self) -> None:
        self.lib.cuModuleUnload(self.module)
        self.lib.cuCtxDestroy_v2(self.context)


def create_demo_dataset(folder: Path, count: int = 120, width: int = 256, height: int = 256) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:height, 0:width]
    for i in range(count):
        red = (xx * (1 + i % 5) + yy * 2 + i * 13) % 256
        green = (yy * (1 + i % 7) + ((xx + i * 3) % width) * 2) % 256
        blue = (np.sin((xx + yy) / (12 + i % 9) + i * .17) * 100 + 128).astype(np.uint8)
        image = Image.fromarray(np.stack([red, green, blue], axis=-1).astype(np.uint8), "RGB")
        draw = ImageDraw.Draw(image)
        x, y = (i * 29) % width, (i * 47) % height
        draw.ellipse((x, y, min(x + 50, width - 1), min(y + 50, height - 1)), outline="white", width=3)
        image.save(folder / f"sample_{i + 1:03d}.png")


def contact_sheet(files: list[Path], output: Path, evidence: Path) -> None:
    selected = [files[i] for i in np.linspace(0, len(files) - 1, min(6, len(files)), dtype=int)]
    tile_w = 220
    sheet = Image.new("RGB", (tile_w * len(selected), 475), "#202830")
    draw = ImageDraw.Draw(sheet)
    for i, path in enumerate(selected):
        x = i * tile_w + 10
        source = Image.open(path).convert("RGB").resize((200, 200))
        result = Image.open(output / f"{path.stem}_enhanced.png").convert("RGB").resize((200, 200))
        sheet.paste(source, (x, 28))
        sheet.paste(result, (x, 245))
        draw.text((x, 8), f"{path.stem} input", fill="white")
        draw.text((x, 451), "GPU output", fill="white")
    sheet.save(evidence)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/input"))
    parser.add_argument("--output", type=Path, default=Path("data/output"))
    parser.add_argument("--generate-demo", action="store_true")
    parser.add_argument("--count", type=int, default=120)
    args = parser.parse_args()
    if args.generate_demo:
        create_demo_dataset(args.input, args.count)
    files = sorted(p for p in args.input.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not files:
        parser.error(f"No PNG/JPEG inputs found in {args.input}; pass --generate-demo to create examples.")
    args.output.mkdir(parents=True, exist_ok=True)
    cuda = CudaDriver()
    rows, started = [], time.perf_counter()
    try:
        for path in files:
            pixels = np.asarray(Image.open(path).convert("RGB"))
            t0 = time.perf_counter()
            processed = cuda.process(pixels)
            elapsed = (time.perf_counter() - t0) * 1000
            target = args.output / f"{path.stem}_enhanced.png"
            Image.fromarray(processed, "RGB").save(target)
            rows.append((path.name, pixels.shape[1], pixels.shape[0], f"{elapsed:.3f}", target.name))
    finally:
        cuda.close()
    total_ms = (time.perf_counter() - started) * 1000
    with (args.output / "run_log.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["input", "width", "height", "gpu_process_ms", "output"])
        writer.writerows(rows)
    contact_sheet(files, args.output, args.output / "execution_evidence.png")
    summary = (f"GPU: {cuda.name}\nKernel: CUDA Driver API PTX, RGB to contrast-enhanced grayscale\n"
               f"Images processed: {len(rows)}\nImage dimensions: {rows[0][1]}x{rows[0][2]} (first image)\n"
               f"Total elapsed: {total_ms:.1f} ms\n")
    (args.output / "execution_log.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise
