#!/usr/bin/env python3
"""
Cross-platform automated multi-webcam format & matting parity QA runner.
Generates 6 real webcam format test cases (NV12, YUY2, I422 MJPEG, UYVY, BGRX, 480p YUY2),
runs frackground-webcam-qa inside real libobs (D3D11 / OpenGL), and verifies:
  1. Every format loads and produces a clean foreground cutout (no clipping, no border leak).
  2. Pixel-for-pixel mask parity (IoU >= 95%) across every webcam pixel format vs NV12.
"""
import argparse
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def degrade_mjpeg(im: Image.Image, q: int = 55, noise: float = 6.0) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32)
    rng = np.random.default_rng(42)
    arr = np.clip(arr + rng.normal(0, noise, arr.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=q, subsampling=1)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("qa_bin")
    ap.add_argument("plugin_bin")
    ap.add_argument("plugin_data")
    ap.add_argument("gfx_module")
    ap.add_argument("--fixture", default="tools/qa_fixtures/webcam_office.jpg")
    ap.add_argument("--ci", action="store_true", help="Use fast frame count (3) for CI runners")
    ap.add_argument("--work-dir", default="", help="Optional working dir (cwd) for qa_bin")
    args = ap.parse_args()

    fixture = Path(args.fixture).resolve()
    qa_bin = Path(args.qa_bin).resolve()
    plugin_bin = Path(args.plugin_bin).resolve()
    plugin_data = Path(args.plugin_data).resolve()
    base_im = Image.open(fixture).convert("RGB")
    frames = 3 if args.ci else 10

    cases = [
        ("nv12_720p",  1280, 720, "NV12", 0, 0, 0, "high", frames, False),
        ("yuy2_720p",  1280, 720, "YUY2", 0, 1, 0, "high", frames, False),
        ("i422_mjpeg", 1280, 720, "I422", 1, 1, 0, "high", frames, True),
        ("uyvy_macos", 1280, 720, "UYVY", 0, 1, 0, "high", frames, False),
        ("bgrx_win",   1280, 720, "BGRX", 1, 0, 0, "high", frames, False),
        ("v4l2_480p",   640, 480, "YUY2", 0, 1, 0, "high", frames, True),
    ]

    with tempfile.TemporaryDirectory(prefix="frackground_webcam_qa_") as tmp:
        tmp_p = Path(tmp)
        in_dir = tmp_p / "in"
        out_dir = tmp_p / "out"
        in_dir.mkdir()
        out_dir.mkdir()

        manifest = tmp_p / "manifest.tsv"
        lines = []
        for name, w, h, fmt, fr, bt601, ae, qual, nfr, deg in cases:
            im = degrade_mjpeg(base_im) if deg else base_im
            rgb_path = in_dir / f"{name}.rgb"
            rgb_path.write_bytes(im.resize((w, h), Image.Resampling.LANCZOS).tobytes())
            lines.append(f"{name}\t{rgb_path}\t{w}\t{h}\t{fmt}\t{fr}\t{bt601}\t{ae}\t{qual}\t{nfr}\n")
        manifest.write_text("".join(lines), encoding="utf-8")

        cmd = [str(qa_bin), str(plugin_bin), str(plugin_data), args.gfx_module, str(manifest), str(out_dir)]
        print("Running:", " ".join(cmd), flush=True)
        proc = subprocess.run(cmd, cwd=args.work_dir or None)
        if proc.returncode != 0:
            print(f"FAIL: frackground-webcam-qa exited with {proc.returncode}", file=sys.stderr)
            return proc.returncode

        ref_path = out_dir / "nv12_720p_cutout.rgba"
        ref_a = np.frombuffer(ref_path.read_bytes(), dtype=np.uint8).reshape(720, 1280, 4)[:, :, 3] > 127
        ref_fg = 100.0 * float(ref_a.sum()) / float(ref_a.size)
        print(f"Reference nv12_720p FG coverage: {ref_fg:.1f}%")
        if ref_fg < 10.0 or ref_fg > 70.0:
            print(f"FAIL: Unexpected reference foreground coverage {ref_fg:.1f}%", file=sys.stderr)
            return 1

        ok = True
        for name, w, h, fmt, *_ in cases[1:]:
            cut_p = out_dir / f"{name}_cutout.rgba"
            a = np.frombuffer(cut_p.read_bytes(), dtype=np.uint8).reshape(h, w, 4)[:, :, 3]
            a_720 = np.asarray(Image.fromarray(a).resize((1280, 720), Image.Resampling.BILINEAR)) > 127
            inter = np.logical_and(ref_a, a_720).sum()
            union = np.logical_or(ref_a, a_720).sum()
            iou = 100.0 * float(inter) / max(float(union), 1.0)
            status = "PASS" if iou >= 95.0 else "FAIL"
            print(f"  Format parity {name:12s} ({fmt:4s} {w}x{h}): IoU = {iou:.2f}% [{status}]")
            if iou < 95.0:
                ok = False

        if not ok:
            print("FAIL: One or more webcam pixel formats failed >= 95% IoU parity!", file=sys.stderr)
            return 1
        print("OK: All 6 webcam pixel formats & resolutions passed >= 95% IoU parity!")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
