#!/usr/bin/env python3
"""
Validate data/frackground.effect against Microsoft's Direct3D 11 HLSL compiler (fxc.exe).
Rewrites OBS Studio's thin .effect wrapper syntax into standard DX11 HLSL so fxc.exe
checks every entry point (VSDefault, PSDraw, PSSmoothBg, PSUpdatePlate) for strict
D3D11 compatibility before shipping a Windows build.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def find_fxc() -> str:
    found = shutil.which("fxc") or shutil.which("fxc.exe")
    if found:
        return found
    kits = Path(r"C:\Program Files (x86)\Windows Kits\10\bin")
    if kits.exists():
        matches = sorted(kits.glob(r"*\x64\fxc.exe"), reverse=True)
        if matches:
            return str(matches[0])
    raise RuntimeError("fxc.exe not found in PATH or Windows 10 SDK")


def obs_effect_to_hlsl(src: str) -> str:
    # Strip OBS technique blocks at bottom of file
    tech_idx = src.find("\ntechnique ")
    if tech_idx != -1:
        src = src[:tech_idx]

    # Collect texture2d names so tex2D(name, uv) -> name.Sample(linear_clamp, uv)
    tex_names = re.findall(r"uniform\s+texture2d\s+(\w+)\s*;", src)

    # Replace uniform texture2d foo; -> Texture2D foo;
    src = re.sub(r"uniform\s+texture2d\s+(\w+)\s*;", r"Texture2D \1;", src)

    # Replace OBS sampler_state linear_clamp { ... }; -> SamplerState linear_clamp;
    src = re.sub(r"sampler_state\s+(\w+)\s*\{[^}]*\}\s*;", r"SamplerState \1;", src, flags=re.S)

    # Replace tex.Sample(linear_clamp, uv) (already DX11) and OBS tex2D(tex, uv)
    for name in tex_names:
        src = re.sub(rf"\b{name}\.Sample\s*\(", f"{name}.Sample(", src)
        src = re.sub(rf"\btex2D\s*\(\s*{name}\s*,", f"{name}.Sample(linear_clamp,", src)

    # OBS uses float4 pos : POSITION in VS input/output; DX11 SV_POSITION in VertOut
    src = re.sub(
        r"(struct\s+VertOut\s*\{[^}]*?float4\s+pos\s*:\s*)POSITION(\s*;)",
        r"\1SV_POSITION\2",
        src,
        flags=re.S,
    )
    # Pixel shader outputs: : TARGET -> : SV_Target
    src = re.sub(r"\)\s*:\s*TARGET\b", ") : SV_Target", src)
    return src


def main() -> int:
    effect_path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/frackground.effect")
    fxc = find_fxc()
    print(f"Using FXC: {fxc}")
    hlsl = obs_effect_to_hlsl(effect_path.read_text(encoding="utf-8"))

    checks = [
        ("VSDefault", "vs_5_0"),
        ("PSDraw", "ps_5_0"),
        ("PSSmoothBg", "ps_5_0"),
        ("PSUpdatePlate", "ps_5_0"),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        hlsl_file = Path(tmp) / "frackground_dx11.hlsl"
        hlsl_file.write_text(hlsl, encoding="utf-8")
        for entry, profile in checks:
            out_dxbc = Path(tmp) / f"{entry}.dxbc"
            cmd = [fxc, "/nologo", "/T", profile, "/E", entry, "/Fo", str(out_dxbc), str(hlsl_file)]
            print("Running:", " ".join(cmd))
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.stdout.strip():
                print(proc.stdout.strip())
            if proc.stderr.strip():
                print(proc.stderr.strip(), file=sys.stderr)
            if proc.returncode != 0:
                print(f"FAILED compiling {entry} ({profile})", file=sys.stderr)
                return proc.returncode
            print(f"OK: {entry} ({profile}) -> {out_dxbc.stat().st_size} bytes DXBC")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
