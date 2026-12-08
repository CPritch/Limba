#!/usr/bin/env python3
"""Validate Limba GLSL 450, HLSL, and WGSL compute shaders.

- GLSL 450: compiles every .comp shader to SPIR-V via glslangValidator and validates with spirv-val.
- HLSL: compiles every compute entry point to SPIR-V via glslangValidator (-D) and validates with spirv-val.
- WGSL: compiles via naga/tint if available, plus strict static structural & binding verification.
"""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SHADERS = ROOT / "backends" / "shaders"

ENTRY_POINTS = [
    "limba_begin_step",
    "limba_k1_prep_curv_reduce",
    "limba_k2_scalar_loop1",
    "limba_k3_curv_whiten",
    "limba_k4_neumann_reduce",
    "limba_k5_scalar_loop2",
    "limba_k6_finish",
]


def run(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, p.stdout.strip()


def validate_glsl(tmp: pathlib.Path) -> None:
    glslang = shutil.which("glslangValidator")
    spirv_val = shutil.which("spirv-val")
    if not glslang:
        raise RuntimeError("glslangValidator not found")

    files = sorted((SHADERS / "glsl").glob("*.comp"))
    assert len(files) == 7, f"Expected 7 GLSL shaders, found {len(files)}"
    for f in files:
        spv = tmp / f"{f.stem}.spv"
        rc, out = run([glslang, "-V", "--target-env", "vulkan1.2", str(f), "-o", str(spv)])
        if rc != 0:
            raise RuntimeError(f"GLSL compile failed for {f.name}:\n{out}")
        if spirv_val:
            rc2, out2 = run([spirv_val, "--target-env", "vulkan1.2", str(spv)])
            if rc2 != 0:
                raise RuntimeError(f"spirv-val failed for {f.name}:\n{out2}")
        print(f"  [GLSL] {f.name:34s} -> SPIR-V ({spv.stat().st_size:5d} B) OK")


def validate_hlsl(tmp: pathlib.Path) -> None:
    glslang = shutil.which("glslangValidator")
    spirv_val = shutil.which("spirv-val")
    if not glslang:
        raise RuntimeError("glslangValidator not found")

    hlsl_file = SHADERS / "hlsl" / "limba.hlsl"
    assert hlsl_file.is_file(), f"Missing {hlsl_file}"
    for entry in ENTRY_POINTS:
        spv = tmp / f"hlsl_{entry}.spv"
        rc, out = run([
            glslang, "-D", "-V", "-S", "comp", "-e", entry,
            "--target-env", "vulkan1.2", str(hlsl_file), "-o", str(spv),
        ])
        if rc != 0:
            raise RuntimeError(f"HLSL compile failed for entry '{entry}':\n{out}")
        if spirv_val:
            rc2, out2 = run([spirv_val, "--target-env", "vulkan1.2", str(spv)])
            if rc2 != 0:
                raise RuntimeError(f"spirv-val failed for HLSL entry '{entry}':\n{out2}")
        print(f"  [HLSL] {entry:34s} -> SPIR-V ({spv.stat().st_size:5d} B) OK")


def validate_wgsl() -> None:
    wgsl_file = SHADERS / "wgsl" / "limba.wgsl"
    src = wgsl_file.read_text()

    naga = shutil.which("naga")
    tint = shutil.which("tint")
    if naga:
        rc, out = run([naga, str(wgsl_file)])
        if rc != 0:
            raise RuntimeError(f"naga validation failed:\n{out}")
        print("  [WGSL] naga validation OK")
    elif tint:
        rc, out = run([tint, "--validate", str(wgsl_file)])
        if rc != 0:
            raise RuntimeError(f"tint validation failed:\n{out}")
        print("  [WGSL] tint validation OK")

    # Structural & binding consistency checks
    for b in range(8):
        assert f"@group(0) @binding({b})" in src, f"Missing @group(0) @binding({b}) in WGSL"
    for entry in ENTRY_POINTS:
        assert re.search(rf"@compute\s+@workgroup_size\([^)]+\)\s+fn\s+{entry}\b", src), (
            f"Missing @compute entry point '{entry}' in WGSL"
        )
    # Brace balance check
    assert src.count("{") == src.count("}"), "Unbalanced braces in WGSL"
    assert src.count("(") == src.count(")"), "Unbalanced parentheses in WGSL"
    print(f"  [WGSL] limba.wgsl (7 entry points, 8 bindings, structural checks) OK")


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        print("Validating Limba GPU compute shaders...")
        validate_glsl(tmp)
        validate_hlsl(tmp)
        validate_wgsl()
    print("ALL SHADER VALIDATION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
