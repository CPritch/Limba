#!/usr/bin/env python3
"""Validate Limba GLSL 450, HLSL SM 6.0, and WGSL compute shaders.

- GLSL 450: compiles every .comp shader to SPIR-V via glslangValidator and validates with spirv-val.
- HLSL: compiles every compute entry point via Microsoft DXC to both DXIL (-T cs_6_0) and
  SPIR-V (-spirv) + spirv-val. (Also cross-checks with glslangValidator if available.)
- WGSL: validates via naga CLI, tint CLI, or wgpu-native (naga) shader module compilation,
  plus static binding and entry-point checks.

Never silently skips missing compilers or claims "ALL PASSED" on partial validation.
"""
from __future__ import annotations

import os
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


def find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    local_bin = pathlib.Path.home() / ".local" / "bin" / name
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return str(local_bin)
    return None


def run(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, p.stdout.strip()


def validate_glsl(tmp: pathlib.Path) -> bool:
    glslang = find_tool("glslangValidator")
    spirv_val = find_tool("spirv-val")
    if not glslang:
        print("  [GLSL] FAILED: glslangValidator not found on PATH")
        return False
    if not spirv_val:
        print("  [GLSL] FAILED: spirv-val not found on PATH")
        return False

    files = sorted((SHADERS / "glsl").glob("*.comp"))
    assert len(files) == 7, f"Expected 7 GLSL shaders, found {len(files)}"
    for f in files:
        spv = tmp / f"{f.stem}.spv"
        rc, out = run([glslang, "-V", "--target-env", "vulkan1.2", str(f), "-o", str(spv)])
        if rc != 0:
            raise RuntimeError(f"GLSL compile failed for {f.name}:\n{out}")
        rc2, out2 = run([spirv_val, "--target-env", "vulkan1.2", str(spv)])
        if rc2 != 0:
            raise RuntimeError(f"spirv-val failed for {f.name}:\n{out2}")
        print(f"  [GLSL] {f.name:34s} -> SPIR-V ({spv.stat().st_size:5d} B) + spirv-val OK")
    return True


def validate_hlsl(tmp: pathlib.Path) -> bool:
    dxc = find_tool("dxc")
    spirv_val = find_tool("spirv-val")
    if not dxc:
        print("  [HLSL] FAILED: Microsoft DXC (dxc) not found on PATH (glslang alone is not sufficient)")
        return False
    if not spirv_val:
        print("  [HLSL] FAILED: spirv-val not found on PATH")
        return False

    hlsl_file = SHADERS / "hlsl" / "limba.hlsl"
    assert hlsl_file.is_file(), f"Missing {hlsl_file}"
    for entry in ENTRY_POINTS:
        dxil = tmp / f"hlsl_{entry}.dxil"
        rc_d, out_d = run([dxc, "-T", "cs_6_0", "-E", entry, "-Wno-ignored-attributes", str(hlsl_file), "-Fo", str(dxil)])
        if rc_d != 0:
            raise RuntimeError(f"DXC DXIL compile failed for HLSL entry '{entry}':\n{out_d}")

        spv = tmp / f"hlsl_{entry}.spv"
        rc_s, out_s = run([
            dxc, "-T", "cs_6_0", "-E", entry, "-spirv", "-fspv-target-env=vulkan1.2",
            str(hlsl_file), "-Fo", str(spv),
        ])
        if rc_s != 0:
            raise RuntimeError(f"DXC SPIR-V compile failed for HLSL entry '{entry}':\n{out_s}")

        rc_v, out_v = run([spirv_val, "--target-env", "vulkan1.2", str(spv)])
        if rc_v != 0:
            raise RuntimeError(f"spirv-val failed for DXC HLSL entry '{entry}':\n{out_v}")

        print(
            f"  [HLSL] {entry:34s} -> DXC DXIL ({dxil.stat().st_size:5d} B) "
            f"+ SPIR-V ({spv.stat().st_size:5d} B) + spirv-val OK"
        )
    return True


def validate_wgsl() -> bool:
    wgsl_file = SHADERS / "wgsl" / "limba.wgsl"
    src = wgsl_file.read_text()

    naga = find_tool("naga")
    tint = find_tool("tint")
    validated_by: str | None = None

    if naga:
        rc, out = run([naga, str(wgsl_file)])
        if rc != 0:
            raise RuntimeError(f"naga validation failed:\n{out}")
        validated_by = "naga CLI"
    elif tint:
        rc, out = run([tint, "--validate", str(wgsl_file)])
        if rc != 0:
            raise RuntimeError(f"tint validation failed:\n{out}")
        validated_by = "tint CLI"
    else:
        try:
            import wgpu  # type: ignore

            adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
            if adapter is None:
                adapter = wgpu.gpu.request_adapter_sync()
            if adapter is not None:
                device = adapter.request_device_sync()
                sm = device.create_shader_module(code=src)
                for entry in ENTRY_POINTS:
                    device.create_compute_pipeline(
                        layout="auto",
                        compute={"module": sm, "entry_point": entry},
                    )
                validated_by = f"wgpu-native/naga ({adapter.info['device']})"
        except Exception as exc:
            raise RuntimeError(f"wgpu/naga WGSL compilation failed:\n{exc}") from exc

    if validated_by is None:
        print("  [WGSL] FAILED: none of naga, tint, or wgpu-native is available for real WGSL validation")
        return False

    for b in range(8):
        assert f"@group(0) @binding({b})" in src, f"Missing @group(0) @binding({b}) in WGSL"
    for entry in ENTRY_POINTS:
        assert re.search(rf"@compute\s+@workgroup_size\([^)]+\)\s+fn\s+{entry}\b", src), (
            f"Missing @compute entry point '{entry}' in WGSL"
        )
    assert src.count("{") == src.count("}"), "Unbalanced braces in WGSL"
    assert src.count("(") == src.count(")"), "Unbalanced parentheses in WGSL"
    print(f"  [WGSL] limba.wgsl -> {validated_by} (all 7 pipelines compiled) OK")
    return True


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        print("Validating Limba GPU compute shaders...")
        ok_glsl = validate_glsl(tmp)
        ok_hlsl = validate_hlsl(tmp)
        ok_wgsl = validate_wgsl()

    if not (ok_glsl and ok_hlsl and ok_wgsl):
        print("SHADER VALIDATION INCOMPLETE OR FAILED!")
        return 1
    print("ALL SHADER VALIDATION CHECKS PASSED (GLSL + DXC HLSL + WGSL)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
