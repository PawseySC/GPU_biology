#!/usr/bin/env python3
"""Environment checks for the OpenFold3 container.

  env_check.py cpu                 packages, versions, entry points (no GPU needed)
  env_check.py gpu --expect-gpus N torch/ROCm sees N GPUs; matmul on each; a Triton kernel

Expected versions come from EXPECTED_OPENFOLD3_VERSION and EXPECTED_ROCM_PREFIX.
Exit status is 1 when any check FAILs.
"""
import argparse
import importlib
import importlib.metadata as md
import os
import shutil
import sys

FAILS = 0


def report(ok, name, detail=""):
    global FAILS
    FAILS += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
    return ok


def try_import(mod):
    try:
        return importlib.import_module(mod), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def cpu_checks():
    report(sys.version_info >= (3, 10), "python version", sys.version.split()[0])

    try:
        ver = md.version("openfold3")
    except md.PackageNotFoundError:
        ver = None
    expected = os.environ.get("EXPECTED_OPENFOLD3_VERSION", "")
    report(ver is not None and (not expected or ver == expected), "openfold3 version", f"{ver} (expected {expected or 'any'})")

    _, err = try_import("openfold3")
    report(err is None, "import openfold3", err or "")

    for mod in ("numpy", "biotite", "rdkit", "pydantic", "ml_collections"):
        _, err = try_import(mod)
        report(err is None, f"import {mod}", err or "")
    pl, err1 = try_import("lightning")
    if pl is None:
        pl, err2 = try_import("pytorch_lightning")
        report(pl is not None, "import lightning / pytorch_lightning", f"{err1}; {err2}" if pl is None else pl.__version__)
    else:
        report(True, "import lightning", pl.__version__)

    torch, err = try_import("torch")
    if not report(torch is not None, "import torch", err or torch.__version__):
        return
    hip = getattr(torch.version, "hip", None)
    prefix = os.environ.get("EXPECTED_ROCM_PREFIX", "")
    report(bool(hip) and hip.startswith(prefix), "torch is a ROCm/HIP build", f"torch.version.hip={hip} (expected prefix '{prefix}')")
    report(getattr(torch.version, "cuda", None) is None, "torch is not a CUDA build", f"torch.version.cuda={torch.version.cuda}")

    for exe in ("run_openfold", "setup_openfold", "validate-openfold3-rocm"):
        path = shutil.which(exe)
        report(path is not None, f"entry point {exe}", path or "not on PATH")

    triton, err = try_import("triton")
    report(triton is not None, "import triton", err or triton.__version__)
    ds, err = try_import("deepspeed")
    print(f"[INFO] deepspeed {'importable ' + ds.__version__ if ds else 'not installed (not needed; evo-attention kernel is off by default)'}")


def gpu_checks(expect):
    import torch

    avail = torch.cuda.is_available()
    if not report(avail, "torch.cuda.is_available()", f"HIP_VISIBLE_DEVICES={os.environ.get('HIP_VISIBLE_DEVICES')}"):
        return
    n = torch.cuda.device_count()
    report(n == expect if expect else n >= 1, "visible GPU count", f"{n} (expected {expect or '>=1'})")
    names = []
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        names.append(p.name)
        print(f"[INFO] device {i}: {p.name}, {p.total_memory / 2**30:.1f} GiB, arch {getattr(p, 'gcnArchName', '?')}")
    report(torch.cuda.is_bf16_supported(), "bf16 supported")

    for i in range(n):
        torch.manual_seed(0)
        a = torch.randn(512, 512)
        b = torch.randn(512, 512)
        ref = a @ b
        with torch.cuda.device(i):
            for dtype, tol in ((torch.float32, 1e-3), (torch.bfloat16, 5e-2)):
                got = (a.to(f"cuda:{i}", dtype) @ b.to(f"cuda:{i}", dtype)).float().cpu()
                rel = ((got - ref).abs().max() / ref.abs().max()).item()
                report(rel < tol, f"cuda:{i} matmul {str(dtype).split('.')[-1]} matches CPU", f"max relative err {rel:.3g} (limit {tol})")

    triton_check()


def triton_check():
    import torch

    try:
        import triton
        import triton.language as tl

        @triton.jit
        def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)

        n = 100_000
        x = torch.rand(n, device="cuda")
        y = torch.rand(n, device="cuda")
        out = torch.empty_like(x)
        add_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)
        torch.cuda.synchronize()
        report(torch.allclose(out, x + y), "triton kernel compiles and runs on GPU", f"triton {triton.__version__}")
    except Exception as exc:
        report(False, "triton kernel compiles and runs on GPU", f"{type(exc).__name__}: {exc}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("cpu", "gpu"))
    ap.add_argument("--expect-gpus", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "cpu":
        cpu_checks()
    else:
        gpu_checks(args.expect_gpus)
    print(f"RESULT: {'FAIL' if FAILS else 'PASS'} ({FAILS} failed)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
