# SPDX-License-Identifier: MIT
"""Tall matmul check: y = x @ w.T with x (M, K) and w (N, K), M very large, K and N small.

On some ROCm / PyTorch builds a BLAS kernel returned wrong numbers (silently) when M was above 2^19 (hipBLASLt)
or above 2^22 (rocBLAS). This script runs M around those limits and compares the GPU result with a CPU fp32
result, computed in row chunks. Error = max|gpu - cpu| / max|cpu|.

  HIP_VISIBLE_DEVICES=0 python tall_gemm.py
  python tall_gemm.py --dtypes float32 --ks 3 64 --max-m 4194305     # smaller run

Exit code 0 = PASS, 1 = FAIL. Needs about (M*K + M*N) * bytes of GPU memory per case, plus the same in CPU RAM.
"""
import argparse, sys, time
import torch

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--dtypes', nargs='+', default=['float32', 'bfloat16'])
ap.add_argument('--ks', nargs='+', type=int, default=[3, 64, 256], help='inner size K (and N is set by --n)')
ap.add_argument('--n', type=int, default=3)
ap.add_argument('--ms', nargs='+', type=int, default=None, help='row counts to test (default: around 2^19 and 2^22)')
ap.add_argument('--max-m', type=int, default=2**22 + 1, help='skip row counts above this (saves memory/time)')
ap.add_argument('--chunk', type=int, default=2**18, help='CPU reference chunk rows')
ap.add_argument('--tol', type=float, default=None, help='tolerance (default 1e-4 fp32, 3e-2 bf16, 1e-2 fp16)')
a = ap.parse_args()
if not torch.cuda.is_available():
    print('FAIL: no GPU visible to torch'); sys.exit(1)
dev = torch.device('cuda')
Ms = a.ms or [2**19 - 1, 2**19, 2**19 + 1, 2**20, 2**21, 2**22 - 1, 2**22, 2**22 + 1]
Ms = [m for m in Ms if m <= a.max_m]
TOL = {'float32': 1e-4, 'bfloat16': 3e-2, 'float16': 1e-2}
print(f'torch {torch.__version__}  device {torch.cuda.get_device_name(0)}  blas {torch.backends.cuda.preferred_blas_library()}')
print(f'{"dtype":9} {"M":>9} {"K":>4} {"N":>3} {"rel_err":>10}  verdict')
nfail = 0; t0 = time.time()
for dtn in a.dtypes:
    dt = getattr(torch, dtn); tol = a.tol or TOL[dtn]
    for K in a.ks:
        g = torch.Generator().manual_seed(1)
        w = torch.randn(a.n, K, generator=g).to(dt).float()
        for M in Ms:
            try:
                x = torch.randn(M, K, generator=g).to(dt).float()
                y = (x.to(dev, dt) @ w.to(dev, dt).t()).float().cpu()
            except torch.OutOfMemoryError:
                print(f'{dtn:9} {M:9d} {K:4d} {a.n:3d} {"-":>10}  skipped (out of memory)'); torch.cuda.empty_cache(); continue
            worst = 0.0; ok = bool(torch.isfinite(y).all())
            for s in range(0, M, a.chunk):  # chunked CPU reference
                ref = x[s:s + a.chunk] @ w.t()
                d = float((y[s:s + a.chunk] - ref).abs().max()) / max(float(ref.abs().max()), 1e-30)
                worst = max(worst, d)
            ok = ok and worst <= tol
            nfail += (not ok)
            print(f'{dtn:9} {M:9d} {K:4d} {a.n:3d} {worst:10.2e}  {"ok" if ok else "WRONG"}', flush=True)
            del x, y
            torch.cuda.empty_cache()
print(f'{time.time() - t0:.0f} s')
print('RESULT: ' + ('PASS (tall_gemm)' if not nfail else f'FAIL (tall_gemm): {nfail} case(s) wrong'))
sys.exit(1 if nfail else 0)
