# SPDX-License-Identifier: MIT
"""Repeat one GPU operation many times and check every result.

Modes:
  gemm : 8 bf16/fp16 matrix multiplies accumulated into one 256 x 512 result (the shape that failed for us).
  mm   : one plain matmul A[m x k] @ B[k x n] (any size / dtype).
  conv : the weight gradient of one ConvTranspose2d (256 -> 128, k2 s2, input 8 x 256 x 48 x 48) through MIOpen.

Checks:
  1. Repeat check (always): every repeat is compared bit for bit with a reference taken
     from the first runs (the result that at least 3 of 7 start runs agree on).
     Catches results that change from run to run.
  2. CPU check (--cpu-check): the reference is also compared with a CPU fp32 result.
     Catches results that are repeatable but wrong. Error = max|gpu - cpu| / max|cpu|; the
     tolerance (--tol) defaults to 3e-2 for bf16, 1e-2 for fp16, 1e-4 for fp32. Gross errors are far above this.
  3. Hang check: if no repeat finishes for --hang_exit_s seconds, the program writes HANG and exits.

Every bad repeat is written to ./out/<tag>_events.jsonl and fsync'd at once, so the record survives a crash.
Exit code: 0 = PASS, 1 = FAIL, 7 = no stable reference, 9 = hang.

  HIP_VISIBLE_DEVICES=0 python op_loops.py gemm --seconds 120 --cpu-check
"""
import argparse, json, os, signal, sys, threading, time
import torch

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('mode', choices=['gemm', 'conv', 'mm'])
ap.add_argument('--tag', default=None, help='name for the files in ./out (default: <mode>_<dtype>)')
ap.add_argument('--seconds', type=float, default=120)
ap.add_argument('--iters', type=int, default=10**9)
ap.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float16', 'float32'])
ap.add_argument('--lib', default='default', choices=['default', 'rocblas', 'hipblaslt'],
                help='BLAS library torch prefers (default = torch default)')
ap.add_argument('--m', type=int, default=256); ap.add_argument('--n', type=int, default=512); ap.add_argument('--k', type=int, default=2304)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--every', type=float, default=10, help='progress line every N seconds')
ap.add_argument('--pad_gb', type=float, default=0, help='allocate this much VRAM first (moves the work buffers to other addresses)')
ap.add_argument('--sleep_ms', type=float, default=0)
ap.add_argument('--sync_each', action='store_true', help='synchronize after every single GEMM')
ap.add_argument('--hang_exit_s', type=float, default=20, help='no repeat finished for this long: write HANG and exit (0 = never)')
ap.add_argument('--cpu-check', dest='cpu_check', action='store_true', help='also compare the reference with a CPU fp32 result')
ap.add_argument('--tol', type=float, default=None, help='CPU-check tolerance, relative to the largest CPU value')
a = ap.parse_args()
tag = a.tag or f'{a.mode}_{a.dtype}'
OUT = os.path.join(os.getcwd(), 'out'); os.makedirs(OUT, exist_ok=True)
if a.lib == 'rocblas':
    torch.backends.cuda.preferred_blas_library('cublas')
elif a.lib == 'hipblaslt':
    torch.backends.cuda.preferred_blas_library('cublaslt')
if not torch.cuda.is_available():
    print('FAIL: no GPU visible to torch'); sys.exit(1)
dev = torch.device('cuda'); dt = getattr(torch, a.dtype)
pad = torch.empty(int(a.pad_gb * 2**30), dtype=torch.uint8, device=dev).fill_(7) if a.pad_gb else None
g = torch.Generator().manual_seed(9)


def rnd(*shape, scale=1.0):
    return (torch.randn(*shape, generator=g) * scale).to(dt).float()  # values exactly representable in dt


# Inputs are made on the CPU (as float32 holding dt values), so the CPU and GPU runs see the same numbers.
if a.mode == 'gemm':
    cin = dict(dY=rnd(a.batch, a.m, a.k, scale=1e-2), col=rnd(a.batch, a.n, a.k))

    def run(dv, t, d):
        out = torch.zeros(a.m, a.n, device=dv, dtype=d)
        for i in range(a.batch):
            out.addmm_(t['dY'][i], t['col'][i].t())
            if a.sync_each:
                torch.cuda.synchronize()
        return out
elif a.mode == 'mm':
    cin = dict(A=rnd(a.m, a.k), B=rnd(a.k, a.n))

    def run(dv, t, d):
        return t['A'] @ t['B']
else:
    cin = dict(x=rnd(8, 256, 48, 48), w=rnd(256, 128, 2, 2, scale=0.05), go=rnd(8, 128, 96, 96, scale=1e-3))

    def run(dv, t, d):
        return torch.ops.aten.convolution_backward(t['go'], t['x'], t['w'], None, [2, 2], [0, 0], [1, 1], True, [0, 0], 1,
                                                   [False, True, False])[1]
gin = {k: v.to(dev, dt) for k, v in cin.items()}


def gpu_run():
    return run(dev, gin, dt)


# Reference by consensus: the operation itself can be wrong, so take the result that at least 3 of 7 runs agree on.
cands = []
for _ in range(7):
    cands.append(gpu_run().clone()); torch.cuda.synchronize()
ref = None
for c in cands:
    if sum(int(bool((c == d).all())) for d in cands) >= 3:
        ref = c; break
if ref is None:
    print('FAIL: NO_CONSENSUS_REFERENCE: fewer than 3 of 7 start runs agree (results change from run to run)', flush=True)
    sys.exit(7)
n_agree = sum(int(bool((ref == d).all())) for d in cands)
meta = dict(tag=tag, mode=a.mode, hip=os.environ.get('HIP_VISIBLE_DEVICES'), args=vars(a), torch=torch.__version__,
            blas=str(torch.backends.cuda.preferred_blas_library()), device=torch.cuda.get_device_name(0),
            arch=getattr(torch.cuda.get_device_properties(0), 'gcnArchName', None), pid=os.getpid(),
            ref_finite=bool(torch.isfinite(ref).all()), ref_absmax=float(ref.float().abs().max()), ref_agree_of_7=n_agree,
            t_start_epoch=time.time())

cpu_result = None
if a.cpu_check:
    tol = a.tol if a.tol is not None else {'bfloat16': 3e-2, 'float16': 1e-2, 'float32': 1e-4}[a.dtype]
    cref = run(torch.device('cpu'), cin, torch.float32)
    diff = (ref.float().cpu() - cref).abs()
    rel = float(diff.max() / cref.abs().max())
    cpu_ok = bool(torch.isfinite(ref).all()) and rel <= tol
    cpu_result = dict(rel_err=rel, tol=tol, ok=cpu_ok, n_off_by_tol=int((diff > tol * cref.abs().max()).sum()))
    meta['cpu_check'] = cpu_result
    print(f"CPU check: max|gpu-cpu|/max|cpu| = {rel:.3e} (tolerance {tol:g}) -> {'ok' if cpu_ok else 'WRONG'}", flush=True)
print(json.dumps(meta), flush=True)

ev_log = open(os.path.join(OUT, f'{tag}_events.jsonl'), 'w')
stop = {'flag': False}
signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__('flag', True))
nbad = 0; it = 0; t0 = time.time(); tl = t0; events = []
beat = {'t': time.time(), 'it': 0}


def verdict():
    why = []
    if nbad: why.append(f'{nbad} repeats differed from the reference')
    if cpu_result and not cpu_result['ok']: why.append(f"result differs from CPU (rel err {cpu_result['rel_err']:.2e} > {cpu_result['tol']:g})")
    return ('PASS', why) if not why else ('FAIL', why)


def watchdog():
    while True:
        time.sleep(1)
        if a.hang_exit_s and time.time() - beat['t'] > a.hang_exit_s:
            msg = dict(HANG=True, last_it=beat['it'], te=round(time.time(), 3), nbad=nbad)
            try:
                ev_log.write(json.dumps(msg) + '\n'); ev_log.flush(); os.fsync(ev_log.fileno())
            except Exception:
                pass
            print('HANG', json.dumps(msg), flush=True)
            print(f'RESULT: FAIL ({tag}): no repeat finished for {a.hang_exit_s:g} s (GPU hang). The card may need a reset or reboot.', flush=True)
            os._exit(9)


threading.Thread(target=watchdog, daemon=True).start()


def summary(final):
    v, why = verdict()
    r = dict(meta=meta, iters_done=it, bad_iters=nbad, seconds=time.time() - t0, final=final, verdict=v, why=why, events=events[:300])
    with open(os.path.join(OUT, f'{tag}.json'), 'w') as f:
        json.dump(r, f, indent=1); f.flush(); os.fsync(f.fileno())


for it in range(1, a.iters + 1):
    o = gpu_run()
    m = o != ref
    n = int(m.sum())
    beat['t'] = time.time(); beat['it'] = it
    if n:
        nbad += 1
        pos = torch.nonzero(m.reshape(m.shape[0], -1))
        ev = dict(it=it, te=round(time.time(), 3), t=round(time.time() - t0, 2), n=n, finite=bool(torch.isfinite(o).all()),
                  maxabs=float(torch.nan_to_num(o[m].float(), nan=0, posinf=0, neginf=0).abs().max()),
                  rows=[int(pos[:, 0].min()), int(pos[:, 0].max())], n_rows=int(pos[:, 0].unique().numel()),
                  cols=[int(pos[:, 1].min()), int(pos[:, 1].max())], n_cols=int(pos[:, 1].unique().numel()))
        events.append(ev)
        ev_log.write(json.dumps(ev) + '\n'); ev_log.flush(); os.fsync(ev_log.fileno())
        if nbad <= 30:
            print('BAD', json.dumps(ev), flush=True)
    now = time.time()
    if now - tl >= a.every:
        tl = now
        print(f'it {it} {now - t0:.0f}s bad {nbad} rate {it / (now - t0):.1f}/s', flush=True)
        summary(False)
    if a.sleep_ms:
        time.sleep(a.sleep_ms / 1000)
    if stop['flag'] or now - t0 > a.seconds:
        break
summary(True)
v, why = verdict()
print(f'DONE {tag}: {it} repeats, {nbad} bad, {time.time() - t0:.0f} s on {meta["device"]}', flush=True)
print(f'RESULT: {v} ({tag})' + (': ' + '; '.join(why) if why else ''), flush=True)
sys.exit(0 if v == 'PASS' else 1)
