# SPDX-License-Identifier: MIT
"""expandable_segments check: does the PyTorch allocator setting change the numbers?

Runs a small 3-D conv forward + backward in fresh subprocesses with
  expandable_segments:True, expandable_segments:False   (several times each, GPU)
  and once on the CPU (fp32 reference).
Each subprocess prints the allocator setting it really used (read back inside the process), so you can
see that the setting took effect. The setting is put in the environment of each subprocess only.
All three variable names are set, because torch uses the first one that is set:
PYTORCH_CUDA_ALLOC_CONF, PYTORCH_HIP_ALLOC_CONF, PYTORCH_ALLOC_CONF.

Checks: (1) the True and False arms must really have the setting asked for, (2) every arm agrees with the CPU result within a tolerance.
Run-to-run differences are printed; small ones are normal for half-precision conv gradients.

  HIP_VISIBLE_DEVICES=0 python alloc_check.py [--runs 4] [--size 64] [--dtype bfloat16]

If your environment has a startup file (.pth) that rewrites the allocator setting, the readback shows it and
the check reports "setting NOT applied". Then run with the guard off, for example:  python -S alloc_check.py
Exit code: 0 = PASS, 1 = FAIL, 2 = setting not applied (test not valid).
"""
import argparse, json, os, subprocess, sys

CHILD = r'''
import json, os, sys, torch
dev, dt, size = sys.argv[1], getattr(torch, sys.argv[2]), int(sys.argv[3])
rb = None
if hasattr(torch._C, '_accelerator_getAllocatorSettings'):
    try: rb = str(torch._C._accelerator_getAllocatorSettings())
    except Exception as e: rb = 'readback failed: %r' % (e,)
g = torch.Generator().manual_seed(5)
x = torch.randn(2, 8, size, size, size, generator=g).to(dt).float()
w = (torch.randn(16, 8, 3, 3, 3, generator=g) * 0.1).to(dt).float()
go = torch.randn(2, 16, size, size, size, generator=g).to(dt).float()
d = torch.device(dev); cdt = dt if dev == 'cuda' else torch.float32
x, w, go = x.to(d, cdt).requires_grad_(False), w.to(d, cdt), go.to(d, cdt)
x = x.clone().requires_grad_(True); w = w.clone().requires_grad_(True)
y = torch.nn.functional.conv3d(x, w, padding=1)
y.backward(go)
if dev == 'cuda': torch.cuda.synchronize()
outs = [t.detach().float().cpu() for t in (y, x.grad, w.grad)]
torch.save(outs, sys.argv[4])
print(json.dumps(dict(device=(torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'), readback=rb, env={k: os.environ.get(k) for k in ('PYTORCH_CUDA_ALLOC_CONF','PYTORCH_HIP_ALLOC_CONF','PYTORCH_ALLOC_CONF')})))
'''
NAMES = ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_HIP_ALLOC_CONF', 'PYTORCH_ALLOC_CONF')


def child(dev, dtype, size, path, setting, python_flags):
    env = dict(os.environ)
    for n in NAMES: env.pop(n, None)
    if setting: env.update({n: setting for n in NAMES})
    if dev == 'cpu': env['HIP_VISIBLE_DEVICES'] = ''; env['CUDA_VISIBLE_DEVICES'] = ''
    p = subprocess.run([sys.executable, *python_flags, '-c', CHILD, dev, dtype, str(size), path], env=env, capture_output=True, text=True)
    if p.returncode:
        print(p.stdout, p.stderr[-2000:]); return None
    return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', type=int, default=4, help='GPU runs per arm')
    ap.add_argument('--size', type=int, default=64, help='conv volume edge (size^3 voxels)')
    ap.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float16', 'float32'])
    ap.add_argument('--tol', type=float, default=None, help='GPU vs CPU tolerance relative to max|cpu| (default 0.1 bf16, 0.05 fp16, 1e-3 fp32)')
    a = ap.parse_args()
    import tempfile, torch
    tol = a.tol or {'bfloat16': 1e-1, 'float16': 5e-2, 'float32': 1e-3}[a.dtype]
    tmp = tempfile.mkdtemp(); fl = []
    # The parent never touches the GPU: every GPU run is in its own subprocess.
    print(f'torch {torch.__version__}  dtype {a.dtype}  size {a.size}^3')
    cpu = child('cpu', a.dtype, a.size, f'{tmp}/cpu.pt', None, fl)
    if cpu is None: print('RESULT: FAIL (alloc_check): CPU run failed'); return 1
    cref = torch.load(f'{tmp}/cpu.pt')
    scale = [float(t.abs().max()) for t in cref]
    arms = {}; not_applied = False; fail = False
    for name, setting in (('True', 'expandable_segments:True'), ('False', 'expandable_segments:False')):
        res = []
        for i in range(a.runs):
            r = child('cuda', a.dtype, a.size, f'{tmp}/{name}_{i}.pt', setting, fl)
            if r is None: print(f'RESULT: FAIL (alloc_check): GPU run failed in arm {name}'); return 1
            res.append(r)
        rbs = sorted({str(r['readback']) for r in res})
        want = f'expandable_segments:{name}'
        applied = all(want in str(r['readback']) for r in res) if all(r['readback'] for r in res) else None
        outs = [torch.load(f'{tmp}/{name}_{i}.pt') for i in range(a.runs)]
        repeat = all(all(bool((o[j] == outs[0][j]).all()) for j in range(3)) for o in outs[1:])
        vs_cpu = max(float((outs[0][j] - cref[j]).abs().max()) / scale[j] for j in range(3))
        vs_cpu_worst = max(max(float((o[j] - cref[j]).abs().max()) / scale[j] for j in range(3)) for o in outs)
        spread = max(max(float((o[j] - outs[0][j]).abs().max()) / scale[j] for j in range(3)) for o in outs)
        ok = vs_cpu_worst <= tol
        print(f'\narm expandable_segments={name}: {a.runs} GPU runs')
        print(f'  device: {res[0]["device"]}')
        print(f'  readback inside the process: {rbs}')
        print(f'  setting applied: {applied}')
        print(f'  runs bit-identical: {repeat}   largest run-to-run difference: {spread:.2e} (relative; info only, tiny differences are normal)')
        print(f'  worst error vs CPU: {vs_cpu_worst:.2e} (tolerance {tol:g})  -> {"ok" if ok else "WRONG"}')
        if applied is not True: not_applied = True
        fail = fail or not ok
    print()
    if not_applied:
        print('RESULT: INVALID (alloc_check): the allocator setting read back is not the one asked for (or cannot be read back).')
        print('        Something in this environment (for example a .pth startup file) changes it. Try: python -S alloc_check.py')
        return 2
    print('RESULT: ' + ('FAIL (alloc_check): see the arms above' if fail else 'PASS (alloc_check)'))
    return 1 if fail else 0


if __name__ == '__main__':
    sys.exit(main())
