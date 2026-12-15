"""Generate pcc (parallel-critical-collapse) inputs at D = 5.0 and 5.5 from the data of Ecker et al.

Reads their Fortran solutions (ext/csc/complete_data/FortranData/data_Fortran.json, Ntau = 1024; resampled by
Fourier interpolation if Ntau > 1024) and the pcc template ext/pcc/data/simulation_4D_1024.json. Matching
points: 'antes' = 0.001/0.1/0.999 (as used for D < 4.8), 'depois' = 0.008/0.5/0.992 (D >= 4.8).
Writes the files in the current directory.

Usage: python gera_configs.py Ntau NLR [D ...] [--match antes|depois|both] [--max-iter N] [--precision P]
  e.g. (the 1-step input of the README):
       python ../gera_configs.py 1024 4500 5.0 --match antes --max-iter 1 --precision 1e-11
"""
import argparse
import json
from pathlib import Path

import numpy as np

AQUI = Path.cwd()
BASEDIR = Path(__file__).resolve().parent
BASE = BASEDIR.parent / "ext"
MATCH = {'antes': (0.001, 0.1, 0.999), 'depois': (0.008, 0.5, 0.992)}


def reamostra(x, N):
    x = np.asarray(x, float)
    n = len(x)
    if N == n:
        return x
    c = np.fft.rfft(x)
    C = np.zeros(N // 2 + 1, complex)
    k = min(len(c), len(C))
    C[:k] = c[:k]
    if n % 2 == 0 and k == n // 2 + 1:
        C[n // 2] *= 0.5          # divide o modo de Nyquist entre +-n/2
    return np.fft.irfft(C, N) * (N / n)


def main():
    ap = argparse.ArgumentParser(description='pcc inputs from data_Fortran.json of Ecker et al.')
    ap.add_argument('Ntau', type=int)
    ap.add_argument('NLR', type=int, help='radial points on each side (NLeft = NRight)')
    ap.add_argument('dims', type=float, nargs='*', default=[5.0, 5.5])
    ap.add_argument('--match', choices=['antes', 'depois', 'both'], default='both')
    ap.add_argument('--max-iter', type=int, default=8)
    ap.add_argument('--precision', type=float, default=1e-12)
    a = ap.parse_args()
    tpl = json.load(open(BASE / 'pcc/data/simulation_4D_1024.json'))
    jf = json.load(open(BASE / 'csc/complete_data/FortranData/data_Fortran.json'))
    match = MATCH if a.match == 'both' else {a.match: MATCH[a.match]}
    for D in a.dims:
        ic = next(v['Initial_Conditions'] for v in jf.values() if float(v['Dim']) == D)
        for nome, (xl, xm, xr) in match.items():
            c = dict(tpl)
            c.update(Ntau=a.Ntau, Dim=D, XLeft=xl, XMid=xm, XRight=xr, NLeft=a.NLR, NRight=a.NLR,
                     PrecisionNewton=a.precision, MaxIterNewton=a.max_iter, Converged=False, Verbose=True)
            c['Initial_Conditions'] = {'Delta': ic['Delta'],
                                       **{k: list(reamostra(ic[k], a.Ntau)) for k in ('fc', 'psic', 'Up')}}
            fn = AQUI / ('D%.1f_%s_N%d_X%d.json' % (D, nome, a.Ntau, a.NLR))
            json.dump(c, open(fn, 'w'))
            print(fn.name)

if __name__ == '__main__':
    main()
