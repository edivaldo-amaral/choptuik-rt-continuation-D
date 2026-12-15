"""Compara a continuacao em n (formulacao RT) com os dados de Ecker et al. (arXiv:2602.10185).

Le continuacao_*.json (continua_n.py) e, de ext/csc/complete_data:
  GammaList.dat  (D, gamma)              -> lambda = 1/gamma
  FortranData/data_Fortran.json          -> Delta(D)
Interpola os dados deles nos D da continuacao (spline cubica) e imprime a tabela.
Uso: python3 compara_ecker.py continuacao_20x48.json [ext]
"""
import json
import sys

import numpy as np
from scipy.interpolate import CubicSpline


def dados_ecker(base):
    g = []
    for line in open(f'{base}/csc/complete_data/GammaList.dat'):
        p = line.split()
        if len(p) >= 2:
            try:
                g.append((float(p[0]), float(p[1])))
            except ValueError:
                pass
    g = np.array(sorted(set(g)))
    jf = json.load(open(f'{base}/csc/complete_data/FortranData/data_Fortran.json'))
    d = sorted({(float(v['Dim']), float(v['Initial_Conditions']['Delta'])) for v in jf.values()})
    d = np.array(d)
    return g, d


def main():
    fn = sys.argv[1]
    base = sys.argv[2] if len(sys.argv) > 2 else 'ext'
    linhas = sorted(json.load(open(fn))['linhas'], key=lambda l: l['D'])
    g, d = dados_ecker(base)
    print('Ecker: gamma em D in [%.3f, %.3f] (%d pontos); Delta em D in [%.3f, %.3f] (%d pontos)' % (
        g[0, 0], g[-1, 0], len(g), d[0, 0], d[-1, 0], len(d)))
    _, iu = np.unique(g[:, 0], return_index=True)
    lam = CubicSpline(g[iu, 0], 1 / g[iu, 1])
    _, iu = np.unique(d[:, 0], return_index=True)
    Dl = CubicSpline(d[iu, 0], d[iu, 1])
    print('    D     Delta_RT     Delta_E      dif      lambda_RT   lambda_E     dif      s_K       s_B')
    for l in linhas:
        D = l['D']
        dE = Dl(D) if d[0, 0] <= D <= d[-1, 0] else np.nan
        lE = lam(D) if g[0, 0] <= D <= g[-1, 0] else np.nan
        print('%6.3f  %10.6f  %10.6f  %+.1e   %9.6f  %9.6f  %+.1e   %.6f  %.6f' % (
            D, l['Delta'], dE, l['Delta'] - dE, l['lambda*'], lE, l['lambda*'] - lE, l['sK'], l['sB']))


if __name__ == '__main__':
    main()
