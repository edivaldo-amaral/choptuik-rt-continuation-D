"""Check the shipped backgrounds (fundos/*.npz) without redoing the continuation in D.

For each background in the file (keys 'n_<n>', D = n + 2; value = [mu, real DOFs of the box, packed as in
rt_num.Caixa(Mb, Nb, 'A')]):
  - residual |F| of the RT-type system in dimension D (a Newton step is taken only if |F| > 1e-12);
  - K = 2 pi mu - int omega_3(tau, 0) dtau, Delta = 2 K;
  - constraint residuals (Omega_1 odd part, Omega_2#);
  - real roots of the linearization L_A (s*, the gauge root mu, the phase root 0) and of the constraint
    operators K_A, K_B (s_K, s_B) in a spectral box; lambda* = 2 pi s* / K = 1/gamma.
Writes a JSON in the same format as continua_n.py, so compara_ecker.py can be applied to it.

Usage: python verifica_fundos.py fundos/fundos_26x60_D4_D4.5_D5_D5.5.npz 26 60 14 42 --saida check_26x60.json
"""
import argparse
import json
import time

import numpy as np

import rt_num as rn
from continua_n import espectro, mais_proximo, newton, reais, restricoes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('npz')
    ap.add_argument('Mb', type=int)
    ap.add_argument('Nb', type=int)
    ap.add_argument('Mh', type=int)
    ap.add_argument('Nh', type=int)
    ap.add_argument('--saida', default='check.json')
    a = ap.parse_args()
    z = np.load(a.npz)
    cx = rn.Caixa(a.Mb, a.Nb, 'A')
    linhas = []
    for key in sorted(z.files, key=lambda k: float(k[2:])):
        t0 = time.time()
        nn = float(key[2:])
        v = z[key]
        assert len(v) == cx.dim + 1, (key, len(v), cx.dim + 1)
        mu, C = float(v[0]), cx.unpack(v[1:])
        S = rn.Sistema(nn, a.Mb, a.Nb)
        print('D = %.4f' % (nn + 2), flush=True)
        mu, C, res = newton(S, mu, C, cx)
        Kr = rn.K_rt(mu, C)
        c1, c2 = restricoes(S, mu, C)
        sA, sK, sKB = espectro(nn, mu, C, a.Mh, a.Nh)
        rA, rK, rKB = reais(sA), reais(sK), reais(sKB)
        lin = {'n': nn, 'D': nn + 2, 'mu': mu, 'K': Kr, 'Delta': 2 * Kr, 'residuo': float(res),
               'restricao_Omega1': c1, 'restricao_Omega2s': c2,
               's*': mais_proximo(rA, 0.6), 'gauge': mais_proximo(rA, mu), 'fase': mais_proximo(rA, 0.0),
               'sK': mais_proximo(rK, 0.37), 'sB': mais_proximo(rKB, 0.07)}
        lin['lambda*'] = 2 * np.pi * lin['s*'] / Kr
        print('   mu = %.10f  Delta = %.8f  |F| = %.1e  constraints %.1e %.1e' % (mu, 2 * Kr, res, c1, c2))
        print('   s* = %.10f  lambda* = %.6f  gamma = %.6f  s_K = %.10f  s_B = %.10f  (%.0f s)' % (
            lin['s*'], lin['lambda*'], 1 / lin['lambda*'], lin['sK'], lin['sB'], time.time() - t0), flush=True)
        print('   L_A real roots > -0.05:', ' '.join('%.6f' % x for x in rA if x > -0.05), flush=True)
        linhas.append(lin)
        with open(a.saida, 'w') as f:
            json.dump({'caixa': [a.Mb, a.Nb], 'espectral': [a.Mh, a.Nh], 'linhas': linhas}, f, indent=1)


if __name__ == '__main__':
    main()
