"""Continuacao em n (D = n + 2) do fundo de RT e das raizes s*, s_K, s_B, mu.

Passos (LEIAME, "Proximo passo"):
  1. le RefA (n = 2) e trunca na caixa do Newton;
  2. Newton em n = 2 (incognitas mu e v, normalizacao Re (v4)_{10} = 0);
  3. continuacao em n com preditor secante;
  4. em cada n: K_RT = 2 pi mu - int omega_3(tau, 0), Delta = 2 K_RT, restricoes S#Omega^+,
     raizes de L_A (s*, mu, fase) e de K_A, K_B (s_K, s_B) na caixa espectral.

Uso: python3 continua_n.py [--caixa 20 48] [--espectral 12 36] [--ns 2,2.02,1.98,...] [--saida arq.json]
"""
import argparse
import json
import time

import numpy as np

import rt_num as rn


def newton(S, mu, C, cx, tol=1e-12, maxit=10, verbose=True):
    jg = cx.pos(3, 1, 0, 0)                      # Re (v4)_{10}: fixado em 0
    livres = np.array([j for j in range(cx.dim) if j != jg])
    for it in range(maxit):
        r = cx.pack(S.F(mu, C))
        nr = np.abs(r).max()
        if verbose:
            print('      it %d  |F| = %.2e  mu = %.12f' % (it, nr, mu), flush=True)
        if nr < tol:
            return mu, C, nr
        A = S.matriz(lambda H: S.L0(mu, C, H), cx)
        J = np.hstack([A[:, livres], cx.pack(S.dlin_dmu(C))[:, None]])
        dy = np.linalg.solve(J, -r)
        x = cx.pack(C)
        x[livres] += dy[:-1]
        x[jg] = 0.0
        C = cx.unpack(x)
        mu += dy[-1]
    r = cx.pack(S.F(mu, C))
    return mu, C, np.abs(r).max()


def restricoes(S, mu, C):
    o1 = S.omega_completo(mu, C, '1')
    o2s = S.omega_completo(mu, C, '2s')
    return float(np.abs(rn.odd_n(o1)[:, :-2]).max()), float(np.abs(o2s[:, :-2]).max())


def reais(s, alvo=None, tol_im=1e-6):
    r = np.sort(s[np.abs(s.imag) < tol_im].real)[::-1]
    return r


def mais_proximo(vals, alvo):
    return float(vals[np.argmin(np.abs(vals - alvo))])


def espectro(nn, mu, C, Mh, Nh):
    S = rn.Sistema(nn, Mh, Nh, *C.shape[-2:])
    _, A = S.matriz_L(mu, C, 'A')
    _, K = S.matriz_K(mu, C, 'A')
    _, KB = S.matriz_K(mu, C, 'B')
    return rn.raizes(A), rn.raizes(K), rn.raizes(KB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--caixa', type=int, nargs=2, default=(20, 48))
    ap.add_argument('--espectral', type=int, nargs=2, default=(12, 36))
    ap.add_argument('--ns', default='2,2.01,2.02,1.99,1.98')
    ap.add_argument('--saida', default='continuacao.json')
    ap.add_argument('--fundos', default=None, help='npz com os fundos (opcional)')
    a = ap.parse_args()
    Mb, Nb = a.caixa
    Mh, Nh = a.espectral
    ns = [float(x) for x in a.ns.split(',')]

    mu0, C0 = rn.le_refa()
    C0 = rn.trunca(C0, Mb, Nb)
    cx = rn.Caixa(Mb, Nb, 'A')
    print('caixa Newton %dx%d (dim %d), espectral %dx%d' % (Mb, Nb, cx.dim, Mh, Nh), flush=True)

    # ramo: lista ordenada de (n, mu, C) ja resolvidos, para o preditor
    resolvidos = {}
    linhas = []
    fundos = {}
    ant = {'s*': 0.7331797, 'sK': 0.4010244, 'sB': 0.0414169}
    for nn in ns:
        t0 = time.time()
        conhecidos = sorted(resolvidos)
        if not conhecidos:
            mu, C = mu0, C0.copy()
        else:
            # dois vizinhos mais proximos -> extrapolacao/interpolacao linear
            viz = sorted(conhecidos, key=lambda x: abs(x - nn))[:2]
            if len(viz) == 1:
                mu, C = resolvidos[viz[0]][0], resolvidos[viz[0]][1].copy()
            else:
                (n1, (m1, c1)), (n2, (m2, c2)) = [(v, resolvidos[v]) for v in viz]
                w = (nn - n1) / (n2 - n1)
                mu, C = m1 + w * (m2 - m1), c1 + w * (c2 - c1)
        print('n = %.4f (D = %.4f)' % (nn, nn + 2), flush=True)
        S = rn.Sistema(nn, Mb, Nb)
        mu, C, res = newton(S, mu, C, cx)
        resolvidos[nn] = (mu, C)
        Kr = rn.K_rt(mu, C)
        c1, c2 = restricoes(S, mu, C)
        sA, sK, sKB = espectro(nn, mu, C, Mh, Nh)
        rA, rK, rKB = reais(sA), reais(sK), reais(sKB)
        lin = {
            'n': nn, 'D': nn + 2, 'mu': mu, 'K': Kr, 'Delta': 2 * Kr, 'residuo': float(res),
            'restricao_Omega1': c1, 'restricao_Omega2s': c2,
            's*': mais_proximo(rA, ant['s*']), 'gauge': mais_proximo(rA, mu), 'fase': mais_proximo(rA, 0.0),
            'sK': mais_proximo(rK, ant['sK']), 'sB': mais_proximo(rKB, ant['sB']),
            'L_A_reais_pos': [float(x) for x in rA if x > -0.05],
            'K_A_reais_pos': [float(x) for x in rK if x > -0.05],
            'K_B_reais_pos': [float(x) for x in rKB if x > -0.05],
        }
        lin['lambda*'] = 2 * np.pi * lin['s*'] / Kr
        print('   mu = %.10f  K = %.10f  Delta = %.8f  restricoes %.1e %.1e' % (mu, Kr, 2 * Kr, c1, c2))
        print('   s* = %.10f (lambda = %.6f)  s_K = %.10f  s_B = %.10f  gauge-mu = %.1e  fase = %.1e  (%.0f s)' % (
            lin['s*'], lin['lambda*'], lin['sK'], lin['sB'], lin['gauge'] - mu, lin['fase'], time.time() - t0),
            flush=True)
        print('   L_A reais > -0.05:', ' '.join('%.6f' % x for x in lin['L_A_reais_pos']), flush=True)
        linhas.append(lin)
        fundos['n_%g' % nn] = np.concatenate([[mu], cx.pack(C)])
        with open(a.saida, 'w') as f:
            json.dump({'caixa': [Mb, Nb], 'espectral': [Mh, Nh], 'linhas': linhas}, f, indent=1)
        if a.fundos:
            np.savez_compressed(a.fundos, **fundos)

    # derivadas por diferencas centrais em torno de n = 2, se disponiveis
    tab = {l['n']: l for l in linhas}
    for h in (0.01, 0.02, 0.05, 0.1):
        if 2 + h in tab and 2 - h in tab:
            d = {k: (tab[2 + h][k] - tab[2 - h][k]) / (2 * h) for k in ('mu', 'Delta', 's*', 'sK', 'sB', 'lambda*')}
            print('h = %.2f: ' % h + '  '.join('d%s/dD = %+.6f' % (k, v) for k, v in d.items()))


if __name__ == '__main__':
    main()
