"""Sistema selecionado de Reiterer-Trubowitz em dimensao geral D = n + 2, em ponto flutuante.

Convencoes (RT, arXiv:1203.3766v1, secao 3), copiadas de ext/rt-src/choptuik.tex:
  campo v_{mn}, funcao  sum_{m,n in Z} v_{mn} e^{i m tau/2} e^{i n theta},  xi = cos theta,
  v_{m,-n} = v_{mn},  v_{-m,-n} = conj(v_{mn}).  Guardamos so m, n >= 0: array (Mb, Nb).
  P: (-1)^n;  d_tau: i m/2;  (1+xi)d_xi + 1 = D_A;  D_B = (D_A + P D_A P)/2;
  R v = (v - v|_{xi=0})/xi:  (R v)_n = 2 sum_L (-1)^L v_{n+1+2L}.

Sistema selecionado (RT: S Omega^+ = O_mu v + mu S Gamma_1 v + S Xi Gamma_2(v, v)), com
S Xi Gamma_2 = diag(odd, 1, 1, 1) aplicado as linhas (Omega_1, Omega_2, Omega_3, Omega_4) da parte
quadratica, e em dimensao geral (rt_dim_geral.py):
  S Gamma_1 v = (0, R((n-1) v1 + (1-P) v2), -(n(n-1)/2) R v1, (n/2) R (1-P) v4).
Incognitas (mu, v), v = (v1 in TP cap XiOdd, v2, v3 in TP, v4 in TAP) com Re (v4)_{10} = 0.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import scipy.fft as sfft

AQUI = Path(__file__).resolve().parent
REFA = AQUI / 'ref' / 'dados' / 'RefA.dat'
WORKERS = 4


# ----------------------------------------------------------------------------- leitura

def le_refa(path: Path = REFA):
    """(mu_A, C) com C complexo (4, 41, 101): coeficientes v_{mn}, m, n >= 0."""
    text = path.read_text()
    head, rest = text.split('\nMultiField\n', 1)
    e = int(re.search(r'TwoExp\s+(-?\d+)', head).group(1))
    c = int(re.search(r'coeff\s+(-?\d+)', head).group(1))
    mu = c * 2.0 ** e
    parts = ('\n' + rest).split('\nField\n')[1:]
    assert len(parts) == 4
    out = []
    for part in parts:
        h = {k: int(v) for k, v in re.findall(r'^(TwoExp|off_m|off_n|num_m|num_n)\s+(-?\d+)$', part, re.M)}
        assert h['off_m'] == 0 and h['off_n'] == 0
        pairs = re.findall(r'\((-?\d+),(-?\d+)\)', part[part.index('('):])
        assert len(pairs) == h['num_m'] * h['num_n']
        s = 2.0 ** h['TwoExp']
        a = np.array([[int(x) * s, int(y) * s] for x, y in pairs])
        out.append((a[:, 0] + 1j * a[:, 1]).reshape(h['num_m'], h['num_n']))
    return mu, np.array(out)


# ----------------------------------------------------------------------------- operadores

def _mn(shape):
    Mb, Nb = shape[-2:]
    return np.arange(Mb)[:, None], np.arange(Nb)[None, :]


def dtau(C):
    m, _ = _mn(C.shape)
    return C * (0.5j * m)


def par(C):
    _, n = _mn(C.shape)
    return C * (1 - 2 * (n % 2))


def D_A(C):
    _, n = _mn(C.shape)
    kc = n * C
    tail = np.cumsum(kc[..., ::-1], axis=-1)[..., ::-1]
    return (n + 1) * C + 2 * (tail - kc)


def D_B(C):
    _, n = _mn(C.shape)
    kc = n * C
    T = np.empty_like(kc)
    for p in (0, 1):
        sub = kc[..., p::2]
        T[..., p::2] = np.cumsum(sub[..., ::-1], axis=-1)[..., ::-1]
    return (n + 1) * C + 2 * (T - kc)


def R_xi(C):
    Nb = C.shape[-1]
    out = np.zeros_like(C)
    for k in range(Nb - 2, -1, -1):
        out[..., k] = 2 * C[..., k + 1] - (out[..., k + 2] if k + 2 < Nb else 0)
    return out


def odd_n(C):
    _, n = _mn(C.shape)
    return C * (n % 2)


def valor_xi0(C):
    """Funcao de tau em xi = 0 (theta = pi/2), por modo m: v_{m0} + 2 sum v_{mn} cos(n pi/2)."""
    _, n = _mn(C.shape)
    w = np.where(n == 0, 1.0, 2.0 * np.cos(n * np.pi / 2))
    return (C * w).sum(axis=-1)


# ----------------------------------------------------------------------------- grade

class Grade:
    """Transformadas coeficientes (m,n >= 0) <-> valores em (tau_j, theta_k)."""

    def __init__(self, Gt, Gth):
        assert Gth % 2 == 0
        self.Gt, self.Gth = Gt, Gth
        self.iP = (Gth // 2 - np.arange(Gth)) % Gth   # theta -> pi - theta  (xi -> -xi)

    @classmethod
    def para(cls, Mmax, Nmax):
        """Grade sem aliasing para produtos de indices |m| <= Mmax, |n| <= Nmax (soma)."""
        Gt = sfft.next_fast_len(Mmax + 1)
        Gth = sfft.next_fast_len(Nmax + 1)
        Gth += Gth % 2
        return cls(Gt, Gth)

    def to_grid(self, C):
        Mb, Nb = C.shape[-2:]
        F = np.zeros(C.shape[:-2] + (self.Gt, self.Gth), dtype=complex)
        F[..., :Mb, :Nb] = C
        F[..., :Mb, self.Gth - np.arange(1, Nb)] = C[..., :, 1:]
        cc = np.conj(C[..., 1:, :])
        mi = self.Gt - np.arange(1, Mb)
        F[..., mi, :Nb] = cc
        F[..., mi[:, None], (self.Gth - np.arange(1, Nb))[None, :]] = cc[..., :, 1:]
        f = sfft.ifft2(F, workers=WORKERS) * (self.Gt * self.Gth)
        return f.real

    def from_grid(self, f, Mb, Nb):
        c = sfft.fft2(f, workers=WORKERS) / (self.Gt * self.Gth)
        return c[..., :Mb, :Nb]

    def P(self, f):
        return f[..., self.iP]


# ----------------------------------------------------------------------------- numeros duais

class Du:
    """a + eps b: a derivada de uma forma quadratica Q(v) na direcao h e Q(v + eps h).b."""
    __slots__ = ('a', 'b')

    def __init__(self, a, b):
        self.a, self.b = a, b

    def __add__(self, o):
        return Du(self.a + o.a, self.b + o.b) if isinstance(o, Du) else Du(self.a + o, self.b)

    __radd__ = __add__

    def __neg__(self):
        return Du(-self.a, -self.b)

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, Du):
            return Du(self.a * o.a, self.a * o.b + self.b * o.a)
        return Du(self.a * o, self.b * o)

    __rmul__ = __mul__


def quad(nn, v1, v2, Pv2, v3, Pv3, v4, Pv4):
    """Partes quadraticas (colchetes xi[...]) de Omega^+_i(n), i = 1, 2, 2s, 3, 4 (rt_dim_geral.Omega)."""
    w2m, w2p = v2, -1 * Pv2
    w3p = -1 * Pv3
    w4m, w4p = v4, -1 * Pv4
    q = v1 - w2p - w2m
    q2 = q * q
    a = w2p * w2m
    return {
        '1': (nn - 1) / 4 * q2 - nn * a - w2p * w2p + 2 * (w3p * w2p) - (w2p - w3p) * q - (2 / nn) * (w4p * w4p),
        '2': (nn - 1) / 4 * q2 - nn * a,
        '2s': 2 * (w3p * w2p) - w2p * w2p - (2 / nn) * (w4p * w4p),
        '3': -1 * ((nn * (nn - 1) / 2) * (0.25 * q2 - a) + w4p * w4m),
        '4': -(nn / 2) * (w2m * w4p + w2p * w4m),
    }


# ----------------------------------------------------------------------------- caixa de DOFs reais

SETOR_M = {'A': (0, 0, 0, 1), 'B': (1, 1, 1, 0)}


class Caixa:
    """DOFs reais de um multicampo de 4 (ou 2, sharp) campos na caixa m < Mb, n < Nb."""

    def __init__(self, Mb, Nb, setor='A', ncampos=4):
        self.Mb, self.Nb, self.setor, self.nc = Mb, Nb, setor, ncampos
        pm = SETOR_M[setor]
        idx = []
        for i in range(ncampos):
            for m in range(Mb):
                if m % 2 != pm[i]:
                    continue
                for n in range(Nb):
                    if i == 0 and n % 2 == 0:
                        continue
                    idx.append((i, m, n, 0))
                    if m > 0:
                        idx.append((i, m, n, 1))
        self.idx = np.array(idx)
        self.dim = len(idx)
        self.I, self.M, self.N, self.Pt = self.idx.T

    def pack(self, C):
        v = C[..., self.I, self.M, self.N]
        return np.where(self.Pt == 0, v.real, v.imag)

    def unpack(self, x):
        C = np.zeros(x.shape[:-1] + (self.nc, self.Mb, self.Nb), dtype=complex)
        re, im = self.Pt == 0, self.Pt == 1
        C[..., self.I[re], self.M[re], self.N[re]] = x[..., re]
        C[..., self.I[im], self.M[im], self.N[im]] += 1j * x[..., im]
        return C

    def pos(self, i, m, n, part):
        w = np.nonzero((self.I == i) & (self.M == m) & (self.N == n) & (self.Pt == part))[0]
        return int(w[0])


# ----------------------------------------------------------------------------- sistema

class Sistema:
    """F(mu, v; n), sua linearizacao L(0) (setores A/B), o operador K das restricoes."""

    def __init__(self, nn, Mb, Nb, Mbg=None, Nbg=None):
        self.nn = float(nn)
        self.Mb, self.Nb = Mb, Nb
        self.Mbg = Mbg or Mb
        self.Nbg = Nbg or Nb
        # produtos fundo x perturbacao, saida restrita a caixa: G > Mbg + 2 Mb (sem aliasing)
        self.g = Grade.para(self.Mbg - 1 + 2 * (Mb - 1), self.Nbg - 1 + 2 * (Nb - 1))
        self.gF = Grade.para(3 * (self.Mbg - 1), 3 * (self.Nbg - 1))

    # --- partes lineares
    def lin(self, mu, C):
        nn = self.nn
        out = np.empty_like(C)
        out[..., 0, :, :] = dtau(C[..., 0, :, :]) + mu * D_B(C[..., 0, :, :])
        out[..., 1, :, :] = (dtau(C[..., 1, :, :]) + mu * D_A(C[..., 1, :, :])
                             + mu * R_xi((nn - 1) * C[..., 0, :, :] + C[..., 1, :, :] - par(C[..., 1, :, :])))
        out[..., 2, :, :] = (dtau(C[..., 2, :, :]) + mu * D_A(C[..., 2, :, :])
                             - mu * (nn * (nn - 1) / 2) * R_xi(C[..., 0, :, :]))
        out[..., 3, :, :] = (dtau(C[..., 3, :, :]) + mu * D_A(C[..., 3, :, :])
                             + mu * (nn / 2) * R_xi(C[..., 3, :, :] - par(C[..., 3, :, :])))
        return out

    def dlin_dmu(self, C):
        nn = self.nn
        out = np.empty_like(C)
        out[0] = D_B(C[0])
        out[1] = D_A(C[1]) + R_xi((nn - 1) * C[0] + C[1] - par(C[1]))
        out[2] = D_A(C[2]) - (nn * (nn - 1) / 2) * R_xi(C[0])
        out[3] = D_A(C[3]) + (nn / 2) * R_xi(C[3] - par(C[3]))
        return out

    @staticmethod
    def _sel(Q, grade, Mb, Nb):
        out = [odd_n(grade.from_grid(Q['1'], Mb, Nb)), grade.from_grid(Q['2'], Mb, Nb),
               grade.from_grid(Q['3'], Mb, Nb), grade.from_grid(Q['4'], Mb, Nb)]
        return np.stack(out, axis=-3)

    def _args(self, g, gr):
        return (g[..., 0, :, :], g[..., 1, :, :], gr.P(g[..., 1, :, :]), g[..., 2, :, :],
                gr.P(g[..., 2, :, :]), g[..., 3, :, :], gr.P(g[..., 3, :, :]))

    # --- F completo (fundo na caixa Mbg x Nbg)
    def F(self, mu, C):
        g = self.gF.to_grid(C)
        Q = quad(self.nn, *self._args(g, self.gF))
        return self.lin(mu, C) + self._sel(Q, self.gF, *C.shape[-2:])

    def omega_completo(self, mu, C, chave):
        """Omega^+_chave inteiro (sem selecao), coeficientes; para conferir as restricoes."""
        nn = self.nn
        g = self.gF.to_grid(C)
        Q = quad(nn, *self._args(g, self.gF))
        Mb, Nb = C.shape[-2:]
        Qc = self.gF.from_grid(Q[chave], Mb, Nb)
        xi = lambda X: _times_xi(X)
        OA = lambda X: dtau(X) + mu * D_A(X)
        if chave == '1':
            return xi(OA(C[0])) + mu * nn * C[0] + xi(Qc)
        if chave == '2s':
            P2, P3 = par(C[1]), par(C[2])
            return xi(-OA(P2)) + mu * (2 * P3 - 2 * P2) + xi(Qc)
        raise ValueError(chave)

    # --- linearizacao aplicada a um lote de perturbacoes H (B, 4, Mb, Nb)
    def L0(self, mu, Cbar, H):
        gb = self.g.to_grid(Cbar)
        gh = self.g.to_grid(H)
        ab, ah = self._args(gb, self.g), self._args(gh, self.g)
        Q = quad(self.nn, *[Du(x, y) for x, y in zip(ab, ah)])
        Qb = {k: v.b for k, v in Q.items()}
        return self.lin(mu, H) + self._sel(Qb, self.g, *H.shape[-2:])

    def matriz(self, op, cx: Caixa, lote=96):
        """Matriz real de um operador linear op(H) nos DOFs de cx (entrada = saida)."""
        A = np.empty((cx.dim, cx.dim))
        for j0 in range(0, cx.dim, lote):
            j1 = min(cx.dim, j0 + lote)
            X = np.zeros((j1 - j0, cx.dim))
            X[np.arange(j1 - j0), np.arange(j0, j1)] = 1.0
            A[:, j0:j1] = cx.pack(op(cx.unpack(X))).T
        return A

    def matriz_L(self, mu, Cbar, setor='A'):
        cx = Caixa(self.Mb, self.Nb, setor)
        return cx, self.matriz(lambda H: self.L0(mu, Cbar, H), cx)

    # --- operador das restricoes K(0) (forma dobrada do LEIAME), c = (c1, c2)
    def K0(self, mu, Cbar, Cc):
        nn = self.nn
        gr = self.g
        gb = gr.to_grid(Cbar)
        w1 = gb[0]
        w2m, w2p = gb[1], -gr.P(gb[1])
        w3m, w3p = gb[2], -gr.P(gb[2])
        gc = gr.to_grid(Cc)
        c1, c2 = gc[..., 0, :, :], gc[..., 1, :, :]
        Pc2 = gr.P(c2)
        k1 = (0.5 * (w2m - w2p + w3p - w3m) * c1
              - 0.25 * ((nn - 1) * (w1 + w2m - w2p) + 2 * w3m) * Pc2
              - 0.25 * ((nn - 1) * (w1 - w2m + w2p) + 2 * w3p) * c2)
        k2 = (0.5 * (nn - 1) * (w1 - w2m - w2p) * c1
              - 0.5 * ((nn - 1) * (w1 - w2m) + (nn + 1) * w2p) * c2)
        Mb, Nb = Cc.shape[-2:]
        out = np.empty_like(Cc)
        out[..., 0, :, :] = (dtau(Cc[..., 0, :, :]) + mu * D_B(Cc[..., 0, :, :])
                             + odd_n(gr.from_grid(k1, Mb, Nb)))
        out[..., 1, :, :] = (dtau(Cc[..., 1, :, :]) + mu * D_A(Cc[..., 1, :, :])
                             + (nn - 1) * mu * R_xi(Cc[..., 0, :, :]) + gr.from_grid(k2, Mb, Nb))
        return out

    def matriz_K(self, mu, Cbar, setor='A'):
        cx = Caixa(self.Mb, self.Nb, setor, ncampos=2)
        return cx, self.matriz(lambda H: self.K0(mu, Cbar, H), cx)


def _times_xi(C):
    """Multiplicacao por xi: (Xi v)_0 = v_1, (Xi v)_n = (v_{n-1} + v_{n+1})/2 (perde o ultimo n+1)."""
    out = np.zeros_like(C)
    out[..., 0] = C[..., 1]
    out[..., 1:-1] = 0.5 * (C[..., :-2] + C[..., 2:])
    out[..., -1] = 0.5 * C[..., -2]
    return out


# ----------------------------------------------------------------------------- utilidades

def trunca(C, Mb, Nb):
    out = np.zeros(C.shape[:-2] + (Mb, Nb), dtype=complex)
    m, n = min(Mb, C.shape[-2]), min(Nb, C.shape[-1])
    out[..., :m, :n] = C[..., :m, :n]
    return out


def K_rt(mu, C):
    """K = 2 pi mu - int_0^{2pi} omega_3(tau, 0) d tau  (RT, eq. zetazeta1)."""
    return 2 * np.pi * (mu - valor_xi0(C[2])[0].real)


def raizes(A):
    """Raizes s de L(s) = A + s: s = -autovalores."""
    return -np.linalg.eigvals(A)
