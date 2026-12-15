# RT-type formulation in general D: continuation in D and comparison with Ecker et al.

This repository reproduces our numbers for the discrete self-similar (Choptuik) solution in D = 4, 4.5, 5 and 5.5,
as compared with Ecker et al. It contains:

- the continuation in D of the Reiterer–Trubowitz (RT) formulation, written for general D = n + 2;
- the comparison with the data of Ecker et al., "Critical spacetime crystals in continuous dimensions"
  (repository `CriticalSpacetimeCrystal`);
- a Newton run of their code `parallel-critical-collapse` (pcc) at D = 5, together with a two-line patch for
  its OpenMP build.

The code comments are in Portuguese; the command-line interfaces and this README are in English.

## Contents

| Path | What it is |
|---|---|
| `rt_num.py` | Floating-point RT-type system in dimension D = n + 2, in RT's Fourier (τ) × Chebyshev (ξ) basis: F(μ, ω; n), its linearization L, the constraint operator K |
| `continua_n.py` | Newton in (μ, ω) and continuation in n, starting from RT's D = 4 reference; for each D: μ, Δ = 2K, the constraint residuals, the real roots s* (relevant mode), s_K, s_B |
| `compara_ecker.py` | Compares Δ(D) and λ(D) = 1/γ with `GammaList.dat` and `FortranData/data_Fortran.json` from `CriticalSpacetimeCrystal` (cubic-spline interpolation of their data) |
| `verifica_fundos.py` | Checks the shipped backgrounds directly (no continuation): residual, Δ, s*, λ*; writes a JSON that `compara_ecker.py` reads |
| `baixa_refA.sh` | Downloads RT's D = 4 reference field `RefA.dat` from arXiv and checks its sha256 (needed for step 2 only) |
| `fundos/fundos_26x60_D4_D4.5_D5_D5.5.npz` | Backgrounds (μ, real DOFs) at D = 4, 4.5, 5, 5.5 in the 26×60 box |
| `fundos/fundos_20x48_D4_D5_D5.5.npz` | The same at D = 4, 5, 5.5 in the 20×48 box (for the truncation check) |
| `pcc/patches/openmp_config_nullptr.patch` | The OpenMP fix for pcc (two lines in `src/ShootingSolver.cpp`) |
| `pcc/patches/optional_print_delta.patch` | Optional, diagnostic only: prints Δ before and after each Newton step (`src/NewtonSolver.cpp`) |
| `pcc/gera_configs.py` | Generates the pcc inputs from the `data_Fortran.json` of Ecker et al.: Ntau, radial grid, matching points "antes" = 0.001/0.1/0.999 (as used for D < 4.8) or "depois" = 0.008/0.5/0.992 |
| `pcc/newton_D5_1step/newton_1step.log` | Log of one Newton step at D = 5 with the "antes" matching (Ntau = 1024, 4500 + 4500 radial points) |
| `pcc/newton_D5_8steps/newton_8steps.log` | Log of the same run with 8 Newton steps (mismatch history) |

A background file stores, for each D, the array `[μ, x]` under the key `n_<n>` (D = n + 2). Here x is the vector
of real degrees of freedom: `rt_num.Caixa(Mb, Nb, 'A').unpack(x)` gives the complex coefficients (4, Mb, Nb).

## Requirements

- Python ≥ 3.10 with numpy and scipy. Tested with Python 3.14.4, numpy 2.5.5 and scipy 1.18.1.
- The repositories of Ecker et al., at the commits we used, and RT's `RefA.dat`:

```bash
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt

git init -q ext/csc
git -C ext/csc fetch -q --depth 1 https://github.com/EckerChristian/CriticalSpacetimeCrystal f002d0af1680abb967e694a121cb2a8de2984b5d
git -C ext/csc checkout -q FETCH_HEAD
git init -q ext/pcc                                                           # only for step 4
git -C ext/pcc fetch -q --depth 1 https://github.com/tobjec/parallel-critical-collapse d011a6a447b8342d439245ee15187eb879070b2b
git -C ext/pcc checkout -q FETCH_HEAD
bash baixa_refA.sh                                                            # only for step 2
```

(The first fetch is about 0.5 GB, mostly `complete_data`.)

- Times below are for 3 cores of a laptop. The scripts use up to 4 FFT threads and the BLAS threads of numpy.
  Limit them with `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` if needed.

## 1. Check the shipped backgrounds (≈ 2 min)

```bash
python verifica_fundos.py fundos/fundos_26x60_D4_D4.5_D5_D5.5.npz 26 60 14 42 --saida check_26x60.json
python compara_ecker.py check_26x60.json ext
```

Expected (26×60 box, spectral box 14×42; |F| ≤ 1e-12, constraint residuals 1e-11 to 1e-13):

| D | μ | Δ (RT form.) | Δ (Ecker et al.) | λ* = 2πs*/K (RT form.) | λ = 1/γ (Ecker et al.) | γ (RT form.) |
|---|---|---|---|---|---|---|
| 4.0 | 0.1683070786 | 3.44545239 | 3.4454527 | 2.674078 | 2.674078 | 0.373961 |
| 4.5 | 0.1629528645 | 3.34113737 | 3.3411468 | 2.509168 | 2.509164 | 0.398539 |
| 5.0 | 0.1579013472 | 3.22170193 | 3.2217611 | 2.420564 | — (no data in 4.79–5.489) | 0.413127 |
| 5.5 | 0.1536367785 | 3.10968255 | 3.1101961 | 2.364431 | 2.364224 | 0.422935 |

`compara_ecker.py` prints the spline of their data at every D. Their γ list has no points between D = 4.79 and
5.489, so its "lambda_E" at D = 5 is an interpolation across that gap, not data.

The value Δ = 3.22170194 at D = 5 that we sent to Ecker et al. by e-mail came from a 32×64 box (not included
here). The 26×60 box included here gives 3.22170193: the difference, 1e-8, is within the truncation error.

## 2. The same from scratch, starting from RT's D = 4 reference (≈ 20–30 min)

```bash
python continua_n.py --caixa 26 60 --espectral 14 42 --ns 2,2.5,3,3.5 \
    --saida continuation_26x60.json --fundos my_fundos_26x60.npz
python compara_ecker.py continuation_26x60.json ext
```

This runs Newton at D = 4 (n = 2) from RT's reference (`ref/dados/RefA.dat`, from `baixa_refA.sh`) and then
continues in n. It reproduces the table of step 1, up to ~1e-9.

## 3. Truncation check with the 20×48 backgrounds (< 1 min)

```bash
python verifica_fundos.py fundos/fundos_20x48_D4_D5_D5.5.npz 20 48 12 36 --saida check_20x48.json
```

Δ = 3.44545493, 3.22170630 and 3.10968969 at D = 4, 5 and 5.5. Between the 20×48 and 26×60 boxes, Δ changes by
≤ 7e-6 and s* by ≤ 1e-7. At D = 5 and 5.5, the difference to the Δ of Ecker et al. (6e-5 and 5e-4) is much
larger than that.

## 4. pcc at D = 5 with the matching used for D < 4.8 (≈ 70 min with 3 threads)

Build with the OpenMP fix. Without it, `cc_openmp` dereferences `config == nullptr` in
`ShootingSolver::integrateToMatchPoint` in the parallel Jacobian and segfaults. The second patch only prints Δ
around each Newton step.

```bash
cd ext/pcc
git apply ../../pcc/patches/openmp_config_nullptr.patch
git apply ../../pcc/patches/optional_print_delta.patch
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DENABLE_OPENMP=ON -DENABLE_SERIAL=ON -DENABLE_MPI=OFF -DENABLE_HYBRID=OFF .. && make -j3
cd ../../../pcc/newton_D5_1step
python ../gera_configs.py 1024 4500 5.0 --match antes --max-iter 1 --precision 1e-11
OMP_NUM_THREADS=3 ../../ext/pcc/build/cc_openmp -s -i D5.0_antes_N1024_X4500.json > my_newton_1step.log 2>&1
grep "Delta" my_newton_1step.log
```

Expected (see `newton_1step.log`):

```
Delta before step 1: 3.22176106504378
Delta after step 1: 3.221702053970312  (fac = 1)
```

- The input is the D = 5 solution of Ecker et al. from `data_Fortran.json` (Δ = 3.22176107), with the matching
  points used below D = 4.8 (XLeft/XMid/XRight = 0.001/0.1/0.999).
- One Newton step moves Δ to 3.22170205. That is 1.1e-7 from our 3.22170193, against 5.9e-5 for the stored
  solution.
- The program then reports that Newton did not converge in 1 iteration (`MaxIterNewton = 1`) and exits with
  status 1; that is expected.
- `pcc/newton_D5_8steps/newton_8steps.log` continues the same run for 8 steps (input:
  `python ../gera_configs.py 1024 4500 5.0 --match antes`, i.e. `MaxIterNewton = 8`, `PrecisionNewton = 1e-12`).
  The mismatch goes 6.35e-7 → 4.49e-9 → 1.31e-10 → 2.27e-12 and then stays at the noise level (~1e-12, at
  `PrecisionNewton`).

## Use of AI assistants

The scripts were developed with AI assistance (Claude, through Claude Code), which wrote most of the code under
the author's direction; the author is responsible for the content.

## Credits and licences

- Code in this repository: MIT licence ([`LICENSE`](LICENSE)).
- `RefA.dat` is an ancillary file of Reiterer & Trubowitz, arXiv:1203.3766 ("Choptuik's critical spacetime exists",
  Comm. Math. Phys. 368 (2019)). It is not redistributed here: `baixa_refA.sh` downloads it from arXiv and checks
  its sha256.
- The data of Ecker et al. (`CriticalSpacetimeCrystal`) are not redistributed here. `compara_ecker.py` reads them
  from the clone at commit `f002d0a`, and `pcc/gera_configs.py` generates the pcc inputs from them.
- The patches in `pcc/patches/` modify `parallel-critical-collapse` (MIT licence, Copyright (c) 2025 Tobias
  Jechtl).
