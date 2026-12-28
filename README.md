<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg"><img src="assets/banner.svg" alt="Chebyshev-Wavelet-Core" width="100%"></picture>
</p>

# Chebyshev-Wavelet-Core

**English** · [繁體中文](README.zh-TW.md)

> MATLAB implementation of the **Operational Matrix of Integration (OMI)** and **Product Operation Matrix (POM)** for second-kind Chebyshev wavelets — generalised from the paper's single hand-computed case to arbitrary resolution and order, verified to zero error, and cross-checked against formal proofs.

[![CI](https://github.com/heinricitorgau/Chebyshev-Wavelet-Core/actions/workflows/ci.yml/badge.svg)](https://github.com/heinricitorgau/Chebyshev-Wavelet-Core/actions/workflows/ci.yml)
![MATLAB](https://img.shields.io/badge/MATLAB-R2021a%2B-orange)
![Toolboxes](https://img.shields.io/badge/toolboxes-none%20required-brightgreen)
![GPU](https://img.shields.io/badge/GPU-gpuArray%20optional-76b900)
![License](https://img.shields.io/badge/License-MIT-blue)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24285430.svg)](https://doi.org/10.5281/zenodo.24285430)
[![Paper](https://img.shields.io/badge/DOI-10.5556%2Fj.tkjm.57.2026.5958-orange)](https://doi.org/10.5556/j.tkjm.57.2026.5958)

Based on

> H. K. Nigam and M. M. Alam, *Convergence analysis of an efficient Chebyshev wavelet and its applications to differential equations via operational matrices of integration*, **Tamkang Journal of Mathematics** 57(3), 171–193 (2026). [doi:10.5556/j.tkjm.57.2026.5958](https://doi.org/10.5556/j.tkjm.57.2026.5958)

The paper writes out its operational matrix for one case by hand: a $16\times16$ matrix for
resolution $k=3$ and order $M=4$. This repository derives the matrices from first principles for
**any** $k$ and $M$, reproduces the paper's matrix exactly, solves its worked examples, and then
takes the basis somewhere the paper does not go — real financial data — to test whether it finds
anything there.

---

## Results at a glance

### 1. The paper's matrix is reproduced exactly — and its general formula corrected

The OMI built for $k=3,\ M=4$ matches the paper's Eq. (4.9) **element by element with zero error**,
with orthonormality and integration exactness at machine precision ($\sim10^{-16}$). Along the way
the derivation showed that the paper's *general* formulas, Eqs. (4.11)/(4.12), are inconsistent
with its own explicit matrix; the implementation follows the version that matches Eq. (4.9)
([details](docs/MATH.md#deviations-from-the-original-paper)).

<p align="center"><img src="figures/fig_structure.png" alt="Block upper-triangular OMI and block-diagonal POM sparsity patterns" width="80%"></p>

### 2. It converges at the theoretical rate

Approximating $f(t)=e^{t}\sin(4t)$ with $M=4$, the $L^2$ error falls from $7.9\times10^{-2}$ to
$4.6\times10^{-9}$ as $k$ goes from 1 to 7 — a measured order of **4.00** per refinement, exactly the
theoretical $2^{M}$.

<p align="center"><img src="figures/fig_convergence.png" alt="L2 error against basis size on a log-log scale, matching the theoretical slope" width="62%"></p>

### 3. It solves the paper's differential equations

For the paper's Example 1, $y'+2y=t$, the computed coefficient $c_{1,0}=0.003866313244751$ matches
the printed value `0.00386631324475085`. With the product matrix handling a variable coefficient,
$y'+t\,y=t$ is solved to **$5.2\times10^{-16}$ — machine precision** — at $k=7,\ M=6$.

<p align="center"><img src="figures/fig_varcoef.png" alt="Wavelet solution of y' + t y = t against the exact solution, with error at machine precision" width="80%"></p>

### 4. Its key formulas are proved in Lean 4

The Lean sources are in [`lean/`](lean/), with the Lean toolchain and Mathlib commit pinned. Each
statement below is proved, with no `sorry` and no axioms beyond Lean's standard three:

| Statement | Lean theorem |
| --- | --- |
| OMI whole-cell block `Nblk` | [`integral_chebyshevU_neg_one_one`](lean/MyMathLib/Wavelet/Integration.lean#L77), [`nblk_coeff`](lean/MyMathLib/Wavelet/Integration.lean#L146) |
| OMI partial-cell block `Mblk`, before truncation | [`integral_wavelet_partial`](lean/MyMathLib/Wavelet/Integration.lean#L237) |
| Chebyshev-$U$ linearisation behind the POM | [`U_mul_U`](lean/MyMathLib/Wavelet/Product.lean#L210) |
| Chebyshev-$U$ orthogonality on $[-1,1]$ | [`chebyshevU_orthogonality`](lean/MyMathLib/Wavelet/Orthogonality.lean#L82) |
| Wavelet orthonormality, within and across cells | [`withinCellOrthonormal`](lean/MyMathLib/Wavelet/Orthogonality.lean#L143), [`wavelet_orthog_of_cell_ne`](lean/MyMathLib/Wavelet/Orthogonality.lean#L60) |
| POM symmetry | [`pomEntry_symm`](lean/MyMathLib/Wavelet/Product.lean#L47) |
| POM projection characterisation | [`pom_projection`](lean/MyMathLib/Wavelet/Product.lean#L157) |

To check the proofs yourself, install [elan](https://github.com/leanprover/elan), then:

```bash
cd lean
lake exe cache get    # prebuilt Mathlib, a large download
lake build            # also fails if a theorem above gains a sorry or a new axiom
```

**What this does not cover.** The proofs are about mathematical definitions written to match the
MATLAB conventions, not about the MATLAB program, which is not formally verified. The assembled
matrix equations, $\int_0^t\Psi = P\,\Psi$ (4.8) and its POM counterpart (4.16), are not stated or
proved in Lean; they are checked numerically.

[`verify/verify_lean_agreement.m`](verify/verify_lean_agreement.m) compares the matrices MATLAB
builds with these formulas, copied into MATLAB by hand. It does not run Lean, so it cannot detect a
copying error or a broken proof. CI runs that script and the Lean build as separate jobs.

### 5. Case study: applied to real markets, it finds no tradeable signal

The same basis drives a financial time-series pipeline — causal denoising, walk-forward and
cross-sectional backtests on 27 years of G10 FX and 31 country/sector ETFs. The result is
negative, and the value is in how carefully that was established:

- **Look-ahead bias, measured:** non-causal wavelet features inflate out-of-sample accuracy by up
  to **7.5 percentage points on a pure random walk**; the causal features stay at 0.50.
- **G10 FX:** mean rank IC −0.0003 (p = 0.51) — the observed value sits in the middle of its null
  distribution.
- **31 ETFs:** greater breadth made the signal statistically real (IC +0.0319, p = 0.005), but it
  worked from 2001–2013 (Sharpe +0.43) and failed after (−0.60), and **simply holding the basket
  (+0.56) beats every strategy**.
- **The null tests themselves are calibrated**, and where they are not, the miscalibration is
  measured and documented rather than hidden.

<p align="center"><img src="figures/fig_fx_real.png" alt="G10 FX: currencies, strategy equity against the passive basket, observed IC inside the null distribution, rolling IC" width="80%"></p>

The full study is in [docs/APPLICATIONS.md](docs/APPLICATIONS.md).

---

## Quick start

```matlab
cd path/to/chebyshev_wavelet_core
setup_paths

[P, ~, info] = build_chebyshev_matrices(3, 4, false, [], 'Verify', true);
disp(info.verify)          % paperEq49: 0  <- element-wise match with Eq.(4.9)

verify_lean_agreement      % matrices above vs formulas copied from Lean
demo_omi_pom               % every figure in this README, a few minutes
```

Requires MATLAB R2021a or later and **no toolboxes**; a GPU is optional. The Python paper-trading
path needs Python 3.10+ and NumPy:

```bash
pip install numpy pytest
python -m pytest -q
```

---

## Documentation

| | |
| --- | --- |
| [**The mathematics**](docs/MATH.md) | Wavelet definition, OMI and POM derivations, numerical verification, deviations from the paper, the paper's examples, limitations, GPU benchmarks |
| [**Case study: financial time series**](docs/APPLICATIONS.md) | Denoising, causal features, walk-forward and cross-sectional backtests, real FX and ETF data, risk filter — and why each result does or does not count |
| [**Installation and usage**](docs/USAGE.md) | Requirements, `build_chebyshev_matrices` API reference, system architecture, project layout, the demo script |
| [Paper outline](docs/PAPER_OUTLINE.md) · [draft](docs/PAPER_DRAFT.md) | A methodology paper drawn from this repository |
| [Contributing](CONTRIBUTING.md) | How to propose a change |

---

## Citation

If this module is useful for your research, please cite the original paper:

```bibtex
@article{Nigam2026Chebyshev,
  author  = {Nigam, Hare Krishna and Alam, Md Mahtab},
  title   = {Convergence analysis of an efficient {C}hebyshev wavelet and its
             applications to differential equations via operational matrices
             of integration},
  journal = {Tamkang Journal of Mathematics},
  volume  = {57},
  number  = {3},
  pages   = {171--193},
  year    = {2026},
  doi     = {10.5556/j.tkjm.57.2026.5958}
}
```

To cite this implementation as well, use GitHub's **Cite this repository** button, which reads
[`CITATION.cff`](CITATION.cff). Every release is archived on Zenodo under
[doi:10.5281/zenodo.24285430](https://doi.org/10.5281/zenodo.24285430), which always resolves to the latest version.

## License

This project is licensed under the [MIT License](LICENSE), Copyright (c) 2026 Kao, En-Tsai.
