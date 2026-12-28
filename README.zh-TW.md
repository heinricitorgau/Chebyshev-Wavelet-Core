<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg"><img src="assets/banner.svg" alt="Chebyshev-Wavelet-Core" width="100%"></picture>
</p>

# Chebyshev-Wavelet-Core

[English](README.md) · **繁體中文**

> 第二類 Chebyshev 小波的**積分運算矩陣（OMI）**與**乘積運算矩陣（POM）**之 MATLAB 實作：由論文唯一一個手算案例推廣到任意解析度與階數，驗證誤差為零，並與形式化證明交叉比對。

[![CI](https://github.com/heinricitorgau/Chebyshev-Wavelet-Core/actions/workflows/ci.yml/badge.svg)](https://github.com/heinricitorgau/Chebyshev-Wavelet-Core/actions/workflows/ci.yml)
![MATLAB](https://img.shields.io/badge/MATLAB-R2021a%2B-orange)
![Toolboxes](https://img.shields.io/badge/toolboxes-none%20required-brightgreen)
![GPU](https://img.shields.io/badge/GPU-gpuArray%20optional-76b900)
![License](https://img.shields.io/badge/License-MIT-blue)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24285430.svg)](https://doi.org/10.5281/zenodo.24285430)
[![Paper](https://img.shields.io/badge/DOI-10.5556%2Fj.tkjm.57.2026.5958-orange)](https://doi.org/10.5556/j.tkjm.57.2026.5958)

依據的論文：

> H. K. Nigam and M. M. Alam, *Convergence analysis of an efficient Chebyshev wavelet and its applications to differential equations via operational matrices of integration*, **Tamkang Journal of Mathematics** 57(3), 171–193 (2026). [doi:10.5556/j.tkjm.57.2026.5958](https://doi.org/10.5556/j.tkjm.57.2026.5958)

論文只手寫出一個案例的運算矩陣：解析度 $k=3$、階數 $M=4$ 的 $16\times16$ 矩陣。本 repo 從第一原理推導出**任意** $k$ 與 $M$ 的矩陣，精確重現論文的矩陣、解出論文的範例，接著把這組基底帶到論文沒有去過的地方——真實的金融資料——檢驗它在那裡能不能找到任何東西。

---

## 結果一覽

### 1. 精確重現論文的矩陣，並修正其通式

$k=3,\ M=4$ 所建構的 OMI 與論文 Eq. (4.9) **逐項比對誤差為零**，正交歸一性與積分精確性皆達機器精度（$\sim10^{-16}$）。推導過程中也發現論文的**通式** Eqs. (4.11)/(4.12) 與它自己寫出的矩陣互相矛盾；本實作採用與 Eq. (4.9) 一致的版本（[詳細說明](docs/MATH.zh-TW.md#與原論文的差異說明)）。

<p align="center"><img src="figures/fig_structure.png" alt="OMI 的區塊上三角結構與 POM 的區塊對角結構" width="80%"></p>

### 2. 以理論速率收斂

以 $M=4$ 近似 $f(t)=e^{t}\sin(4t)$，$k$ 由 1 增加到 7 時，$L^2$ 誤差由 $7.9\times10^{-2}$ 降到 $4.6\times10^{-9}$，每次加細的實測收斂階數為 **4.00**，與理論的 $2^{M}$ 完全一致。

<p align="center"><img src="figures/fig_convergence.png" alt="L2 誤差對基底大小的對數圖，與理論斜率吻合" width="62%"></p>

### 3. 解出論文的微分方程

論文 Example 1 $y'+2y=t$ 算出的係數 $c_{1,0}=0.003866313244751$，與論文印出的 `0.00386631324475085` 相符。再用乘積矩陣處理變係數，$y'+t\,y=t$ 在 $k=7,\ M=6$ 下誤差為 **$5.2\times10^{-16}$，達到機器精度**。

<p align="center"><img src="figures/fig_varcoef.png" alt="y' + t y = t 的小波解與精確解，誤差達機器精度" width="80%"></p>

### 4. 關鍵公式已在 Lean 4 中證明

Lean 原始碼在 [`lean/`](lean/)，Lean 工具鏈與 Mathlib 的 commit 皆已固定。下表各項都已證明，沒有 `sorry`，也沒有使用 Lean 三個標準公理以外的公理：

| 敘述 | Lean 定理 |
| --- | --- |
| OMI 整格積分區塊 `Nblk` | [`integral_chebyshevU_neg_one_one`](lean/MyMathLib/Wavelet/Integration.lean#L77), [`nblk_coeff`](lean/MyMathLib/Wavelet/Integration.lean#L146) |
| OMI 格內部分積分區塊 `Mblk`（截斷前） | [`integral_wavelet_partial`](lean/MyMathLib/Wavelet/Integration.lean#L237) |
| POM 背後的 Chebyshev-$U$ 線性化公式 | [`U_mul_U`](lean/MyMathLib/Wavelet/Product.lean#L210) |
| $[-1,1]$ 上的 Chebyshev-$U$ 正交性 | [`chebyshevU_orthogonality`](lean/MyMathLib/Wavelet/Orthogonality.lean#L82) |
| 小波正交歸一性（同格與跨格） | [`withinCellOrthonormal`](lean/MyMathLib/Wavelet/Orthogonality.lean#L143), [`wavelet_orthog_of_cell_ne`](lean/MyMathLib/Wavelet/Orthogonality.lean#L60) |
| POM 對稱性 | [`pomEntry_symm`](lean/MyMathLib/Wavelet/Product.lean#L47) |
| POM 投影特徵化 | [`pom_projection`](lean/MyMathLib/Wavelet/Product.lean#L157) |

要自行檢查證明，請先安裝 [elan](https://github.com/leanprover/elan)，再執行：

```bash
cd lean
lake exe cache get    # 下載預先編譯的 Mathlib，檔案很大
lake build            # 上表定理若出現 sorry 或新的公理，也會編譯失敗
```

**未涵蓋的範圍。** 證明的對象是依 MATLAB 約定寫成的數學定義，不是 MATLAB 程式；MATLAB 程式本身沒有經過形式化驗證。組裝後的矩陣等式 $\int_0^t\Psi = P\,\Psi$（4.8）與 POM 的對應等式（4.16）沒有在 Lean 中敘述或證明，只做了數值檢查。

[`verify/verify_lean_agreement.m`](verify/verify_lean_agreement.m) 把 MATLAB 建構的矩陣與手動抄進 MATLAB 的上述公式比對。它不會執行 Lean，因此無法發現抄寫錯誤或證明失效。CI 以兩個獨立的 job 分別執行這支腳本與 Lean 編譯。

### 5. 案例研究：用在真實市場上，沒有找到可交易的訊號

同一組基底也驅動一條金融時間序列管線：因果去噪、walk-forward 與橫斷面回測，資料涵蓋 27 年的 G10 外匯與 31 檔國家／產業 ETF。結果是負面的，而價值在於這個結論是多麼嚴謹地建立起來的：

- **前視偏誤的實測**：非因果的小波特徵在**純隨機漫步上**能把樣本外準確率灌水多達 **7.5 個百分點**；因果特徵則維持在 0.50。
- **G10 外匯**：平均 rank IC −0.0003（p = 0.51），觀測值正好落在虛無分布的中間。
- **31 檔 ETF**：廣度提高後訊號在統計上變成真的（IC +0.0319，p = 0.005），但它在 2001–2013 年有效（Sharpe +0.43），之後失效（−0.60），而且**直接持有整籃 ETF（+0.56）勝過所有策略**。
- **虛無檢定本身經過校準**；校準不完美的地方，偏差都被量測並寫進文件，而不是藏起來。

<p align="center"><img src="figures/fig_fx_real.png" alt="G10 外匯：各幣別走勢、策略淨值對被動持有、觀測 IC 落在虛無分布內、滾動 IC" width="80%"></p>

完整研究在 [docs/APPLICATIONS.zh-TW.md](docs/APPLICATIONS.zh-TW.md)。

---

## 快速開始

```matlab
cd path/to/chebyshev_wavelet_core
setup_paths

[P, ~, info] = build_chebyshev_matrices(3, 4, false, [], 'Verify', true);
disp(info.verify)          % paperEq49: 0  <- 與 Eq.(4.9) 逐項相符

verify_lean_agreement      % 上面建構的矩陣 vs 抄自 Lean 的公式
demo_omi_pom               % 產生本 README 的所有圖，約數分鐘
```

需要 MATLAB R2021a 以上，**不需要任何工具箱**；GPU 為選配。Python 模擬交易路徑需要 Python 3.10+ 與 NumPy：

```bash
pip install numpy pytest
python -m pytest -q
```

---

## 文件

| | |
| --- | --- |
| [**數學**](docs/MATH.zh-TW.md) | 小波定義、OMI 與 POM 的推導、數值驗證、與論文的差異、論文範例、限制、GPU 效能基準 |
| [**案例研究：金融時間序列**](docs/APPLICATIONS.zh-TW.md) | 去噪、因果特徵、walk-forward 與橫斷面回測、真實外匯與 ETF 資料、風險濾網，以及每個結果為何算數或不算數 |
| [**安裝與使用**](docs/USAGE.zh-TW.md) | 系統需求、`build_chebyshev_matrices` API 參考、系統架構、專案結構、示範腳本 |
| [論文綱要](docs/PAPER_OUTLINE.md) · [草稿](docs/PAPER_DRAFT.md) | 由本 repo 整理的方法論論文 |
| [貢獻指南](CONTRIBUTING.md) | 如何提出修改 |

---

## 引用

如果本模組對你的研究有幫助，請引用原論文：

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

如果也要引用這份實作，請使用 GitHub 側欄的 **Cite this repository** 按鈕，它讀取的是 [`CITATION.cff`](CITATION.cff)。每個版本都會存檔到 Zenodo，[doi:10.5281/zenodo.24285430](https://doi.org/10.5281/zenodo.24285430) 永遠指向最新版。

## 授權

本專案採用 [MIT License](LICENSE)，Copyright (c) 2026 Kao, En-Tsai.
