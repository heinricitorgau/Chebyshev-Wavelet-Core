# CLAUDE.md

給 Claude Code 的專案指引。人類讀者請看 [README.md](README.md)（英文）或 [README.zh-TW.md](README.zh-TW.md)（繁體中文）。

**文件分工**：README 只放精簡首頁（數學為主角、金融為案例研究，各結果附一張圖）。完整內容在 `docs/`：`MATH.md`（理論、驗證、與論文差異、論文範例、限制、效能）、`APPLICATIONS.md`（金融案例研究的所有章節）、`USAGE.md`（需求、安裝、API、架構、專案結構、示範腳本）。每份都有 `.zh-TW.md` 雙胞胎。修改結果數字時，先改 `docs/` 中的對應章節，若該數字也出現在 README 的「結果一覽」，兩處一起改。

## 這個專案是什麼

以 MATLAB 實作第二類 Chebyshev 小波的積分運算矩陣（OMI）與乘積運算矩陣（POM），依據 Nigam & Alam (2026), *Tamkang J. Math.* 57(3), 171–193，並在其上建構一條完整的金融時間序列研究管線：去噪 → 因果特徵 → 單一序列回測 → 橫斷面回測 → 真實外匯資料 → 利差。

**主體是研究專案，不是實盤交易系統。** MATLAB 路徑負責建構與驗證訊號；`chebyshev_wavelet_py/` 與 `run_sandbox.py` 是獨立的 Python 模擬交易決策路徑，僅連接 IB Paper Trading，且沙盒拒絕在 `paper_only` 關閉或 `submit_orders` 開啟時執行。模擬交易基礎設施的存在不代表訊號已可交易：目前在真實 G10 外匯上的結論是「未找到可交易訊號」，且該結論已寫入文件。不要為了讓數字好看而調參——本專案的價值在於嚴謹的驗證流程，不在於績效。

## 目錄結構

```
core/       build_chebyshev_matrices.m  論文核心數學（OMI / POM）
            project_root.m              取得套件根目錄（見「路徑規則」）
pipeline/   wavelet_denoise_series.m    去噪與趨勢特徵（批次、非因果）
            wavelet_features.m          因果特徵萃取（供建模使用）
            wavelet_risk_filter.m       風險／波動度濾網（曝險控制）
backtest/   walkforward_backtest.m      單一序列預測與 walk-forward 回測
            cross_sectional_backtest.m  橫斷面多空回測
            cost_sensitivity.m          交易成本敏感度
            parameter_sensitivity.m     參數敏感度
            subperiod_stability.m       子期間穩定性
            universe_resampling.m       標的池重抽樣
dataio/     load_fx_data.m              ECB 外匯日資料（Frankfurter API）
            load_fx_carry.m             G10 短期利率（FRED）
            load_etf_data.m             31 檔國家／產業 ETF（Yahoo）
demos/      demo_omi_pom.m              十二節示範，產生 README 與 docs 所有圖檔
verify/     verify_lean_agreement.m     抄自 Lean 的閉式 vs MATLAB 實作（不執行 Lean）
            run_ci_checks.m             CI 執行的 MATLAB 檢查（checkcode、Eq.(4.9)、Lean 公式比對）
lean/       MyMathLib/Wavelet/*.lean   Lean 4 證明；AxiomCheck.lean 檢查 sorry 與公理（cd lean && lake build）
docs/       MATH.md, APPLICATIONS.md, USAGE.md（及 .zh-TW.md）  完整文件
            PAPER_OUTLINE.md, PAPER_DRAFT.md  方法論論文大綱與草稿
figures/    README 與 docs 使用的 PNG（由示範腳本產生，勿手動編輯）
data/       抓取的資料快取（已 gitignore，不進版控）
setup_paths.m                           一次加入所有子目錄至搜尋路徑

chebyshev_wavelet_py/                   Python 模擬交易路徑
            chebyshev_core.py, operators.py        數值核心
            signal_generator.py, extended_signals.py  因果訊號
            price_quality.py            價格品質與股息調整防護
            risk_manager.py             部位與回撤限制
            execution_guard.py          下單前成本閘門
            live_orchestrator.py        決策流程編排
            ib_adapter.py               IB Paper Trading 介面（選用相依 ib_async）
            config_loader.py, data_store.py  設定與決策紀錄
run_sandbox.py                          模擬交易決策沙盒（IB 或合成資料）
config.json                             Python 路徑設定
tests/      test_extended_modules.py    Python 測試（pytest）
```

## 執行方式

```matlab
cd path/to/chebyshev_wavelet_core
setup_paths          % 必要：加入所有子目錄
demo_omi_pom         % 完整示範（約數分鐘）
```

示範腳本會自行加入路徑，故 `demo_omi_pom` 也可在未執行 `setup_paths` 時直接呼叫。

Python 路徑：

```bash
python -m pytest -q
python run_sandbox.py --cycles 30
```

`--source ib` 需要 `ib_async`。不要重新改回已停止維護的 `ib_insync`；兩者的 `eventkit`／`aeventkit` 使用相同模組名稱，不宜裝在同一環境。

## 硬性慣例（違反會破壞既有性質）

**不得引入任何工具箱相依。** README 與 `docs/USAGE.md` 明確承諾「必要工具箱：無」（CI 會以 grep 強制檢查）。`corr`、`tiedrank`、`zscore`、`prctile`、`fitlm`、`glmfit` 等皆屬 Statistics Toolbox，禁止使用——本專案已自行實作 `local_tiedrank`、`local_corr`、ridge 閉式解與 IRLS logistic。新增程式後請執行：

```bash
grep -nE '\b(corr|tiedrank|fitlm|fitclinear|glmfit|nanmean|zscore|prctile|quantile|ttest)\s*\(' **/*.m
```

**註解用繁體中文，圖表文字用英文。** MATLAB 預設字型不含 CJK，中文標籤在 `exportgraphics` 匯出的 PNG 中會變成方框，且其他平台未必安裝中文字型。

**中英文件必須同步。** `README.md` 與 `README.zh-TW.md`，以及 `docs/` 下每份文件與其 `.zh-TW.md` 版本，內容必須一致，含目錄、專案結構、章節表與所有數據表。修改其一必須同步另一份。

**所有圖檔必須可由示範腳本重現。** `docs/USAGE.md` 寫著「設 `EXPORT_PNG = true` 重跑即可重新產生圖檔」。若新增圖表，其產生程式必須放進 `demos/demo_omi_pom.m`，不可用一次性腳本產生後提交——那會使文件敘述變成假的。

**路徑規則：一律使用 `project_root()`，不得相對於 `pwd`。** 資料快取與圖檔位置必須與目前工作目錄無關，否則從不同目錄執行會找不到快取或把檔案寫錯地方。

## 方法論規則（本專案最重要的部分）

這些規則都是在開發過程中因為實際踩到問題而建立的，違反會導致錯誤結論。

**因果性優先。** 特徵在時刻 `t` 只能使用 `t` 及之前的資料。`wavelet_features` 提供 `'Verify', true` 會擾動未來資料並檢查過去特徵是否改變（必須為 0，否則直接報錯）。實測前視偏誤可在毫無訊號的資料上虛增最多 7.5 個百分點的樣本外準確率。

**任何績效宣稱都必須先過虛無假設檢定。** 回測模組皆內建 `'NullRuns'`。沒有 p 值的 Sharpe 沒有意義。

**虛無檢定本身的校準必須驗證，不能假設。** 開發中發現原本以內部驗證選擇 λ 會使 `P(p<0.05)` 由 0.05 膨脹至 0.10~0.125——校準不良的顯著性檢定比沒有檢定更危險。改用固定 λ 後回到名目水準。新增或修改虛無檢定機制時，必須在「無訊號」的合成資料上重跑校準（40~50 次重複），確認 p 值接近均勻分布。

**p 值顯著不等於有獲利。** 當交易成本夠高時，整個虛無分布會被壓成負值；此時觀測值「贏過多數虛無樣本」只代表「賠得比隨機少」。本專案已兩次踩到此陷阱（皆已記錄於 `docs/APPLICATIONS.md`）。判定訊號時要求 IC 與 Sharpe 的 p 值**同時**顯著。

**橫斷面模組的 IC p 值左尾偏厚。** 實測 `P(p<0.05)` 約 0.10（名目兩倍，約 2 個標準誤）。三輪調查未找到可修正的機制，故文件建議 IC 的 p 值採用 0.01 門檻。不要把 0.05 附近的結果當成結論。

**在有漂移的價格序列上，準確率與 Sharpe 都會獎勵單純做多。** 對照基準不是 0.5，而是 `res.baseline` 同時回報的多數類與買進持有績效。

**低績效可能來自實作方式而非訊號無效——必須分離兩者。** ETF 面板上小波訊號的每日周轉達 1.989，5 bps 下年化成本約 25%，使 Sharpe 為 −0.63；改為每月再平衡後成本降至 1.9%、Sharpe 轉正，而 IC 完全不變（+0.0319）。看到高周轉伴隨負績效時，請先用 `'RebalanceEvery'` 掃描頻率，再判斷訊號是否無效。

**橫斷面資料必須先處理配息／利差。** 標的間的配息率差異會直接成為排序中的假訊號：ETF 標的池的隱含配息率跨越 1.08%~4.25%（價差 3.2 個百分點），外匯的利差跨越 −1.74%~+1.97%。ETF 用股息調整價格、外匯用 `'ReturnType','total'`。

**降險策略必須以「等波動度」比較。** 任何降低曝險的機制都會同時降低回撤與報酬，單看 maxDD 變小毫無意義——把曝險砍半就能達成。正確作法是先將對照組（如買進持有）縮放至與策略相同的已實現波動，再比較 Sharpe 與 maxDD。

**用代理變數計算相關性前，先確認代理沒有被截斷破壞。** 曾以 `1/曝險` 當作波動估計的代理，但曝險被 cap 在 1，使低波動期的資訊全被壓平，得出「小波 0.578 vs EWMA 0.029」的假象；直接比對原始 sigma 後為 0.632 vs 0.670（EWMA 反而較佳）。任何經過截斷、平滑或上下限處理的量都不適合當代理。

**掃描參數後挑最佳值，必須以比較次數修正 p 值。** 曾在 12 個組合（3 特徵集 × 4 再平衡頻率）中選出 Sharpe +0.22、p=0.020；Bonferroni 調整後為約 0.24，不顯著。單一數字看似顯著不代表選擇過程無偏。

**雙軌開發必須有橋接檢驗，不能假設兩軌談的是同一個對象。** Lean 形式化若採用與 MATLAB 不同的 cell 分割或正規化，證得再嚴謹也對這份程式碼毫無保證——本專案初版即如此（Lean 用 `[n/2^k,(n+1)/2^k)` 與自由 scale，MATLAB 用 `[(n-1)/2^(k-1), n/2^(k-1))` 與 `2^(k/2)√(2/π)`）。約定對齊後，須以 `verify/verify_lean_agreement.m` 把 Lean 已證定理的**閉式結果**與 MATLAB 實際建構的矩陣逐項比對。新增任何形式化定理後都應在該腳本補上對應比對。

**效能數字不可在 CPU 競爭下量測。** 本機實測同一運算在不同 MATLAB 行程間可差 6 倍。發布基準前須在機器閒置時量測，並註明量測條件。

**虛無構造建議用 `'shift'`，不要用 `'block'`。** 三者於 200~250 次無訊號重複的 KS 均勻性檢定：`'block'`（現行預設）KS p = 0.002~0.011，明顯不均勻；`'blockperm'`（區塊排列，不放回）accuracy 0.109、Sharpe 0.034，大幅改善但 Sharpe 仍未達標；`'shift'` 0.106~0.361，兩項皆乾淨。機制已定位：自助法取後放回會改變經驗報酬分布（實測平均值偏移 −1.4e-2、標準差 −8.5e-3），排列則恆為 0。殘留偏離的來源**已測過兩個假設、兩個都被否證**：區塊長度（`'block'` 在 5~126 皆滿強度不均勻）與接點數量（`'blockperm'` 掃 5~504，接點由 399 降到 3，KS 僅由 0.125 降到 0.095，且始終達不到 `'shift'` 的 0.085）。殘留偏離**只出現在 Sharpe**，accuracy 在所有 `'blockperm'` 組態下都均勻（KS p = 0.095~0.185），故問題在已實現報酬路徑的尺度而非預測的排序。判定它是真實而非雜訊的依據：六個區塊長度**全部**落在 KS p ≤ 0.052，而 `'shift'` 為 0.106；若真的校準良好，六個獨立組態不該全部指向同一邊。此事目前無解，文件與論文都應照此揭露。預設維持 `'block'` 僅為相容既有已發布結果。

順帶一個可重複使用的觀察：`'blockperm'` 在 BlockLen=504（n=2000，僅 4 個區塊）時虛無 Sharpe 的相異值恰為 **24 = 4!**，多樣性完全塌陷如預期，但校準並未因此變差（KS 0.095、虛無 sd 0.416 對上其他組態的 ~0.44）。設計此類掃描時應同時記錄虛無統計量的相異值個數，才能分辨「多樣性不足」與「構造有偏」兩種失效。

**虛無檢定的校準要看整個 p 分布，不能只看 `P(p<0.05)`。** 校準研究以 250 次重複 × 200 虛無樣本重跑後，三個對照臂的 `P(p<0.05)` 都落在名目值 ±2 SE 內（SE = 0.014），但 KS 均勻性檢定顯示預設的 `NullMode='block'` 並不均勻（KS p = 0.007~0.011），`'shift'` 才乾淨（0.215~0.444）。偏離方向是單調右移：最低十分位只有 0.052~0.088（期望 0.100），中位數 p ≈ 0.59，即觀測值大約落在自身虛無分布的第 40 百分位——檢定偏保守、會少報而非多報。40 次重複時 KS 完全沒有偵測力，這個缺陷看不出來。推測機制（未驗證）：區塊自助法為取後放回，每條虛無路徑有各自的已實現變異，Sharpe 的分母分布因此變寬；循環位移只改相位，完整保留報酬分布與自我相關。**注意這與橫斷面 IC 左尾偏厚是相反方向的兩個獨立缺陷，勿混為一談。** 目前刻意不改預設值：`docs/APPLICATIONS.md` 所有已發布結果都是在 `block` 下產生的，靜默翻轉會破壞其可重現性。

## 驗證方式

CI（`.github/workflows/ci.yml`）在 MATLAB R2021a 與最新版上執行 `verify/run_ci_checks.m`（checkcode 全檔、Eq.(4.9) 誤差 0、`verify_lean_agreement` 全數相符），並以 grep 強制「無工具箱相依」；Python 則在 3.10（無 `ib_async`，IB 測試跳過）與 3.12（含 `ib_async`）跑 pytest。本機可直接呼叫 `run_ci_checks` 重現 CI 的 MATLAB 部分。Lean 證明由獨立的 `lean` job 以 `lake build --wfail` 檢查。

```matlab
% 全部檔案的靜態檢查（應全部 clean）
for f = ["core/build_chebyshev_matrices.m", "core/project_root.m", ...
         "pipeline/wavelet_denoise_series.m", "pipeline/wavelet_features.m", ...
         "backtest/walkforward_backtest.m", "backtest/cross_sectional_backtest.m", ...
         "dataio/load_fx_data.m", "dataio/load_fx_carry.m", ...
         "demos/demo_omi_pom.m", "verify/verify_lean_agreement.m", "setup_paths.m"]
    r = checkcode(f);
    fprintf('%-45s %d issues\n', f, numel(r));
end

% 核心數學：應與論文 Eq.(4.9) 逐項相同（誤差 0）
[~,~,info] = build_chebyshev_matrices(3, 4, false, [], 'Verify', true);
disp(info.verify)

% 因果性：leakTest 必須為 0
[~,~,~,d] = wavelet_features(S, T, 'Verify', true);

% 雙軌一致性：抄自 Lean 的閉式 vs MATLAB 實作，不執行 Lean（應回報「全數相符」）
verify_lean_agreement
```

## 已知結果（勿重複驗證）

- **核心數學正確**：與論文 Eq.(4.9) 逐項誤差 0；論文的通式 Eqs.(4.11)/(4.12) 有排版錯誤，本實作採與 Eq.(4.9) 一致的版本（已記錄於 `docs/MATH.md`）。
- **偵測力上限**：單一序列在 n=2500 下需 AR(1) φ ≈ 0.20 才偵測得到，真實股票僅 0.00~0.05。瓶頸是標的廣度，非參數。
- **真實 G10 外匯**：純即期與總報酬皆未找到可交易訊號。加入 carry 為特徵後，小波特徵反而使 Sharpe 由 +0.27 降至 −0.18（周轉上升 123 倍）。純 carry 策略 Sharpe 0.27、最大回撤 30.4%、復原耗時 4 年，不符合穩定投資的標準。
- **31 檔國家／產業 ETF**：廣度由 9 提高至 31 後，小波的橫斷面 IC 由 +0.0051（p=0.144）提升至 +0.0319（p=0.005），訊號在統計上確實存在。但子期間拆解顯示 2001–2013 為 +0.43、2014–2026 為 −0.60（動能+小波，每月再平衡），屬於「曾經有效後失效」而非穩定策略；且等權買進持有為 +0.56，優於任何策略組合。橫斷面動能於 2009 年後衰減在文獻上有記載。

## 操作上的坑

- **MATLAB 的 `webread` 無法連上 FRED**（連線被重設；加 User-Agent 後變逾時），但 curl 正常。`load_fx_carry` 已內建 curl 後備路徑。
- **背景研究執行期間不要修改被測的 `.m` 檔**。MATLAB 會在函數被呼叫時檢查時間戳並重新載入，導致後段重複使用到新版本，整個研究混到兩個版本。本專案已因此重跑過兩次。
- **平行分片一律加 `-singleCompThread`。** 本專案的矩陣很小（2000×18 的 ridge），BLAS 多緒毫無好處只有同步成本。實測單次重複：多緒 43.5 秒、單緒 **21.4 秒**——單緒快一倍。更嚴重的是並行時：5 個多緒行程（5×10 = 50 條緒搶 10 核）的**聚合吞吐反而比單一行程還差 2.2 倍**（0.0125 vs 0.0278 rep/s），整批作業從 20 分鐘膨脹到 5.6 小時。這與上面「效能數字不可在 CPU 競爭下量測」是不同的坑：那條講量測失真，這條講實際執行變慢。
- **MATLAB 授權有並行實例上限（本機為 10）。** 超出時第 11 個實例以 `error 5001`（Unable to communicate with required MathWorks services）失敗，訊息完全看不出是授權問題。跑分片時請留 1~2 個名額給臨時的 `checkcode` 等指令。
- **長時間背景腳本必須逐次存檢查點，不能只在跑完才 `save`。** 曾因行程被外部終止（exit code `0x40010004` = `DBG_TERMINATE_PROCESS`）而損失 27 分鐘的全部運算。`calib_worker.m` 的三層防護可作範本：(1) 每次重複後存檔，先寫 `.tmp.mat` 再 `movefile` 改名，避免存到一半被砍留下毀損檔；(2) 啟動時載入既有檔案並跳過已完成的重複，種子與重複編號綁定使續跑結果與一次跑完完全相同；(3) `try/catch` 印出堆疊、保存部分結果、`exit(1)` 結束。另寫一個每次覆寫的純文字進度檔——`-batch` 的 stdout 重導至檔案時是**區塊緩衝**的，外部無法即時得知進度，曾因此誤判行程卡住。
- **不要用 bash heredoc 傳含 LaTeX 反斜線的內容**（`\text`、`\approx` 會被 shell 解讀成控制字元）。改用 Write/Edit 工具。
- **重跑示範腳本會覆寫所有 PNG，但多數只有 metadata 變動**（檔案大小完全相同）。提交前應剔除這類無意義的二進位變動，只提交實際改變的圖檔。
