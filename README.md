> **注意 / Note:** 本 repo 內建的 `data/` 與 `src/data/` 都是**合成測試資料**（見 [`data/README.md`](data/README.md)），僅供建置、測試與展示。下文數字（筆數、R² 等）描述的是原始真實資料版本。
>
> Windows 執行檔由 GitHub Actions 自動建置（Actions → build → artifact，或 Releases）。

# 玻璃材料設計工程師工作台 v3.0 (Glass Material Design Engineer Workbench) — 完整技術與操作說明書

**版本**：v3.0.0 (2026-10-18)  
**架構**：Rust + Zed GPUI (Direct3D 11 / Metal 硬體加速 GUI) + DuckDB 嵌入式分析引擎 + Python 預訓練三模型集成 (GBDT + Tanh MLP + Ridge)  
**專為**：Frank (洪立昕) 玻璃材料設計與專利 FTO 工程團隊打造

---

## 一、Windows 執行期 Log 錯誤診斷與源碼修復說明

針對您本地執行 `cargo run` 時出現的 4 項 Windows GPUI / DirectX 訊息與錯誤，我們在源碼中完成了底層根因修復：

| 原始 Log 錯誤 / 警告訊息 | 根本原因診斷 (Root Cause) | v3.0 源碼修復方案 (`src/main.rs`) |
| :--- | :--- | :--- |
| `ERROR : 此應用程式要求了某操作，該操作所依賴的 SDK 元件遺失了或不相符。 (0x887A002D)`<br>`WARN gpui_windows::directx_devices: Failed to get DXGI debug interface.` | `gpui_windows` 在 `dev` (debug) 模式下會嘗試向 Windows 請求 `DXGI_DEBUG_ALL` 介面，而一般工程筆電未安裝選用功能「Windows 圖形工具 (Graphics Tools)」，因此 Windows COM 回傳 `DXGI_ERROR_SDK_COMPONENT_MISSING (0x887A002D)` 並自動降級為一般 Direct3D 11.1 裝置（Intel Iris Xe Graphics）。 | 在 `main()` 預設配置 `tracing_subscriber::EnvFilter` (`info,gpui_windows::directx_devices=error,gpui::window::a11y=error`)，自動屏蔽非致命的 DXGI Debug SDK 探測噪音，同時保留可透過環境變數 `RUST_LOG=debug` 開啟完整追蹤的能力。 |
| `INFO gpui::window::a11y: a11y: focused element (FocusId(18v1)) has no accessibility node (it has no element id)` | 根節點 `div().track_focus(&self.root_focus)` 綁定了鍵盤焦點控制代碼，但未賦予 GPUI 元素 `.id(...)`，導致 Windows UI Automation (無障礙輔助技術) 無法建立對應的節點 ID。 | 在 `Render::render` 的根容器加上 `.id("workbench-root")`，使焦點元件具備合法的無障礙節點識別碼。 |
| `ERROR : window not found`<br>`ERROR : 不正確的視窗控制代碼 (0x80040102)` (`CLIPBRD_E_BAD_DATA` / OLE DragDrop)<br>`ERROR : 無效的視窗控制代碼。 (0x80070578)` (`ERROR_INVALID_WINDOW_HANDLE`) | 1. 舊版 `main()` 將 `cx.open_window(...)` 包在非同步 `cx.spawn(...)` 內，且未註冊 `cx.on_window_closed` 事件。<br>2. 當使用者點擊右上角關閉視窗後，Windows 銷毀了 `HWND`，但 GPUI 背景執行緒與 `run_job` 非同步任務仍在嘗試更新已銷毀的視窗控制代碼或註銷 OLE 剪貼簿。 | 1. 改為在 `Application::new().run` 主執行緒同步呼叫 `cx.open_window(...)` 並啟用 `cx.activate(true)`。<br>2. 註冊 `cx.on_window_closed(\|cx\| { if cx.windows().is_empty() { cx.quit(); } })`，當視窗關閉時立即乾淨終止應用程式迴圈。<br>3. 在 `Workbench::run_job` 回呼中加入 `if cx.windows().is_empty() { return; }` 雙重保護。 |

---

## 二、預測模型與「誠實」驗證 (Ensemble v3.1)

> **v3.1 修正（2026-11-03）**：舊版（v3.0）README 與 UI 顯示的 R²（E 0.94、Ts 0.94、CTE 0.95 等）來自隨機 5 折交叉驗證，並且部分數字寫死在程式裡。因為 2,173 筆資料只來自 58 篇專利，同一專利內的配方幾乎相同，隨機分折會讓訓練與驗證互相洩漏，**R² 被高估**。v3.1 改為**以專利分組的交叉驗證**，數字全部由訓練腳本寫入 `data/trained_models.json`，程式不再有寫死的準確度、手調修正與夾值。

訓練資料：`data/glasses.csv` 中 `in_model_training=true` 的 2,173 筆專利實施例（58 個來源，與舊 `glass_xgboost_dataset.csv` 逐列相同，重新訓練得到完全相同的模型）。訓練前：排除用差值回補的 81 筆、組成加總 < 95 mol% 的 40 筆，並將相同組成合併（中位數），剩下約 575 組不重複組成。模型使用 29 維特徵（20 項 mol% 氧化物 + 9 項結構特徵，與 `build_29_feature_vector` 完全一致）。

### 1. 特徵空間 (29 維)
- **20 項莫耳百分比氧化物**：`SiO2`, `Al2O3`, `B2O3`, `MgO`, `CaO`, `SrO`, `BaO`, `ZnO`, `Li2O`, `Na2O`, `K2O`, `P2O5`, `TiO2`, `ZrO2`, `SnO2`, `Fe2O3`, `Sb2O3`, `As2O3`, `La2O3`, `Y2O3`。
- **9 項結構特徵**：`RO_total`、`R2O_total`、`network_former_sum`、`RO/Al2O3`、`MgO/RO`、`CaO/RO`、`SrO+BaO`、`Al2O3/B2O3`、`excess_modifier = RO + R2O − Al2O3`。

### 2. 三模型集成與專利分組交叉驗證
每個性質由 GBDT、Tanh MLP（29→24→1）與 Ridge 組成；集成權重為各模型出折誤差的倒數權重（不再用網格搜尋最佳化報告指標）。完整表格由訓練腳本產生：[`training/TRAINING_REPORT.md`](training/TRAINING_REPORT.md)。

| 性質 | 單位 | n | 專利數 | **R²（專利分組）** | R²（隨機分折，僅供對照） | MAE | 90% 誤差 | 可作設計限制？ |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 應變點 `strain_point_C` | °C | 206 | 16 | **0.84** | 0.93 | 6.9 | 15.0 | ✅ |
| 退火點 `anneal_point_C` | °C | 92 | 1 | （單一專利，無法驗證） | — | 2.8 | 5.8 | ❌ 僅供參考 |
| 軟化點 `softening_point_C` | °C | 92 | 1 | （單一專利，無法驗證） | — | 3.1 | 5.4 | ❌ 僅供參考 |
| 楊氏模數 `youngs_modulus_GPa` | GPa | 119 | 14 | **0.28** | 0.84 | 2.9 | 5.6 | ❌ |
| 比模數 | GPa·cm³/g | 109 | 13 | **−0.33** | 0.65 | 1.1 | 2.2 | ❌（程式內改為 E/ρ 計算） |
| 熱膨脹係數 `cte_10e7_per_C` | ×10⁻⁷/°C | 337 | 22 | **0.76** | 0.99 | 4.5 | 16.2 | ✅（誤差帶偏寬） |
| 密度 `density_g_cm3` | g/cm³ | 355 | 20 | **0.57** | 0.96 | 0.04 | 0.07 | ✅（勉強） |
| 液相線溫度 `liquidus_temp_C` | °C | 163 | 8 | **−1.46** | 0.18 | 33.0 | 60.8 | ❌ 比平均值還差 |
| 液相線黏度 `liquidus_viscosity_log10_P` | log10(P) | 153 | 4 | **−0.05** | 0.41 | 0.22 | 0.46 | ❌ |
| 熔融溫度 `melting_temp_T200P_C` | °C | 55 | 3 | **−4.48** | 0.75 | 53.0 | 67.8 | ❌ |

判讀：
- 「R²（專利分組）」是模型對**沒看過的專利**的預測能力。低於 0.5 的性質，程式一律標示為弱模型（`reliability.weak_properties`），逆向設計與 `auto_tune` 不得以它為依據，也不得宣稱已改善。
- 預測值**不再被手調公式改寫或夾制**；超出訓練範圍、模型互相矛盾（例如退火點低於應變點）會寫在 `prediction.warnings`。
- `tg` 欄位只是 `strain_point_c` 的別名，**沒有 Tg 模型**；專利條款中的 `tg` / `tg_C` 在 FTO 掃描裡列為「無法評估」。
- 要改善楊氏模數、液相線等性質，需要更多不同專利與公司自家的實測熔片資料。

---

## 三、自動 FTO 專利侵權比對引擎 (44 篇四大廠專利庫)

軟體內建 `data/patents.json`（涵蓋 **C 廠 17 篇、N 廠 11 篇、A 廠 5 篇、AS 廠 4 篇、中國本土廠 CN-B/CN-R/CN-U 4 篇、S/L 廠 3 篇**，共 **44 篇**；啟動時同步寫入 DuckDB 的 `patents` / `claims` / `claim_*` 表），每次修改配方或點擊預測時，自動完成以下檢核：

1. **雙軌單位自動對齊 (`mol%` vs. `wt%`)**：自動依據每篇專利請求項的法定基準（例如 C 廠 US7851394B2 / US8640498B2 為 `mol%`，C 廠 LNXT US10077205B2 與 AS 廠為 `wt%`）進行精確化學計量換算後比對。
2. **複合代數限制式求值 (Relational Constraints)**：每條限制式的 `expr` 字串由內建的運算式解析器直接求值（支援 `+ - * /`、括號、氧化物名稱、`RO`、`R2O`），例如 `(MgO + CaO + SrO + BaO) / Al2O3`、`(Al2O3 / CaO) * (B2O3 / RO)`、`SiO2 * CaO / MgO`。新增專利不必改程式碼；**無法解析的限制式會列在 `unevaluated`，不再被靜默略過**。
3. **物理性質請求項規避判定 (Property Safe Harbors)**：只用**可靠的**性質模型（專利分組驗證 R² ≥ 0.5）判斷，且預測值必須超出界限**多於模型的典型誤差（90% 誤差帶）**才算規避；`tg` / `tg_C` 這類沒有模型的性質，以及不可靠的模型，列為「無法評估」。
4. **到期日判斷**：以資料中的 `expiry_date` 與今天比較（不再只看狀態文字）。到期日已過但狀態文字仍寫 Active 的專利，會標為 EXPIRED 並在 `notes` 要求專利人員確認。
5. **風險分級依距離**：`gap_to_claim_norm` 是「配方要移動多遠才會進入請求項範圍」（氧化物 1 單位 = 1 個百分點；比值 1 單位 = 界限的 5%）。小於 `NEAR_BOUNDARY_NORM`（0.5，工程預設值，非法律標準）者為 BORDERLINE；只差幾個百分點內不再算 CLEAR。
6. **範圍未解析 (`ScopeNotParsed`, SCOPE UNKNOWN)**：請求項沒有任何可評估的組成範圍時（例如匯入專利時沒解析到範圍），不再被判為 HIGH RISK，也**不會再由實施例自動推估範圍**；需由專利人員補入請求項。

> FTO 結果只是風險指標，不是法律意見；資料模型目前是「每篇專利一組請求項」，尚未拆到逐條 claim，也未模擬均等論。

---

## 四、軟體模組與操作指南 (7 大工程工作區)

啟動軟體後，頂部導覽列提供 7 個專業模組：

1. **1. Composition & FTO Designer（配方設計與即時預測工作區）**
   - **參考配方按鈕**：一鍵載入 `AF-REF-1`…`AF-REF-4`（無鹼 TFT 基板）、`LA-REF-1`（低鹼）、`LP-REF-1`/`LP-REF-2`（LTPS/OLED，含 FTO 白區設計）、`CG-REF-1`/`CG-REF-2`（強化蓋板）、`SL-REF-1`（鈉鈣）（整數近似配方；參考配方不存任何物性值，物性一律即時預測）。名稱為中性編號，不含公司、品牌或產線字樣；舊版名稱會在啟動時自動改名。
   - **雙軌輸入與鎖定**：支援 `mol%` 與 `wt%` 即時切換、單一氧化物微調 (`-0.5` / `+0.5`)、正規化至 100%，以及「Lock」鎖定特定氧化物以供逆向設計使用。
   - **右側即時儀表板**：同時呈現 **10 項 ML 預測物性**、**關鍵結構莫耳比**，以及 **44 篇專利 FTO 風險分級清單**（自動置頂顯示 `HIGH RISK` / `WATCH` / `BORDERLINE` 專利與安全規避條件）。
2. **2. Inverse Design（多目標逆向配方優化引擎）**
   - 設定目標楊氏模數 $E_{\min}$、應變點 $T_{\text{strain},\min}$、最大熱膨脹係數 $\text{CTE}_{\max}$、最大液相線溫度 $T_{L,\max}$ 與最大密度 $\rho_{\max}$。
   - 內建 **差分進化 / 隨機局部搜尋演算法 (4,500 次迭代)**，在嚴格遵守您鎖定的氧化物 (`locked oxides`) 前提下，同時懲罰任何落入有效專利範圍的配方，自動找出滿足物性且具備多重 FTO Safe Harbors 的最佳候選配方，並可一鍵套用至設計器。
3. **3. Batch Calculator（工業原料配料與熔解計算器）**
   - 內建 **16 種高純度工業原料**（SiO₂ 石英砂、Al₂O₃ 氧化鋁、Al(OH)₃ 氫氧化鋁、H₃BO₃ 硼酸、無水硼砂、MgO、MgCO₃ 菱鎂礦、CaCO₃ 石灰石、SrCO₃ 碳酸鍶、BaCO₃ 碳酸鋇、ZnO、SnO₂ 澄清劑、ZrO₂、Li₂CO₃、Na₂CO₃、K₂CO₃）。
   - 自動依據 H₃BO₃ 硼揮發補償係數 (`B2O3 Retention`) 計算每 100 kg 玻璃液所需的各原料精確投料重量 (kg)、氣體逸散損失 (`CO2` / `H2O` LOI %)，以及熔窯總收率。
4. **4. Embodied DB（專利實施例資料庫檢索）**
   - 啟動時（內容雜湊改變時）自動將 `data/glasses.csv`（**2,202 筆專利實施例**，唯讀）與 `data/patents.json`（**44 組請求項**）寫入 DuckDB `workbench.duckdb` 的統一資料表（見下方「資料庫統一」）。
   - 支援依專利號、廠商代號、氧化物組成與物性快速檢索，並可將目前設計的配方儲存至本地資料庫（只存手動輸入的實測值，預測值不寫入）。
5. **5. SQL / DuckDB（互動式 SQL 分析工作台）**
   - 直接對 `glasses`、`property_values`、`patents`、`claims` 及檢視表 `composition_properties`、`patent_ranges` 執行唯讀分析查詢（例如統計各廠 LTPS 玻璃的 $\text{RO}/\text{Al}_2\text{O}_3$ 分佈），並支援一鍵匯出查詢結果為 CSV。
6. **6. ETL Pipeline（專利 HTML/JSON 批次清洗管線）**
   - 支援指定本地專利資料夾，自動執行多執行緒清洗、單位標準化（自動修復 `kPoise` 黏度、`Mpsi` 模數、`×10⁻⁷/°C` CTE 歧義）並寫入 DuckDB。
7. **7. System Log（系統與模型運行日誌）**
   - 完整記錄每次模型推論、逆向設計收斂過程與資料庫匯出入狀態。

---

## 五、專案目錄結構與本地編譯 / 重新訓練指南

### 1. 壓縮包目錄結構 (`glass_engineering_workbench.zip`)
```text
glass_engineering_workbench/
├── Cargo.toml                          # Rust 專案配置 (gpui 0.2.2, duckdb 1.4, rayon, serde 等)
├── Cargo.lock                          # 鎖定依賴版本確保本地編譯一致
├── README.md                           # 專案快速說明書
├── src/
│   ├── main.rs                         # GPUI 桌面端主程式 (已修復 Windows DXGI/A11y/HWND 錯誤)
│   ├── db/
│   │   ├── mod.rs                      # DuckDB 連線、匯入、查詢、模型儲存
│   │   └── unified.rs                  # 統一玻璃 + 專利範圍資料庫 (schema 4、舊版遷移、檢視表)
│   ├── domain/
│   │   ├── mod.rs
│   │   ├── composition.rs              # 26 種成分雙軌換算 (mol% <-> wt%) 與商業預設配方
│   │   ├── vocab.rs                    # 性質名稱/單位的唯一詞彙表 (tg_C ≠ strain_point_C)
│   │   └── design.rs                   # 預訓練三模型集成推論引擎 + 44 篇專利 FTO 掃描 + 逆向設計
│   └── services/
│       ├── mod.rs
│       ├── batch.rs                    # 16 種工業原料配料與揮發補償計算
│       └── etl.rs                      # 專利表格 ETL 清洗服務
├── data/
│   ├── glasses.csv                     # ★ 唯一玻璃資料來源：2,202 筆專利實施例 (廠商代號、品質旗標、專利連結)
│   ├── patents.json                    # ★ 唯一專利範圍來源：44 組請求項 (schema 3.0.0，廠商代號)
│   ├── excluded_records.csv            # 原始萃取時剔除的 262 筆 (僅供稽核)
│   ├── trained_models.json             # 由 training/train_glass_models.py 產生的模型權重 (勿手改)
│   ├── public_patent_glass_examples.csv# 300 筆展示子集 (每列都連到 glasses.csv 的 fixture_id)
│   └── legacy/                         # 統一前的舊檔 (僅供 build_canonical_data.py 重建，程式不讀)
└── training/
    ├── build_canonical_data.py         # 由 data/legacy/ 重建 glasses.csv / patents.json / excluded_records.csv
    ├── train_glass_models.py           # 完整模型訓練腳本 (讀 data/glasses.csv，生成 trained_models.json 與 CV 報告)
    ├── train_xgboost_glass_models.py   # 原版 XGBoost 訓練與特徵重要度分析腳本
    └── cv_metrics_report.csv           # 10 項物理性質 5-Fold 交叉驗證詳細指標報告
```

### 2. 本地編譯與執行步驟 (Windows 10 / 11, macOS, Linux)
1. 解壓縮 `glass_engineering_workbench.zip` 至任意英文路徑資料夾。
2. 開啟終端機 (PowerShell 或 Command Prompt) 進入該目錄：
   ```powershell
   cd glass_engineering_workbench
   cargo run --release
   ```
   *(註：建議使用 `cargo run --release` 或 `cargo run`；由於我們已在 `main.rs` 預設配置好 `EnvFilter` 並修正視窗關閉生命週期，即使在 `cargo run` debug 模式下也不會再跳出 `0x887A002D`、`a11y` 或 `0x80070578` 視窗控制代碼錯誤。)*

### 3. 如何新增實驗數據並重新訓練模型
> **要把成分或專利範圍加在哪個檔、格式與規範：請先讀 [`docs/ADDING_DATA.md`](docs/ADDING_DATA.md)。**
> 重點：自己的配方用視窗或 `upsert_glass`；自己的專利把文字放進 `inbox\` 資料夾後用 `ingest_patent`；
> 隨程式發佈的內建資料改 `data/legacy/` 再跑 `training/build_canonical_data.py`（`data/glasses.csv`、`data/patents.json` 是產生檔，不要手改）。

若您未來在實驗室測得新的玻璃熔片數據，只需：
1. 在 App 中用 `upsert_glass` / 實驗紀錄寫入（只寫實測值），再用 App 內 `train_model`。若要納入**內建**模型，請把資料加進 `data/legacy/` 的來源檔，執行 `training/build_canonical_data.py` 重新產生 `data/glasses.csv`（`source_group` 欄是分組驗證依據；`in_model_training=true` 才會進內建模型），細節見 `docs/ADDING_DATA.md` §1.5。
2. 執行訓練管線（只需 numpy 與 pandas，約 2 分鐘）更新 `data/trained_models.json`、`training/cv_metrics_report.csv` 與 `training/TRAINING_REPORT.md`：
   ```powershell
   uv run --no-project --with numpy --with pandas python training/train_glass_models.py
   ```
   - 以專利（來源）分組交叉驗證，並同時列出隨機分折 R² 以顯示洩漏程度；來源少於 3 個的性質標為 `cv_valid=false`。
   - 相同組成先合併；用差值回補的列預設排除（`--include-restored` 可保留）。
3. 重新執行 `cargo build --release`，新的模型權重即會編進執行檔。程式啟動時若發現 `trained_models.json` 缺少任何一項必要性質會直接報錯，而不是用預設常數頂替。
4. `training/train_xgboost_glass_models.py` 是舊版獨立實驗腳本，不再是正式流程的一部分。

> App 內的 `train_model` 只用**專利報告值與實測值**訓練（`property_values.kind` 為 `reported` / `measured`；每個性質至少 30 筆，否則略過並沿用內建模型），並以來源專利分組做出折驗證。預測值（`kind='predicted'`）、遷移時無法確認來源的舊值（`legacy_unverified`）與合成示範資料一律不進訓練。

### 4. 資料庫統一（schema 4，2026-11）
- **玻璃**：`glasses`（每支玻璃一列，`origin` = patent_example / benchmark / lab / user_updated / ai_agent / patent_embodiment…，`patent_id` 連到專利）＋ `glass_components`（依原報告基準存放，不四捨五入）＋ `property_values`（`kind` = reported / measured / predicted / legacy_unverified）。
- **專利範圍**：`patents`（`origin` = builtin / ingested，含版本）＋ `claims` ＋ `claim_oxide_bounds` / `claim_relations` / `claim_property_bounds` ＋ `patent_events`。所有氧化物與性質界限都保留（舊固定表會丟掉 As₂O₃、Sb₂O₃、Fe₂O₃、La₂O₃、Y₂O₃、CeO₂、GeO₂、R2O_total 等）。
- **檢視表（不是複本）**：`composition_properties`（寬表、mol%）、`patent_ranges`（寬表、全部界限）、`v_glass_mol`、`v_glass_wt`、`v_glass_property_best`。
- **舊資料庫**第一次開啟時自動遷移；舊表改名為 `legacy_v3_*` 保留，不刪除（`synthetic_glass` 示範假資料除外）。遷移結果見 `status` → `database.migration_report`。
- 合成示範表只有設定 `GEW_SEED_DEMO=1` 才會建立。
