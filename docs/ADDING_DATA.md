# 新增玻璃成分與專利範圍 / Adding compositions and patent scope

本文件說明：**要把資料加在哪個檔、格式與規範是什麼**。所有範例中的公司以代號表示（見 §0），
玻璃名稱一律使用中性編號，不含公司、品牌、產品或產線字樣。

> 一句話版本：
> * 自己的新配方 → 視窗輸入後按「儲存至資料庫」，或用 `upsert_glass`（寫入資料庫，可撤銷）。
> * 自己的新專利 → 把專利文字放進 `inbox` 資料夾，用 `ingest_patent`（先 `dry_run`）。
> * 想讓資料「隨程式發佈」→ 改 `data/legacy/` 下的來源檔，再執行 `training/build_canonical_data.py`；
>   **不要手改** `data/glasses.csv`、`data/patents.json`、`data/excluded_records.csv`、`data/trained_models.json`。

## 0. 命名與保密規範

| 項目 | 規範 |
|---|---|
| 公司 | 一律用代號：`C`、`N`、`A`、`AS`、`H`、`S`、`WS`（白區／自家設計）。其他公司由程式自動給 `OTH-xxxxxx`。不得寫真實公司名。 |
| 玻璃名稱 | `<家族碼>-<4 位流水號>`，例如 `AF-0001`。家族碼：`AF` 無鹼 TFT 基板、`LP` 無鹼 LTPS/OLED 基板、`LA` 低鹼顯示玻璃、`CG` 化學強化蓋板、`OS` 光學/特殊、`SL` 光伏/鈉鈣、`RF` 內部參考。 |
| 內建參考配方 | `AF-REF-1`…（`<家族碼>-REF-<n>`）。舊版名稱（`C-EXG`、`N-OA11`、`H-L2` 等）會在啟動時自動改成新名稱，資料不會遺失。 |
| 自己新增的玻璃 | 建議 `LAB-0001`、`EXP-0001` 這類中性編號（`upsert_glass` 的 `id`）。不要在名稱、備註、來源欄寫公司、品牌、產品型號或產線。 |
| 專利 | 專利號（如 `US7851394B2`）照實填；擁有人只填代號（`brand_code`）。 |
| 單位 | 每筆成分必須註明 `mol%` 或 `wt%`。程式不會猜單位。 |

## 1. 新增玻璃成分

### 1.1 在視窗新增（最簡單）
1. 「配方與預測」頁輸入成分字串，例如 `SiO2:67, Al2O3:16, B2O3:5, MgO:6, CaO:4, BaO:2`。
2. 選擇 `mol%` 或 `wt%`。
3. 填配方代號與名稱，按「💾 儲存至資料庫」。
4. 若有**實測**值，在「數據與比較」頁填 E、Ts、CTE、ρ、T_L 再儲存。沒有量測就留空，**不要**填預測值。

### 1.2 用指令新增（CLI / MCP / HTTP）
```powershell
cargo run --release --quiet -- ai json '{"action":"upsert_glass","id":"LAB-0001","spec":"SiO2:67, Al2O3:16, B2O3:5, MgO:6, CaO:4, BaO:2","basis":"mol%","dry_run":true}'
```
先 `dry_run:true`，檢查回傳的 `would_succeed` 與 `problems`，確認後拿掉 `dry_run` 再送一次。
覆寫既有 id 需要人在視窗核准；內建專利例（`read_only`）不可覆寫。

### 1.3 成分字串規則
* 格式 `氧化物:數值`，以逗號、分號或換行分隔；也接受 `=`。氧化物名稱不分大小寫。
* 支援的氧化物：`SiO2 Al2O3 B2O3 MgO CaO SrO BaO ZnO Li2O Na2O K2O P2O5 TiO2 ZrO2 SnO2 Fe2O3 Sb2O3 As2O3 La2O3 Y2O3 CeO2 GeO2 Cr2O3 MnO Cl2`。
* 同一氧化物只能出現一次（重複會報錯，不再自動合併）。
* 數值必須是非負有限數；總和不是 100 時，程式會依比例換算到 100，並在回傳的 `input_notices` 明講。
  請盡量輸入總和 98–102 的資料。
* `analyze` 的批次參數：`batch_kg` 0.05–100000；`b2o3_retention` 0.50–1.00。超出範圍會報錯，不再靜默修正。

### 1.4 物性欄位規範（只收「報告值或實測值」）
`upsert_glass` 的物性欄位只放**專利報告值或自己量到的值**，不可放預測值：

| 欄位 | 單位 | 可接受範圍 |
|---|---|---|
| `density` | g/cm³ | 1–8 |
| `young_modulus` | GPa | 10–200 |
| `strain_point`（`tg` 為舊別名，仍是應變點） | °C | 200–1000 |
| `cte` | ×10⁻⁷/°C | 0–200 |
| `liquidus` | °C | 400–2000 |

超出範圍會被拒絕。玻璃轉換溫度 `tg_C` 與應變點 `strain_point_C` 是不同物性，不可混用。

### 1.5 想隨程式一起發佈的內建資料
內建玻璃由 `training/build_canonical_data.py` 從 `data/legacy/` 產生：

| 檔案 | 用途 |
|---|---|
| `data/legacy/glass_master_database_v2.json` | 專利例主資料（`embodiments_xgboost`） |
| `data/legacy/glass_xgboost_dataset.csv` | 與上列逐列對齊的氧化物與物性表 |
| `data/public_patent_glass_examples.csv` | 公開示範子集（每列對應到 `glasses.fixture_id`） |

加完資料後執行：
```powershell
uv run --no-project --with numpy --with pandas python training/build_canonical_data.py
uv run --no-project --with numpy --with pandas python training/train_glass_models.py   # 約 2 分鐘，可選
cargo build --release   # 模型與資料都編進執行檔
```
產生的 `data/glasses.csv` 欄位：`glass_id, display_name, patent_id, source_group, sample_label, brand_code,
origin, glass_family, quality_tier, basis_reported, sum_reported, …, <氧化物>_mol, <氧化物>_wt, <物性>…`。
`display_name` 由腳本自動依家族碼編號，**不要手填公司或產品名稱**。

## 2. 新增專利範圍

專利範圍＝每件專利一組請求項範圍（`oxide_bounds`、`relational_constraints`、`property_bounds`）。
FTO 掃描只把它當風險指標，**不是法律意見**；範圍請由專利人員確認。

### 2.1 自己的專利（建議）：`inbox` + `ingest_patent`
1. 把專利文字存成 `.txt .md .json .html .htm .csv`（≤ 5 MB），放進
   `%LOCALAPPDATA%\GlassEngineeringWorkbench\inbox\`（若設了 `GLASS_WORKBENCH_DB`，則是該資料庫旁的 `inbox\`）。
2. 先 dry-run：
   ```powershell
   cargo run --release --quiet -- ai json '{"action":"ingest_patent","file_path":"my_patent.txt","dry_run":true}'
   ```
   `target` 會告訴你該專利號是否已存在、是否會取代內建範圍。
3. 程式**不會推測**請求項範圍：文字裡沒有可解析的範圍，就會回報 `ScopeNotParsed`，必須明確傳入：
   ```json
   {"action":"ingest_patent","raw_text":"…","patent_id":"US00000000B2","brand_code":"N",
    "oxide_bounds":{"SiO2":[64,71],"Al2O3":[9,12],"B2O3":[7,12]},
    "relational_constraints":[{"name":"RO_over_Al2O3","expr":"(MgO + CaO + SrO + BaO) / Al2O3","basis":"mol%","min":1.0,"max":1.25}],
    "property_bounds":{"strain_point_C":{"min":650},"cte_10e7_per_C":{"min":28,"max":33}},
    "expiry_date":"2030-01-01"}
   ```
4. 重新匯入既有專利號會產生新版本並需要核准。

### 2.2 範圍欄位規範
| 欄位 | 規範 |
|---|---|
| `oxide_bounds` | `氧化物 → [最小, 最大]`，**一律 mol%**。可用 `R2O_total` 之類的合計欄。 |
| `relational_constraints[]` | `name`、`expr`、`basis`、`min`、`max`。`expr` 可用 `+ - * /`、括號、氧化物名、`RO`、`R2O`；無法解析會被回報，不會被略過。 |
| `property_bounds` | 鍵：`youngs_modulus_GPa`、`strain_point_C`、`tg_C`、`cte_10e7_per_C`、`density_g_cm3`、`liquidus_temp_C`、`liquidus_viscosity_kP`；值 `{min?, max?}`。只有可靠的模型（grouped CV R² ≥ 0.5）才會參與判定。 |
| `expiry_date` | ISO 日期（`YYYY-MM-DD`），不知道就留空，不要猜。 |
| `brand_code` | 代號（`C N A AS H S WS`），不明用 `UNK`。 |
| `status` | 程式自動標 `Unverified (AI ingested …)`，由專利人員確認後再更新。 |

### 2.3 想隨程式一起發佈的內建專利範圍
來源檔是 `data/legacy/fto_patents_v2.json`；執行 `training/build_canonical_data.py` 後產生
`data/patents.json`（schema 3.0.0，每件專利一個合併請求項集合，`claim_granularity: combined_claim_set`）。
**不要手改 `data/patents.json`。** 來源檔中的公司名稱會在產生時被轉成代號。

## 3. 載入、選用、自己製作整個資料庫（資料來源）

「資料來源」讓您**不改程式、不改內建檔**就能換用其他成分資料庫與專利資料庫。視窗第 6 頁「資料來源」與指令
`list_sources` / `load_source` / `set_source_active` / `remove_source` / `source_template` 做同一件事。

| 項目 | 規範 |
|---|---|
| 預設 | 只有內建的 `builtin-glasses`、`builtin-patents` 是「已驗證」且啟用。其餘都是「僅格式檢查」，載入後**預設停用**。 |
| 「僅格式檢查」的意思 | 檔案讀得進來、欄位對得上、數值落在合理範圍；**內容是否正確由您確認**。程式不會把它標成已驗證。 |
| 檔案位置 | 放在 `<資料庫資料夾>\inbox`（或 `GEW_ALLOWED_DIRS` 列的資料夾）。視窗裡輸入完整路徑時會先複製到 inbox。 |
| 檔案類型 | 成分庫 `.csv` / `.tsv` / `.parquet`；專利庫 `.json`；網路權重 `.json`。上限 1 GB。 |
| 基準 | 檔內有 `basis` 欄（`mol%`／`wt%`）最好；沒有就在載入時聲明（`--basis mol%`）。**沒聲明基準的列不會用來訓練。** |
| 異常值 | 超出合理範圍的物性值會被移除並計數（密度 1–8、E 10–200、應變點 200–1000、CTE 0–200、液相線 400–2000、Tg 100–1200），整列不會被刪。 |

### 3.1 自己製作成分庫
1. `ai source_template glass` 會在 inbox 寫出空白範本 `gew_glass_template.csv`（不覆蓋已存在的檔）。
2. 用 Excel 或文字編輯器填寫：一列一個玻璃。欄位：`id`、`basis`、`group_id`（來源論文／專利／批次，驗證時同一組不會被拆開）、
   氧化物欄（`SiO2`、`Al2O3`…，單位為百分數，不是 0–1 小數）、物性欄 `density_g_cm3`、`youngs_modulus_GPa`、`strain_point_C`、
   `tg_C`（玻璃轉移點，不是應變點）、`cte_10e7_per_C`、`liquidus_temp_C`。
3. **只填報告值或實測值**，沒量的留空；不要填預測值。
4. `ai load_source my-glasses --file my_glasses.csv`，看 `warnings` 與 `source.report`，再 `ai set_source_active my-glasses --active true`。
5. 訓練：視窗「專利與模型」頁選「目前啟用的資料來源」，或 `ai train_model --sources builtin-glasses,my-glasses`。
   結果會列出 `data_sources_used` 與 `unverified_sources`。

### 3.2 自己製作專利庫
`ai source_template patent` → 填 `patents` 陣列（每件至少 `patent_id`、`basis`；`oxide_bounds` 是 `{"SiO2":[60,75]}`，單位同該件的 `basis`）
→ `ai load_source my-patents --file my_patents.json --kind patent` → `ai set_source_active my-patents --active true`。
公司名稱會被轉成代號。沒有任何範圍的專利在掃描時顯示「範圍未解析」，不是清白也不是命中。
掃描範圍可在 `ai list_sources` 的 `scan_scope` 看到；關掉 `builtin-patents` 就只掃您載入的與自己入庫的。

### 3.3 匯入外部訓練好的神經網路（預測用）
格式 `gew_network_v1`（JSON）：每個性質一組「29 個特徵 → 一層 tanh 隱藏層 → 1 個輸出」的權重，與內建 MLP 完全相同的排列。
1. `ai source_template network` 會寫出範本並說明 29 個特徵的順序；`training/export_builtin_network.py` 會把內建 MLP 匯成一個可用的範例
   （`docs/examples/gew_network_from_builtin.json`）。
2. 在別處訓練後，依範本把權重寫成 JSON（`x_mean`、`x_std`、`y_mean`、`y_std`、`w1[29][隱藏]`、`b1`、`w2`、`b2`，可選 `metrics`）。
3. `ai import_network --file net.json --model my-net`（先加 `--dry-run` 看 `problems`）。匯入**不會自動啟用**。
4. `ai select_model my-net`（視窗：模型清單按「切換載入」）。有提供網路的性質用網路的值預測；沒提供的沿用內建預測。
5. GEW 沒有訓練、也無法驗證這個網路：它的每個預測都帶「無跨專利驗證」警告，可靠度標「不可靠」。您在 `metrics` 填的數字只當附註。
   請用自己的實測玻璃檢查後再使用。

## 4. 自我檢查清單
- [ ] 單位已註明（`mol%`／`wt%`）。
- [ ] 名稱／備註／來源欄沒有公司、品牌、產品、產線。
- [ ] 沒有把預測值當成物性值存入。
- [ ] 先 `dry_run`，`would_succeed:true` 且 `problems` 為空。
- [ ] 專利範圍為「請求項寫的範圍」，不是從例子推測的範圍。
- [ ] 結果中的「無字面重疊」不寫成「可安全使用」；請專利人員確認。
- [ ] 載入的資料庫只是「僅格式檢查」：回報結果時說明用了哪些來源、哪些尚未驗證。
- [ ] 匯入的網路沒有經過 GEW 驗證：先用自己的實測玻璃比對。
