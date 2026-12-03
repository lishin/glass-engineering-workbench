# 範例 / Worked examples

以下指令都在 Windows PowerShell 5.1 實際執行過(2026-11-24,`cargo build --release` 後)。
所有範例加 `--model builtin_ensemble_v3`,結果就不會被目前選用的其他模型改變,別人可以重現。
公司一律用代號(C、N、A、AS、H、S、WS)。預測值是**預測**,不是量測。

```powershell
$exe = "target\release\glass_engineering_workbench.exe"
$sp  = "SiO2:67, Al2O3:16, B2O3:5, MgO:6, CaO:4, BaO:2"   # 單位:mol%
$m   = "builtin_ensemble_v3"
```

## 範例 1:預測一個配方 + 專利風險 + 配料單

```powershell
& $exe ai analyze $sp --mol --no-sync --batch-kg 0.5 --model $m
```

實際看到的重點:

| 欄位 | 結果 | 該怎麼說 |
|---|---|---|
| `glass_family` | 無鹼鋁硼矽玻璃 | |
| `reliability.level` | `unreliable` | 各子模型對 CTE 的預測相差 23.4%,不要把數字當成可靠結果 |
| `reliability.weak_properties` | 楊氏模數(patent-grouped CV R²=0.28)、液相線溫度、熔融溫度等 | 這些屬性不能當設計限制,也不能當結果引用 |
| `fto_top_patents` | C 廠 US12999888B2:HIGH RISK;N 廠 US12441653B2:HIGH RISK;A 廠 US12017953B2:BORDERLINE | 「在已存的 44 組請求項中發現字面重疊,需專利團隊確認」,不要寫「安全」或「不侵權」 |
| `batch_summary` | 0.5 kg 玻璃,B₂O₃ 保留率 0.95,原料總重約 561.3 g | 可直接照單秤料 |

## 範例 2:重量百分比輸入

```powershell
& $exe ai analyze "SiO2:70, Al2O3:10" --wt --no-sync --model $m
```

單位一定要明講。不知道就問使用者,不要猜。

## 範例 3:提高楊氏模數 2 GPa,並避開 C 廠的 HIGH 風險

```powershell
& $exe ai auto_tune $sp --mol --delta-e 2 --avoid C --no-sync --model $m
```

實際結果:`success_claim_allowed` = **false**。建議的調整是 SiO₂ 67→69、B₂O₃ 5→4、MgO 6→5(mol%)。
因為 `success_claim_allowed` 是 false,只能說「目標沒有達成」;而且楊氏模數模型本身很弱(R²=0.28),
就算達成也只是模型趨勢,要熔製並量測才算數。

## 範例 4:單一氧化物的影響

```powershell
& $exe ai sweep $sp --mol --oxide Al2O3 --span 3
```

`sweep` 不接受 `--no-sync` 和 `--model`,所以它用**目前選用的模型**(先用 `ai status` 看 `active_model_id`)。
讀 `slope_per_1mol`(每增加 1 mol% 的變化),說是「模型趨勢」。

## 範例 5:查資料庫(唯讀)

```powershell
& $exe ai sql "SELECT COUNT(*) AS n FROM glasses"
```

## 範例 6:記錄一個實測玻璃(先 dry-run)

PowerShell 5.1 的兩條規則:每個雙引號前加反斜線,payload 裡不要有空白。

```powershell
& $exe ai json '{\"action\":\"upsert_glass\",\"dry_run\":true,\"id\":\"LAB-0001\",\"spec\":\"SiO2:67,Al2O3:16,B2O3:5,MgO:6,CaO:4,BaO:2\",\"basis\":\"mol%\",\"density\":2.45,\"notes\":\"melt_example_measured\"}'
```

確認 `would_succeed:true` 且 `problems` 為空,再去掉 `\"dry_run\":true` 正式寫入。
只填真的量到的值,不要填預測值。範例中的 2.45 只是示意數字,不是真實量測。

## 範例 7:出問題時

| 看到 | 做法 |
|---|---|
| `status:"pending_approval"` | 不要重試,請使用者在視窗中核准 |
| `unknown_field` | 依 `valid_fields` 修正,只重試一次(例如 `status` 不接受 `--no-sync`) |
| exit code 2 | 指令跑完但回報錯誤,讀 `error` 和 `problems` |
| `os error 4551` | Windows 擋了新編譯的 exe,告訴使用者,不要繞過 |
