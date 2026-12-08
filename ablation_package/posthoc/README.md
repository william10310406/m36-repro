# 事後分析（看過主結果之後才加做）

這些分析是在兩次外部審閱之後（2026-12-07～08）才加的，論文要標成「事後分析」（post hoc）。
它們不重新訓練主實驗的模型，只用 A100 上已存的計數檔、預測或模型。

這裡的程式是**當時在 A100 上執行的版本，照原樣複製過來保存出處**。其中兩支需要本資料夾以外的東西，在這個實驗室包裡不能直接重跑：

| 程式 | 做什麼 | 輸出（`expected/posthoc/`） | 能不能在這個包裡重跑 |
|---|---|---|---|
| `posthoc_from_counts.py` | 只用計數檔：(1) 19 個變體的 bootstrap p 值和 Benjamini–Hochberg 校正；(2) 會議室 SF736：CFAR 的實際 PFA，B4／B4b／M36 − 調參 CA-CFAR 的配對差和 CI（8 段會議室錄製重抽 2000 次）；(4) 0.5 m 那段錄製每個變體的 PD | `fdr_bh.csv`、`meeting_room_vs_cfar.csv`、`recording_0_5m_by_variant.csv` | 不能直接：它讀 A100 的資料夾結構（`a100_phase1_…/compare/counts.csv` 等） |
| `sf736_test_pfa.py` | 每個變體在走廊考試錄製段和會議室的實際 PFA（規則 a） | `sf736_test_pfa.csv` | 同上 |
| `equivalence_from_counts.py` | B1a／B1b／B1c 和 M36 的 90% CI（等效性敏感度分析，10,000 次重抽） | `equivalence_b1.csv` | 可以：`python equivalence_from_counts.py ../expected/counts.csv out.csv` |
| `label_jitter.py` | 單人錄製「相鄰兩幀標籤換格」的比例 | `label_jitter.csv` | 需要學長的 `y_*_R18G6.mat` |
| `ab_rangeshift.py` | 距離平移測試：功率剖面整段沿距離平移 s 格，用同一個模型、同一個門檻重新預測 | `shift_summary.csv`、`check_s0.txt` | 需要 A100 上存的 `model.h5` |
| `ab_seen_eval.py` | 切法對照：M36 在「考試錄製段的前 80% 有沒有出現在訓練裡」兩種條件下的走廊 PD | `seen_control_summary.csv`、`seen_control_check.txt` | 需要 `ab_train.py` 的 `S0_seen` 設定（只在 A100 版本裡），以及 25 個新訓練的模型 |

檢查：`check_s0.txt`（平移 0 格時和主表計數 1050/1050 相同）、`seen_control_check.txt`（沒看過的條件在完整考試錄製段上 = 主表 54.34%）。
