# Mistral 5 Nano on an RTX PRO 6000: Basalt vs llama.cpp

Benchmark scripts and raw data for running Mistral 5 Nano Preview ([mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), MXFP4 experts) on one RTX PRO 6000 Blackwell Max-Q (300 W) with [Basalt](https://github.com/jesdga95/basalt) 0.10.0 and [llama.cpp](https://github.com/ggml-org/llama.cpp) master `6a72ead`: single-request decode speed, concurrency 1 to 8, and three public datasets (MT-Bench-TW, TMMLU+, HumanEval+).

中文：在 RTX PRO 6000 Max-Q 上，用 Basalt 與 llama.cpp 跑同一個 MXFP4 版 Mistral 5 Nano Preview 的實測腳本與原始數據。

完整說明：<https://compute.zaoseq.com/articles/mistral5-nano-basalt-llamacpp/>

## 結果摘要

![單人解碼速度](figures/fig1-single.png)

單人解碼速度（token/s，含思考），中位數（三次的最小–最大）：

| 設定 | 繁體中文 | 英文 | 程式碼 |
|---|---|---|---|
| Basalt・MTP（預設） | 281.7（242.7–291.5） | 302.6（296.0–306.5） | 373.4（350.2–379.8） |
| Basalt・關閉 MTP | 187.6（187.2–188.0） | 186.2（186.0–186.7） | 185.1（184.9–185.5） |
| llama.cpp・MTP | 143.3（130.9–143.5） | 175.9（170.5–182.0） | 216.7（211.2–219.7） |
| llama.cpp・關閉 MTP | 143.1（143.1–143.3） | 142.8（142.7–142.9） | 142.4（142.3–142.7） |

![並發總輸出](figures/fig2-concurrency.png)

並發 1 / 2 / 4 / 8 的總輸出（token/s，繁中提示，每點一輪）：

| 設定 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Basalt・MTP | 264.3 | 378.8 | 511.2 | 701.5 |
| Basalt・關閉 MTP | 184.5 | 289.8 | 429.8 | 664.2 |
| llama.cpp・MTP | 141.8 | 208.9 | 278.5 | 351.7 |
| llama.cpp・關閉 MTP | 140.0 | 236.9 | 377.1 | 483.2 |

![三個公開資料集](figures/fig3-quality.png)

| 資料集 | Basalt | llama.cpp |
|---|---|---|
| MT-Bench-TW：含簡體字的回答 | 32/160（20.0%） | 30/160（18.8%） |
| TMMLU+ 正確率 | 571/670（85.2%） | 562/670（83.9%） |
| HumanEval+ 通過率 | 154/163（94.5%） | 155/163（95.1%） |

- 兩個引擎的專家權重相同；Basalt 保留官方格式，ggml-org 的 GGUF 把其餘張量轉成 Q8_0。
- llama.cpp 並發 2 以上關閉 MTP 比開啟快。
- 顯存（測速後 `nvidia-smi`）：Basalt 54,310 MiB，llama.cpp 57,034 MiB。

## 測試條件

| 項目 | 內容 |
|---|---|
| GPU | RTX PRO 6000 Blackwell Max-Q 96GB，300 W |
| 系統 | Ubuntu 22.04.5，驅動 595.112.07，CUDA 13.0 |
| Basalt | 0.10.0 原始碼編譯（`-DBASALT_MODELS=mistral5`），`jesdga/Mistral-5-Nano-Basalt` 的 `Mistral-5-Nano-Preview-MXFP4.basalt`（修訂版 `3a568342`） |
| llama.cpp | master `6a72ead`，`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` 的 MXFP4 與 MTP 檔（修訂版 `f3fb9c7e`） |
| 共同 | 上下文 32K、8 個請求槽、思考強度 low、temperature 1.0、top_p 1.0、min_p 0.005、無系統提示 |
| 思考上限 | Basalt 依 `max_tokens` 自動設定（1,024 → 512、4,096 → 3,072、8,192 → 6,144），llama.cpp 用 `--reasoning-budget` 設成相同數字 |

資料集：

- [ZoneTwelve/mt-bench-tw](https://huggingface.co/datasets/ZoneTwelve/mt-bench-tw)（Apache-2.0）第一輪 80 題 × 2 次，最多 4,096 token。簡體字＝不在 Big5 且 OpenCC `s2tw` 會轉換的字（`check_text.py`）。
- [ikala/tmmluplus](https://huggingface.co/datasets/ikala/tmmluplus) v1.1（MIT）67 科 × test 前 10 題，最多 4,096 token。
- [evalplus/humanevalplus](https://huggingface.co/datasets/evalplus/humanevalplus)（Apache-2.0）164 題排除 HumanEval/32（測試的參數順序寫反，改正後標準解答仍有 7 組輸入不通過），最多 8,192 token，每題限時 60 秒。

## 重現

```bash
pip install opencc-python-reimplemented numpy pandas pyarrow
python3 prepare_datasets.py          # 產生三個題目檔
bash run-basalt.sh                   # BASALT=… PACK=… 可指定路徑
bash run-llama.sh                    # LLAMA_SERVER=… GGUF_DIR=… 可指定路徑
python3 check_text.py results/basalt-mtbench.json
python3 humaneval_test.py --regrade results/basalt-humaneval.json humanevalplus-163.json
```

結果寫在 `results/`。`data/` 是這次的原始數據，包含每個請求的 token 數、時間、思考與回答全文；速度測試輸出中模型提到的雲端業者名稱已改成 `[VENDOR]`。

## 檔案

| 檔案 | 用途 |
|---|---|
| `bench.py` | 單人與並發測速 |
| `lang_test.py` | MT-Bench-TW |
| `check_text.py` | 簡體字與英文夾雜檢查 |
| `tmmlu_test.py` | TMMLU+ |
| `humaneval_test.py` | HumanEval+ 產生與評分（`--regrade` 重新評分） |
| `prepare_datasets.py` | 從指定修訂版下載並抽題 |
| `run-basalt.sh`、`run-llama.sh` | 這次的完整執行順序 |

## 授權

腳本以 MIT 授權釋出。模型權重依 Mistral 5 Ecosystem Open-Weight License；資料集依各自授權。
