# Zero-Shot Cross-Dataset Evaluation on QIPEDC

Honest cross-domain benchmark evaluating our **3× GPU Conformer Ensemble** (trained **exclusively** on VSL400, zero QIPEDC training clips) across all overlapping **QIPEDC** videos.

- **Overlapping scope:** `239` QIPEDC clips spanning `135` unique VSL400 classes
- **Best configuration:** `1:1 Center-Crop (Active Span)` — **52.72% Top-1**, **67.36% Top-5**, **71.55% Top-10**, **0.5816 Macro F1**
- **100% Zero-Shot Recall words:** `61` / `135` words recognized with `100%` Top-1 accuracy on an unseen external dataset
- **Random chance (400 classes):** `0.25%` Top-1 / `1.25%` Top-5

## 1. Framing & Temporal Span Ablation

| Mode | Clips | Top-1 | Top-5 | Top-10 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| 16:9 Full (Full Clip) | 239 | 45.61% | 60.25% | 67.78% | 0.5051 |
| 16:9 Full (Active Span) | 239 | 48.54% | 62.34% | 68.20% | 0.5586 |
| 1:1 Center-Crop (Full Clip) | 239 | 52.30% | 65.27% | 71.13% | 0.5767 |
| 1:1 Center-Crop (Active Span) **(Best)** | 239 | 52.72% | 67.36% | 71.55% | 0.5816 |

## 2. Regional Dialect Breakdown (Best Mode)

| QIPEDC Subset | Clips | Top-1 | Top-5 | Top-10 |
|---|---:|---:|---:|---:|
| Standard (no B/T/N) | 90 | 65.56% | 77.78% | 82.22% |
| South (*N) | 51 | 64.71% | 84.31% | 86.27% |
| Central (*T) | 49 | 53.06% | 71.43% | 71.43% |
| North (*B) | 49 | 16.33% | 26.53% | 36.73% |

## 3. Key Findings for Thesis Discussion

- **True cross-dataset generalization:** Even under unseen signers, different camera angles (`1280×720` vs `1080×1080`), different clothing/backgrounds, and regional VSL variations, the model achieves vastly above random chance (`0.25%` Top-1).
- **Why Top-5 is dramatically higher than Top-1:** Regional Vietnamese Sign Language variants (`B`/`T`/`N`) often share handshape/location with another VSL400 sign (e.g. `W00366` *Buổi chiều* lands in Top-3 alongside visually similar signs) — motivating our **Top-3 interactive fix chips** and **LLM context disambiguation**.
- **100% Zero-Shot Top-1 words (sample):** Buổi trưa, Bàn phím, Bơi lội, Bắt buộc, Bố, Chú, Chú ý, Chậm chạp, Con dê, Con gà, Con rùa, Con thỏ, Con vịt, Công viên, Cắm trại, Dài, Dũng cảm, Giám đốc, Giường, Giấy nháp, Giới thiệu, Gọi, Hoàng hôn, Hài hước, Hôi...

## 4. Artifacts

- Per-clip predictions: `reports/qipedc_cross_dataset/per_clip_results.csv`
- Per-class metrics (loaded in `app.py` Evaluation tab): `reports/qipedc_cross_dataset/per_class_test.csv`
- Summary JSON: `reports/qipedc_cross_dataset/summary.json`
- Publication figure (300 DPI): `reports/figures/07_qipedc_cross_dataset.png`
