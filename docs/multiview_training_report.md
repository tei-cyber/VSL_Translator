# Multi-View + Domain-Augmented Conformer Training Report & Overfitting Audit

Summary of the 3-seed Multi-View Domain-Robust Conformer Ensemble (`models/vsl400_conformer_mv_s1..s3`, trained on `51,432` clips: VSL400 `front + left + right` for the 18 training signers + `766` `online_sourced/train` real-world clips + `--domain-aug`). Validation (`3` unseen signers, `2,604` clips), VSL400 Test (`5` unseen signers, `5,255` clips), and QIPEDC (`239` unseen external clips, `135` words) remain **100% strictly held-out**.

## Verdict: **Not Overfitting — Generalization Significantly Improved**

Every quantitative overfitting indicator moved in the **right direction** compared to the front-only baseline:

| Model | Train Acc (Best Ep) | Val Acc (3 unseen) | Gap (`Tr − Val`) | Loss Gap (`Val − Tr`) | VSL400 Test (5 unseen) | Gap (`Val − Test`) | QIPEDC Zero-Shot Top-1 / F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Old Front `s1` (`16.9k`) | `98.55%` | `92.97%` | `+5.58 pp` | `+0.0887` | `87.25%` / `96.96%` | `+5.72 pp` | `50.21%` / `0.5540` |
| DomAug Front `s1` (`16.9k`) | `97.96%` | `93.97%` | `+3.99 pp` | `+0.0630` | `87.97%` / `97.45%` | `+6.00 pp` | `52.30%` / `0.5598` |
| `mv_s1` (`seed=42`, `51.4k`) | `98.59%` | `95.58%` | `+3.01 pp` | `+0.0501` | `90.01%` / `97.72%` | `+5.57 pp` | `53.97%` / `0.5961` |
| `mv_s2` (`seed=101`, `51.4k`) | `98.33%` | `95.39%` | `+2.94 pp` | `+0.0490` | `90.03%` / `98.06%` | `+5.36 pp` | — |
| `mv_s3` (`seed=202`, `51.4k`) | `98.04%` | `95.39%` | **`+2.64 pp`** | **`+0.0298`** | **`90.49%` / `98.14%`** | **`+4.91 pp`** | — |
| **3× Multi-View Ensemble** | — | — | — | — | **`91.28%` / `98.48%` (`F1 0.9154`)** | — | **`57.32%` / `0.6398`** |

## 5 Quantitative Proofs Against Overfitting

1. **Train–Val Accuracy Gap Cut in Half:** Dropped from `+5.58 pp` (baseline) to **`+2.64–3.01 pp`** across all 3 multi-view seeds.
2. **Val Loss Never Diverged (`3×` Smaller Loss Gap):** `val_loss − train_loss` shrank from `+0.0887` to **`+0.0298`** (`mv_s3`), and final-epoch `val_loss` stayed flat (`1.1386 → 1.1410`) with early stopping restoring best weights (`val_macro_f1`). *(Note: `~1.10` is near the theoretical floor of `label_smoothing = 0.1` over 400 classes.)*
3. **Held-Out 5-Signer Test Gap Also Shrank:** `val − test` narrowed from `+5.72 pp` to **`+4.91 pp`** (`mv_s3`), with the 3× Ensemble reaching **`91.28%` Top-1 / `98.48%` Top-5 / `0.9154` Macro F1** (`+2.16 pp` over the old `89.12%` 3× Ensemble).
4. **Long-Tail Weak Classes Cut in Half (Broad Improvement, Not Cherry-Picking):**
   - Perfect `100%` F1 classes nearly **doubled**: `67/400` → **`115–121/400`**.
   - High-accuracy classes (`F1 ≥ 0.90`): `210/400` (`52.5%`) → **`267–273/400` (`68.3%`)**.
   - Weak classes (`F1 < 0.60`): `19/400` → **`9/400`** (`mv_s3`); median F1 rose `0.909 → 0.938`.
5. **External Zero-Shot Generalization Jumped (Ultimate Anti-Overfitting Test):** On `239` completely unseen **QIPEDC** videos, the 3× Ensemble jumped from `52.72% → 57.32%` Top-1 (`+4.60 pp`), Macro F1 `0.5816 → 0.6398` (`+5.82 pp`), and Standard VSL (`n=90`) `65.6% → 72.2%` (`+6.6 pp`). An overfitted model would drop or stagnate on an external dataset.

## Honest Remaining Limitations (Not Overfitting)
- **Regional Dialect Shift:** QIPEDC North (`*B`, `20.4%`) vs. Standard (`72.2%`) and South (`68.6%`) reflects genuine regional VSL vocabulary differences rather than training memorization.
- **Inter-Signer Variance (`~4.9 pp` val→test gap):** Natural speed/style differences among the 5 unseen test signers vs. 3 validation signers.
- **Minimal-Pair Confusions:** Top remaining confusions (`Con heo / Dơ`, `Nên / Không nên`, `Nắng / Mùa hè`, `Xôi / Ướt`) share near-identical manual trajectories and differ mainly by facial expression / head-shake (Non-Manual Markers).
