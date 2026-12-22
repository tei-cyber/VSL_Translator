# VSL Translator — Vietnamese Sign Language Recognition & Video Translation

> **Tài liệu khóa luận:**
> - **Báo cáo (PDF):** [docs/Nhóm 81_Cuốn Báo cáo.pdf](docs/Nhóm%2081_Cuốn%20B%C3%A1o%20c%C3%A1o.pdf)
> - **Slide bảo vệ (PPTX):** [docs/Nhóm 81.pptx](docs/Nhóm%2081.pptx)
> - **Model**: [VSL model](https://huggingface.co/TEiXDD/VSL_translator_models)
> - **Video trình bày:** [Video](docs/Video%2trình%2bày.mp4) | [Youtube](https://youtu.be/TMd5pyEvXnw)

Real-time and offline Vietnamese Sign Language (VSL) translator. Recognizes **400 Vietnamese words** from body-aware MediaPipe Tasks GPU landmarks (`Pose` + `Face` + `Hand` on OpenGL ES GPU) using a **1D-Conformer** architecture with strict **signer-held-out** evaluation.

---

## Final Results (Signer-Held-Out Test Sets)

| Model | Extractor / Dataset | Test Clips (Unseen Signers) | Word Top-1 | Top-5 | Word Macro F1 |
|---|---|---:|---:|---:|---:|
| `v1` BiLSTM (hands only) | CPU / ViSign + P1 (100w) | 1,031 | 66.3 % | 93.3 % | 0.429 |
| `v3` BiLSTM (`models/v3_bilstm`) | CPU / ViSign + P1 (100w + `no_sign`) | 1,031 | 71.2 % | 93.4 % | 0.619 |
| `models/vsl400_bilstm` (2L BiLSTM) | CPU / VSL400 Full | 5,255 (5 signers) | 77.5 % | 93.4 % | 0.776 |
| `models/vsl400_conformer` *(GPU, default)* | **GPU Tasks / VSL400** | **5,255 (5 signers)** | **87.25 %** | **96.96 %** | **0.873** |
| **`3x GPU Conformer Ensemble`** *(default)* | **GPU Tasks / VSL400** | **5,255 (5 signers)** | **89.12 %** | **97.74 %** | **0.893** |
| Legacy Holistic 3x Ensemble *(archived)* | CPU Holistic / VSL400 | 5,255 (5 signers) | 89.10 % | 97.70 % | 0.895 |

- All exported TFLite (`fp32`) models achieve **100.0 % top-1 agreement** with Keras.
- **CPU vs. GPU Live Speed (`480p`):** Full GPU (**65.5 FPS** end-to-end, `15.3 ms/frame`) vs CPU-only no-dGPU (**19.7 FPS**, `50.7 ms/frame` with `1.40 ms` TFLite Conformer). See [06_cpu_vs_gpu_benchmark.png](reports/figures/06_cpu_vs_gpu_benchmark.png).
- All model was test on Ryzen 7 5800H and RTX 3070m 8gb vram

---

## Quick Start

Activate the training/inference environment (uses GPU MediaPipe Tasks by default

### Web Demo UI (Video Translator + Live GPU Camera + Evaluation)

```bash
pip install requirements.txt
python app.py
```


---

## Dataset Provenance & Licence Notice (`[TODO]`)

> **Important — VSL400 Official Source, Access & Citation (`[TODO]`):**
> - **Official VSL400 dataset:** *"A Multi-view Dataset for Vietnamese Word-Level Sign Language Recognition"* (Trung Nguyen Quoc, Khoi Pham Dang, Viet Truong Duy, Vinh Truong Hoang, Matěj Šindelář, & Petr Bilik — *Scientific Data*; Zenodo DOI: `https://doi.org/10.5281/zenodo.17943573`, 74,259 clips, 400 words, 3 views).
> - Raw videos on Zenodo are distributed under **controlled access** (requiring a Data Usage Agreement).
> - The local copy used during development (`datasets/data/vsl_v2/raw/raw/VSL400`) came from an unattributed third-party Kaggle mirror ([`nguyenanfms/vsl-vietnamese-sign-language-v2`](https://www.kaggle.com/datasets/nguyenanfms/vsl-vietnamese-sign-language-v2); several similar unlabelled mirrors exist on Kaggle).
> - **Before thesis submission or publication:** request official academic access via Zenodo (`10.5281/zenodo.17943573`), cite the official VSL400 paper, and do **not** redistribute raw VSL400 videos publicly.
