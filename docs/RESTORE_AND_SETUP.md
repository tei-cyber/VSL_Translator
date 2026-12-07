# Hướng Dẫn Sao Lưu & Khôi Phục Dự Án VSL Translator

Tài liệu này ghi lại đầy đủ **bộ dữ liệu, mô hình phụ trợ, phiên bản môi trường, cấu trúc thư mục và câu lệnh tái lập từ đầu** để bạn có thể xóa toàn bộ dự án khỏi máy tính và khôi phục lại hoàn chỉnh bất kỳ lúc nào sau khi `git clone`.

---

## 1. Phân loại tệp: Git lưu gì vs. Cần khôi phục cục bộ

| Nhóm tệp | Có trên Git? | Ghi chú |
| :--- | :---: | :--- |
| Mã nguồn Web, trích xuất đặc trưng, huấn luyện, benchmark (`app.py`, `vsl_features.py`, `gloss_to_vi.py`, `translate_video.py`, `vsl_main.py`, `train_and_prep/`, `benchmarks/`) | **Có** | Đầy đủ, không chứa dữ liệu vi phạm DUA. |
| Mã nguồn ứng dụng Android (`android_app/app/src/main/`, `labels.json`, test parity) | **Có** | Không kèm trọng số `.tflite`, `.task` và APK. |
| Tài liệu báo cáo, slide bảo vệ (`docs/kltn.docx`, `docs/VSL_Translator_Defense_IUH.pptx`, `docs/*.md`) | **Có** | Lưu trong `docs/`. |
| Bộ dữ liệu video thô (`datasets/`) & cache đặc trưng (`vsl400_gpu_front/`, `vsl400_gpu_sides/`) | **Không** | Bị `.gitignore` do dung lượng lớn và điều khoản **VSL400 DUA** (không phân phối lại video gốc). |
| Trọng số mô hình (`models/`, `*.tflite`, `*.keras`, `*.task`) | **Không** | Bị `.gitignore` do dung lượng lớn; cần tải lại hoặc chép từ bản sao lưu USB/CD. |
| Bản cục bộ có từ điển (`app_dict.py`, `archive/apk/vsl-translator-debug.apk`, `archive/`) | **Không** | Chỉ lưu cá nhân/ngoại tuyến, không đẩy lên Git công khai. |

---

## 2. Danh mục Bộ Dữ Liệu (Datasets) & Vị trí Đặt Tệp

### 2.1. Danh sách các bộ dữ liệu đã dùng

| STT | Tên bộ dữ liệu | Vai trò trong dự án | Quy mô | Nguồn tải / Định danh | Đường dẫn đặt trong dự án |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **VSL400** (*A Multi-view Dataset for Vietnamese Word-Level Sign Language Recognition*) | **Dữ liệu huấn luyện, kiểm định & kiểm thử chính** (`18` signer train / `3` val / `5` test, `3` góc `front/left/right`) | `74.259` clip, `400` từ, `26` người ký | Zenodo DOI: `10.5281/zenodo.17943573` (cần đồng ý **Data Usage Agreement – DUA** trên Zenodo) | `datasets/data/vsl_v2/raw/raw/VSL400/` |
| 2 | **Online-Sourced VSL (`vsl_v2`)** | Tăng cường đa dạng miền thực tế khi huấn luyện Multi-View (`+766` clip từ `27` từ trùng VSL400) | `814` clip thô (`766` clip hợp lệ sau lọc) | Kho dữ liệu `vsl_v2` (tập tổng hợp video VSL nguồn trực tuyến `online_sourced/train`) | `datasets/data/vsl_v2/raw/raw/online_sourced/` |
| 3 | **QIPEDC** (*Từ điển Ngôn ngữ Ký hiệu Việt Nam – Bộ GD&ĐT / Kaggle `vsl-vietnamese-sign-languages` v5*) | **Đánh giá chéo ngoài miền (Zero-Shot Cross-Dataset)** – tuyệt đối không đưa vào tập huấn luyện | `239` clip khớp `135` từ VSL400 (phân vùng Chuẩn / Nam / Trung / Bắc) | Cổng chính thức: `http://qipedc.moet.gov.vn` · Bản đóng gói Kaggle: `vsl-vietnamese-sign-languages` (version 5) | `datasets/data/vsl-vietnamese-sign-languages/versions/5/Dataset/` |
| 4 | **20BN-Jester** *(tùy chọn)* | Tạo mẫu âm / trạng thái nghỉ (`no_sign`) nếu muốn huấn luyện lại mô hình có lớp `no_sign` | ~`64.448` chuỗi ảnh cử chỉ không phải VSL | Kaggle slug: `toxicmender/20bn-jester` (`kaggle datasets download -d toxicmender/20bn-jester`) | `datasets/negatives/jester/` |
| 5 | **Clip nghỉ tự quay** *(tùy chọn)* | Mẫu nghỉ thực tế từ webcam (`own_*.mp4`) | ~`7` clip ngắn | Tự ghi bằng `python train_and_prep/record_nosign.py` | `datasets/negatives/own/` |

> **Lưu ý DUA:** Bộ dữ liệu **VSL400** chỉ được phép dùng cho mục đích nghiên cứu/học thuật; tuyệt đối không tải video gốc lên kho Git công khai hay đóng gói vào bản APK phát hành.

---

## 3. Các Mô Hình Phụ Trợ (MediaPipe Tasks & Ollama LLM)

### 3.1. Bộ 4 tệp MediaPipe Tasks (`.task`)

Tải trực tiếp từ kho chính thức Google MediaPipe Solutions vào `models/mediapipe_tasks/` (và sao chép cùng 4 tệp này vào `android_app/app/src/main/assets/` nếu build ứng dụng Android):

```bash
mkdir -p models/mediapipe_tasks android_app/app/src/main/assets

# 1. Pose Landmarker Full (~9.0 MB) — dùng cho Web & trích xuất dữ liệu
curl -L -o models/mediapipe_tasks/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task

# 2. Pose Landmarker Lite (~5.5 MB) — dùng cho chế độ Live Camera trên Android
curl -L -o models/mediapipe_tasks/pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task

# 3. Face Landmarker (~3.6 MB) — 13 điểm tiếp xúc khuôn mặt
curl -L -o models/mediapipe_tasks/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task

# 4. Hand Landmarker (~7.5 MB) — 21 khớp mỗi bàn tay
curl -L -o models/mediapipe_tasks/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

# Sao chép sang Android assets
cp models/mediapipe_tasks/*.task android_app/app/src/main/assets/
```

### 3.2. Mô hình ngôn ngữ cục bộ (Ollama – Giai đoạn 2 dịch chuỗi Gloss)

Cài đặt [Ollama](https://ollama.com) và tải mô hình khuyến nghị:

```bash
# Mô hình mặc định khuyến nghị (95.5% ngữ nghĩa, độ trễ 59.9 ms)
ollama pull qwen2.5:1.5b

# Tùy chọn — chỉ cần nếu chạy lại benchmark so sánh 3 LLM (benchmarks/benchmark_gloss_llm.py)
ollama pull qwen2.5:3b
ollama pull gemma3:4b
```

*(Nếu không cài Ollama, hệ thống tự động chuyển về bộ dịch theo luật `gloss_to_vi.py` hoàn toàn ngoại tuyến.)*

---

## 4. Yêu Cầu Môi Trường Hệ Thống (Đã Kiểm Thử)

### 4.1. Môi trường Python & Hệ điều hành (Web / Huấn luyện)
- **Hệ điều hành:** Linux x86_64 (Arch / Ubuntu 22.04+)
- **Python:** `3.11.x` (đã kiểm thử trên `3.11.16`)
- **Phần cứng tham chiếu:** CPU đa nhân (hoặc GPU NVIDIA hỗ trợ CUDA + OpenGL ES / EGL cho MediaPipe Tasks GPU)
- **Công cụ hệ thống bắt buộc:**
  - `ffmpeg` (có bộ mã hóa `libx264` để chuyển mã video MP4 H.264 Baseline tương thích trình duyệt)
  - `ollama` (tùy chọn, cho Giai đoạn 2 dịch câu bằng LLM)
- **Thư viện Python cốt lõi** (cài từ `requirements.txt`):
  - `tensorflow==2.19.1`, `keras==3.15.1`, `mediapipe==0.10.18`
  - `opencv-contrib-python==4.11.0.86`, `numpy==1.26.4`, `protobuf==4.25.3`
  - `fastapi==0.165.0`, `uvicorn==0.54.0`, `python-multipart==0.0.34`
  - `scikit-learn==1.9.1`, `pandas==3.0.6`, `matplotlib==3.11.2`, `scipy==1.17.1`, `tqdm==4.70.1`

### 4.2. Môi trường Android Native (`android_app/`)
- **JDK:** OpenJDK 17 (`java-17-openjdk`)
- **Android SDK:** `compileSdk 34`, `targetSdk 34`, `minSdk 29` (Android 10+)
- **Gradle / AGP / Kotlin:** Gradle `9.6.0` · Android Gradle Plugin `9.5.3` · Kotlin `2.2.10`
- **Tệp cục bộ cần tạo sau khi clone:** `android_app/local.properties`
  ```properties
  sdk.dir=/home/<ten_user>/Android/Sdk
  ```
- **Lưu ý `android_app/gradle.properties`:** Kiểm tra lại dòng `org.gradle.java.home=/usr/lib/jvm/java-17-openjdk` cho khớp đường dẫn JDK 17 trên máy mới.

---

## 5. Quy Trình Khôi Phục Dự Án

### Bước 0: Clone mã nguồn và thiết lập Python venv

```bash
git clone <URL_REPO_CUA_BAN> VSL_Translator
cd VSL_Translator

python3.11 -m venv .venv-train
source .venv-train/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

### Lộ trình A — Khôi phục nhanh (khi đã sao lưu thư mục `models/` từ USB/CD)

Nếu bạn giữ bản sao lưu thư mục `models/` (khoảng ~`60–80 MB` cho riêng bộ `mv_s1..s3` + `mediapipe_tasks`), không cần tải lại video VSL400 hay huấn luyện lại:

1. Chép thư mục `models/` vào gốc dự án (`VSL_Translator/models/`), đảm bảo có đủ:
   - `models/mediapipe_tasks/{pose_landmarker_full,pose_landmarker_lite,face_landmarker,hand_landmarker}.task`
   - `models/vsl400_conformer_mv_s1/{vsl_model_fp16.tflite,vsl_model_fp32.tflite,vsl_model_int8.tflite,labels.json,inference_config.json}`
   - `models/vsl400_conformer_mv_s2/...`
   - `models/vsl400_conformer_mv_s3/...`
2. Chép trọng số vào `android_app/app/src/main/assets/` để build Android:
   ```bash
   cp models/mediapipe_tasks/*.task android_app/app/src/main/assets/
   cp models/vsl400_conformer_mv_s1/vsl_model_fp16.tflite android_app/app/src/main/assets/vsl_conformer_s1.tflite
   cp models/vsl400_conformer_mv_s2/vsl_model_fp16.tflite android_app/app/src/main/assets/vsl_conformer_s2.tflite
   cp models/vsl400_conformer_mv_s3/vsl_model_fp16.tflite android_app/app/src/main/assets/vsl_conformer_s3.tflite
   cp models/vsl400_conformer_mv_s3/vsl_model_int8.tflite android_app/app/src/main/assets/vsl_conformer_live_int8.tflite
   ```
3. Khởi chạy Web UI:
   ```bash
   source .venv-train/bin/activate
   python app.py
   # Mở trình duyệt: http://127.0.0.1:8080
   ```
4. Biên dịch & cài Android APK:
   ```bash
   cd android_app
   ./gradlew assembleRelease
   adb install -r app/build/outputs/apk/release/app-release.apk
   ```

---

### Lộ trình B — Tái lập hoàn toàn từ dữ liệu thô (khi không còn bản sao lưu `models/`)

Thực hiện lần lượt sau khi đã hoàn thành **Bước 0**, **Mục 2** (đặt đúng dữ liệu vào `datasets/`) và **Mục 3.1** (tải 4 tệp `.task`):

#### Bước 1: Trích xuất đặc trưng khung xương `183-D × 64` (preset `v3`)

```bash
# 1a. Trích xuất VSL400 góc chính diện (train/val/test, 18/3/5 signer, seed=42) -> vsl400_gpu_front/
python train_and_prep/prepare_vsl400_gpu.py \
  --vsl400-root datasets/data/vsl_v2/raw/raw/VSL400 \
  --out vsl400_gpu_front \
  --views front --val-test-views front \
  --preset v3 --max-side 480 --workers 3 --seed 42

# 1b. Trích xuất thêm 2 góc nghiêng (left, right) CHỈ cho 18 signer train -> vsl400_gpu_sides/
python train_and_prep/prepare_vsl400_gpu.py \
  --vsl400-root datasets/data/vsl_v2/raw/raw/VSL400 \
  --out vsl400_gpu_sides \
  --views left right --train-only \
  --preset v3 --max-side 480 --workers 3 --seed 42

# 1c. Trích xuất QIPEDC (test chéo) + online_sourced/train (tăng cường miền)
python train_and_prep/prepare_domain_data.py
```

#### Bước 2: Huấn luyện mô hình đối chứng & tổ hợp `3× Multi-View Conformer`

```bash
# (Tùy chọn) Đối chứng BiLSTM trên VSL400 front (~77.5% Top-1)
python train_and_prep/train_vsl_lstm.py \
  --data vsl400_gpu_front --work models/vsl400_bilstm \
  --model bilstm --lstm-layers 2 --units 128 \
  --standardize --deltas --fill-gaps 8 --epochs 80 --batch 64 --seed 42 --require-gpu

# Huấn luyện 3 seed Multi-View + Domain-Aug Conformer (51,432 clip train)
for pair in "mv_s1:42" "mv_s2:101" "mv_s3:202"; do
  name="${pair%%:*}"
  seed="${pair##*:}"
  python train_and_prep/train_vsl_lstm.py \
    --data vsl400_gpu_front \
    --extra-train vsl400_gpu_sides/dataset.npz vsl400_gpu_front/online_sourced_train.npz \
    --work "models/vsl400_conformer_${name}" \
    --model conformer --units 128 \
    --standardize --deltas --fill-gaps 8 \
    --domain-aug --label-smoothing 0.1 --weight-decay 1e-4 \
    --epochs 120 --patience 25 --batch 64 --seed "${seed}" --require-gpu
done
```

#### Bước 3: Lượng tử hóa `INT8` (`2.30 MB`), kiểm thử parity và chép sang Android

```bash
# Xuất bản INT8 + kiểm tra tương đồng (parity) Python vs. Android
python benchmarks/export_mobile_parity.py

# Chép trọng số vào Android assets
cp models/mediapipe_tasks/*.task android_app/app/src/main/assets/
cp models/vsl400_conformer_mv_s1/vsl_model_fp16.tflite android_app/app/src/main/assets/vsl_conformer_s1.tflite
cp models/vsl400_conformer_mv_s2/vsl_model_fp16.tflite android_app/app/src/main/assets/vsl_conformer_s2.tflite
cp models/vsl400_conformer_mv_s3/vsl_model_fp16.tflite android_app/app/src/main/assets/vsl_conformer_s3.tflite
cp models/vsl400_conformer_mv_s3/vsl_model_int8.tflite android_app/app/src/main/assets/vsl_conformer_live_int8.tflite
```

#### Bước 4: Tái tạo các đánh giá & 7 biểu đồ thực nghiệm (`reports/figures/`)

```bash
python benchmarks/eval_qipedc_fast.py          # Kiểm thử chéo QIPEDC (57.32% Top-1)
python benchmarks/benchmark_gloss_llm.py       # Benchmark 3 LLM cục bộ (cần Ollama)
python benchmarks/benchmark_mp_gpu.py          # Benchmark tốc độ GPU vs CPU
python benchmarks/make_thesis_charts.py        # Biểu đồ 01..05 & 07
python benchmarks/make_cpu_gpu_chart.py        # Biểu đồ 06 (3 tầng phần cứng)
```

---

## 6. Checklist Sao Lưu Trước Khi Xóa Dự Án Khỏi Máy

Trước khi xóa thư mục `VSL_Translator/` để giải phóng dung lượng (~hàng chục GB video), nên chép ra ổ cứng rời / USB / đám mây cá nhân (chế độ riêng tư) các mục nhẹ nhưng tốn thời gian tạo lại nhất:

1. **`models/vsl400_conformer_mv_s1/`, `mv_s2/`, `mv_s3/`** (~`50 MB`): toàn bộ trọng số đã huấn luyện (`FP32`, `FP16`, `INT8`, `best.keras`, báo cáo CSV/JSON) — tiết kiệm nhiều giờ trích xuất và huấn luyện GPU.
2. **`models/mediapipe_tasks/`** (`~26 MB`): bộ 4 tệp `.task` đúng phiên bản đã kiểm thử.
3. **`reports/`** (`~10 MB`): toàn bộ số liệu JSON/CSV và 7 biểu đồ `300 DPI` đã đưa vào báo cáo.
4. **`archive/apk/vsl-translator-debug.apk`** (`~128 MB`, tùy chọn cá nhân): bản APK debug có sẵn từ điển 400 từ chạy ngoại tuyến.
5. **`app_dict.py`** (`~70 KB`, tùy chọn cá nhân): bản Web UI cục bộ có tab Từ điển.
6. **`archive/docs/VSL400_Data_Usage_Agreement.pdf`**: bản thỏa thuận DUA đã ký để lưu hồ sơ.
