# Chest X-Ray Pneumonia Detection with Deep Learning

Dự án phân loại ảnh y tế sử dụng Deep Learning để phát hiện viêm phổi (Pneumonia) tự động từ ảnh X-quang ngực. Mô hình chính sử dụng **ResNet50 pre-trained** với chiến lược huấn luyện hai giai đoạn (two-phase fine-tuning), đạt độ chính xác **92.63%** trên tập test.

---

## Mục lục

- [Bài toán](#bài-toán)
- [Dataset](#dataset)
- [Kiến trúc mô hình](#kiến-trúc-mô-hình)
- [Kết quả](#kết-quả)
- [Cài đặt & Chạy](#cài-đặt--chạy)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Kỹ thuật & Chi tiết huấn luyện](#kỹ-thuật--chi-tiết-huấn-luyện)

---

## Bài toán

**Phân loại nhị phân** từ ảnh X-quang ngực:
- `NORMAL` — Phổi bình thường
- `PNEUMONIA` — Viêm phổi

Viêm phổi là nguyên nhân gây tử vong hàng đầu ở trẻ em và người già. Ở nhiều khu vực thiếu bác sĩ X-quang, mô hình tự động hoá chẩn đoán có giá trị thực tiễn cao. Ngưỡng dự đoán được đặt ở **0.35** (thay vì 0.5 mặc định) nhằm giảm thiểu False Negative — tức là hạn chế bỏ sót ca bệnh, ưu tiên độ nhạy trong bối cảnh y tế.

---

## Dataset

**Nguồn**: [Chest X-Ray Images (Pneumonia) — Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

| Tập | NORMAL | PNEUMONIA | Tổng |
|-----|--------|-----------|------|
| Train (gốc) | 1,341 | 3,875 | 5,216 |
| Validation (gốc) | 8 | 8 | 16 |
| Test | 234 | 390 | 624 |

Dự án gộp train + validation gốc rồi chia lại theo tỷ lệ **80/20**:

| Tập (sau xử lý) | NORMAL | PNEUMONIA | Tổng |
|-----------------|--------|-----------|------|
| Train | 1,080 | 3,107 | 4,187 |
| Validation | 269 | 776 | 1,045 |
| Test | 234 | 390 | 624 |

**Mất cân bằng lớp**: Tỉ lệ PNEUMONIA:NORMAL ≈ 2.87:1. Xử lý bằng `WeightedRandomSampler` và `BCEWithLogitsLoss` có trọng số:
- Weight NORMAL: 1.9384
- Weight PNEUMONIA: 0.6738

---

## Kiến trúc mô hình

### Mô hình chính — ResNet50 (`deep-chest-x-ray_Model_Resnet50_Final.ipynb`)

```
ResNet50 (ImageNet pre-trained)
    └── Frozen backbone (Phase 1) / Unfrozen backbone (Phase 2)
        └── Classification Head:
              Flatten
              Dropout(0.4)
              Linear(2048 → 1)
```

**Chiến lược huấn luyện hai giai đoạn**:

| | Phase 1 — Warm-up | Phase 2 — Fine-tuning |
|-|-------------------|-----------------------|
| Backbone | Frozen | Unfrozen |
| Số epoch | 30 | 30 |
| LR (backbone) | — | 1e-5 |
| LR (classifier) | 1e-3 | 1e-4 |
| Scheduler | ReduceLROnPlateau | CosineAnnealingLR |
| Optimizer | Adam (wd=1e-4) | Adam (wd=1e-4) |

### Các mô hình so sánh

| Mô hình | File | Đặc điểm |
|---------|------|-----------|
| ResNet18 | `DeepLearning_Chest_X_Ray_Resnet18.ipynb` | Backbone nhẹ hơn, 512 output channels |
| Pure CNN | `CNN_thuần.ipynb` | Tự xây từ đầu, 4 conv blocks |

---

## Kết quả

### So sánh các mô hình

| Mô hình | Accuracy | Precision | Recall | F1-Score |
|---------|----------|-----------|--------|----------|
| **ResNet50** | **92.63%** | **98.86%** | 89.23% | **93.80%** |
| ResNet18 | 92.15% | 95.96% | 91.28% | 93.56% |
| Pure CNN | 70.51% | 94.40% | 56.15% | 70.42% |

### ResNet50 — Chi tiết trên tập Test

| | Precision | Recall | F1 |
|-|-----------|---------|----|
| NORMAL | 85% | 98% | 91% |
| PNEUMONIA | 99% | 89% | 94% |

**Confusion Matrix (ResNet50)**:

```
                 Predicted
                 NORMAL   PNEUMONIA
Actual NORMAL  [  218         16  ]
       PNEUMONIA[  42        348  ]
```

- True Positive (viêm phổi đúng): 348
- False Negative (bỏ sót viêm phổi): 42
- False Positive (báo động nhầm): 16
- True Negative (bình thường đúng): 218

---

## Cài đặt & Chạy

### Option 1: Google Colab (Khuyến nghị)

Mở notebook trực tiếp trên Colab, chạy từng cell theo thứ tự. Dataset được tải tự động qua `kagglehub`.

### Option 2: Local

```bash
# 1. Cài dependencies
pip install torch torchvision scikit-learn numpy pillow matplotlib seaborn pandas kagglehub

# 2. Cấu hình Kaggle API
# Tải kaggle.json từ https://www.kaggle.com/settings/account
# Đặt tại ~/.kaggle/kaggle.json

# 3. Chạy notebook chính
jupyter notebook deep-chest-x-ray_Model_Resnet50_Final.ipynb
```

### Các tham số cấu hình chính

```python
IMAGE_SIZE         = 224   # Kích thước ảnh đầu vào ResNet
BATCH_SIZE         = 32    # Batch size huấn luyện
VAL_SPLIT          = 0.2   # Tỷ lệ tập validation
NUM_EPOCHS_PHASE1  = 30    # Số epoch giai đoạn warm-up
NUM_EPOCHS_PHASE2  = 30    # Số epoch giai đoạn fine-tuning
SEED               = 42    # Seed cố định (reproducibility)
THRESHOLD          = 0.35  # Ngưỡng phân loại (giảm False Negative)
```

---

## Cấu trúc dự án

```
DeepLearning_Chest_X_Ray/
│
├── deep-chest-x-ray_Model_Resnet50_Final.ipynb   # Mô hình chính (ResNet50)
├── DeepLearning_Chest_X_Ray_Resnet18.ipynb        # Mô hình so sánh (ResNet18)
├── CNN_thuần.ipynb                                # Mô hình baseline (Pure CNN)
│
├── Kich_thuoc_anh.ipynb                           # Phân tích kích thước ảnh dataset
├── So_sánh_ảnh_X_quang.ipynb                     # Trực quan hoá preprocessing/augmentation
│
└── README.md
```

---

## Kỹ thuật & Chi tiết huấn luyện

### Tiền xử lý ảnh

**Train** (có augmentation để tăng cường dữ liệu):
```
Resize(256) → RandomCrop(224) → RandomHorizontalFlip(p=0.5)
→ RandomRotation(5°) → ColorJitter(brightness=0.15, contrast=0.15)
→ RandomAffine(translate=0.05, scale=0.9–1.1)
→ Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
```

**Validation / Test** (không augmentation):
```
Resize((224, 224)) → Normalize(ImageNet stats)
```

### Kỹ thuật chống overfitting & mất cân bằng

| Kỹ thuật | Áp dụng |
|----------|---------|
| Transfer Learning | ResNet50/18 pre-trained ImageNet |
| Differential LR | Backbone lr << Classifier lr (Phase 2) |
| WeightedRandomSampler | Cân bằng class khi lấy batch |
| BCEWithLogitsLoss + pos_weight | Penalize False Negative |
| Dropout(0.4) | Regularisation ở classification head |
| CosineAnnealingLR | Smooth LR decay ở Phase 2 |
| Fixed seed (42) | Reproducibility |

### Dependencies

| Thư viện | Mục đích |
|----------|----------|
| PyTorch + torchvision | Deep learning framework, pre-trained models |
| scikit-learn | Metrics, confusion matrix |
| NumPy / Pandas | Xử lý dữ liệu |
| Pillow | Đọc/ghi ảnh |
| Matplotlib / Seaborn | Trực quan hoá |
| kagglehub | Tải dataset từ Kaggle |

---

## Nhận xét

- **Transfer Learning là chìa khoá**: Mô hình pure CNN chỉ đạt 70.5% trong khi ResNet50 đạt 92.6%, cho thấy pre-trained features từ ImageNet cực kỳ hiệu quả ngay cả cho ảnh y tế.
- **ResNet50 vs ResNet18**: ResNet50 nhỉnh hơn về Precision (98.9% vs 96%), phù hợp khi cần giảm báo động nhầm. ResNet18 có Recall cao hơn (91.3% vs 89.2%), phù hợp khi cần bắt hết ca bệnh và triển khai trên thiết bị nhẹ.
- **Ngưỡng 0.35**: Trong chẩn đoán y tế, bỏ sót bệnh (False Negative) nguy hiểm hơn báo nhầm (False Positive), nên ngưỡng được hạ xuống để tăng Recall.
