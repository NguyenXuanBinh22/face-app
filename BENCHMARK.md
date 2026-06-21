# Benchmark: FP32 vs W8A16 trên CPU (Galaxy A51)

Đo hiệu năng model nhận diện khuôn mặt (MobileNetV3, embedding 512 chiều) chạy bằng
**ONNX Runtime · CPU** trên thiết bị demo.

## Thiết lập đo

| | |
|---|---|
| Thiết bị | Samsung Galaxy A51 (SM-A515F), Android 13 |
| SoC | Exynos 9611 (8 nhân Cortex-A) · GPU Mali-G72 · **không có NPU** |
| Engine | ONNX Runtime 1.19.2, EP = CPU (4 threads), không NNAPI |
| Input / Output | `[1,3,112,112]` float32 NCHW → `[1,512]` float32 |
| Cách đo tốc độ | Log `Inference: XXms` (chỉ forward pass `session.run`), 10 lần/bản, bỏ lần đầu (warm-up) |
| Cách đo RAM | `adb shell dumpsys meminfo com.example.facerecognition` |
| Ngày đo | 2026-06-21 |

Hai model so sánh **cùng kiến trúc, cùng trọng số** — bản FP32 chính là bản W8A16 đã gỡ QDQ
(`.tflite_convert/model_fp32.onnx`), nên khác biệt chỉ đến từ độ chính xác số (precision).

| Model | Lượng tử hóa | File |
|---|---|---|
| FP32 | không | `.tflite_convert/model_fp32.onnx` (self-contained, 0 node QDQ) |
| W8A16 | weight INT8, activation INT16 (QDQ) | `app/src/main/assets/face/model.onnx` (+ `model.data`) |

## Kết quả

### Tốc độ inference (CPU, đo sạch, cùng điều kiện nhiệt)

| | FP32 | W8A16 |
|---|---|---|
| Steady (trung bình 9 lần) | **~35–36 ms** | **~51 ms** |
| Dải | 32–39 ms | 47–55 ms |
| Warm-up (lần đầu) | 46 ms | 66 ms |

→ **FP32 nhanh hơn ~1.45×** trên CPU.

### Bộ nhớ (RAM)

| Hạng mục | FP32 | W8A16 | Chênh |
|---|---|---|---|
| TOTAL PSS | ~160 MB | ~131 MB | W8A16 −30 MB |
| TOTAL RSS | ~220 MB | ~191 MB | W8A16 −29 MB |
| Native Heap (ORT + model) | ~77 MB | ~47 MB | W8A16 −30 MB |
| Java Heap | ~12 MB | ~12 MB | ≈ 0 |
| Code | ~27 MB | ~27 MB | ≈ 0 |
| Graphics (camera) | ~30 MB | ~30 MB | ≈ 0 |

→ **W8A16 tiết kiệm ~30 MB RAM** (PSS −22%, Native Heap −40%). Chênh lệch nằm gọn ở
Native Heap vì W8A16 lưu weight 1 byte (INT8) + activation 2 byte (INT16), còn FP32 dùng 4 byte.

## Kết luận

| | FP32 | W8A16 | Ưu thế |
|---|---|---|---|
| Tốc độ CPU | ~35 ms | ~51 ms | **FP32** (~1.45×) |
| RAM | ~160 MB | ~131 MB | **W8A16** (−30 MB) |

Trên thiết bị **không có NPU** như A51, W8A16 là một **đánh đổi tốc-độ-lấy-RAM**: chậm hơn ~45%
nhưng nhẹ hơn ~30 MB. Nguyên nhân W8A16 *chậm hơn* trên CPU:

- Các node `QuantizeLinear` / `DequantizeLinear` thêm overhead ở mỗi layer.
- Kernel INT16 ít được tối ưu SIMD trên ARM NEON hơn đường FP32.
- W8A16 được thiết kế để tăng tốc trên **NPU / QNN (Hexagon)** — A51 không có nên mất hết lợi thế,
  chỉ còn phần overhead.

**Khuyến nghị:** ưu tiên tốc độ trên CPU → dùng FP32 hoặc thử **W8A8 (INT8 thuần)**; ưu tiên RAM
hoặc có NPU → W8A16.
