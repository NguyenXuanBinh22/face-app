# Hướng dẫn chạy project FaceApp (Nhận diện khuôn mặt on-device)

Ứng dụng Android (Kotlin, giao diện Views — không phải Compose) nhận diện khuôn mặt **chạy hoàn
toàn trên thiết bị**. Camera trước (CameraX) hiển thị preview kèm khung oval; người dùng bấm nút để
**Đăng ký** (tên → embedding) hoặc **Nhận diện** một khuôn mặt so với danh sách đã đăng ký bằng
cosine similarity.

> Lưu ý: file `CLAUDE.md` mô tả module tên `:faceapp`, nhưng **mã nguồn thực tế dùng module `:app`**
> (root project `photometricAndroidApp`). Hướng dẫn dưới đây bám theo cấu trúc thực tế trong repo.

---

## 1. Yêu cầu môi trường

| Thành phần | Yêu cầu |
|---|---|
| JDK | **JDK 17 trở lên** (Gradle 9.4.1 cần JDK 17+ để chạy). Toolchain biên dịch Java 11 được Gradle tự tải qua foojay-resolver. |
| Android SDK | `compileSdk`/`targetSdk` = **36**, `minSdk` = **24** (Android 7.0). Cần cài API 36 qua SDK Manager. |
| Android Studio | Khuyến nghị bản mới (Ladybug/Meerkat trở lên) để tương thích AGP 9.2.1. |
| Gradle | 9.4.1 — **không cần cài**, dùng wrapper `gradlew.bat` có sẵn. |
| Thiết bị | **Điện thoại thật có camera trước** (khuyến nghị). Emulator chạy được nhưng camera ảo và GPU/NNAPI hạn chế. |

### Cấu hình đường dẫn SDK

File `local.properties` (không commit vào git) phải trỏ đúng tới Android SDK trên máy bạn:

```properties
sdk.dir=C\:\\Users\\<TÊN_USER>\\AppData\\Local\\Android\\Sdk
```

Nếu mở bằng Android Studio thì IDE thường tự tạo file này.

---

## 2. Cách chạy nhanh (Android Studio — khuyến nghị)

1. Mở Android Studio → **Open** → chọn thư mục `G:\DATN\FaceApp`.
2. Chờ Gradle sync xong (lần đầu sẽ tải dependency, hơi lâu).
3. Cắm điện thoại đã bật **USB debugging** (hoặc tạo emulator có camera).
4. Chọn cấu hình **app** → bấm **Run ▶**.
5. Khi app mở, **cấp quyền Camera**.

---

## 3. Cách chạy bằng dòng lệnh (PowerShell trên Windows)

Tất cả lệnh chạy tại thư mục gốc project, dùng wrapper `.\gradlew.bat`:

> **Cần `JAVA_HOME` trỏ tới một JDK 17+.** Nếu chạy ngoài Android Studio mà gặp lỗi
> `JAVA_HOME is not set and no 'java' command could be found in your PATH`, hãy set tạm trong
> PowerShell (dùng JDK đi kèm Android Studio — JBR):
>
> ```powershell
> $env:JAVA_HOME = "C:\Program Files\Android\Android Studio\jbr"
> ```
>
> Hoặc cài đặt cố định bằng biến môi trường hệ thống. Đường dẫn JBR có thể khác trên máy bạn
> (vd: `%LOCALAPPDATA%\Programs\Android Studio\jbr`).

```powershell
# Build APK debug
.\gradlew.bat :app:assembleDebug

# Cài thẳng lên thiết bị/emulator đang kết nối
.\gradlew.bat :app:installDebug

# Kiểm tra lint
.\gradlew.bat :app:lintDebug

# Dọn build
.\gradlew.bat clean
```

APK sau khi build nằm ở: `app\build\outputs\apk\debug\app-debug.apk`

Cài thủ công bằng adb:

```powershell
adb install -r app\build\outputs\apk\debug\app-debug.apk
```

---

## 4. Cách sử dụng app

Màn hình duy nhất gồm preview camera + khung oval + 3 nút:

- **Đăng ký**: canh mặt vào khung oval → bấm **Đăng ký** → nhập tên → lưu. Có thể đăng ký một người
  nhiều lần (nhiều ảnh) để tăng độ ổn định.
- **Nhận diện**: canh mặt → bấm **Nhận diện**. App hiện `tên · điểm` nếu khớp, `Không rõ (điểm)`
  nếu dưới ngưỡng, hoặc `Chưa có ai được đăng ký` nếu gallery rỗng.
- **Danh sách**: xem những người đã đăng ký (kèm số ảnh), bấm vào một tên để **xoá**.

Dữ liệu đăng ký lưu ở `filesDir/face_gallery.json` trong vùng dữ liệu riêng của app.

---

## 5. Model & cơ chế hoạt động

App bundle sẵn 3 file trong `app/src/main/assets/face/`:

| File | Kích thước | Dùng cho |
|---|---|---|
| `model.tflite` | ~13.8 MB | TensorFlow Lite (LiteRT) — ưu tiên, chạy GPU delegate (Mali) |
| `model.onnx` | ~0.26 MB | ONNX Runtime — bản dự phòng |
| `model.data` | ~13.9 MB | External weights cho `model.onnx` |

**Chọn engine tự động** (`FaceEngine.create`):
1. Nếu có `model.tflite` → dùng **TFLite**, thử **GPU delegate (FP16)** → lỗi thì fallback **CPU**.
2. Nếu không có/khởi tạo TFLite lỗi → fallback **ONNX Runtime**, thử **NNAPI** → fallback **CPU**.

Backend đang chạy hiển thị ngay trên màn hình, ví dụ `Sẵn sàng · TFLite · GPU` hoặc
`Sẵn sàng · ONNX · NNAPI`.

**Tiền xử lý** (phải giữ nguyên, khớp với lúc train):
- Crop vuông giữa khung → resize **112×112**, thứ tự kênh **RGB**, giá trị `pixel/255`
  (chỉ resize, **không** chuẩn hoá mean/std).
- TFLite input NHWC `[1,112,112,3]`; ONNX input NCHW `[1,3,112,112]` — code tự xử lý đúng layout.
- Output: embedding **512 chiều** đã L2-normalize.

**So khớp**: cosine similarity == dot product (vì embedding đã chuẩn hoá). Lấy điểm cao nhất qua các
ảnh đã đăng ký; ≥ `THRESHOLD` thì coi là khớp.

---

## 6. Tinh chỉnh ngưỡng (quan trọng)

Ngưỡng nằm ở `FaceGallery.kt`:

```kotlin
const val THRESHOLD = 0.5f
```

Model được train trên ảnh **albedo (photometric)** nhưng app đưa vào ảnh **RGB thường từ camera**,
nên có domain gap → điểm cosine thực tế có thể thấp hơn kỳ vọng. **Cần đo trên máy thật và tinh
chỉnh**: quan sát điểm số ở các trường hợp đúng/sai rồi điều chỉnh `THRESHOLD` cho phù hợp.

---

## 7. Cấu trúc mã nguồn

```
app/src/main/java/com/example/facerecognition/
├── MainActivity.kt          # Màn hình chính: CameraX preview + oval + 3 nút, điều phối luồng
├── FaceEngine.kt            # Interface engine + factory chọn TFLite/ONNX + hàm l2normalize
├── TfliteFaceEmbedder.kt    # Hiện thực TFLite (GPU→CPU)
├── FaceEmbedder.kt          # Hiện thực ONNX (NNAPI→CPU), copy model.onnx+model.data ra filesDir
├── FaceGallery.kt           # Lưu/đọc gallery JSON, enroll/recognize/list/delete, ngưỡng cosine
├── ImageUtils.kt            # ImageProxy→Bitmap (YUV/JPEG + xoay), center-crop vuông
└── OvalOverlayView.kt       # View vẽ scrim mờ + lỗ oval làm khung canh mặt

app/src/main/res/
├── layout/activity_main.xml # Bố cục: PreviewView + overlay + TextView + ProgressBar + 3 nút
└── values/strings.xml       # Chuỗi tiếng Việt (giữ quy ước tiếng Việt khi thêm mới)
```

Thư mục `onnx/`, `model_code/`, `.tflite_convert/` chỉ để tham khảo/retrain model — **không cần để
build app**.

---

## 8. Lỗi thường gặp

| Triệu chứng | Cách xử lý |
|---|---|
| Gradle sync lỗi JDK | Đảm bảo JDK 17+ (Settings → Build Tools → Gradle → Gradle JDK). |
| `SDK location not found` | Tạo/sửa `local.properties` cho `sdk.dir` đúng đường dẫn SDK. |
| Thiếu API 36 | Mở SDK Manager cài Android SDK Platform 36. |
| Màn hình đen, không có preview | Kiểm tra đã cấp quyền **Camera**; thiết bị có camera trước. |
| Hiển thị `Tải model thất bại` | Kiểm tra 3 file model còn trong `assets/face/`; xem Logcat tag `FaceEngine`. |
| Nhận diện luôn "Không rõ" | Hạ `THRESHOLD`; đăng ký lại nhiều ảnh; đảm bảo ánh sáng/đối mặt tốt. |

Theo dõi log bằng Logcat với các tag: `FaceMain`, `FaceEngine`, `FaceEmbedder`, `TfliteFace`,
`FaceGallery` (có in cả thời gian inference mỗi lần chạy).