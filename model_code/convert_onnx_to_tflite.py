"""
Convert model nhận diện khuôn mặt ONNX -> TFLite (FP32, NHWC) để chạy GPU trên Android.

⚠️  KHÔNG chạy được trên Python 3.14 (TensorFlow chưa hỗ trợ).
    Dùng Python 3.10–3.12 — khuyến nghị Google Colab (giống pipeline cũ).

----------------------------------------------------------------------
CÁCH DÙNG (Colab hoặc venv Python 3.10–3.12)
----------------------------------------------------------------------
1) Cài tooling (Colab: chạy 1 lần):
   pip install -U onnx2tf tensorflow onnx onnxruntime onnx-simplifier \
                  sng4onnx onnx_graphsurgeon ai-edge-litert

2) Đặt 2 file cạnh script (cùng thư mục):
   - model.onnx     (chính là onnx/model.onnx trong repo)
   - model.data     (external weights, BẮT BUỘC nằm cạnh model.onnx)

3) Chạy:
   python convert_onnx_to_tflite.py

4) Lấy kết quả:
   saved_model/model_float32.tflite
   -> đổi tên thành  model.tflite
   -> copy vào       app/src/main/assets/face/model.tflite

App Android sẽ tự phát hiện model.tflite và chạy bằng GPU delegate.
Input model giữ nguyên ngữ nghĩa: RGB, giá trị pixel/255 (không mean/std);
onnx2tf chuyển layout NCHW [1,3,112,112] -> NHWC [1,112,112,3] tự động.
"""

import onnx2tf

ONNX_PATH = "model.onnx"   # cần model.data nằm cạnh
OUT_DIR = "saved_model"

onnx2tf.convert(
    input_onnx_file_path=ONNX_PATH,
    output_folder_path=OUT_DIR,
    copy_onnx_input_output_names_to_tflite=True,
    non_verbose=True,
)

print("Xong. File cần lấy: " + OUT_DIR + "/model_float32.tflite")
print("Đổi tên -> model.tflite, copy vào app/src/main/assets/face/")
