package com.example.facerecognition

import android.content.Context
import android.graphics.Bitmap
import android.util.Log

/**
 * Bộ trích đặc trưng khuôn mặt: ảnh đã crop → embedding 512 chiều (đã L2-normalize).
 * Có 2 hiện thực:
 *  - [TfliteFaceEmbedder]  : model .tflite, ưu tiên GPU delegate (Mali) → CPU fallback.
 *  - [FaceEmbedder] (ONNX) : model .onnx, NNAPI → CPU (ONNX Runtime Android không có GPU).
 */
interface FaceEngine : AutoCloseable {
    /** Nhãn engine + backend đang chạy, ví dụ "TFLite · GPU" hoặc "ONNX · NNAPI". */
    val label: String

    fun embed(face: Bitmap): FloatArray

    companion object {
        const val IMG_SIZE = 112
        const val EMBED_DIM = 512
        private const val TAG = "FaceEngine"
        private const val TFLITE_ASSET = "face/model.tflite"

        /**
         * Có sẵn `face/model.tflite` → dùng TFLite (GPU). Ngược lại fallback ONNX.
         * Nếu khởi tạo TFLite lỗi vì lý do nào đó cũng tự rơi về ONNX.
         */
        fun create(context: Context): FaceEngine {
            val hasTflite = runCatching {
                context.assets.openFd(TFLITE_ASSET).close(); true
            }.getOrDefault(false)

            if (hasTflite) {
                runCatching { return TfliteFaceEmbedder(context) }
                    .onFailure { Log.w(TAG, "TFLite init lỗi, dùng ONNX: ${it.message}") }
            }
            return FaceEmbedder(context)
        }

        /** L2-normalize tại chỗ, trả về chính mảng đó. */
        fun l2normalize(v: FloatArray): FloatArray {
            var s = 0.0
            for (x in v) s += x.toDouble() * x
            val inv = (1.0 / (kotlin.math.sqrt(s) + 1e-8)).toFloat()
            for (i in v.indices) v[i] *= inv
            return v
        }
    }
}
