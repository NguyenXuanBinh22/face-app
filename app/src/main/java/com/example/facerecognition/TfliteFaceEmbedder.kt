package com.example.facerecognition

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.gpu.GpuDelegateFactory
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * Chạy model khuôn mặt định dạng .tflite, ưu tiên GPU delegate (FP16) trên Mali → CPU fallback.
 * Model do onnx2tf sinh ra có input NHWC [1, 112, 112, 3] (onnx2tf tự transpose từ NCHW).
 * Tiền xử lý giữ nguyên: RGB, pixel/255 (không mean/std). Output [1, 512] → L2-normalize.
 */
class TfliteFaceEmbedder(context: Context) : FaceEngine {

    private val interpreter: Interpreter
    private var gpuDelegate: GpuDelegate? = null
    override val label: String
    private val inputNhwc: Boolean

    init {
        val model = loadModel(context)
        var delegate: GpuDelegate? = null
        var backend = "CPU"
        val interp = run {
            // Thử GPU delegate trước.
            runCatching {
                val gpuOpts = GpuDelegateFactory.Options().apply {
                    setPrecisionLossAllowed(true) // FP16 — nhanh ~2x trên Mali
                }
                val d = GpuDelegate(gpuOpts)
                val opts = Interpreter.Options().apply { addDelegate(d) }
                val i = Interpreter(model, opts)
                delegate = d
                backend = "GPU"
                i
            }.getOrElse {
                Log.w(TAG, "GPU delegate lỗi, dùng CPU: ${it.message}")
                Interpreter(model, Interpreter.Options().apply { numThreads = 4 })
            }
        }
        interpreter = interp
        gpuDelegate = delegate
        label = "TFLite · $backend"

        val inShape = interpreter.getInputTensor(0).shape()
        // NHWC khi kênh nằm ở dim cuối; NCHW khi dim[1] == 3.
        inputNhwc = inShape.size == 4 && inShape[3] == 3
        Log.i(TAG, "Input shape=${inShape.joinToString()} nhwc=$inputNhwc backend=$backend")
    }

    override fun embed(face: Bitmap): FloatArray {
        val size = FaceEngine.IMG_SIZE
        val input = if (face.width == size && face.height == size) {
            face
        } else {
            Bitmap.createScaledBitmap(face, size, size, true)
        }

        val n = size * size
        val pixels = IntArray(n)
        input.getPixels(pixels, 0, size, 0, 0, size, size)
        if (input !== face) input.recycle()

        val buf = ByteBuffer.allocateDirect(4 * 3 * n).order(ByteOrder.nativeOrder())
        val fb = buf.asFloatBuffer()
        if (inputNhwc) {
            // [1, H, W, 3] — xen kẽ R,G,B từng pixel.
            for (i in 0 until n) {
                val p = pixels[i]
                fb.put(((p shr 16) and 0xFF) / 255.0f)
                fb.put(((p shr 8) and 0xFF) / 255.0f)
                fb.put((p and 0xFF) / 255.0f)
            }
        } else {
            // [1, 3, H, W] — kênh R, rồi G, rồi B.
            for (i in 0 until n) fb.put(((pixels[i] shr 16) and 0xFF) / 255.0f)
            for (i in 0 until n) fb.put(((pixels[i] shr 8) and 0xFF) / 255.0f)
            for (i in 0 until n) fb.put((pixels[i] and 0xFF) / 255.0f)
        }
        buf.rewind()

        val output = Array(1) { FloatArray(FaceEngine.EMBED_DIM) }
        val started = System.nanoTime()
        interpreter.run(buf, output)
        val ms = (System.nanoTime() - started) / 1_000_000
        Log.i(TAG, "Inference: ${ms}ms ($label)")

        return FaceEngine.l2normalize(output[0])
    }

    override fun close() {
        runCatching { interpreter.close() }
        runCatching { gpuDelegate?.close() }
    }

    private fun loadModel(context: Context): MappedByteBuffer {
        val dir = File(context.filesDir, "face")
        if (!dir.exists()) dir.mkdirs()
        val dest = File(dir, "model.tflite")
        val expected = context.assets.openFd("face/model.tflite").use { it.declaredLength }
        if (!(dest.exists() && dest.length() == expected)) {
            context.assets.open("face/model.tflite").use { input ->
                FileOutputStream(dest).use { output -> input.copyTo(output) }
            }
            Log.i(TAG, "Copied model.tflite (${dest.length()} bytes)")
        }
        FileInputStream(dest).use { fis ->
            val ch = fis.channel
            return ch.map(FileChannel.MapMode.READ_ONLY, 0, ch.size())
        }
    }

    companion object {
        private const val TAG = "TfliteFace"
    }
}
