package com.example.facerecognition

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.providers.NNAPIFlags
import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.EnumSet
import kotlin.math.sqrt

/**
 * Bọc model nhận diện khuôn mặt (MobileNetV3, ONNX).
 * - Input : `input` [1, 3, 112, 112] float32 NCHW, thứ tự kênh RGB, giá trị pixel/255
 *   (khớp notebook: chỉ resize 112×112, KHÔNG chuẩn hoá mean/std).
 * - Output: `output_0` [1, 512] float32 — embedding (model đã L2-normalize; ta normalize lại phòng hờ).
 *
 * Asset `face/model.onnx` + `face/model.data` được copy ra filesDir trước khi tạo session
 * (ONNX Runtime cần file external data nằm cạnh file .onnx trên đĩa).
 */
class FaceEmbedder(context: Context) : FaceEngine {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    override val label: String

    init {
        val modelPath = ensureModelOnDisk(context)
        val (sess, backend) = buildSession(modelPath)
        session = sess
        label = "ONNX · $backend"
        inputName = session.inputNames.first()
    }

    private fun buildSession(modelPath: String): Pair<OrtSession, String> {
        // Thử NNAPI (NPU/accelerator), fallback CPU nếu lỗi.
        runCatching {
            val opts = OrtSession.SessionOptions().apply {
                addNnapi(EnumSet.of(NNAPIFlags.CPU_DISABLED))
                setIntraOpNumThreads(4)
            }
            val s = env.createSession(modelPath, opts)
            Log.i(TAG, "Session: NNAPI")
            return s to "NNAPI"
        }.onFailure { Log.w(TAG, "NNAPI thất bại, dùng CPU: ${it.message}") }

        val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) }
        Log.i(TAG, "Session: CPU")
        return env.createSession(modelPath, opts) to "CPU"
    }

    /** Bitmap khuôn mặt (đã crop) → embedding 512 chiều đã L2-normalize. */
    override fun embed(face: Bitmap): FloatArray {
        val input = if (face.width == IMG_SIZE && face.height == IMG_SIZE) {
            face
        } else {
            Bitmap.createScaledBitmap(face, IMG_SIZE, IMG_SIZE, true)
        }

        val n = IMG_SIZE * IMG_SIZE
        val pixels = IntArray(n)
        input.getPixels(pixels, 0, IMG_SIZE, 0, 0, IMG_SIZE, IMG_SIZE)
        if (input !== face) input.recycle()

        val buf = ByteBuffer.allocateDirect(4 * 3 * n).order(ByteOrder.nativeOrder())
        val fb = buf.asFloatBuffer()
        // NCHW: toàn bộ kênh R, rồi G, rồi B.
        for (i in 0 until n) fb.put(((pixels[i] shr 16) and 0xFF) / 255.0f)
        for (i in 0 until n) fb.put(((pixels[i] shr 8) and 0xFF) / 255.0f)
        for (i in 0 until n) fb.put((pixels[i] and 0xFF) / 255.0f)
        fb.rewind()

        val shape = longArrayOf(1, 3, IMG_SIZE.toLong(), IMG_SIZE.toLong())
        val started = System.nanoTime()
        OnnxTensor.createTensor(env, fb, shape).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { result ->
                val ms = (System.nanoTime() - started) / 1_000_000
                Log.i(TAG, "Inference: ${ms}ms")
                val out = (result.get(0) as OnnxTensor).floatBuffer
                val emb = FloatArray(EMBED_DIM)
                out.get(emb)
                return l2normalize(emb)
            }
        }
    }

    private fun l2normalize(v: FloatArray): FloatArray {
        var s = 0.0
        for (x in v) s += x.toDouble() * x
        val inv = (1.0 / (sqrt(s) + 1e-8)).toFloat()
        for (i in v.indices) v[i] *= inv
        return v
    }

    override fun close() {
        runCatching { session.close() }
    }

    private fun ensureModelOnDisk(context: Context): String {
        val dir = File(context.filesDir, ASSET_DIR)
        if (!dir.exists()) dir.mkdirs()
        copyAssetIfChanged(context, "$ASSET_DIR/$MODEL_FILE", File(dir, MODEL_FILE))
        copyAssetIfChanged(context, "$ASSET_DIR/$WEIGHTS_FILE", File(dir, WEIGHTS_FILE))
        return File(dir, MODEL_FILE).absolutePath
    }

    private fun copyAssetIfChanged(context: Context, assetName: String, dest: File) {
        val expectedSize = context.assets.openFd(assetName).use { it.declaredLength }
        if (dest.exists() && dest.length() == expectedSize) return
        context.assets.open(assetName).use { input ->
            FileOutputStream(dest).use { output -> input.copyTo(output) }
        }
        Log.i(TAG, "Copied $assetName (${dest.length()} bytes)")
    }

    companion object {
        private const val TAG = "FaceEmbedder"
        const val IMG_SIZE = 112
        const val EMBED_DIM = 512
        private const val ASSET_DIR = "face"
        private const val MODEL_FILE = "model.onnx"
        private const val WEIGHTS_FILE = "model.data"
    }
}
