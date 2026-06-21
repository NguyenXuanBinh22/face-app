package com.example.facerecognition

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.text.InputType
import android.util.Log
import android.view.View
import android.widget.EditText
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.google.android.material.button.MaterialButton
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Màn hình duy nhất: preview camera + khung oval, 3 nút Đăng ký / Nhận diện / Danh sách.
 * Luồng: canh mặt vào oval → bấm nút → chụp 1 ảnh → crop vuông 112 → embedding → enroll/recognize.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var viewFinder: PreviewView
    private lateinit var tvResult: TextView
    private lateinit var progress: ProgressBar
    private lateinit var btnEnroll: MaterialButton
    private lateinit var btnRecognize: MaterialButton
    private lateinit var btnList: MaterialButton

    private var imageCapture: ImageCapture? = null
    private var embedder: FaceEngine? = null
    private lateinit var gallery: FaceGallery
    private var busy = false

    private val requestCamera = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startCamera()
        else Toast.makeText(this, R.string.perm_needed, Toast.LENGTH_LONG).show()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        viewFinder = findViewById(R.id.viewFinder)
        tvResult = findViewById(R.id.tvResult)
        progress = findViewById(R.id.progress)
        btnEnroll = findViewById(R.id.btnEnroll)
        btnRecognize = findViewById(R.id.btnRecognize)
        btnList = findViewById(R.id.btnList)

        gallery = FaceGallery(this)

        btnEnroll.setOnClickListener { promptEnroll() }
        btnRecognize.setOnClickListener { doRecognize() }
        btnList.setOnClickListener { showPeopleDialog() }

        loadModel()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            requestCamera.launch(Manifest.permission.CAMERA)
        }
    }

    private fun loadModel() {
        tvResult.text = getString(R.string.model_loading)
        lifecycleScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching { FaceEngine.create(applicationContext) }
            }
            result.onSuccess {
                embedder = it
                tvResult.text = getString(R.string.model_ready_fmt, it.label)
            }.onFailure {
                Log.e(TAG, "Model load failed", it)
                tvResult.text = getString(R.string.model_load_failed, it.message ?: "")
            }
            refreshButtons()
        }
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(viewFinder.surfaceProvider)
            }
            imageCapture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .build()
            runCatching {
                provider.unbindAll()
                provider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_FRONT_CAMERA,
                    preview,
                    imageCapture,
                )
            }.onFailure { Log.e(TAG, "Camera bind failed", it) }
        }, ContextCompat.getMainExecutor(this))
    }

    /** Chụp 1 ảnh, crop vuông 112×112, trả về bitmap khuôn mặt qua [onFace]. */
    private fun captureFace(onFace: (Bitmap) -> Unit) {
        val capture = imageCapture ?: run {
            Toast.makeText(this, R.string.perm_needed, Toast.LENGTH_SHORT).show()
            return
        }
        setBusy(true)
        capture.takePicture(
            ContextCompat.getMainExecutor(this),
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    val face = image.use {
                        val raw = ImageUtils.imageProxyToBitmap(it)
                        val sq = ImageUtils.centerCropSquare(raw, FaceEngine.IMG_SIZE)
                        if (raw !== sq) raw.recycle()
                        sq
                    }
                    onFace(face)
                }

                override fun onError(exception: ImageCaptureException) {
                    Log.e(TAG, "Capture failed", exception)
                    setBusy(false)
                    Toast.makeText(
                        this@MainActivity,
                        getString(R.string.capture_error, exception.message ?: ""),
                        Toast.LENGTH_SHORT,
                    ).show()
                }
            },
        )
    }

    private fun promptEnroll() {
        if (embedder == null) {
            Toast.makeText(this, R.string.model_not_ready, Toast.LENGTH_SHORT).show()
            return
        }
        val input = EditText(this).apply {
            hint = getString(R.string.enroll_hint_name)
            inputType = InputType.TYPE_TEXT_FLAG_CAP_WORDS
        }
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.enroll_dialog_title)
            .setView(input)
            .setPositiveButton(R.string.common_ok) { _, _ ->
                val name = input.text.toString().trim()
                if (name.isEmpty()) {
                    Toast.makeText(this, R.string.enroll_empty_name, Toast.LENGTH_SHORT).show()
                } else {
                    doEnroll(name)
                }
            }
            .setNegativeButton(R.string.common_cancel, null)
            .show()
    }

    private fun doEnroll(name: String) {
        val emb = embedder ?: return
        captureFace { face ->
            lifecycleScope.launch {
                withContext(Dispatchers.Default) {
                    val vec = emb.embed(face)
                    gallery.enroll(name, vec)
                }
                face.recycle()
                setBusy(false)
                tvResult.text = getString(R.string.result_hint)
                Toast.makeText(
                    this@MainActivity,
                    getString(R.string.enroll_ok, name),
                    Toast.LENGTH_SHORT,
                ).show()
            }
        }
    }

    private fun doRecognize() {
        val emb = embedder ?: run {
            Toast.makeText(this, R.string.model_not_ready, Toast.LENGTH_SHORT).show()
            return
        }
        captureFace { face ->
            lifecycleScope.launch {
                val res = withContext(Dispatchers.Default) {
                    val vec = emb.embed(face)
                    gallery.recognize(vec)
                }
                face.recycle()
                setBusy(false)
                tvResult.text = when {
                    res.empty -> getString(R.string.result_empty)
                    res.name != null -> getString(R.string.result_match, res.name, res.score)
                    else -> getString(R.string.result_unknown, res.score)
                }
            }
        }
    }

    private fun showPeopleDialog() {
        val people = gallery.listPeople()
        if (people.isEmpty()) {
            Toast.makeText(this, R.string.list_empty, Toast.LENGTH_SHORT).show()
            return
        }
        val labels = people
            .map { getString(R.string.list_item, it.first, it.second) }
            .toTypedArray()
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.list_dialog_title)
            .setItems(labels) { _, which ->
                confirmDelete(people[which].first)
            }
            .setPositiveButton(R.string.common_ok, null)
            .show()
    }

    private fun confirmDelete(name: String) {
        MaterialAlertDialogBuilder(this)
            .setTitle(getString(R.string.delete_confirm_title, name))
            .setMessage(R.string.delete_confirm_msg)
            .setPositiveButton(R.string.common_delete) { _, _ ->
                gallery.delete(name)
                Toast.makeText(this, getString(R.string.deleted, name), Toast.LENGTH_SHORT).show()
            }
            .setNegativeButton(R.string.common_cancel, null)
            .show()
    }

    private fun setBusy(value: Boolean) {
        busy = value
        progress.visibility = if (value) View.VISIBLE else View.GONE
        refreshButtons()
    }

    private fun refreshButtons() {
        val ready = embedder != null && !busy
        btnEnroll.isEnabled = ready
        btnRecognize.isEnabled = ready
        btnList.isEnabled = !busy
    }

    override fun onDestroy() {
        super.onDestroy()
        embedder?.close()
        embedder = null
    }

    companion object {
        private const val TAG = "FaceMain"
    }
}
