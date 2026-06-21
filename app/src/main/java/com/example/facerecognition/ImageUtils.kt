package com.example.facerecognition

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.ImageProxy
import java.io.ByteArrayOutputStream

/** Tiện ích chuyển ImageProxy (CameraX) → Bitmap và center-crop vuông. */
object ImageUtils {

    fun imageProxyToBitmap(image: ImageProxy): Bitmap {
        val bitmap = when (image.format) {
            ImageFormat.YUV_420_888 -> yuv420ToBitmap(image)
            else -> jpegProxyToBitmap(image)
        }
        val rotation = image.imageInfo.rotationDegrees
        return if (rotation != 0) rotate(bitmap, rotation.toFloat()) else bitmap
    }

    private fun jpegProxyToBitmap(image: ImageProxy): Bitmap {
        val buffer = image.planes[0].buffer
        val bytes = ByteArray(buffer.remaining())
        buffer.get(bytes)
        return BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
    }

    private fun yuv420ToBitmap(image: ImageProxy): Bitmap {
        val yBuffer = image.planes[0].buffer
        val uBuffer = image.planes[1].buffer
        val vBuffer = image.planes[2].buffer
        val ySize = yBuffer.remaining()
        val uSize = uBuffer.remaining()
        val vSize = vBuffer.remaining()

        val nv21 = ByteArray(ySize + uSize + vSize)
        yBuffer.get(nv21, 0, ySize)
        vBuffer.get(nv21, ySize, vSize)
        uBuffer.get(nv21, ySize + vSize, uSize)

        val yuvImage = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
        val out = ByteArrayOutputStream()
        yuvImage.compressToJpeg(Rect(0, 0, image.width, image.height), 95, out)
        val bytes = out.toByteArray()
        return BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
    }

    private fun rotate(bitmap: Bitmap, degrees: Float): Bitmap {
        val matrix = Matrix().apply { postRotate(degrees) }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    /** Cắt vuông ở giữa rồi scale về [targetSize] × [targetSize]. */
    fun centerCropSquare(source: Bitmap, targetSize: Int): Bitmap {
        val shorter = minOf(source.width, source.height)
        val xOffset = (source.width - shorter) / 2
        val yOffset = (source.height - shorter) / 2

        val square = Bitmap.createBitmap(source, xOffset, yOffset, shorter, shorter)
        val scaled = Bitmap.createScaledBitmap(square, targetSize, targetSize, true)
        if (square !== source && square !== scaled) square.recycle()
        return scaled
    }
}
