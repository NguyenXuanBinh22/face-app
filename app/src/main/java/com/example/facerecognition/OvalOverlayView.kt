package com.example.facerecognition

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View

/**
 * Lớp phủ tối + khoét 1 hình oval trong suốt ở giữa làm khung canh khuôn mặt.
 * Chỉ là hướng dẫn trực quan — việc crop ảnh do [ImageUtils.centerCropSquare] đảm nhiệm.
 */
class OvalOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyle: Int = 0,
) : View(context, attrs, defStyle) {

    private val scrimPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#80000000")
    }
    private val clearPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        xfermode = PorterDuffXfermode(PorterDuff.Mode.CLEAR)
    }
    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
        color = Color.WHITE
    }
    private val oval = RectF()

    init {
        // Cần software layer để PorterDuff.CLEAR khoét được lỗ trong suốt.
        setLayerType(LAYER_TYPE_SOFTWARE, null)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        // Oval rộng ~72% bề ngang, cao ~46% chiều cao, đặt hơi lệch lên trên giữa màn.
        val ovalW = w * 0.72f
        val ovalH = h * 0.46f
        val cx = w / 2f
        val cy = h * 0.42f
        oval.set(cx - ovalW / 2f, cy - ovalH / 2f, cx + ovalW / 2f, cy + ovalH / 2f)

        canvas.drawRect(0f, 0f, w, h, scrimPaint)
        canvas.drawOval(oval, clearPaint)
        canvas.drawOval(oval, borderPaint)
    }
}
