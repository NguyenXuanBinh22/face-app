package com.example.facerecognition

import android.content.Context
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Gallery khuôn mặt đã đăng ký, lưu JSON ở filesDir/face_gallery.json.
 * Mỗi người giữ nhiều embedding (mỗi lần đăng ký 1 vector) để tăng độ ổn định khi nhận diện.
 *
 * So khớp = cosine similarity. Vì embedding đã L2-normalize nên cosine == tích vô hướng (dot).
 */
class FaceGallery(context: Context) {

    data class Person(val name: String, val embeddings: MutableList<FloatArray>)

    /** Kết quả nhận diện: [name] != null nếu vượt ngưỡng; [empty] = gallery rỗng. */
    data class Result(val name: String?, val score: Float, val empty: Boolean)

    private val file = File(context.filesDir, FILE_NAME)
    private val people = mutableListOf<Person>()

    init {
        load()
    }

    fun enroll(name: String, embedding: FloatArray) {
        val person = people.firstOrNull { it.name.equals(name, ignoreCase = true) }
        if (person != null) {
            person.embeddings.add(embedding)
        } else {
            people.add(Person(name, mutableListOf(embedding)))
        }
        save()
    }

    fun recognize(probe: FloatArray): Result {
        if (people.isEmpty()) return Result(null, -1f, empty = true)
        var bestName: String? = null
        var bestScore = -1f
        for (person in people) {
            for (e in person.embeddings) {
                val s = dot(probe, e)
                if (s > bestScore) {
                    bestScore = s
                    bestName = person.name
                }
            }
        }
        val name = if (bestScore >= THRESHOLD) bestName else null
        return Result(name, bestScore, empty = false)
    }

    /** Danh sách (tên, số ảnh) đã đăng ký. */
    fun listPeople(): List<Pair<String, Int>> =
        people.map { it.name to it.embeddings.size }

    fun delete(name: String) {
        people.removeAll { it.name == name }
        save()
    }

    private fun dot(a: FloatArray, b: FloatArray): Float {
        var s = 0f
        val n = minOf(a.size, b.size)
        for (i in 0 until n) s += a[i] * b[i]
        return s
    }

    private fun load() {
        if (!file.exists()) return
        runCatching {
            val root = JSONObject(file.readText())
            val arr = root.optJSONArray("people") ?: return
            people.clear()
            for (i in 0 until arr.length()) {
                val po = arr.getJSONObject(i)
                val name = po.getString("name")
                val embArr = po.getJSONArray("embeddings")
                val embeddings = ArrayList<FloatArray>(embArr.length())
                for (j in 0 until embArr.length()) {
                    val vec = embArr.getJSONArray(j)
                    val f = FloatArray(vec.length())
                    for (k in 0 until vec.length()) f[k] = vec.getDouble(k).toFloat()
                    embeddings.add(f)
                }
                people.add(Person(name, embeddings))
            }
        }.onFailure { Log.w(TAG, "Đọc gallery lỗi: ${it.message}") }
    }

    private fun save() {
        runCatching {
            val arr = JSONArray()
            for (person in people) {
                val embArr = JSONArray()
                for (e in person.embeddings) {
                    val vec = JSONArray()
                    for (v in e) vec.put(v.toDouble())
                    embArr.put(vec)
                }
                arr.put(JSONObject().put("name", person.name).put("embeddings", embArr))
            }
            file.writeText(JSONObject().put("people", arr).toString())
        }.onFailure { Log.w(TAG, "Ghi gallery lỗi: ${it.message}") }
    }

    companion object {
        private const val TAG = "FaceGallery"
        private const val FILE_NAME = "face_gallery.json"

        /**
         * Ngưỡng cosine để coi là "khớp". Khởi điểm 0.5 — CẦN TINH CHỈNH trên máy thật:
         * model train trên ảnh albedo (photometric) nên với ảnh RGB camera có domain gap,
         * điểm cosine thực tế có thể thấp hơn notebook (~0.8–0.99).
         */
        const val THRESHOLD = 0.5f
    }
}
