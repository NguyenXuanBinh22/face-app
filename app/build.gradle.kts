plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.example.facerecognition"
    compileSdk {
        version = release(36) {
            minorApiLevel = 1
        }
    }

    defaultConfig {
        applicationId = "com.example.facerecognition"
        minSdk = 24
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    // Model ONNX/TFLite + external data không được nén để mmap/đọc trực tiếp.
    androidResources {
        noCompress += listOf("onnx", "data", "tflite")
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.material)
    implementation(libs.androidx.activity)
    implementation(libs.androidx.constraintlayout)

    // CameraX — preview + chụp ảnh
    implementation("androidx.camera:camera-core:1.3.2")
    implementation("androidx.camera:camera-camera2:1.3.2")
    implementation("androidx.camera:camera-lifecycle:1.3.2")
    implementation("androidx.camera:camera-view:1.3.2")

    // ONNX Runtime (mobile) — chạy model .onnx (CPU/NNAPI). KHÔNG có GPU EP trên Android.
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.19.2")

    // TensorFlow Lite (LiteRT) — chạy model .tflite trên GPU (Mali) qua GPU delegate.
    // litert 1.0.1 thiếu class GpuDelegateFactory(.Options) mà GpuDelegate cần →
    // tensorflow-lite-gpu-api 2.16.1 bổ sung đúng class đó (không trùng với litert-gpu).
    implementation("com.google.ai.edge.litert:litert:1.0.1")
    implementation("com.google.ai.edge.litert:litert-gpu:1.0.1")
    implementation("org.tensorflow:tensorflow-lite-gpu-api:2.16.1")

    // Kotlin coroutines (lifecycleScope + Dispatchers.IO/Default)
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
}
