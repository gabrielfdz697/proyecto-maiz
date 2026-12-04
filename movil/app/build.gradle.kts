plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "mx.tecnm.maiz"
    compileSdk = 35

    defaultConfig {
        applicationId = "mx.tecnm.maiz"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    // Los modelos .tflite se leen mapeados en memoria: no deben comprimirse dentro del .apk
    androidResources {
        noCompress += "tflite"
    }
}

dependencies {
    // LiteRT (antes TensorFlow Lite). Se usa la 1.4.0 porque conserva la clase org.tensorflow.lite.Interpreter
    // y lee modelo_q.tflite; con 2.3.0 no existe esa clase y con tensorflow-lite:2.16.1 falla el modelo cuantizado.
    implementation("com.google.ai.edge.litert:litert:1.4.0")

    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.exifinterface:exifinterface:1.3.7")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
}
