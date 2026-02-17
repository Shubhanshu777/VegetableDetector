package com.example.vegetabledetector;

import android.Manifest;
import android.content.pm.PackageManager;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import android.graphics.Matrix;
import android.os.Bundle;
import android.util.Log;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.annotation.OptIn;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ExperimentalGetImage;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.core.Preview;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import com.google.common.util.concurrent.ListenableFuture;

import org.tensorflow.lite.Interpreter;

import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {

    private static final String TAG = "VegetableDetector";
    private static final int CAMERA_PERMISSION_REQUEST_CODE = 100;
    private static final String MODEL_FILENAME = "model.tflite";
    private static final String LABEL_FILENAME = "label.txt";
    private static final float CONFIDENCE_THRESHOLD = 0.5f;

    private PreviewView previewView;
    private TextView resultTextView;
    private TextView confidenceTextView;

    private Interpreter tfliteInterpreter;
    private List<String> labelList;
    private int modelInputWidth;
    private int modelInputHeight;
    private int modelInputChannels;
    private boolean isFloatModel;

    private ExecutorService analysisExecutor;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        previewView = findViewById(R.id.previewView);
        resultTextView = findViewById(R.id.resultTextView);
        confidenceTextView = findViewById(R.id.confidenceTextView);

        analysisExecutor = Executors.newSingleThreadExecutor();

        try {
            loadModel();
            loadLabels();
        } catch (IOException e) {
            Log.e(TAG, "Failed to load model or labels", e);
            Toast.makeText(this, "Failed to load model: " + e.getMessage(), Toast.LENGTH_LONG).show();
            finish();
            return;
        }

        if (hasCameraPermission()) {
            startCamera();
        } else {
            requestCameraPermission();
        }
    }

    /**
     * Load the TFLite model from assets and configure the interpreter.
     */
    private void loadModel() throws IOException {
        MappedByteBuffer modelBuffer = loadModelFile();
        tfliteInterpreter = new Interpreter(modelBuffer);

        int[] inputShape = tfliteInterpreter.getInputTensor(0).shape();
        // Expected shape: [1, height, width, channels]
        modelInputHeight = inputShape[1];
        modelInputWidth = inputShape[2];
        modelInputChannels = inputShape[3];

        isFloatModel = tfliteInterpreter.getInputTensor(0).dataType().name().equals("FLOAT32");

        Log.i(TAG, "Model loaded. Input shape: [" + inputShape[0] + ", " + modelInputHeight
                + ", " + modelInputWidth + ", " + modelInputChannels + "] isFloat=" + isFloatModel);
    }

    /**
     * Memory-map the TFLite model file from the assets folder.
     */
    private MappedByteBuffer loadModelFile() throws IOException {
        AssetFileDescriptor fileDescriptor = getAssets().openFd(MODEL_FILENAME);
        FileInputStream inputStream = new FileInputStream(fileDescriptor.getFileDescriptor());
        FileChannel fileChannel = inputStream.getChannel();
        long startOffset = fileDescriptor.getStartOffset();
        long declaredLength = fileDescriptor.getDeclaredLength();
        MappedByteBuffer buffer = fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength);
        inputStream.close();
        fileDescriptor.close();
        return buffer;
    }

    /**
     * Read class labels from the label.txt file in assets.
     */
    private void loadLabels() throws IOException {
        labelList = new ArrayList<>();
        BufferedReader reader = new BufferedReader(
                new InputStreamReader(getAssets().open(LABEL_FILENAME)));
        String line;
        while ((line = reader.readLine()) != null) {
            String trimmed = line.trim();
            if (!trimmed.isEmpty()) {
                labelList.add(trimmed);
            }
        }
        reader.close();
        Log.i(TAG, "Labels loaded (" + labelList.size() + "): " + labelList);
    }

    private boolean hasCameraPermission() {
        return ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED;
    }

    private void requestCameraPermission() {
        ActivityCompat.requestPermissions(this,
                new String[]{Manifest.permission.CAMERA},
                CAMERA_PERMISSION_REQUEST_CODE);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, @NonNull String[] permissions,
                                           @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == CAMERA_PERMISSION_REQUEST_CODE) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                startCamera();
            } else {
                Toast.makeText(this, "Camera permission is required for detection.", Toast.LENGTH_LONG).show();
                finish();
            }
        }
    }

    /**
     * Set up CameraX with a preview and an image analysis use-case.
     */
    private void startCamera() {
        ListenableFuture<ProcessCameraProvider> cameraProviderFuture =
                ProcessCameraProvider.getInstance(this);

        cameraProviderFuture.addListener(() -> {
            try {
                ProcessCameraProvider cameraProvider = cameraProviderFuture.get();
                bindCameraUseCases(cameraProvider);
            } catch (ExecutionException | InterruptedException e) {
                Log.e(TAG, "Failed to start camera", e);
                Toast.makeText(this, "Failed to start camera.", Toast.LENGTH_SHORT).show();
            }
        }, ContextCompat.getMainExecutor(this));
    }

    private void bindCameraUseCases(@NonNull ProcessCameraProvider cameraProvider) {
        // Preview
        Preview preview = new Preview.Builder().build();
        preview.setSurfaceProvider(previewView.getSurfaceProvider());

        // Image analysis for real-time inference
        ImageAnalysis imageAnalysis = new ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build();

        imageAnalysis.setAnalyzer(analysisExecutor, this::analyzeImage);

        // Use back camera
        CameraSelector cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA;

        // Unbind previous use-cases and bind new ones
        cameraProvider.unbindAll();
        cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalysis);
    }

    /**
     * Analyse each camera frame: convert to bitmap, preprocess, run inference, display result.
     */
    @OptIn(markerClass = ExperimentalGetImage.class)
    private void analyzeImage(@NonNull ImageProxy imageProxy) {
        try {
            Bitmap bitmap = imageProxyToBitmap(imageProxy);
            if (bitmap == null) {
                return;
            }

            // Resize to model input dimensions
            Bitmap resizedBitmap = Bitmap.createScaledBitmap(bitmap, modelInputWidth, modelInputHeight, true);

            // Prepare input buffer
            ByteBuffer inputBuffer = preprocessBitmap(resizedBitmap);

            // Run inference
            float[][] outputArray = new float[1][labelList.size()];
            tfliteInterpreter.run(inputBuffer, outputArray);

            // Find best prediction
            float[] probabilities = outputArray[0];
            int bestIndex = 0;
            float bestConfidence = probabilities[0];
            for (int i = 1; i < probabilities.length; i++) {
                if (probabilities[i] > bestConfidence) {
                    bestConfidence = probabilities[i];
                    bestIndex = i;
                }
            }

            String predictedLabel = (bestIndex < labelList.size())
                    ? labelList.get(bestIndex)
                    : "Unknown";
            float finalConfidence = bestConfidence;

            // Update UI on main thread
            runOnUiThread(() -> updateResultUI(predictedLabel, finalConfidence));

        } catch (Exception e) {
            Log.e(TAG, "Error during image analysis", e);
        } finally {
            imageProxy.close();
        }
    }

    /**
     * Convert an RGBA_8888 ImageProxy to a Bitmap.
     */
    private Bitmap imageProxyToBitmap(@NonNull ImageProxy imageProxy) {
        ImageProxy.PlaneProxy plane = imageProxy.getPlanes()[0];
        ByteBuffer buffer = plane.getBuffer();
        int pixelStride = plane.getPixelStride();
        int rowStride = plane.getRowStride();
        int rowPadding = rowStride - pixelStride * imageProxy.getWidth();

        Bitmap bitmap = Bitmap.createBitmap(
                imageProxy.getWidth() + rowPadding / pixelStride,
                imageProxy.getHeight(),
                Bitmap.Config.ARGB_8888);
        bitmap.copyPixelsFromBuffer(buffer);

        // Crop to actual image width (remove padding)
        if (bitmap.getWidth() > imageProxy.getWidth()) {
            bitmap = Bitmap.createBitmap(bitmap, 0, 0, imageProxy.getWidth(), imageProxy.getHeight());
        }

        // Handle rotation
        int rotationDegrees = imageProxy.getImageInfo().getRotationDegrees();
        if (rotationDegrees != 0) {
            Matrix matrix = new Matrix();
            matrix.postRotate(rotationDegrees);
            bitmap = Bitmap.createBitmap(bitmap, 0, 0, bitmap.getWidth(), bitmap.getHeight(), matrix, true);
        }

        return bitmap;
    }

    /**
     * Convert a resized bitmap into a ByteBuffer suitable for TFLite input.
     * Normalises pixel values to [0, 1] for float models.
     */
    private ByteBuffer preprocessBitmap(@NonNull Bitmap bitmap) {
        int bytesPerChannel = isFloatModel ? 4 : 1;
        ByteBuffer inputBuffer = ByteBuffer.allocateDirect(
                1 * modelInputHeight * modelInputWidth * modelInputChannels * bytesPerChannel);
        inputBuffer.order(ByteOrder.nativeOrder());
        inputBuffer.rewind();

        int[] pixelValues = new int[modelInputWidth * modelInputHeight];
        bitmap.getPixels(pixelValues, 0, bitmap.getWidth(), 0, 0, bitmap.getWidth(), bitmap.getHeight());

        for (int pixelValue : pixelValues) {
            int red = (pixelValue >> 16) & 0xFF;
            int green = (pixelValue >> 8) & 0xFF;
            int blue = pixelValue & 0xFF;

            if (isFloatModel) {
                inputBuffer.putFloat(red / 255.0f);
                inputBuffer.putFloat(green / 255.0f);
                inputBuffer.putFloat(blue / 255.0f);
            } else {
                inputBuffer.put((byte) red);
                inputBuffer.put((byte) green);
                inputBuffer.put((byte) blue);
            }
        }

        return inputBuffer;
    }

    /**
     * Update the on-screen labels with the prediction result.
     */
    private void updateResultUI(@NonNull String label, float confidence) {
        if (confidence >= CONFIDENCE_THRESHOLD) {
            resultTextView.setText(label);
            confidenceTextView.setText(String.format("Confidence: %.1f%%", confidence * 100));
            resultTextView.setTextColor(getColor(android.R.color.holo_green_dark));
        } else {
            resultTextView.setText("No detection");
            confidenceTextView.setText(String.format("Confidence: %.1f%%", confidence * 100));
            resultTextView.setTextColor(getColor(android.R.color.holo_red_dark));
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (analysisExecutor != null) {
            analysisExecutor.shutdown();
        }
        if (tfliteInterpreter != null) {
            tfliteInterpreter.close();
        }
    }
}
