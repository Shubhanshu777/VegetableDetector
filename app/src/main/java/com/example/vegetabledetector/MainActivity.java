package com.example.vegetabledetector;

import android.Manifest;
import android.content.pm.PackageManager;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import android.graphics.Matrix;
import android.graphics.RectF;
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
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Main activity that opens the camera, runs a TFLite object detection model
 * on each frame, and draws bounding boxes with labels for detected vegetables.
 *
 * Model outputs 4 tensors:
 *   [0] scores     [1, 10]     - confidence per detection
 *   [1] boxes      [1, 10, 4]  - bounding boxes (ymin, xmin, ymax, xmax normalised)
 *   [2] numDetect  [1]         - number of valid detections
 *   [3] classIds   [1, 10]     - class index per detection (float, 0-based)
 */
public class MainActivity extends AppCompatActivity {

    private static final String TAG = "VegetableDetector";
    private static final int CAMERA_PERMISSION_REQUEST_CODE = 100;
    private static final String MODEL_FILENAME = "model.tflite";
    private static final String LABEL_FILENAME = "label.txt";
    private static final float CONFIDENCE_THRESHOLD = 0.4f;
    private static final int MAX_DETECTIONS = 10;

    private PreviewView previewView;
    private OverlayView overlayView;
    private TextView resultTextView;

    private Interpreter tfliteInterpreter;
    private List<String> labelList;
    private int modelInputWidth;
    private int modelInputHeight;

    private ExecutorService analysisExecutor;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        previewView = findViewById(R.id.previewView);
        overlayView = findViewById(R.id.overlayView);
        resultTextView = findViewById(R.id.resultTextView);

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
     * Load the TFLite model from assets and read input tensor dimensions.
     */
    private void loadModel() throws IOException {
        MappedByteBuffer modelBuffer = loadModelFile();
        tfliteInterpreter = new Interpreter(modelBuffer);

        int[] inputShape = tfliteInterpreter.getInputTensor(0).shape();
        // Expected shape: [1, height, width, channels]
        modelInputHeight = inputShape[1];
        modelInputWidth = inputShape[2];

        Log.i(TAG, "Model loaded. Input: " + modelInputHeight + "x" + modelInputWidth);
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
        Preview preview = new Preview.Builder().build();
        preview.setSurfaceProvider(previewView.getSurfaceProvider());

        ImageAnalysis imageAnalysis = new ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build();

        imageAnalysis.setAnalyzer(analysisExecutor, this::analyzeImage);

        CameraSelector cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA;

        cameraProvider.unbindAll();
        cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalysis);
    }

    /**
     * Analyse each camera frame: convert to bitmap, preprocess, run object detection,
     * and draw bounding boxes on the overlay.
     */
    @OptIn(markerClass = ExperimentalGetImage.class)
    private void analyzeImage(@NonNull ImageProxy imageProxy) {
        try {
            Bitmap bitmap = imageProxyToBitmap(imageProxy);
            if (bitmap == null) {
                return;
            }

            Bitmap resizedBitmap = Bitmap.createScaledBitmap(bitmap, modelInputWidth, modelInputHeight, true);
            ByteBuffer inputBuffer = preprocessBitmap(resizedBitmap);

            // Prepare output buffers for all 4 output tensors
            float[][] outputScores = new float[1][MAX_DETECTIONS];       // [1, 10]
            float[][][] outputBoxes = new float[1][MAX_DETECTIONS][4];   // [1, 10, 4]
            float[] outputNumDetections = new float[1];                   // [1]
            float[][] outputClassIds = new float[1][MAX_DETECTIONS];     // [1, 10]

            Map<Integer, Object> outputMap = new HashMap<>();
            outputMap.put(0, outputScores);
            outputMap.put(1, outputBoxes);
            outputMap.put(2, outputNumDetections);
            outputMap.put(3, outputClassIds);

            // Run multi-output inference
            tfliteInterpreter.runForMultipleInputsOutputs(
                    new Object[]{inputBuffer}, outputMap);

            // Parse detections above threshold
            int numDetections = Math.min((int) outputNumDetections[0], MAX_DETECTIONS);
            List<DetectionResult> detections = new ArrayList<>();

            for (int i = 0; i < numDetections; i++) {
                float score = outputScores[0][i];
                if (score < CONFIDENCE_THRESHOLD) {
                    continue;
                }

                int classId = (int) outputClassIds[0][i];
                String label = (classId >= 0 && classId < labelList.size())
                        ? labelList.get(classId)
                        : "Unknown (" + classId + ")";

                // Box format: [ymin, xmin, ymax, xmax] normalised to 0-1
                float yMin = Math.max(0f, outputBoxes[0][i][0]);
                float xMin = Math.max(0f, outputBoxes[0][i][1]);
                float yMax = Math.min(1f, outputBoxes[0][i][2]);
                float xMax = Math.min(1f, outputBoxes[0][i][3]);

                RectF boundingBox = new RectF(xMin, yMin, xMax, yMax);
                detections.add(new DetectionResult(boundingBox, label, classId, score));
            }

            List<DetectionResult> finalDetections = detections;
            runOnUiThread(() -> {
                overlayView.setDetections(finalDetections);
                if (finalDetections.isEmpty()) {
                    resultTextView.setText("No vegetables detected");
                    resultTextView.setTextColor(getColor(android.R.color.holo_red_dark));
                } else {
                    StringBuilder summary = new StringBuilder();
                    for (DetectionResult detection : finalDetections) {
                        if (summary.length() > 0) {
                            summary.append(" | ");
                        }
                        summary.append(detection.toString());
                    }
                    resultTextView.setText(summary.toString());
                    resultTextView.setTextColor(getColor(android.R.color.holo_green_dark));
                }
            });

        } catch (Exception e) {
            Log.e(TAG, "Error during image analysis", e);
        } finally {
            imageProxy.close();
        }
    }

    /**
     * Convert an RGBA_8888 ImageProxy to a Bitmap, handling row padding and rotation.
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

        if (bitmap.getWidth() > imageProxy.getWidth()) {
            bitmap = Bitmap.createBitmap(bitmap, 0, 0, imageProxy.getWidth(), imageProxy.getHeight());
        }

        int rotationDegrees = imageProxy.getImageInfo().getRotationDegrees();
        if (rotationDegrees != 0) {
            Matrix matrix = new Matrix();
            matrix.postRotate(rotationDegrees);
            bitmap = Bitmap.createBitmap(bitmap, 0, 0, bitmap.getWidth(), bitmap.getHeight(), matrix, true);
        }

        return bitmap;
    }

    /**
     * Convert a resized bitmap into a float32 ByteBuffer normalised to [0, 1].
     * Pixel order: RGB (no alpha).
     */
    private ByteBuffer preprocessBitmap(@NonNull Bitmap bitmap) {
        ByteBuffer inputBuffer = ByteBuffer.allocateDirect(
                1 * modelInputHeight * modelInputWidth * 3 * 4);
        inputBuffer.order(ByteOrder.nativeOrder());
        inputBuffer.rewind();

        int[] pixelValues = new int[modelInputWidth * modelInputHeight];
        bitmap.getPixels(pixelValues, 0, bitmap.getWidth(), 0, 0, bitmap.getWidth(), bitmap.getHeight());

        for (int pixelValue : pixelValues) {
            int red = (pixelValue >> 16) & 0xFF;
            int green = (pixelValue >> 8) & 0xFF;
            int blue = pixelValue & 0xFF;

            inputBuffer.putFloat(red / 255.0f);
            inputBuffer.putFloat(green / 255.0f);
            inputBuffer.putFloat(blue / 255.0f);
        }

        return inputBuffer;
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
