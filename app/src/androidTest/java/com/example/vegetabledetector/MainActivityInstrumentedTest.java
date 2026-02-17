package com.example.vegetabledetector;

import android.content.Context;

import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;

import org.junit.Test;
import org.junit.runner.RunWith;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.List;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

/**
 * Instrumented tests that run on an Android device/emulator.
 * These verify that the model and label assets are correctly bundled
 * and that the TFLite interpreter can load the model.
 */
@RunWith(AndroidJUnit4.class)
public class MainActivityInstrumentedTest {

    @Test
    public void appContext_hasCorrectPackageName() {
        Context appContext = InstrumentationRegistry.getInstrumentation().getTargetContext();
        assertEquals("com.example.vegetabledetector", appContext.getPackageName());
    }

    @Test
    public void labelFile_existsInAssets() throws IOException {
        Context context = InstrumentationRegistry.getInstrumentation().getTargetContext();
        InputStream inputStream = context.getAssets().open("label.txt");
        assertNotNull(inputStream);
        inputStream.close();
    }

    @Test
    public void labelFile_containsFiveLabels() throws IOException {
        Context context = InstrumentationRegistry.getInstrumentation().getTargetContext();
        List<String> labels = loadLabelsFromAssets(context);
        assertEquals(5, labels.size());
    }

    @Test
    public void labelFile_containsExpectedLabels() throws IOException {
        Context context = InstrumentationRegistry.getInstrumentation().getTargetContext();
        List<String> labels = loadLabelsFromAssets(context);

        assertTrue(labels.contains("Gooseberry"));
        assertTrue(labels.contains("green chilli"));
        assertTrue(labels.contains("Tomato"));
        assertTrue(labels.contains("Onion"));
        assertTrue(labels.contains("Eggplant"));
    }

    @Test
    public void labelFile_hasNoEmptyLabels() throws IOException {
        Context context = InstrumentationRegistry.getInstrumentation().getTargetContext();
        List<String> labels = loadLabelsFromAssets(context);

        for (String label : labels) {
            assertFalse("Label should not be empty", label.isEmpty());
        }
    }

    @Test
    public void modelFile_existsInAssets() throws IOException {
        Context context = InstrumentationRegistry.getInstrumentation().getTargetContext();
        InputStream inputStream = context.getAssets().open("model.tflite");
        assertNotNull(inputStream);

        // Verify file has content (model should be at least a few KB)
        int fileSize = inputStream.available();
        assertTrue("Model file should not be empty", fileSize > 0);
        inputStream.close();
    }

    @Test
    public void tfliteModel_canBeLoaded() throws IOException {
        Context context = InstrumentationRegistry.getInstrumentation().getTargetContext();
        org.tensorflow.lite.Interpreter interpreter = null;

        try {
            java.io.FileInputStream fileInputStream = new java.io.FileInputStream(
                    context.getAssets().openFd("model.tflite").getFileDescriptor());
            java.nio.channels.FileChannel fileChannel = fileInputStream.getChannel();
            long startOffset = context.getAssets().openFd("model.tflite").getStartOffset();
            long declaredLength = context.getAssets().openFd("model.tflite").getDeclaredLength();
            java.nio.MappedByteBuffer modelBuffer = fileChannel.map(
                    java.nio.channels.FileChannel.MapMode.READ_ONLY, startOffset, declaredLength);

            interpreter = new org.tensorflow.lite.Interpreter(modelBuffer);
            assertNotNull(interpreter);

            // Verify input tensor shape
            int[] inputShape = interpreter.getInputTensor(0).shape();
            assertEquals("Input should be 4-dimensional [batch, height, width, channels]",
                    4, inputShape.length);
            assertEquals("Batch size should be 1", 1, inputShape[0]);
            assertEquals("Should have 3 channels (RGB)", 3, inputShape[3]);

            // Verify model input is 320x320
            assertEquals("Input height should be 320", 320, inputShape[1]);
            assertEquals("Input width should be 320", 320, inputShape[2]);

            // Verify this is an object detection model with 4 output tensors
            int outputTensorCount = interpreter.getOutputTensorCount();
            assertEquals("Object detection model should have 4 output tensors",
                    4, outputTensorCount);

            // Output[0]: scores [1, 10]
            int[] scoresShape = interpreter.getOutputTensor(0).shape();
            assertEquals(2, scoresShape.length);
            assertEquals(10, scoresShape[1]);

            // Output[1]: boxes [1, 10, 4]
            int[] boxesShape = interpreter.getOutputTensor(1).shape();
            assertEquals(3, boxesShape.length);
            assertEquals(10, boxesShape[1]);
            assertEquals(4, boxesShape[2]);

        } finally {
            if (interpreter != null) {
                interpreter.close();
            }
        }
    }

    private List<String> loadLabelsFromAssets(Context context) throws IOException {
        List<String> labels = new ArrayList<>();
        BufferedReader reader = new BufferedReader(
                new InputStreamReader(context.getAssets().open("label.txt")));
        String line;
        while ((line = reader.readLine()) != null) {
            String trimmed = line.trim();
            if (!trimmed.isEmpty()) {
                labels.add(trimmed);
            }
        }
        reader.close();
        return labels;
    }
}
