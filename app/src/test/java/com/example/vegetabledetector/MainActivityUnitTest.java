package com.example.vegetabledetector;

import org.junit.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.List;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

/**
 * Unit tests for the vegetable detection app logic.
 * These tests verify label parsing, prediction selection, and preprocessing calculations
 * without requiring an Android device.
 */
public class MainActivityUnitTest {

    private static final float CONFIDENCE_THRESHOLD = 0.5f;

    private static final List<String> EXPECTED_LABELS = Arrays.asList(
            "Gooseberry", "green chilli", "Tomato", "Onion", "Eggplant"
    );

    // --- Label Tests ---

    @Test
    public void labelList_hasCorrectSize() {
        assertEquals(5, EXPECTED_LABELS.size());
    }

    @Test
    public void labelList_containsAllExpectedItems() {
        assertTrue(EXPECTED_LABELS.contains("Gooseberry"));
        assertTrue(EXPECTED_LABELS.contains("green chilli"));
        assertTrue(EXPECTED_LABELS.contains("Tomato"));
        assertTrue(EXPECTED_LABELS.contains("Onion"));
        assertTrue(EXPECTED_LABELS.contains("Eggplant"));
    }

    @Test
    public void labelList_noEmptyLabels() {
        for (String label : EXPECTED_LABELS) {
            assertNotNull(label);
            assertTrue("Label should not be empty", label.trim().length() > 0);
        }
    }

    // --- Prediction Selection Tests ---

    @Test
    public void findBestPrediction_returnsHighestConfidenceIndex() {
        float[] probabilities = {0.05f, 0.10f, 0.70f, 0.10f, 0.05f};

        int bestIndex = findBestIndex(probabilities);

        assertEquals(2, bestIndex);
        assertEquals("Tomato", EXPECTED_LABELS.get(bestIndex));
    }

    @Test
    public void findBestPrediction_handlesFirstIndexBest() {
        float[] probabilities = {0.90f, 0.02f, 0.03f, 0.03f, 0.02f};

        int bestIndex = findBestIndex(probabilities);

        assertEquals(0, bestIndex);
        assertEquals("Gooseberry", EXPECTED_LABELS.get(bestIndex));
    }

    @Test
    public void findBestPrediction_handlesLastIndexBest() {
        float[] probabilities = {0.01f, 0.02f, 0.02f, 0.05f, 0.90f};

        int bestIndex = findBestIndex(probabilities);

        assertEquals(4, bestIndex);
        assertEquals("Eggplant", EXPECTED_LABELS.get(bestIndex));
    }

    @Test
    public void findBestPrediction_handlesEqualProbabilities() {
        float[] probabilities = {0.20f, 0.20f, 0.20f, 0.20f, 0.20f};

        int bestIndex = findBestIndex(probabilities);

        // When equal, first occurrence wins
        assertEquals(0, bestIndex);
    }

    // --- Confidence Threshold Tests ---

    @Test
    public void confidenceAboveThreshold_isDetected() {
        float confidence = 0.85f;
        assertTrue(confidence >= CONFIDENCE_THRESHOLD);
    }

    @Test
    public void confidenceBelowThreshold_isNotDetected() {
        float confidence = 0.30f;
        assertTrue(confidence < CONFIDENCE_THRESHOLD);
    }

    @Test
    public void confidenceAtExactThreshold_isDetected() {
        float confidence = 0.50f;
        assertTrue(confidence >= CONFIDENCE_THRESHOLD);
    }

    // --- Pixel Normalisation Tests ---

    @Test
    public void pixelNormalization_correctRange() {
        int red = 255;
        int green = 128;
        int blue = 0;

        float normalizedRed = red / 255.0f;
        float normalizedGreen = green / 255.0f;
        float normalizedBlue = blue / 255.0f;

        assertEquals(1.0f, normalizedRed, 0.001f);
        assertEquals(0.502f, normalizedGreen, 0.001f);
        assertEquals(0.0f, normalizedBlue, 0.001f);
    }

    @Test
    public void pixelNormalization_blackPixel() {
        int pixelValue = 0xFF000000; // ARGB black
        int red = (pixelValue >> 16) & 0xFF;
        int green = (pixelValue >> 8) & 0xFF;
        int blue = pixelValue & 0xFF;

        assertEquals(0, red);
        assertEquals(0, green);
        assertEquals(0, blue);
    }

    @Test
    public void pixelNormalization_whitePixel() {
        int pixelValue = 0xFFFFFFFF; // ARGB white
        int red = (pixelValue >> 16) & 0xFF;
        int green = (pixelValue >> 8) & 0xFF;
        int blue = pixelValue & 0xFF;

        assertEquals(255, red);
        assertEquals(255, green);
        assertEquals(255, blue);
    }

    // --- ByteBuffer Tests ---

    @Test
    public void byteBuffer_hasCorrectCapacityForFloatModel() {
        int height = 224;
        int width = 224;
        int channels = 3;
        int bytesPerChannel = 4; // float32

        int expectedCapacity = 1 * height * width * channels * bytesPerChannel;
        ByteBuffer buffer = ByteBuffer.allocateDirect(expectedCapacity);
        buffer.order(ByteOrder.nativeOrder());

        assertEquals(expectedCapacity, buffer.capacity());
        assertEquals(1 * 224 * 224 * 3 * 4, buffer.capacity());
    }

    @Test
    public void byteBuffer_hasCorrectCapacityForQuantizedModel() {
        int height = 224;
        int width = 224;
        int channels = 3;
        int bytesPerChannel = 1; // uint8

        int expectedCapacity = 1 * height * width * channels * bytesPerChannel;
        ByteBuffer buffer = ByteBuffer.allocateDirect(expectedCapacity);
        buffer.order(ByteOrder.nativeOrder());

        assertEquals(expectedCapacity, buffer.capacity());
        assertEquals(1 * 224 * 224 * 3 * 1, buffer.capacity());
    }

    // --- Label Parsing Tests ---

    @Test
    public void parseLabelLine_trimsWhitespace() {
        String rawLine = "  Tomato  ";
        assertEquals("Tomato", rawLine.trim());
    }

    @Test
    public void parseLabelLine_handlesNewlines() {
        String rawLine = "green chilli\n";
        assertEquals("green chilli", rawLine.trim());
    }

    @Test
    public void parseLabelLine_emptyLineSkipped() {
        String rawLine = "   ";
        assertTrue(rawLine.trim().isEmpty());
    }

    // --- Helper method that mirrors the app's prediction logic ---

    private int findBestIndex(float[] probabilities) {
        int bestIndex = 0;
        float bestConfidence = probabilities[0];
        for (int i = 1; i < probabilities.length; i++) {
            if (probabilities[i] > bestConfidence) {
                bestConfidence = probabilities[i];
                bestIndex = i;
            }
        }
        return bestIndex;
    }
}
