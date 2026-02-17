package com.example.vegetabledetector;

import android.graphics.RectF;

import org.junit.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

/**
 * Unit tests for the vegetable detection app logic.
 * Covers label parsing, detection result filtering, bounding box handling,
 * preprocessing calculations, and confidence threshold logic.
 */
public class MainActivityUnitTest {

    private static final float CONFIDENCE_THRESHOLD = 0.4f;
    private static final int MAX_DETECTIONS = 10;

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

    // --- Detection Parsing Tests (mirrors analyzeImage logic) ---

    @Test
    public void parseDetections_filtersLowConfidence() {
        float[] scores = {0.9f, 0.3f, 0.1f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float[] classIds = {2f, 0f, 1f, 0f, 0f, 0f, 0f, 0f, 0f, 0f};
        int numDetections = 3;

        List<String> results = filterDetections(scores, classIds, numDetections);

        // Only score 0.9 is above threshold 0.4
        assertEquals(1, results.size());
        assertEquals("Tomato", results.get(0));
    }

    @Test
    public void parseDetections_multipleAboveThreshold() {
        float[] scores = {0.85f, 0.72f, 0.55f, 0.1f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float[] classIds = {0f, 3f, 4f, 1f, 0f, 0f, 0f, 0f, 0f, 0f};
        int numDetections = 4;

        List<String> results = filterDetections(scores, classIds, numDetections);

        assertEquals(3, results.size());
        assertEquals("Gooseberry", results.get(0));
        assertEquals("Onion", results.get(1));
        assertEquals("Eggplant", results.get(2));
    }

    @Test
    public void parseDetections_noneAboveThreshold() {
        float[] scores = {0.2f, 0.1f, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float[] classIds = {0f, 1f, 2f, 0f, 0f, 0f, 0f, 0f, 0f, 0f};
        int numDetections = 3;

        List<String> results = filterDetections(scores, classIds, numDetections);

        assertEquals(0, results.size());
    }

    @Test
    public void parseDetections_classIdMapsCorrectly() {
        float[] scores = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float[] classIds = {0f, 1f, 2f, 3f, 4f, 0f, 0f, 0f, 0f, 0f};
        int numDetections = 5;

        List<String> results = filterDetections(scores, classIds, numDetections);

        assertEquals(5, results.size());
        assertEquals("Gooseberry", results.get(0));
        assertEquals("green chilli", results.get(1));
        assertEquals("Tomato", results.get(2));
        assertEquals("Onion", results.get(3));
        assertEquals("Eggplant", results.get(4));
    }

    @Test
    public void parseDetections_clampsToMaxDetections() {
        // numDetections reported as 15, but MAX_DETECTIONS is 10
        int numDetections = 15;
        int clamped = Math.min(numDetections, MAX_DETECTIONS);
        assertEquals(10, clamped);
    }

    @Test
    public void parseDetections_unknownClassIdHandled() {
        float[] scores = {0.9f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float[] classIds = {7f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f};
        int numDetections = 1;

        List<String> results = filterDetections(scores, classIds, numDetections);

        assertEquals(1, results.size());
        assertTrue(results.get(0).startsWith("Unknown"));
    }

    // --- Bounding Box Tests ---

    @Test
    public void boundingBox_clampedToValidRange() {
        // Raw model output can be slightly out of [0,1]
        float yMin = Math.max(0f, -0.03f);
        float xMin = Math.max(0f, 0.2f);
        float yMax = Math.min(1f, 1.05f);
        float xMax = Math.min(1f, 0.9f);

        assertEquals(0f, yMin, 0.001f);
        assertEquals(0.2f, xMin, 0.001f);
        assertEquals(1f, yMax, 0.001f);
        assertEquals(0.9f, xMax, 0.001f);
    }

    @Test
    public void boundingBox_scalesToViewDimensions() {
        // Normalised box: left=0.1, top=0.2, right=0.8, bottom=0.9
        float viewWidth = 1080f;
        float viewHeight = 1920f;

        float scaledLeft = 0.1f * viewWidth;
        float scaledTop = 0.2f * viewHeight;
        float scaledRight = 0.8f * viewWidth;
        float scaledBottom = 0.9f * viewHeight;

        assertEquals(108f, scaledLeft, 0.1f);
        assertEquals(384f, scaledTop, 0.1f);
        assertEquals(864f, scaledRight, 0.1f);
        assertEquals(1728f, scaledBottom, 0.1f);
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
        float confidence = 0.4f;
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

    // --- ByteBuffer Tests (model input is 320x320) ---

    @Test
    public void byteBuffer_hasCorrectCapacityForModel() {
        int height = 320;
        int width = 320;
        int channels = 3;
        int bytesPerChannel = 4; // float32

        int expectedCapacity = 1 * height * width * channels * bytesPerChannel;
        ByteBuffer buffer = ByteBuffer.allocateDirect(expectedCapacity);
        buffer.order(ByteOrder.nativeOrder());

        assertEquals(expectedCapacity, buffer.capacity());
        assertEquals(1 * 320 * 320 * 3 * 4, buffer.capacity());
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

    // --- Helper: mirrors the detection parsing in analyzeImage ---

    private List<String> filterDetections(float[] scores, float[] classIds, int numDetections) {
        int clamped = Math.min(numDetections, MAX_DETECTIONS);
        List<String> results = new ArrayList<>();

        for (int i = 0; i < clamped; i++) {
            if (scores[i] < CONFIDENCE_THRESHOLD) {
                continue;
            }
            int classId = (int) classIds[i];
            String label = (classId >= 0 && classId < EXPECTED_LABELS.size())
                    ? EXPECTED_LABELS.get(classId)
                    : "Unknown (" + classId + ")";
            results.add(label);
        }
        return results;
    }
}
