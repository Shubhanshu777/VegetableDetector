package com.example.vegetabledetector;

import android.graphics.RectF;

import androidx.annotation.NonNull;

/**
 * Represents a single object detection result from the TFLite model.
 * Contains the bounding box, class label, and confidence score.
 */
public class DetectionResult {

    private final RectF boundingBox;
    private final String label;
    private final float confidence;
    private final int classId;

    public DetectionResult(@NonNull RectF boundingBox, @NonNull String label, int classId, float confidence) {
        this.boundingBox = boundingBox;
        this.label = label;
        this.classId = classId;
        this.confidence = confidence;
    }

    @NonNull
    public RectF getBoundingBox() {
        return boundingBox;
    }

    @NonNull
    public String getLabel() {
        return label;
    }

    public int getClassId() {
        return classId;
    }

    public float getConfidence() {
        return confidence;
    }

    @NonNull
    @Override
    public String toString() {
        return label + " (" + String.format("%.1f%%", confidence * 100) + ")";
    }
}
