package com.example.vegetabledetector;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.View;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import java.util.ArrayList;
import java.util.List;

/**
 * Custom view that draws bounding boxes and labels on top of the camera preview.
 * Call {@link #setDetections(List)} to update the drawn boxes.
 */
public class OverlayView extends View {

    private static final int[] BOX_COLORS = {
            Color.rgb(76, 175, 80),   // green
            Color.rgb(255, 152, 0),   // orange
            Color.rgb(33, 150, 243),  // blue
            Color.rgb(233, 30, 99),   // pink
            Color.rgb(156, 39, 176),  // purple
    };

    private final Paint boxPaint;
    private final Paint textPaint;
    private final Paint textBackgroundPaint;
    private List<DetectionResult> detections = new ArrayList<>();

    public OverlayView(Context context, @Nullable AttributeSet attrs) {
        super(context, attrs);

        boxPaint = new Paint();
        boxPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setStrokeWidth(6f);
        boxPaint.setAntiAlias(true);

        textPaint = new Paint();
        textPaint.setColor(Color.WHITE);
        textPaint.setTextSize(42f);
        textPaint.setAntiAlias(true);
        textPaint.setFakeBoldText(true);

        textBackgroundPaint = new Paint();
        textBackgroundPaint.setStyle(Paint.Style.FILL);
        textBackgroundPaint.setAntiAlias(true);
    }

    /**
     * Update the list of detections to draw. Triggers a redraw.
     *
     * @param detections list of detection results with normalised bounding boxes (0-1 range)
     */
    public void setDetections(@NonNull List<DetectionResult> detections) {
        this.detections = detections;
        postInvalidate();
    }

    @Override
    protected void onDraw(@NonNull Canvas canvas) {
        super.onDraw(canvas);

        int viewWidth = getWidth();
        int viewHeight = getHeight();

        for (DetectionResult detection : detections) {
            int colorIndex = detection.getClassId() % BOX_COLORS.length;
            int color = BOX_COLORS[colorIndex];
            boxPaint.setColor(color);
            textBackgroundPaint.setColor(color);

            // Scale normalised box coordinates to view dimensions
            RectF normalizedBox = detection.getBoundingBox();
            RectF scaledBox = new RectF(
                    normalizedBox.left * viewWidth,
                    normalizedBox.top * viewHeight,
                    normalizedBox.right * viewWidth,
                    normalizedBox.bottom * viewHeight
            );

            // Draw bounding box
            canvas.drawRect(scaledBox, boxPaint);

            // Draw label background + text above the box
            String labelText = detection.toString();
            float textWidth = textPaint.measureText(labelText);
            float textHeight = 42f;
            float labelPadding = 8f;

            float labelTop = Math.max(scaledBox.top - textHeight - labelPadding * 2, 0);
            canvas.drawRect(
                    scaledBox.left,
                    labelTop,
                    scaledBox.left + textWidth + labelPadding * 2,
                    labelTop + textHeight + labelPadding * 2,
                    textBackgroundPaint
            );

            canvas.drawText(
                    labelText,
                    scaledBox.left + labelPadding,
                    labelTop + textHeight + labelPadding / 2,
                    textPaint
            );
        }
    }
}
