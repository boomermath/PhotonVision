/*
 * Copyright (C) Photon Vision.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

package org.photonvision.vision.nn.depth;

import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfPoint;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.RotatedRect;
import org.opencv.core.Scalar;
import org.opencv.imgproc.Imgproc;
import org.photonvision.vision.nn.common.Letterbox;

/**
 * Relative depth for one frame, backed by the raw (still quantized) CV_8UC1 model output. Larger
 * values are closer. Takes ownership of the output matrix.
 */
public class MidasV2DepthMap implements DepthMap {
    private static final Scalar MASK_ON = new Scalar(255);
    private static final double AXIS_ALIGNED_TOLERANCE_DEG = 0.1;

    /** 256x1 BGR plasma table, built once. Read-only after class initialization. */
    private static final Mat PLASMA_LUT = createPlasmaLut();

    private final Mat depth;
    private final Letterbox letterbox;

    /**
     * @param depthOutputMatrix Raw model output, the same size as the resized model input
     * @param letterbox The transform applied to the original frame before running the model
     */
    public MidasV2DepthMap(Mat depthOutputMatrix, Letterbox letterbox) {
        this.depth = depthOutputMatrix;
        this.letterbox = letterbox;
    }

    private static Mat createPlasmaLut() {
        byte[] values = new byte[256];
        for (int i = 0; i < values.length; i++) {
            values[i] = (byte) i;
        }
        Mat ramp = new Mat(256, 1, CvType.CV_8UC1);
        Mat lut = new Mat();
        ramp.put(0, 0, values);
        Imgproc.applyColorMap(ramp, lut, Imgproc.COLORMAP_PLASMA);
        ramp.release();
        return lut;
    }

    /**
     * Returns the mean quantized depth (0-255) in {@code rect}, given in original-image
     * coordinates, or 0 if it does not overlap the depth map.
     */
    @Override
    public int getDepthOfArea(RotatedRect rect) {
        if (isEmpty() || rect == null) {
            return 0;
        }

        // Transform corners, not RotatedRect size/angle: minAreaRect often returns -90 deg with
        // width and height swapped, which is wrong after an anisotropic resize.
        Point[] vertices = new Point[4];
        rect.points(vertices);
        for (int i = 0; i < vertices.length; i++) {
            vertices[i] = letterbox.toLetterboxed(vertices[i]);
        }

        int minX = Integer.MAX_VALUE;
        int minY = Integer.MAX_VALUE;
        int maxX = Integer.MIN_VALUE;
        int maxY = Integer.MIN_VALUE;
        for (Point v : vertices) {
            minX = Math.min(minX, (int) v.x);
            minY = Math.min(minY, (int) v.y);
            maxX = Math.max(maxX, (int) v.x);
            maxY = Math.max(maxY, (int) v.y);
        }

        // fillConvexPoly includes the boundary, so the max edge is inclusive
        Rect roi = clip(minX, minY, maxX + 1, maxY + 1);
        if (roi == null) {
            return 0;
        }

        Mat region = depth.submat(roi);
        try {
            double mean =
                    isAxisAligned(rect.angle)
                            ? Core.mean(region).val[0]
                            : maskedMean(region, vertices, roi);
            return (int) Math.round(mean);
        } finally {
            region.release();
        }
    }

    /** Averages {@code region} inside the polygon. Shifts {@code vertices} into ROI coordinates. */
    private static double maskedMean(Mat region, Point[] vertices, Rect roi) {
        for (Point v : vertices) {
            v.x = (int) v.x - roi.x;
            v.y = (int) v.y - roi.y;
        }

        MatOfPoint polygon = new MatOfPoint(vertices);
        Mat mask = Mat.zeros(roi.height, roi.width, CvType.CV_8UC1);
        try {
            Imgproc.fillConvexPoly(mask, polygon, MASK_ON);
            return Core.mean(region, mask).val[0];
        } finally {
            polygon.release();
            mask.release();
        }
    }

    private static boolean isAxisAligned(double angleDeg) {
        double remainder = Math.abs(angleDeg % 90);
        return remainder < AXIS_ALIGNED_TOLERANCE_DEG
                || remainder > 90 - AXIS_ALIGNED_TOLERANCE_DEG;
    }

    /**
     * Writes a BGR plasma heatmap of this depth map into {@code dst}, cropped to the original-frame
     * content of the model input and resized to {@code src}, which may be a scaled version of the
     * original frame.
     */
    @Override
    public void drawDepthMap(Mat src, Mat dst) {
        if (src == null || dst == null || src.empty()) {
            return;
        }

        Rect roi = null;
        if (!isEmpty()) {
            Rect content = letterbox.getContentRect(depth.size());
            roi = clip(content.x, content.y, content.x + content.width, content.y + content.height);
        }
        if (roi == null) {
            src.copyTo(dst);
            return;
        }

        Mat cropped = depth.submat(roi);
        Mat normalized = new Mat();
        Mat colored = new Mat();
        try {
            // Everything but the final resize runs at tensor resolution
            Core.normalize(cropped, normalized, 0, 255, Core.NORM_MINMAX, CvType.CV_8U);
            Imgproc.applyColorMap(normalized, colored, PLASMA_LUT);
            Imgproc.resize(colored, dst, src.size(), 0, 0, Imgproc.INTER_LINEAR);
        } finally {
            cropped.release();
            normalized.release();
            colored.release();
        }
    }

    /** Clips a half-open box to the depth map, returning null if nothing remains. */
    private Rect clip(int x0, int y0, int x1, int y1) {
        int left = Math.max(x0, 0);
        int top = Math.max(y0, 0);
        int width = Math.min(x1, depth.cols()) - left;
        int height = Math.min(y1, depth.rows()) - top;
        return width > 0 && height > 0 ? new Rect(left, top, width, height) : null;
    }

    @Override
    public boolean isEmpty() {
        return depth == null || depth.empty();
    }

    @Override
    public void release() {
        if (depth != null) {
            depth.release();
        }
    }
}
