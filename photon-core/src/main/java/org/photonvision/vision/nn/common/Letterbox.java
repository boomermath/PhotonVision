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

package org.photonvision.vision.nn.common;

import java.util.ArrayList;
import java.util.List;
import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.RotatedRect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import org.photonvision.vision.pipe.impl.NeuralNetworkPipeResult;

public class Letterbox {
    double dx;
    double dy;
    double scaleX;
    double scaleY;

    public Letterbox(double dx, double dy, double scale) {
        this(dx, dy, scale, scale);
    }

    public Letterbox(double dx, double dy, double scaleX, double scaleY) {
        this.dx = dx;
        this.dy = dy;
        this.scaleX = scaleX;
        this.scaleY = scaleY;
    }

    /**
     * Resize the frame to the new shape and "letterbox" it.
     *
     * <p>Letterboxing is the process of resizing an image to a new shape while maintaining the
     * aspect ratio of the original image. The new image is padded with a color to fill the
     * remaining space.
     *
     * @param frame
     * @param letterboxed
     * @param newShape
     * @param color
     * @return
     */
    public static Letterbox letterbox(Mat frame, Mat letterboxed, Size newShape, Scalar color) {
        // from https://github.com/ultralytics/yolov5/issues/8427#issuecomment-1172469631
        var frameSize = frame.size();
        var r = Math.min(newShape.height / frameSize.height, newShape.width / frameSize.width);

        var newUnpad = new Size(Math.round(frameSize.width * r), Math.round(frameSize.height * r));

        resizeOrCopy(frame, letterboxed, newUnpad);

        var dw = newShape.width - newUnpad.width;
        var dh = newShape.height - newUnpad.height;

        dw /= 2;
        dh /= 2;

        int top = (int) (Math.round(dh - 0.1f));
        int bottom = (int) (Math.round(dh + 0.1f));
        int left = (int) (Math.round(dw - 0.1f));
        int right = (int) (Math.round(dw + 0.1f));
        Core.copyMakeBorder(
                letterboxed, letterboxed, top, bottom, left, right, Core.BORDER_CONSTANT, color);

        return new Letterbox(dw, dh, r);
    }

    /**
     * Resize the frame to the new shape without preserving aspect ratio.
     *
     * <p>The image is stretched to exactly {@code newShape}. No padding is added.
     *
     * @param frame input image
     * @param resized output image
     * @param newShape target size
     * @return transform describing the stretch from the original frame to the resized image
     */
    public static Letterbox resize(Mat frame, Mat resized, Size newShape) {
        var frameSize = frame.size();
        var scaleX = newShape.width / frameSize.width;
        var scaleY = newShape.height / frameSize.height;

        resizeOrCopy(frame, resized, newShape);

        return new Letterbox(0, 0, scaleX, scaleY);
    }

    private static void resizeOrCopy(Mat src, Mat dst, Size size) {
        if (!src.size().equals(size)) {
            Imgproc.resize(src, dst, size, Imgproc.INTER_LINEAR);
        } else {
            src.copyTo(dst);
        }
    }

    /**
     * Maps a point from original-frame coordinates into model-input coordinates.
     *
     * @param original Point in the original image
     * @return The same point after the letterbox or resize transform
     */
    public Point toLetterboxed(Point original) {
        return new Point(original.x * scaleX + dx, original.y * scaleY + dy);
    }

    /**
     * Maps a rotated rect from letterboxed coordinates back into original-frame coordinates.
     *
     * @param letterboxed Rect in letterboxed image space
     * @return The same rect in the original (unletterboxed) image
     */
    private RotatedRect fromLetterboxed(RotatedRect letterboxed) {
        // angle is unchanged from letterbox transformation
        return new RotatedRect(
                new Point(
                        (letterboxed.center.x - dx) / scaleX, (letterboxed.center.y - dy) / scaleY),
                new Size(letterboxed.size.width / scaleX, letterboxed.size.height / scaleY),
                letterboxed.angle);
    }

    /**
     * Returns the area of a letterboxed image that holds the original frame, excluding padding.
     *
     * @param letterboxedSize Size of the letterboxed image, including padding
     * @return Crop rect in letterboxed coordinates
     */
    public Rect getContentRect(Size letterboxedSize) {
        // Rounding matches the top/left border added by letterbox()
        return new Rect(
                (int) Math.round(dx - 0.1f),
                (int) Math.round(dy - 0.1f),
                (int) Math.round(letterboxedSize.width - 2 * dx),
                (int) Math.round(letterboxedSize.height - 2 * dy));
    }

    /**
     * Resizes the detections to the original frame size.
     *
     * @param unscaled The detections to resize
     * @return The resized detections
     */
    public List<NeuralNetworkPipeResult> resizeDetections(List<NeuralNetworkPipeResult> unscaled) {
        var ret = new ArrayList<NeuralNetworkPipeResult>(unscaled.size());

        for (var t : unscaled) {
            ret.add(
                    new NeuralNetworkPipeResult(
                            fromLetterboxed(t.bbox()), t.classIdx(), t.confidence()));
        }
        return ret;
    }
}
