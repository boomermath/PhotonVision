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

package org.photonvision.vision.nn.objects;

import java.awt.Color;
import java.util.List;
import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.common.util.ColorHelper;
import org.photonvision.tflite.TFLiteJNI;
import org.photonvision.tflite.TFLiteJNI.TFLiteSource;
import org.photonvision.vision.nn.common.Letterbox;
import org.photonvision.vision.nn.common.TFLiteRuntime;
import org.photonvision.vision.pipe.impl.NeuralNetworkPipeResult;

/** Manages an object detector using the TFLite backend. */
public class TFLiteObjectDetector implements ObjectDetector {
    private static final Logger logger = new Logger(TFLiteObjectDetector.class, LogGroup.General);

    private final TFLiteRuntime runtime;

    private final TFLiteModel model;

    private final Size inputSize;

    private final Mat letterboxed = new Mat();

    /** Returns the model in use by this detector. */
    @Override
    public TFLiteModel getModel() {
        return model;
    }

    /**
     * Creates a new TFLite detector from the given model.
     *
     * @param model The model to create the detector from.
     * @param backend The backend to run the detector on.
     */
    public TFLiteObjectDetector(TFLiteModel model, TFLiteSource backend) {
        this.model = model;
        this.inputSize =
                new Size(model.properties.resolutionWidth(), model.properties.resolutionHeight());

        this.runtime = new TFLiteRuntime(model, backend);
        if (!runtime.isQuantized()) {
            runtime.release();
            throw new UnsupportedOperationException("Model must be quantized.");
        }
    }

    /**
     * Returns the classes that the detector can detect
     *
     * @return The classes
     */
    @Override
    public List<String> getClasses() {
        return model.properties.labels();
    }

    /**
     * Detects objects in the given input image using the TFLite detector.
     *
     * @param in The input image to perform object detection on.
     * @param nmsThresh The threshold value for non-maximum suppression.
     * @param boxThresh The threshold value for bounding box detection.
     * @return A list of NeuralNetworkPipeResult objects representing the detected objects. Returns
     *     an empty list if the detector is not initialized or if no objects are detected.
     */
    @Override
    public List<NeuralNetworkPipeResult> detect(Mat in, double nmsThresh, double boxThresh) {
        if (!runtime.isValid()) {
            logger.error(
                    "Detector is not initialized or has already been released! Model: "
                            + model.modelFile.getName());
            return null;
        }

        // Resize the frame to the input size of the model
        Letterbox scale =
                Letterbox.letterbox(
                        in, letterboxed, this.inputSize, ColorHelper.colorToScalar(Color.GRAY));
        if (!letterboxed.size().equals(this.inputSize)) {
            throw new RuntimeException("Letterboxed frame is not the right size!");
        }

        // Detect objects in the letterboxed frame
        var results =
                TFLiteJNI.detectObjects(
                        runtime.getPtr(), letterboxed.getNativeObjAddr(), boxThresh, nmsThresh);

        if (results == null) {
            return List.of();
        }

        return scale.resizeDetections(
                List.of(results).stream()
                        .map(it -> new NeuralNetworkPipeResult(it.rect, it.class_id, it.conf))
                        .toList());
    }

    /** Thread-safe method to release the detector. */
    @Override
    public void release() {
        runtime.release();
        letterboxed.release();
    }
}
