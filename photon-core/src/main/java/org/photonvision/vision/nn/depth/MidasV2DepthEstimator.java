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

import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.tflite.TFLiteJNI;
import org.photonvision.tflite.TFLiteJNI.TFLiteSource;
import org.photonvision.vision.nn.common.Letterbox;
import org.photonvision.vision.nn.common.TFLiteRuntime;

public class MidasV2DepthEstimator implements DepthEstimator {
    private static final Logger logger = new Logger(MidasV2DepthEstimator.class, LogGroup.General);

    private final MidasV2DepthModel depthModel;
    private final TFLiteRuntime runtime;

    private final Size tensorSize =
            new Size(
                    MidasV2DepthModel.MIDAS_V2_INPUT_TENSOR_SIZE,
                    MidasV2DepthModel.MIDAS_V2_INPUT_TENSOR_SIZE);

    private final Mat letterboxed = new Mat();

    public MidasV2DepthEstimator(MidasV2DepthModel depthModel) {
        this.depthModel = depthModel;
        this.runtime = new TFLiteRuntime(depthModel, TFLiteSource.QNN);

        // The depth map is read as raw quantized (CV_8UC1) output
        if (!runtime.isQuantized()) {
            runtime.release();
            throw new UnsupportedOperationException("Model must be quantized.");
        }
    }

    @Override
    public void release() {
        runtime.release();
        letterboxed.release();
    }

    @Override
    public DepthMap depth(Mat in) {
        if (!runtime.isValid()) {
            logger.error(
                    "Depth estimator is not initialized or has already been released! Model: "
                            + depthModel.getProperties().nickname());
            return null;
        }

        Letterbox letterbox = Letterbox.resize(in, letterboxed, this.tensorSize);
        if (!letterboxed.size().equals(tensorSize)) {
            throw new RuntimeException("Letterboxed frame is not the right size!");
        }

        // Estimate depth over the letterboxed frame
        long outputTensorPtr =
                TFLiteJNI.detectDepth(runtime.getPtr(), letterboxed.getNativeObjAddr());

        if (outputTensorPtr == 0) {
            throw new RuntimeException("Could not detect depth!");
        }

        return new MidasV2DepthMap(new Mat(outputTensorPtr), letterbox);
    }
}
