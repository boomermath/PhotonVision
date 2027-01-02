package org.photonvision.vision.nn.depth;

import java.awt.*;
import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.common.util.ColorHelper;
import org.photonvision.tflite.TFLiteJNI;
import org.photonvision.tflite.TFLiteJNI.TFLiteSource;
import org.photonvision.vision.nn.TFLiteRuntime;
import org.photonvision.vision.nn.objects.Letterbox;

public class MidasV2DepthEstimator implements DepthEstimator {
    private final Logger logger = new Logger(MidasV2DepthEstimator.class, LogGroup.General);
    private final MidasV2DepthModel depthModel;
    private final TFLiteRuntime runtime;

    private Size tensorSize =
            new Size(
                    MidasV2DepthModel.MIDAS_V2_INPUT_TENSOR_SIZE,
                    MidasV2DepthModel.MIDAS_V2_INPUT_TENSOR_SIZE);

    private Mat letterboxed = new Mat();

    public MidasV2DepthEstimator(MidasV2DepthModel depthModel) {
        this.depthModel = depthModel;
        this.runtime = new TFLiteRuntime(depthModel, TFLiteSource.QNN);
    }

    @Override
    public void release() {
        runtime.release();
    }

    @Override
    public MidasV2DepthMap depth(Mat in) {
        if (!runtime.isValid()) {
            logger.error(
                    "Detector for is not initialized or has already been released! Model: "
                            + depthModel.getProperties().nickname());
            return null;
        }

        Letterbox scale =
                Letterbox.letterbox(
                        in, letterboxed, this.tensorSize, ColorHelper.colorToScalar(Color.GRAY));
        if (!letterboxed.size().equals(tensorSize)) {
            throw new RuntimeException("Letterboxed frame is not the right size!");
        }

        // Detect objects in the letterboxed frame
        long outputTensorPtr =
                TFLiteJNI.detectDepth(runtime.getPtr(), letterboxed.getNativeObjAddr());

        if (outputTensorPtr == 0) {
            throw new RuntimeException("Could not detect depth!");
        }

        Mat outputTensorMatrix = new Mat(outputTensorPtr);

        return new MidasV2DepthMap(outputTensorMatrix, scale);
    }

    @Override
    public boolean isLoaded() {
        return runtime.isValid();
    }
}
