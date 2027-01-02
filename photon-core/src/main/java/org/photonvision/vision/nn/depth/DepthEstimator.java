package org.photonvision.vision.nn.depth;

import org.opencv.core.Mat;
import org.photonvision.vision.opencv.Releasable;

public interface DepthEstimator extends Releasable {
    MidasV2DepthMap depth(Mat in);

    boolean isLoaded();
}
