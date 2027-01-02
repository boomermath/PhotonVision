package org.photonvision.vision.nn.depth;

import org.opencv.core.Mat;
import org.opencv.core.RotatedRect;
import org.photonvision.vision.opencv.Releasable;

public interface DepthMap extends Releasable {
    int getDepthOfArea(RotatedRect rect);

    void drawDepthMap(Mat src, Mat dst);

    boolean isEmpty();
}
