package org.photonvision.vision.nn.depth;

import org.photonvision.vision.nn.Model;

public interface DepthModel extends Model {
    DepthEstimator load();
}
