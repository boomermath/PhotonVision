package org.photonvision.vision.nn.objects;

import org.photonvision.vision.nn.Model;

public interface ObjectDetectionModel extends Model {
    ObjectDetector load();
}
