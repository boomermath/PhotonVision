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

package org.photonvision.vision.pipeline.result;

import java.util.List;
import org.photonvision.vision.frame.Frame;
import org.photonvision.vision.nn.depth.DepthMap;
import org.photonvision.vision.target.TrackedTarget;

public class ObjectDetectionPipelineResult extends CVPipelineResult {
    private DepthMap depthMap;

    public ObjectDetectionPipelineResult(
            long sequenceID,
            double processingNanos,
            double fps,
            List<TrackedTarget> targets,
            Frame inputFrame,
            List<String> classNames,
            DepthMap depthMap) {
        super(sequenceID, processingNanos, fps, targets, inputFrame, classNames);
        this.depthMap = depthMap;
    }

    /** Transfers ownership of the depth map, or null if depth was not computed. */
    public DepthMap takeDepthMap() {
        DepthMap taken = depthMap;
        depthMap = null;
        return taken;
    }

    @Override
    public void release() {
        if (depthMap != null) {
            depthMap.release();
            depthMap = null;
        }
        super.release();
    }
}
