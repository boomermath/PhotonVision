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
import org.photonvision.vision.opencv.Releasable;

public interface DepthEstimator extends Releasable {
    /**
     * Estimates relative depth over a color image.
     *
     * @param in The image to run on
     * @return The depth map, owned by the caller, or null if the estimator is not loaded
     */
    DepthMap depth(Mat in);

    boolean isLoaded();
}
