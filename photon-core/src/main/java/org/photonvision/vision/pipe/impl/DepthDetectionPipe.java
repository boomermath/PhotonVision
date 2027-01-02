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

package org.photonvision.vision.pipe.impl;

import org.opencv.core.Mat;
import org.photonvision.common.configuration.NeuralNetworkModelManager;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.vision.nn.depth.DepthEstimator;
import org.photonvision.vision.nn.depth.DepthMap;
import org.photonvision.vision.nn.depth.DepthModel;
import org.photonvision.vision.opencv.CVMat;
import org.photonvision.vision.pipe.CVPipe;

/**
 * Estimates relative depth over a color image. Outputs null if depth is disabled or unavailable.
 * The caller owns the returned {@link DepthMap} and must release it.
 */
public class DepthDetectionPipe
        extends CVPipe<CVMat, DepthMap, DepthDetectionPipe.DepthDetectionPipeParams> {
    private static final Logger logger =
            new Logger(DepthDetectionPipe.class, LogGroup.VisionModule);

    private DepthEstimator estimator;

    /** Set when depth fails, so we don't retry every frame. Cleared by toggling depth off. */
    private boolean failed = false;

    @Override
    protected DepthMap process(CVMat in) {
        if (!params.enabled() || estimator == null) return null;

        Mat frame = in.getMat();
        if (frame.empty()) return null;

        try {
            DepthMap depthMap = estimator.depth(frame);
            if (depthMap != null && depthMap.isEmpty()) {
                depthMap.release();
                return null;
            }
            return depthMap;
        } catch (RuntimeException e) {
            fail("Depth estimation failed", e);
            return null;
        }
    }

    @Override
    public void setParams(DepthDetectionPipeParams params) {
        super.setParams(params);

        if (!params.enabled()) {
            releaseEstimator();
            failed = false;
        } else if (estimator == null && !failed) {
            loadEstimator();
        }
    }

    private void loadEstimator() {
        try {
            estimator =
                    NeuralNetworkModelManager.getInstance()
                            .getDefaultDepthModel()
                            .map(DepthModel::load)
                            .orElse(null);
            if (estimator == null) fail("No depth model is available", null);
        } catch (RuntimeException e) {
            fail("Failed to load depth model", e);
        }
    }

    /** Disables depth without interrupting the rest of the pipeline. */
    private void fail(String message, RuntimeException cause) {
        failed = true;
        releaseEstimator();

        message += "; continuing without depth. Toggle depth off and on to retry.";
        if (cause != null) {
            logger.error(message, cause);
        } else {
            logger.error(message);
        }
    }

    private void releaseEstimator() {
        if (estimator != null) {
            estimator.release();
            estimator = null;
        }
    }

    @Override
    public void release() {
        releaseEstimator();
    }

    // Changeable if new depth models are added
    public static record DepthDetectionPipeParams(boolean enabled) {}
}
