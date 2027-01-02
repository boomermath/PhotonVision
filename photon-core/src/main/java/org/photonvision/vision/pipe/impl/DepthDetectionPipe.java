package org.photonvision.vision.pipe.impl;

import java.util.Comparator;
import java.util.IdentityHashMap;
import java.util.List;
import org.opencv.core.Mat;
import org.photonvision.common.configuration.NeuralNetworkModelManager;
import org.photonvision.vision.nn.depth.DepthEstimator;
import org.photonvision.vision.nn.depth.DepthMap;
import org.photonvision.vision.nn.depth.DepthModel;
import org.photonvision.vision.opencv.CVMat;
import org.photonvision.vision.pipe.CVPipe;
import org.photonvision.vision.target.TrackedTarget;
import org.wpilib.util.Pair;

public class DepthDetectionPipe
        extends CVPipe<
                Pair<CVMat, List<TrackedTarget>>,
                DepthMap,
                DepthDetectionPipe.DepthDetectionPipeParams> {
    private DepthEstimator estimator;

    public DepthDetectionPipe() {
        if (getParams() != null && getParams().enabled) {
            loadEstimator();
        }
    }

    private void loadEstimator() {
        estimator =
                NeuralNetworkModelManager.getInstance()
                        .getDefaultDepthModel()
                        .map(DepthModel::load)
                        .orElse(null);
    }

    @Override
    protected DepthMap process(Pair<CVMat, List<TrackedTarget>> in) {
        CVMat inputImg = in.getFirst();
        List<TrackedTarget> targets = in.getSecond();

        if (!params.enabled || estimator == null) return null;

        Mat frame = inputImg.getMat();

        if (frame.empty()) return null;

        DepthMap depthMap = estimator.depth(frame);
        if (depthMap == null || depthMap.isEmpty()) {
            if (depthMap != null) depthMap.release();
            return null;
        }

        if (targets.size() > 1) {
            // Compute each depth once, rather than on every comparison
            var depths = new IdentityHashMap<TrackedTarget, Integer>(targets.size());
            for (TrackedTarget t : targets) {
                depths.put(t, depthMap.getDepthOfArea(t.getMinAreaRect()));
            }
            targets.sort(Comparator.comparingInt((TrackedTarget t) -> depths.get(t)).reversed());
        }

        return depthMap;
    }

    @Override
    public void setParams(DepthDetectionPipeParams params) {
        if (params.enabled && (estimator == null || !estimator.isLoaded())) {
            loadEstimator();
        }

        if (!params.enabled && estimator != null && estimator.isLoaded()) {
            estimator.release();
        }

        super.setParams(params);
    }

    @Override
    public void release() {
        if (estimator != null) {
            estimator.release();
        }
    }

    // Changeable if new depth models are added
    public record DepthDetectionPipeParams(boolean enabled) {}
}
