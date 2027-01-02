package org.photonvision.vision.nn.depth;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.photonvision.common.configuration.NeuralNetworkModelManager;
import org.photonvision.common.configuration.NeuralNetworkModelsSettings.ModelProperties;

public class MidasV2DepthModel implements DepthModel {
    protected static final int MIDAS_V2_INPUT_TENSOR_SIZE = 256;
    public final ModelProperties modelProperties;

    public MidasV2DepthModel(ModelProperties modelProperties) {
        if (modelProperties == null) {
            throw new NullPointerException("Parameter 'modelProperties' can not be null");
        }

        if (!Files.exists(modelProperties.modelPath())) {
            throw new IllegalStateException(
                    "Model file does not exist: " + modelProperties.modelPath());
        }

        if (modelProperties.resolutionHeight() != MIDAS_V2_INPUT_TENSOR_SIZE
                || modelProperties.resolutionWidth() != MIDAS_V2_INPUT_TENSOR_SIZE) {
            throw new IllegalStateException("Resolution height and resolution width are not equal");
        }

        if (modelProperties.family() != NeuralNetworkModelManager.Family.RUBIK) {
            throw new IllegalStateException("Model family should be RUBIK");
        }

        if (modelProperties.version() != NeuralNetworkModelManager.Version.MIDAS_V2) {
            throw new IllegalStateException("Model version should be MIDAS_V2");
        }

        this.modelProperties = modelProperties;
    }

    public static ModelProperties constructDefaultModelProperties(Path modelPath) {
        return new ModelProperties(
                modelPath,
                "midas_depth_v2",
                List.of(),
                MIDAS_V2_INPUT_TENSOR_SIZE,
                MIDAS_V2_INPUT_TENSOR_SIZE,
                NeuralNetworkModelManager.Family.RUBIK,
                NeuralNetworkModelManager.Version.MIDAS_V2);
    }

    @Override
    public DepthEstimator load() {
        return new MidasV2DepthEstimator(this);
    }

    @Override
    public Path getPath() {
        return modelProperties.modelPath();
    }

    @Override
    public ModelProperties getProperties() {
        return modelProperties;
    }

    @Override
    public String toString() {
        return "MidasV2DepthModel [path=" + modelProperties + "]";
    }
}
