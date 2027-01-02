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
            throw new IllegalArgumentException(
                    "Model file does not exist: " + modelProperties.modelPath());
        }

        if (modelProperties.resolutionHeight() != MIDAS_V2_INPUT_TENSOR_SIZE
                || modelProperties.resolutionWidth() != MIDAS_V2_INPUT_TENSOR_SIZE) {
            throw new IllegalArgumentException(
                    "Model resolution must be "
                            + MIDAS_V2_INPUT_TENSOR_SIZE
                            + "x"
                            + MIDAS_V2_INPUT_TENSOR_SIZE);
        }

        if (modelProperties.family() != NeuralNetworkModelManager.Family.RUBIK) {
            throw new IllegalArgumentException("Model family should be RUBIK");
        }

        if (modelProperties.version() != NeuralNetworkModelManager.Version.MIDAS_V2) {
            throw new IllegalArgumentException("Model version should be MIDAS_V2");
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
