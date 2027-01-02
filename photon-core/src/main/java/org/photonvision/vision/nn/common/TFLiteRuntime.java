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

package org.photonvision.vision.nn.common;

import java.lang.ref.Cleaner;
import java.lang.ref.Cleaner.Cleanable;
import java.util.concurrent.atomic.AtomicBoolean;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.tflite.TFLiteJNI;
import org.photonvision.tflite.TFLiteJNI.TFLiteSource;
import org.photonvision.vision.opencv.Releasable;

/**
 * Manages the native lifecycle (loading, validation, and thread-safe teardown) of a TFLite model
 * instance backed by {@link TFLiteJNI}.
 */
public class TFLiteRuntime implements Releasable {
    private static final Logger logger = new Logger(TFLiteRuntime.class, LogGroup.General);

    private static final Cleaner cleaner = Cleaner.create();

    private final Cleanable cleanable;
    private final AtomicBoolean released = new AtomicBoolean(false);

    /** Pointer to the native TFLite instance */
    private final long ptr;

    private static Runnable cleanupAction(long ptr) {
        return () -> TFLiteJNI.destroy(ptr);
    }

    /**
     * Creates and initializes a native TFLite runtime for the given model and backend.
     *
     * @param model The model to load.
     * @param backend The backend to run the model on.
     */
    public TFLiteRuntime(Model model, TFLiteSource backend) {
        String modelPath = model.getPath().toString();

        try {
            ptr =
                    TFLiteJNI.create(
                            modelPath, model.getProperties().version().ordinal(), backend.value());
        } catch (Exception e) {
            logger.error("Failed to create TFLite model from path " + modelPath, e);
            throw new RuntimeException("Failed to create TFLite model from path " + modelPath, e);
        }

        if (ptr == 0) {
            logger.error(
                    "Failed to create TFLite model from path "
                            + modelPath
                            + ". Please ensure the model is valid and compatible with the TFLite backend.");
            throw new RuntimeException("Failed to create TFLite model from path " + modelPath);
        }

        // Register the cleaner to release the native instance when it goes out of scope
        cleanable = cleaner.register(this, cleanupAction(ptr));

        logger.debug("Created TFLite runtime for model " + model.getPath().getFileName());
    }

    /**
     * Returns the native pointer for this TFLite runtime, or 0 if invalid or already released.
     *
     * @return The native pointer.
     */
    public long getPtr() {
        return isValid() ? ptr : 0;
    }

    /** Returns whether this runtime holds a valid, unreleased native instance. */
    public boolean isValid() {
        return ptr != 0 && !released.get();
    }

    /** Returns whether the loaded TFLite model is quantized. */
    public boolean isQuantized() {
        if (!isValid()) {
            throw new IllegalStateException("TFLite runtime is not valid or has been released.");
        }
        return TFLiteJNI.isQuantized(ptr);
    }

    /** Thread-safe method to release the native TFLite instance. */
    @Override
    public void release() {
        released.set(true);
        cleanable.clean();
    }
}
