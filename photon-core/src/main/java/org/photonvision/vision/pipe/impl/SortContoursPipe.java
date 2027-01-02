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

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import org.photonvision.vision.frame.FrameStaticProperties;
import org.photonvision.vision.opencv.ContourSortMode;
import org.photonvision.vision.pipe.CVPipe;
import org.photonvision.vision.target.PotentialTarget;

public class SortContoursPipe
        extends CVPipe<
                List<PotentialTarget>, List<PotentialTarget>, SortContoursPipe.SortContoursParams> {
    private final SortedPotentialTargets m_sortedTargets = new SortedPotentialTargets();

    @Override
    protected List<PotentialTarget> process(List<PotentialTarget> in) {
        Comparator<PotentialTarget> comparator;
        if (params.sortMode() != ContourSortMode.Centermost) {
            comparator = params.sortMode().getComparator();
        } else {
            // we need knowledge of camera properties to calculate this distance -- do it
            // ourselves
            comparator = Comparator.comparingDouble(this::calcSquareCenterDistance);
        }

        return m_sortedTargets.sortAndKeep(in, comparator, params.maxTargets());
    }

    private double calcSquareCenterDistance(PotentialTarget tgt) {
        return Math.hypot(
                params.frameStaticProperties().centerX - tgt.getMinAreaRect().center.x,
                params.frameStaticProperties().centerY - tgt.getMinAreaRect().center.y);
    }

    @Override
    public void release() {}

    public static record SortContoursParams(
            ContourSortMode sortMode,
            int maxTargets,
            FrameStaticProperties frameStaticProperties) {}
}
