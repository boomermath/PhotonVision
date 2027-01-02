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

import java.util.Comparator;
import java.util.IdentityHashMap;
import java.util.List;
import org.photonvision.vision.nn.depth.DepthMap;
import org.photonvision.vision.pipe.CVPipe;
import org.photonvision.vision.target.PotentialTarget;
import org.wpilib.util.Pair;

/**
 * Sorts targets closest-first using a depth map, keeping at most the configured number of targets.
 * Used in place of {@link SortContoursPipe} when depth is available.
 */
public class SortByDepthPipe
        extends CVPipe<
                Pair<DepthMap, List<PotentialTarget>>,
                List<PotentialTarget>,
                SortByDepthPipe.SortByDepthParams> {
    private final SortedPotentialTargets m_sortedTargets = new SortedPotentialTargets();

    @Override
    protected List<PotentialTarget> process(Pair<DepthMap, List<PotentialTarget>> in) {
        DepthMap depthMap = in.getFirst();
        List<PotentialTarget> targets = in.getSecond();

        // Compute each depth once, rather than on every comparison
        IdentityHashMap<PotentialTarget, Integer> depths = new IdentityHashMap<>(targets.size());
        for (PotentialTarget target : targets) {
            depths.put(target, depthMap.getDepthOfArea(target.getMinAreaRect()));
        }

        Comparator<PotentialTarget> comparator = Comparator.<PotentialTarget>comparingInt(depths::get).reversed();

        // Larger values are closer
        return m_sortedTargets.sortAndKeep(
                targets,  comparator, params.maxTargets());
    }

    @Override
    public void release() {}

    public static record SortByDepthParams(int maxTargets) {}
}
