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
import org.photonvision.vision.target.PotentialTarget;
import org.photonvision.vision.target.TrackedTarget;

/**
 * Sorts {@link PotentialTarget}s and keeps at most N of them.
 *
 * <p>Targets from the previous frame are released on the next sort. {@link TrackedTarget#release()}
 * frees contour mats, but not {@link PotentialTarget} shape memory, so the sort step has to hold
 * onto every target until then.
 */
final class SortedPotentialTargets {
    private final List<PotentialTarget> m_sorted = new ArrayList<>();

    List<PotentialTarget> sortAndKeep(
            List<PotentialTarget> in, Comparator<PotentialTarget> comparator, int maxTargets) {
        for (var oldTarget : m_sorted) {
            oldTarget.release();
        }
        m_sorted.clear();

        if (!in.isEmpty()) {
            m_sorted.addAll(in);
            m_sorted.sort(comparator);
        }

        return new ArrayList<>(m_sorted.subList(0, Math.min(m_sorted.size(), maxTargets)));
    }
}
