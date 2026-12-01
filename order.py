#!/usr/bin/env python3
"""
Frame Order Reconstruction

Reconstructs the chronological order of shuffled video frames using computer
vision techniques: color/grayscale histograms, ORB feature matching, and
sequence optimization with chronological direction determination.

Usage:
    python order.py /path/to/frames/

Output:
    Frame filenames, one per line, in best-guess chronological order.
    Nothing else is printed to stdout. Diagnostics go to stderr.
"""

import sys
import os
import math
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FEATURE_SIZE = (128, 128)
COARSE_SIZE = (48, 48)
ORB_MAX_FEATURES = 500
ORB_SCALE_FACTOR = 1.2
ORB_LEVELS = 8
HIST_BINS = 32
ORB_MIN_MATCHES = 8
W_HIST = 0.25
W_ORB = 0.30
W_COARSE = 0.15
W_INTENSITY = 0.30
BEAM_WIDTH = 12
BEAM_DEPTH = 6
TWO_OPT_MAX_ITER = 200


def load_frames(frame_dir):
    """Load all PNG frames from the given directory.

    Returns a list of dicts with keys: name, path, rgb, gray.
    Exits with error if any image is unreadable, since every frame must
    appear exactly once in the output.
    """
    if not os.path.isdir(frame_dir):
        print(f"Error: not a directory: {frame_dir}", file=sys.stderr)
        sys.exit(1)

    names = sorted(
        n for n in os.listdir(frame_dir)
        if n.lower().endswith('.png')
    )

    frames = []
    for name in names:
        path = os.path.join(frame_dir, name)
        try:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                print(f"Error: unreadable image: {path}", file=sys.stderr)
                sys.exit(1)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            frames.append({
                'name': name,
                'path': path,
                'rgb': img,
                'gray': gray,
            })
        except Exception as e:
            print(f"Error: error reading {path}: {e}", file=sys.stderr)
            sys.exit(1)

    return frames


def extract_features(frame):
    """Extract compact features from a frame for similarity comparison."""
    gray = frame['gray']
    rgb = frame['rgb']

    gray_small = cv2.resize(gray, FEATURE_SIZE, interpolation=cv2.INTER_AREA)
    rgb_small = cv2.resize(rgb, FEATURE_SIZE, interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(rgb_small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None,
                        [HIST_BINS, HIST_BINS, HIST_BINS],
                        [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist, norm_type=cv2.NORM_L2)
    hist = hist.flatten()

    gray_hist = cv2.calcHist([gray_small], [0], None,
                             [HIST_BINS], [0, 256])
    cv2.normalize(gray_hist, gray_hist, norm_type=cv2.NORM_L2)
    gray_hist = gray_hist.flatten()

    coarse = cv2.resize(gray, COARSE_SIZE, interpolation=cv2.INTER_AREA)
    coarse = coarse.astype(np.float32).flatten()
    coarse = coarse - coarse.mean()
    norm = np.linalg.norm(coarse)
    if norm > 0:
        coarse = coarse / norm

    orb = cv2.ORB_create(
        nfeatures=ORB_MAX_FEATURES,
        scaleFactor=ORB_SCALE_FACTOR,
        nlevels=ORB_LEVELS,
    )
    keypoints, descriptors = orb.detectAndCompute(gray_small, None)

    return {
        'hist': hist,
        'gray_hist': gray_hist,
        'coarse': coarse,
        'keypoints': keypoints,
        'descriptors': descriptors,
    }


def histogram_distance(h1, h2):
    """Histogram correlation distance (0 = identical, 2 = opposite)."""
    corr = cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)
    return float(max(0.0, min(2.0, 1.0 - corr)))


def orb_distance(desc1, desc2, kp1, kp2):
    """ORB feature matching distance."""
    if desc1 is None or desc2 is None:
        return 0.5

    if len(desc1) == 0 or len(desc2) == 0:
        return 0.5

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        matches = bf.knnMatch(desc1, desc2, k=2)
    except cv2.error:
        return 0.5

    good = 0
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < 0.75 * n.distance:
                good += 1
        elif len(match_pair) == 1:
            good += 1

    total = min(len(desc1), len(desc2))
    if total == 0:
        return 0.5

    match_ratio = good / total
    if good < ORB_MIN_MATCHES:
        return 0.5

    return 1.0 - match_ratio


def coarse_distance(c1, c2):
    """Normalized Euclidean distance between coarse grayscale vectors."""
    diff = c1 - c2
    return float(np.linalg.norm(diff) / np.sqrt(len(c1)))


def intensity_distance(f1, f2):
    """Normalized absolute difference in mean pixel intensity.

    Returns 0 for identical mean intensity, up to 1 for maximal difference.
    """
    i1 = float(np.mean(f1['gray']))
    i2 = float(np.mean(f2['gray']))
    return abs(i1 - i2) / 255.0


def compute_dissimilarity(f1, f2, feats1, feats2):
    """Compute combined dissimilarity between two frames."""
    d_hist = 0.5 * histogram_distance(feats1['hist'], feats2['hist'])
    d_hist += 0.5 * histogram_distance(feats1['gray_hist'], feats2['gray_hist'])

    d_orb = orb_distance(
        feats1['descriptors'], feats2['descriptors'],
        feats1['keypoints'], feats2['keypoints']
    )

    d_coarse = coarse_distance(feats1['coarse'], feats2['coarse'])

    d_int = intensity_distance(f1, f2)

    dissimilarity = (W_HIST * d_hist +
                     W_ORB * d_orb +
                     W_COARSE * d_coarse +
                     W_INTENSITY * d_int)
    return dissimilarity


def compute_dissimilarity_matrix(frames, features):
    """Compute the full N x N dissimilarity matrix."""
    n = len(frames)
    D = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        fi = frames[i]
        fei = features[i]
        for j in range(i + 1, n):
            d = compute_dissimilarity(fi, frames[j], fei, features[j])
            D[i, j] = d
            D[j, i] = d

    return D


def greedy_path_from(D, start):
    """Build a path greedily by always going to the nearest unvisited neighbor."""
    n = len(D)
    visited = [False] * n
    path = [start]
    visited[start] = True

    current = start
    for _ in range(n - 1):
        best_next = -1
        best_dist = np.inf
        row = D[current]
        for j in range(n):
            if not visited[j] and row[j] < best_dist:
                best_dist = row[j]
                best_next = j
        if best_next == -1:
            break
        path.append(best_next)
        visited[best_next] = True
        current = best_next

    return path


def path_cost(D, path):
    """Total dissimilarity cost of a path."""
    cost = 0.0
    for i in range(len(path) - 1):
        cost += D[path[i], path[i + 1]]
    return cost


def two_opt(D, path, max_iterations=TWO_OPT_MAX_ITER):
    """Improve a path using 2-opt swaps."""
    best = list(path)
    best_cost = path_cost(D, best)
    n = len(best)

    for _ in range(max_iterations):
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                if j - i == 1:
                    continue
                new_path = best[:i] + best[i:j][::-1] + best[j:]
                new_cost = path_cost(D, new_path)
                if new_cost < best_cost - 1e-12:
                    best = new_path
                    best_cost = new_cost
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    return best


def _complete_from_endpoint(path, visited, D):
    """Complete a partial path from its endpoint using the actual visited set.
    
    Starting from path[-1], repeatedly add the nearest unvisited neighbor
    until all nodes are visited. This preserves the already-visited nodes
    from the partial path, unlike greedy_path_from which restarts from start.
    """
    n = len(D)
    # Start from the endpoint, with all nodes in path already visited
    current = path[-1]
    completed = list(path)
    visited_set = set(visited)  # copy
    
    for _ in range(n - len(path)):
        best_next = -1
        best_dist = np.inf
        row = D[current]
        for j in range(n):
            if j not in visited_set and row[j] < best_dist:
                best_dist = row[j]
                best_next = j
        if best_next == -1:
            break
        visited_set.add(best_next)
        completed.append(best_next)
        current = best_next
    
    return completed


def beam_search_path(D, start, beam_width=BEAM_WIDTH, beam_depth=BEAM_DEPTH):
    """Beam search for a low-cost path starting from a given node."""
    n = len(D)
    if n <= 1:
        return [start]

    beams = [([start], {start}, 0.0)]

    for _ in range(min(beam_depth, n - 1)):
        candidates = []
        for path, visited, cost in beams:
            current = path[-1]
            for j in range(n):
                if j not in visited:
                    new_path = path + [j]
                    new_visited = visited | {j}
                    new_cost = cost + D[current, j]
                    candidates.append((new_path, new_visited, new_cost))

        if not candidates:
            break

        candidates.sort(key=lambda x: x[2])
        beams = candidates[:beam_width]

    best_path = None
    best_cost = np.inf
    for path, visited, cost in beams:
        if len(path) == n:
            complete_path = path
            complete_cost = cost
        else:
            # Complete from the endpoint with the actual visited set
            complete_path = _complete_from_endpoint(path, visited, D)
            complete_cost = path_cost(D, complete_path)
        if complete_cost < best_cost:
            best_cost = complete_cost
            best_path = complete_path

    return best_path


def find_best_path(D):
    """Find the best ordering of frames."""
    n = len(D)
    if n == 0:
        return []
    if n == 1:
        return [0]
    if n == 2:
        return [0, 1] if D[0, 1] <= D[1, 0] else [1, 0]

    min_dists = []
    for i in range(n):
        row = D[i].copy()
        row[i] = np.inf
        min_dists.append(row.min())
    min_dists = np.array(min_dists)

    n_candidates = min(n, max(8, n // 4))
    endpoint_order = np.argsort(min_dists)[::-1]
    candidates = endpoint_order[:n_candidates].tolist()

    for idx in np.argsort(min_dists)[:n_candidates]:
        if idx not in candidates and len(candidates) < n:
            candidates.append(int(idx))

    best_path = None
    best_cost = np.inf

    for start in candidates:
        path = beam_search_path(D, start)
        path = two_opt(D, path)
        cost = path_cost(D, path)
        if cost < best_cost:
            best_cost = cost
            best_path = path

    return best_path


def estimate_motion_direction(gray1, gray2):
    """Estimate the dominant motion direction between two grayscale images."""
    orb = cv2.ORB_create(nfeatures=200)
    kp1, desc1 = orb.detectAndCompute(gray1, None)
    kp2, desc2 = orb.detectAndCompute(gray2, None)

    if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) == 0:
        return (0.0, 0.0)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    try:
        matches = bf.match(desc1, desc2)
    except cv2.error:
        return (0.0, 0.0)

    if len(matches) < 5:
        return (0.0, 0.0)

    dxs = []
    dys = []
    for m in matches:
        p1 = kp1[m.queryIdx].pt
        p2 = kp2[m.trainIdx].pt
        dxs.append(p2[0] - p1[0])
        dys.append(p2[1] - p1[1])

    return (float(np.median(dxs)), float(np.median(dys)))


def flow_consistency_score(frames, order):
    """Score how consistent the motion is in the given order."""
    n = len(order)
    if n < 3:
        return 0.0

    motions = []
    for i in range(n - 1):
        g1 = frames[order[i]]['gray']
        g2 = frames[order[i + 1]]['gray']
        g1 = cv2.resize(g1, (96, 96), interpolation=cv2.INTER_AREA)
        g2 = cv2.resize(g2, (96, 96), interpolation=cv2.INTER_AREA)
        dx, dy = estimate_motion_direction(g1, g2)
        motions.append((dx, dy))

    total_score = 0.0
    count = 0
    for i in range(len(motions) - 1):
        dx1, dy1 = motions[i]
        dx2, dy2 = motions[i + 1]
        norm1 = math.hypot(dx1, dy1)
        norm2 = math.hypot(dx2, dy2)
        if norm1 > 1.0 and norm2 > 1.0:
            dot = dx1 * dx2 + dy1 * dy2
            cos_sim = dot / (norm1 * norm2)
            total_score += cos_sim
            count += 1

    if count == 0:
        return 0.0
    return total_score / count


def mean_intensity(frames, order):
    """Compute mean pixel intensity for each frame in the given order."""
    intensities = []
    for idx in order:
        intensities.append(float(np.mean(frames[idx]['gray'])))
    return intensities


def intensity_trend_score(intensities):
    """Score how well intensities follow a monotonic trend.

    Returns a value in [-1, 1]: 1 = strongly increasing, -1 = strongly decreasing,
    0 = no clear trend. Uses Spearman-like rank correlation.
    """
    n = len(intensities)
    if n < 3:
        return 0.0

    # Rank the intensities
    sorted_idx = np.argsort(intensities)
    ranks = np.empty(n, dtype=np.float64)
    ranks[sorted_idx] = np.arange(n, dtype=np.float64)

    # Rank the positions (0, 1, 2, ..., n-1)
    position_ranks = np.arange(n, dtype=np.float64)

    # Spearman correlation between intensity ranks and position ranks
    mean_r = np.mean(ranks)
    mean_p = np.mean(position_ranks)
    num = np.sum((ranks - mean_r) * (position_ranks - mean_p))
    den = np.sqrt(np.sum((ranks - mean_r) ** 2) * np.sum((position_ranks - mean_p) ** 2))
    if den == 0:
        return 0.0
    return float(num / den)


def determine_direction(frames, order):
    """Determine whether the path should be forward or reverse.

    Uses multiple cues:
    1. Motion consistency (ORB-based): consecutive motion vectors should be
       aligned in correct chronological order.
    2. Intensity trend: gradual brightness changes (e.g., lighting) often
       follow a monotonic trend in time.

    Returns the order (forward or reverse) with the best combined directional
    evidence. When cues conflict or are ambiguous, keeps the forward order.
    """
    if len(order) <= 2:
        return order

    forward_score = flow_consistency_score(frames, order)
    reversed_order = list(reversed(order))
    reverse_score = flow_consistency_score(frames, reversed_order)

    # Intensity trend cue
    forward_intensities = mean_intensity(frames, order)
    forward_trend = intensity_trend_score(forward_intensities)
    reverse_trend = -forward_trend  # reversing flips the trend sign

    # Combine cues: motion consistency + intensity trend
    # Weight motion consistency more heavily for moving scenes,
    # intensity trend more for static scenes with lighting changes.
    motion_margin = reverse_score - forward_score
    trend_margin = reverse_trend - forward_trend

    # Reverse only if there's clear evidence from at least one cue
    # and the other cue doesn't strongly contradict
    reverse_evidence = 0.6 * motion_margin + 0.4 * trend_margin

    if reverse_evidence > 0.1:
        return reversed_order
    return order


def main():
    frame_dir = sys.argv[1] if len(sys.argv) > 1 else '/frames'

    frames = load_frames(frame_dir)

    if len(frames) == 0:
        return 0

    if len(frames) == 1:
        print(frames[0]['name'])
        return 0

    features = [extract_features(f) for f in frames]

    D = compute_dissimilarity_matrix(frames, features)

    order = find_best_path(D)

    order = determine_direction(frames, order)

    for idx in order:
        print(frames[idx]['name'])

    return 0


if __name__ == '__main__':
    sys.exit(main())