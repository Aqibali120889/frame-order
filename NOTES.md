# Frame Order Reconstruction - Notes

## Approach

The solution reconstructs the chronological order of shuffled video frames
using a multi-cue computer vision pipeline:

1. **Feature extraction** per frame:
   - HSV color histogram (32^3 bins, L2-normalized) — captures color distribution
   - Grayscale histogram (32 bins, L2-normalized) — captures luminance distribution
   - Coarse 48x48 grayscale (zero-mean, unit-norm) — captures spatial structure
   - ORB keypoints and descriptors (up to 500 features) — captures local texture

2. **Pairwise dissimilarity** between frames:
   - Combined weighted score: 30% histogram correlation, 40% ORB match ratio,
     30% coarse grayscale MSE
   - Each component is normalized to ~[0, 1] before weighting
   - ORB is treated as an optional cue: when keypoints/descriptors are missing
     or matching is unreliable (< 8 good matches), ORB contributes a neutral
     0.5 score so it neither dominates nor unfairly penalizes

3. **Sequence optimization**:
   - Beam search (width=12, depth=4) from multiple candidate starting frames
   - Candidate starts include frames with high nearest-neighbor distance
     (likely endpoints) and frames with low nearest-neighbor distance
   - Each beam result is refined with 2-opt local search (segment reversal)
   - The lowest-cost path across all candidates is selected

4. **Chronological direction**:
   - ORB-based motion vectors computed between consecutive frame pairs
   - Motion consistency score: cosine similarity of consecutive motion vectors
   - Forward vs reverse is compared; reverse is chosen only if its consistency
     score exceeds forward by a clear margin (> 0.05)
   - For purely translational constant-speed motion, forward and reverse are
     inherently ambiguous; the dissimilarity-based order is kept in that case

## Key Algorithms and Rationale

- **Histogram correlation** (`cv2.HISTCMP_CORREL`): Robust to small spatial
  shifts and works well when frames have distinct color distributions.
- **ORB feature matching with ratio test**: Captures local texture similarity
  and is resilient to lighting changes. Treated as optional because flat or
  textureless frames produce few keypoints.
- **Beam search + 2-opt**: Better than pure greedy for path finding. Beam
  search explores multiple promising prefixes; 2-opt refines by reversing
  segments. CPU-efficient and avoids O(N!) TSP complexity.
- **Motion consistency for direction**: In correct chronological order,
  consecutive motion vectors (e.g., object moving left, then continuing left)
  should be more aligned than in reverse. This is the primary directional
  cue, but it is inherently ambiguous for uniform motion.

## How to Build and Run

```bash
# Build
docker build -t frame-order .

# Run (read-only mount, no network)
docker run --rm --network none -v /path/to/video/:/frames:ro frame-order
```

Output: frame filenames, one per line, to stdout.

## Tests

Run the test/benchmark script:

```bash
python test_order.py
```

This generates synthetic sequences (moving shapes, shuffles, lighting changes,
scene transitions, edge cases) and reports accuracy metrics.

## Known Limitations

- **Direction ambiguity**: Sequences with uniform translational motion at
  constant speed are indistinguishable from their reverse using motion
  consistency alone. No algorithm can determine direction from appearance
  alone without additional cues (e.g., gravity, growth, aging).
- **Scene transitions**: Abrupt cuts create high dissimilarity between frames
  on either side of the cut, which may be incorrectly placed in the middle of
  the sequence rather than at an end.
- **Similar frames**: Nearly identical frames (e.g., static camera, no motion)
  produce near-zero dissimilarity, making their relative order arbitrary.
- **Beam search limitations**: For very long sequences (N > 100), beam search
  with depth=4 may not explore enough of the path space. The 2-opt refinement
  helps mitigate this.

## Approaches Considered but Rejected

- **Optical flow (dense)**: Too slow for CPU-only processing on many frames.
  Replaced with ORB-based sparse motion estimation.
- **Deep learning models (CNNs, etc.)**: Require GPU for reasonable speed,
  pretrained weights (internet-dependent), and are heavyweight. Rejected per
  the offline/CPU-only requirement.
- **Pure greedy nearest-neighbor**: Gets stuck in local optima; beam search +
  2-opt produces measurably better results.
- **Using only color histograms**: Fails when frames have similar colors but
  different content (e.g., same object in different positions).
- **Using only ORB**: Fails on textureless frames and is sensitive to
  lighting changes. Combined with histograms for robustness.
