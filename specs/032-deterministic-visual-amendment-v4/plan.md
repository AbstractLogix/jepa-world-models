# Plan

Replace the pooling operation in v4 model subclasses with a fixed-shape mean. Preserve v3 parameter names and initialization. Add a CUDA-only study preflight, a separately versioned runner and evidence validator, and lock the amendment and implementation before any study fit. Test mathematical equivalence and preflight behavior on CPU. Run CUDA validation only on a suitable device after review.
