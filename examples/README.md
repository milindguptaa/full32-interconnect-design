---
type: project-documentation
tags: [research, portfolio]
updated: 2026-12-16
---

# Examples

The public example workflow is intentionally small:

1. Run the test suite to exercise route decoding and GDS verification.
2. Use a locally produced best_design.json with
   layout_generation/generate_d2d_layout.py.
3. Verify the generated layout with
   layout_generation/verify_d2d_layout.py.

Full surrogate-backed optimization examples require authorized external model
and dataset inputs and are therefore not bundled.
