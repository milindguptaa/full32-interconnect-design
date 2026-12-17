---
type: project-readme
tags: [interconnects, optimization, layout, portfolio]
updated: 2026-12-16
---

# Full32 | From interconnect requirements to layout

**Milind Gupta · RPI undergraduate research · 2026**

This research prototype explores how to represent an interconnect as a constrained design problem, generate physical candidates and evaluate their electrical behavior. I worked on the design representation, routing rules, proposal/evaluation loop, and layout generation.

The design challenge is balancing signal integrity, route validity, and physical footprint. I separated geometric validation from electrical evaluation so candidates can be inspected before an expensive model run.

```mermaid
flowchart LR
    A[Target requirements] --> B[Parametric layout]
    B --> C[Route validation]
    C --> D[Candidate evaluation]
    D --> E[Optimization loop]
    E --> B
    D --> F[GDS export and verification]
```

The public code supports route and layout tests. The portfolio checkout passed all **12 tests** on December 16, 2026, including route-angle validation, JSON loading and GDS structural verification. Full model-backed runs use a separately controlled surrogate release. This project is related interconnect research distinct from the paper-specific D2D-SLEUTH contribution.

[Portfolio](https://github.com/milindguptaa/portfolio)

## Technical implementation

This folder contains my Full32/UCIe interconnect design and optimization work.
It represents a specification-to-design workflow that:

- encodes Full32 interconnect geometries and target constraints;
- generates valid vertical and 45-degree routes;
- proposes layouts with random, genetic, and Bayesian-optimization strategies;
- evaluates loss, crosstalk, VTF, impedance, and footprint objectives; and
- exports and structurally verifies multilayer GDS layouts.

This is a separate research component from the paper-specific attack-wire
analysis. It is included here because it represents my related interconnect
design work, not because every Full32 result is part of the D2D-SLEUTH paper.

## Public and private execution paths

The route, layout, target-spec, and GDS code is included here. The optional
surrogate interfaces are preserved, but Dan's private model release, model
weights, and training data are not redistributed.

The public tests exercise route validity, Full32 decoding, JSON loading, and
GDS structural checks. A complete surrogate-backed optimization run requires
an authorized external model and data release.

## Installation and tests

From this folder:

~~~powershell
python -m pip install -r requirements.txt
python -m pip install -e .
$env:PYTHONPATH = "$PWD\src"
python -m unittest discover -s tests -v
~~~

The target specification is in specs/full32_ucie_super_hard.json. The layout
generation scripts accept an optimizer-produced best_design.json and write a
GDS file for verification.

To use an authorized external surrogate, set DAN_SURROGATE_RELEASE to the
local release directory and pass its model/data paths explicitly to the
relevant command. No private path is required for the public tests.

## Main implementation modules

- src/design_loop/full32.py: Full32 design representation, target evaluation,
  and optimization.
- src/design_loop/layout.py: layout and geometry parameterization.
- src/design_loop/route_rules.py: vertical/45-degree route validation.
- src/design_loop/proposer.py: random and genetic proposal policies.
- src/design_loop/vtf.py and ucie.py: electrical metrics and specification
  limits.
- layout_generation/: GDS export and structural verification.
