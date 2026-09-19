# Figure and data QA

- Both runs contain 500 consecutive, finite energy records at learning rate
  0.0005, with 100 global samples per update and no chunking.
- The comparison script verifies the matching physical/model-size/optimizer
  protocol fields before plotting. Hardware and rank configuration differ and
  are explicitly listed in the reports.
- All 1,000 training observations are used; no rows are removed. Smoothing is
  a labeled trailing mean of up to 20 updates, overlaid on the raw curves.
- Fresh-checkpoint error bars show one Monte Carlo SEM from 100 configurations
  per fixed state; they are not seed-level confidence intervals.
- The source preflight has 13 passes, no failures and one accepted warning:
  no TIFF export. Editable SVG/PDF masters and 600-dpi PNG previews are supplied.
- Both PNGs were inspected at readable size: axes, legend and labels are clear,
  no text overlap is present, and extrema/error bars remain visible.
- The standalone baseline matched the official TQS initial weights and 2D
  outputs exactly in the source-equivalence check. No official-source file was
  modified. The step-500 checkpoint is present and contains finite parameters.
