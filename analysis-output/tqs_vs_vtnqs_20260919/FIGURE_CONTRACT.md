# TQS versus VTNQS comparison contract

- Question: does restoring official TQS masked-softmax attention improve energy
  under the same 500-update, 100-sample Heisenberg protocol?
- Evidence: the complete 500-row trajectory and post-update-500 100-sample
  evaluation for each model. Lower energy per site is better. There is one
  training seed per model; 500 updates are not 500 independent trials.
- Main figure: both raw trajectories and explicitly labeled trailing means
  with a maximum window of 20 updates. No excluded rows or seed-level error band.
- Supporting figure: fresh checkpoint energy estimates with one Monte Carlo
  standard error per trained state. These bars do not describe training-seed
  variability or establish an algorithm-level confidence interval.
- Backend: Python/Matplotlib, following the existing saved Python preference.
- Export: white background, editable SVG/PDF text, 600-dpi PNG previews,
  approximately 183-mm main figure and 89-mm supporting figure, source-data CSVs.
- Boundary: original TQS uses native attention initialization. VTNQS used two
  RTX 4090 GPUs and TQS uses one RTX 5090; rank sampling streams differ. The
  comparison is descriptive, not a kernel-only ablation or a speedup experiment.
