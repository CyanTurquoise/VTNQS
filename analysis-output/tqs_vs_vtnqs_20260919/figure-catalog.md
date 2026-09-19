# Figure catalog

## Energy comparison

Purpose: compare optimization trajectories at the same update budget. All 500 raw estimates per method are shown lightly; solid curves are trailing arithmetic means of up to 20 updates. Original TQS has the lower first-100 average, while VTNQS has the lower last-10 mean. The original TQS baseline does not improve the endpoint energy in these runs. This does not support blaming the weak 500-update performance solely on the vicinity-attention addition. No seed-level uncertainty is shown.

## Fresh checkpoint comparison

Purpose: compare independently sampled post-update-500 estimates rather than only pre-update training rows. Points are mean energy/site and bars are one MC SEM from 100 fresh configurations. VTNQS has the lower observed estimate. These intervals are conditional on the trained states and cannot establish a training-method significance claim.

Both figures use spin-half Heisenberg units, one seed per model, and the same fixed physical/sample/optimizer settings. Hardware, process count and initialization differences are documented in the analysis report.
