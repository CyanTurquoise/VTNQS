# Statistical appendix

| Model | Last-10 mean E/N | Last-10 temporal SD | Fresh E/N | MC SEM | Wall time (s) | GPU configuration |
|---|---:|---:|---:|---:|---:|---|
| Original TQS | -0.23139276 | 0.00404517 | -0.22933252 | 0.00543342 | 270.846 | 1 × NVIDIA GeForce RTX 5090 |
| VTNQS | -0.24855687 | 0.00822443 | -0.25490740 | 0.00623808 | 672.081 | 2 × NVIDIA GeForce RTX 4090 |

- Comparison unit: an independently trained model; n=1 per method.
- Each curve contains all 500 updates; no rows are excluded.
- Last-10 temporal SD describes the last 10 dependent update estimates, not seed variability.
- Fresh evaluation: 100 independent configurations from each fixed final model; reported bars are one estimated Monte Carlo standard error. They do not measure training variability.
- No algorithm-level confidence interval or significance test is justified. No p-values, bootstrap over updates, or multiple-testing correction are used.
- Descriptive absolute effect, VTNQS minus TQS: last-10 -0.01716411; fresh estimate -0.02557488 J/site. Relative percentages are not used for these negative energies.
- Minimum noisy training values are not the primary performance metric.

There is one training run per model. Training updates are serially related, so they cannot substitute for repeated seeds. Native TQS and VVT-style attention initialization differ, and the change in construction order can also change the random initialization of later modules. TQS ran on one RTX 5090; VTNQS ran on two RTX 4090 GPUs. Rank sampling streams therefore differ. Timing is not a controlled speed comparison.
