# Original TQS versus VTNQS

Question: does restoring the official masked-softmax TQS model improve energy under the same finite training budget? Lower energy is better.

| Model | Last-10 mean E/N | Last-10 temporal SD | Fresh E/N | MC SEM | Wall time (s) | GPU configuration |
|---|---:|---:|---:|---:|---:|---|
| Original TQS | -0.23139276 | 0.00404517 | -0.22933252 | 0.00543342 | 270.846 | 1 × NVIDIA GeForce RTX 5090 |
| VTNQS | -0.24855687 | 0.00822443 | -0.25490740 | 0.00623808 | 672.081 | 2 × NVIDIA GeForce RTX 4090 |

VTNQS minus TQS: -0.01716411 J/site for the last-10 training mean and -0.02557488 J/site for the fresh checkpoint estimate. VTNQS has the lower last-10 mean; VTNQS has the lower fresh checkpoint estimate.

## Interpretation

Original TQS has the lower average training energy over updates 1–100. Early optimization and endpoint performance should be distinguished. The original TQS baseline does not improve the endpoint energy in these runs. This does not support blaming the weak 500-update performance solely on the vicinity-attention addition. This is a descriptive result for these two configurations, not evidence of general superiority or a causal kernel-only effect.

There is one training run per model. Training updates are serially related, so they cannot substitute for repeated seeds. Native TQS and VVT-style attention initialization differ, and the change in construction order can also change the random initialization of later modules. TQS ran on one RTX 5090; VTNQS ran on two RTX 4090 GPUs. Rank sampling streams therefore differ. Timing is not a controlled speed comparison.

## Claim candidates

- Claim: VTNQS has the lower recorded last-10 mean.
  - Evidence: both complete CSVs and fresh 100-sample evaluations.
  - Allowed wording: VTNQS reached the lower last-10 training mean in these recorded runs.
  - Forbidden stronger wording: vicinity attention is universally better, or cannot hurt.
  - Uncertainty: one seed, different initialization policies and GPU/process configurations.
  - Next check: paired seeds on the same hardware with shared non-attention initialization.
  - Decision: keep the descriptive claim; defer causal/general claims.
