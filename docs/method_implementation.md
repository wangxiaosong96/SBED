# Method specification and implementation choices

This reference follows the supplied SBED manuscript equations but cannot reconstruct unspecified choices or historical run artifacts. Exact choices below are exposed so future runs are reviewable.

| Manuscript | Implementation |
| --- | --- |
| Eqs. (1)-(4) | `forest.signed_adjacency`, `preprocessing.spectral_features` |
| Type-specific encoders | `model.SBED.__init__`, two linear layers with an intermediate ReLU/dropout; width configurable |
| Eq. (10), Q=(I+L_s)^-1 | `audit.exact_equilibrium`, small-graph verification only |
| Eq. (16), raw root estimator | `forest.sample_equilibrium` |
| Eqs. (17)-(18), partition Top-K | `forest.sparsify`; diagonal excluded from both off-diagonal budgets |
| Eqs. (19)-(21) | `model.SBED.encode`; separate signed L1-normalized channels, gate and LayerNorm |
| Eqs. (22)-(24) | `model.SBED.decode`; endpoint projections, concatenation, absolute difference, product, forward u-to-i compatibility |
| Eq. (25) | Weighted BCE with weights N/(2N_pos), N/(2N_neg), calculated from supervision edges only |
| Algorithm 1 | One parameter update per epoch after decoder-batch loss accumulation |

## SVD and aggregation

The signed biadjacency is M by N. Features are U sqrt(Sigma) and V sqrt(Sigma), not merely right singular vectors of a square lifted adjacency. Randomized SVD is seeded and the actual rank is recorded; requested rank is capped at min(M,N). Encoder width and decoder width default to 64, output width to 32; these exposed implementation choices are not claimed to recover unreported historical settings.

For the manuscript-style gated configuration, q_aa is stored, but messages exclude diagonal entries and the residual is H_a. Separate channel normalization, gates and LayerNorm modify the original linear equilibrium map. The representations therefore do not equal exact FJ states. `self_term: equilibrium` and the `direct` variant expose the corresponding controls. `direct` uses Q_bar H without per-channel renormalization or LayerNorm before the common decoder. Row-wise Top-K is generally asymmetric; compatibility consistently uses q_bar[u, M+i].

The compatibility column remains present but is set to zero in no-EC controls, keeping the decoder input width fixed. No-equilibrium removes both messages and compatibility. No-SE uses trainable node-ID embeddings, not pretrained external attributes. Unused gate parameters remain in the common model state for consistent architecture loading; parameter counts are recorded, and unused parameters receive no loss gradient unless an explicit L2 term is enabled.

Adam's `weight_decay` is applied as configured. The optional additional `l2_coefficient * sum(theta^2)` defaults to zero to avoid silently adding a second L2 penalty. The manuscript did not provide historical values for every implementation choice; new experiments must record their resolved settings.

## Forest estimator and MSE audit

At unit root weight, a random walk at degree d terminates with probability 1/(d+1), otherwise moving to a uniformly chosen neighbor. Last-exit pointers erase loops, and the root sign is determined by which copy of the target is reached. Each original source contributes one signed root observation per forest. S independent forests are sampled sequentially using an explicit local RNG; there is no epsilon-based replacement of S, no variance reduction, and no post-normalization of raw Q_hat.

The source dictionaries aggregate signed root counts. A source can accumulate at most S root candidates; zero net counts are omitted from sparse storage but still count as zero in a full-matrix audit. Top-K is a separate operation. Ties are resolved by lower column ID, and zeros are not stored as neighbors. A walk safety limit raises an exception rather than returning a truncated estimate.

On a fixed graph define Q=(I+D-A_signed)^-1 and R=(I+D-|A_signed|)^-1. The single-forest signed root variable X_ab has E[X_ab]=Q_ab and E[X_ab^2]=R_ab. The audit computes V_off=sum_{a!=b}(R_ab-Q_ab^2) and B_off=sum_{a!=b}Q_ab^2 and checks B_off+V_off=n-tr(R). Figure 6(a) reports the mean off-diagonal relative squared Frobenius error Z_S=||Off(Q_hat_S-Q)||_F^2/B_off with a 95% Monte Carlo interval. Its theoretical mean is V_off/(S B_off). The summary retains the unsquared diagnostic fields for earlier consumers.

The error calculation includes all off-diagonal entries of raw Q_hat before any Top-K selection. For overlap, both the exact and estimated neighbors exclude self and coefficients of magnitude at most 10^-12. Each channel retains up to its budget, with ties resolved by node index. A row contributes its intersection size divided by its exact neighborhood size. The mean uses the rows with nonempty exact neighborhoods in that channel. The unbiasedness result applies to the raw estimator.

## Limits

The sequential Python sampler prioritizes inspectability, not upstream parallel performance. No benchmark/GPU performance or published approximation curve was reproduced when assembling this repository. Exact audits have an explicit node limit. Structural preprocessing is static and transductive; new endpoints need a new context and preprocessing.
