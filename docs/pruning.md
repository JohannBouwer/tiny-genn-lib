# Structured pruning of GENNs

Implementation: `src/tiny_genn/prune.py`. Interactive demo: `examples/quickstart_marimo.py`
(`uv run --group notebooks marimo edit examples/quickstart_marimo.py`).

## Goal

Find the **smallest** gradient-enhanced network (GENN) whose value *and* gradient
accuracy is as good as the best network we can get on the same data. The smallest
network matters for edge deployment, where the parameter count and FLOPs of the
surrogate are hard constraints.

## Model and loss

A tanh MLP $\hat f_\theta$ on standardized inputs and outputs. A gradient in the
normalized space is the physical gradient times $\sigma_x / \sigma_y$. Training
minimizes

$$
\mathcal L(\theta) = \tfrac12\,\overline{(\hat f - y)^2}
 + \gamma\,\tfrac12\,\overline{\lVert\nabla_x \hat f - \nabla_x y\rVert^2}
 + \lambda \sum_\ell \lVert W_\ell\rVert_F^2
 + \lambda_g \sum_{j \in \text{hidden}} \lVert g_j \rVert_2 .
$$

- The first two terms are Sobolev training [Czarnecki et al., 2017]. A sample in $d$
  dimensions with its gradient carries $1 + d$ constraints instead of one.
- $g_j = [W^{\text{in}}_{j,:},\ b_j,\ W^{\text{out}}_{:,j}]$ collects every parameter
  that belongs to hidden neuron $j$. The group lasso [Yuan & Lin, 2006; Scardapane et
  al., 2017] drives whole groups to exactly-small norms, so a neuron's group norm
  tells you how much it is used.

Optimizer: full-batch Adam, then L-BFGS (strong Wolfe). The data is small, so the
second stage is cheap and fits the gradients tightly.

## Algorithm

1. **Wide fit.** Train an over-parameterized net (e.g. `[64, 64]`) with
   $\lambda_g > 0$.
2. **Prune round.** Greedy removal (`rank="greedy"`, default): remove the neuron whose
   removal raises the training data loss least (exact, by zeroing its outgoing
   weights), rescore all remaining neurons, and repeat until the loss has risen by more
   than `batch_tol` (10 %) since the start of the round; at least one neuron per
   round. Rescoring after every removal stops two neurons that cover for each other
   from both being removed. Batches are large while many neurons are redundant (a
   GENN often goes from 32/32 to about 13/8 in the first round) and shrink to single
   neurons near the knee, where the selection needs fine steps. The older
   `rank="norm"` removes the lowest `frac` of neurons by $\lVert g_j\rVert_2$. On Water
   flow (10 seeds, budgets 80 and 320) greedy gave the same accuracy, fewer size
   outliers (largest GENN 183 vs. 697 parameters) and 25--30 % faster GENN fits; the
   spread between initializations was unchanged. Never shrink a layer below
   `min_width`.
   Removal **slices** the weight matrices: the incoming row and bias are dropped from
   layer $\ell$ and the outgoing column from layer $\ell+1$, so the stored network
   really shrinks. This is structured pruning [Li et al., 2017; Liu et al., 2017], not
   a sparse mask.
3. **Fine-tune** with the penalty on, which keeps pushing the next candidates toward
   zero.
4. **Debias**: a short L-BFGS polish with $\lambda_g = 0$. The lasso shrinks every
   weight, not only the ones that end up removed, so scoring a penalized model
   understates what that architecture can do. *Found empirically: without this step,
   the wide baseline was ~5× worse and the pruned net inherited that bias.*
5. **Score** on a validation set:
   $s = \tfrac12(\text{rel. L2 value err} + \text{rel. L2 gradient err})$.
   The gradient error is taken w.r.t. standardized inputs ($\partial y/\partial x_i
   \cdot \sigma_{x_i}$), the same scaling as the training loss. With raw components, an
   input with a small range dominates: on Water flow, $\partial y/\partial r_w$ is about
   5000× the others and carried 100% of the gradient error. Then a few validation
   points decided the score, the path was flat, and the 1-SE rule over-pruned.
6. Repeat steps 2–5 until every layer reaches `min_width`, or until `patience`
   *consecutive* rounds score above `stop_factor` × the best so far. Pruning
   continues from a bad round, and any round back under the threshold resets the
   count.
7. **Select** the smallest network on the path that is "as good as" the best one,
   $s_{\min}$:
   - `select="1se"` (default): $s - s_{\min} \le \mathrm{SE}(s - s_{\min})$, the
     one-standard-error rule [Breiman et al., 1984; Hastie et al., 2009]. The SE comes
     from a **paired bootstrap**: resample the validation points with replacement
     about 1000 times and score *every* model on the *same* resample. Noise shared by
     all models, such as a hard point in a corner, cancels in the gap. Only existing
     predictions are reused, so it costs **no new function evaluations**.
   - `select="tol"`: $s \le (1 + \text{tol})\, s_{\min}$, a fixed relative margin.
8. **Repeat over initializations** (`n_inits`, default 5): run steps 2–7 on the
   given wide net and on `n_inits − 1` retrains of it from other seeds (same data),
   and keep the run whose selected net has the median size. The selected size
   depends mostly on the initialization (see below), so one path is noisy.
9. **Refit** (`refit()`): retrain the selected architecture on training + validation
   points, warm-started from the pruned weights with the group penalty off. The
   validation set only decides the *size*, so no expensive evaluation is spent on
   validation alone.

### Why select along the path instead of stopping early

The first version stopped at the first round that exceeded $(1+\text{tol})$ × the
wide baseline. It failed for two reasons:

- With ~40 validation points, $s$ is noisy. A single bump in the first round ended
  the run.
- On small data the wide net is *not* the best model: it over-fits. Pruning often
  **lowers** the error. The right reference is the best model seen on the path.

## First result (Wing weight, 10D, 40 train + 40 val points, seed 0)

Errors on a 1000-point test set:

| Model | Params | Value err | Grad err |
|---|---|---|---|
| wide `[64, 64]` | 4929 | 0.22% | 5.8% |
| pruned → `[10, 7, 5, 1]` | **123** | 0.20% | 3.5% |
| from scratch at the pruned architecture | 123 | 0.18% | 3.4% |
| GEKPLS | (stores ~451 values) | 0.73% | 12.6% |

That is 40× smaller and slightly more accurate than the wide net. In this case
training from scratch at the found architecture matches the pruned net, so here
pruning acts as **architecture search**, with no lottery-ticket advantage. This needs
checking across problems, sample sizes and seeds.

## Knobs

| Arg | Default | Effect |
|---|---|---|
| `group_lambd` (on `TorchGENN`) | 0 (use ~1e-5 for pruning) | Larger values sparsify more but bias the fit more |
| `frac` | 0.1 | Fraction of hidden neurons removed per round |
| `select` | `"1se"` | Selection rule, see step 7 |
| `tol` | 0.1 | Accuracy given up for size, `tol` rule only |
| `n_boot` / `boot_seed` | 1000 / 0 | Paired-bootstrap resamples, `1se` rule only |
| `finetune_adam` / `finetune_lbfgs` / `debias_lbfgs` | 300 / 50 / 100 | Cost against recovery per round |
| `stop_factor` | 3 | A round scoring above this × best counts as "bad" |
| `n_inits` | 5 | Wide-net initializations pruned; the median-size selection is returned (1 = single path) |
| `patience` | 3 | Consecutive bad rounds before stopping (1 = stop on the first) |

### Exploring past the edge (patience)

With `patience=1`, all three of Wing weight, Water flow and Robot arm (40 points)
stopped on the first round above 3× best. With `patience=3` they all prune down to
1–2 neurons per layer, and the selections don't change: past the edge the error
rises steeply and doesn't recover, so the edge was a real capacity limit rather
than noise. Patience still matters. On Wing weight a 39-param round scored 2.8×
best right after a 3.4× round, so the old rule cut the path at a point it would
otherwise have crossed.

### 1-SE selection and refitting (40 train + 40 val, seed 0)

Test errors (1000 points), value / gradient:

| Problem | Rule | Selected | Params | Pruned | + warm refit | Fresh refit | Wide [64,64] on all 80 |
|---|---|---|---|---|---|---|---|
| Wing weight | tol, 1se | [7, 5] | 123 | 0.20 / 3.5% | **0.14 / 1.6%** | 0.15 / 1.8% | 0.10 / 2.0% |
| Water flow | tol | [63, 52] | 3948 | 0.28 / 1.7% | 0.14 / 1.0% | 0.24 / 1.1% | 0.24 / 1.0% |
| Water flow | **1se** | [5, 3] | **67** | 0.31 / 1.4% | **0.21 / 1.1%** | 0.43 / 1.6% | 0.24 / 1.0% |
| Robot arm | tol, 1se | [13, 10] | 216 | 2.3 / 13.9% | 1.5 / 11.5% | 1.4 / 12.2% | 1.8 / 12.7% |

- **1-SE fixes the Water flow case.** The early, noisy minimum (3948 params) no longer
  blocks selection. The 67-param net sits at 1.13× best, which is within one SE, and
  after refitting it matches a wide net trained on the same 80 points (59× smaller).
  On the other two problems both rules pick the same net.
- **Refit always helps.** Warm start usually beats a fresh retrain of the same
  architecture. On Water flow the pruned weights also beat training from scratch at
  67 params (0.31 / 1.4% vs 0.52 / 2.1% in the notebook run). That is the first hint
  of an advantage beyond architecture search, and it needs checking over seeds.

### Where the size spread comes from (8 datasets × 8 initializations, `1se`)

Over 20 seeds the selected size on one problem spans up to 100× (Water flow
38–3943 params), while the test score after refit varies only about ±30%. Changing
the bias fold, OBS ranking and compensation, `frac`, the fine-tune optimizer, or
bagging the selection over bootstrap resamples did not reduce this spread. A crossed
grid on the five SMT problems (current pipeline, 40 + 40 points) splits the variance
of log₁₀(params) into dataset and initialization parts:

| Problem | Share of size variance from the data | Share of refit-score variance from the data |
|---|---|---|
| Rosenbrock | 6% | 52% |
| Branin | 0% | 71% |
| Robot arm | 17% | 7% |
| Water flow | 17% | 61% |
| Wing weight | 9% | 23% |

**The size is set mostly by the initialization; the accuracy mostly by the data.**
On Water flow and Wing weight, the occasional 1000+ param selections come and go with
the seed on the same data (e.g. Wing weight dataset 0: 2221 params for one seed,
114–129 for the other seven), and improve the refit score by only ~0.1 points.
Taking the median-size run over K initializations, simulated from the grid:

| Problem | sd log₁₀(params), K = 1 / 3 / 5 | P(≥ 1000 params), K = 1 / 3 / 5 | Refit score, K = 1 / 5 |
|---|---|---|---|
| Robot arm | 0.34 / 0.20 / 0.16 | 5 / 1 / 0% | 6.53 / 6.34% |
| Wing weight | 0.43 / 0.25 / 0.19 | 11 / 4 / 2% | 1.08 / 1.04% |
| Water flow | 0.73 / 0.65 / 0.59 | 25 / 19 / 15% | 0.78 / 0.76% |
| Branin | 0.47 / 0.30 / 0.24 | 72 / 79 / 81% | 1.62 / 1.70% |
| Rosenbrock | 0.62 / 0.48 / 0.40 | 72 / 80 / 85% | 1.29 / 1.17% |

Hence `n_inits=5`. Rosenbrock and Branin (2D, 40 points) genuinely prefer large
nets: within a dataset the large selections are clearly more accurate. On Water flow
one dataset in eight selects large nets for most seeds, so some of its spread is data.

## Open questions and future work

- **Selection noise.** Solved for now with `select="1se"`. Still open: the bootstrap
  covers validation noise only, not training noise (seeds), and "best" is picked on
  the same data, so it stays optimistically biased.

- **Validation budget.** The validation points are extra simulations. Alternatives:
  k-fold or leave-one-out over the training set, or cheap validation from the
  gradient residual alone.
- **Layer removal.** A layer that reaches width 1 is a bottleneck. Collapse it, or
  test depth as a separate dimension.
- **Compensation.** Fold nearly constant neurons into the next bias, or refit the
  outgoing weights after each removal (the cheap core of OBS [Hassibi & Stork, 1993]).
- **Lottery tickets.** Rewind the pruned architecture to its *initial* weights and
  retrain [Frankle & Carbin, 2019]. Compare against random re-initialization (the
  current "scratch" control).
- **Edge metrics.** FLOPs per prediction, cost of gradient prediction (forward-mode
  through a tiny net), quantization to int8/fp16, and its effect on gradient accuracy.
- **Bayesian alternative.** Horseshoe priors on neuron groups [Ghosh & Doshi-Velez,
  2017] give soft pruning plus uncertainty, which closes the gap with GEK.

## References

- Breiman, Friedman, Olshen & Stone (1984). *Classification and Regression Trees.* Wadsworth.
- Hastie, Tibshirani & Friedman (2009). *The Elements of Statistical Learning*, 2nd ed., §7.10.
- Czarnecki et al. (2017). *Sobolev Training for Neural Networks.* NeurIPS.
- Frankle & Carbin (2019). *The Lottery Ticket Hypothesis.* ICLR.
- Ghosh & Doshi-Velez (2017). *Model Selection in Bayesian Neural Networks via Horseshoe Priors.* arXiv:1705.10388.
- Han, Pool, Tran & Dally (2015). *Learning both Weights and Connections for Efficient Neural Networks.* NeurIPS.
- Hassibi & Stork (1993). *Second Order Derivatives for Network Pruning: Optimal Brain Surgeon.* NeurIPS.
- LeCun, Denker & Solla (1990). *Optimal Brain Damage.* NeurIPS.
- Li et al. (2017). *Pruning Filters for Efficient ConvNets.* ICLR.
- Liu et al. (2017). *Learning Efficient Convolutional Networks through Network Slimming.* ICCV.
- Molchanov et al. (2017). *Pruning Convolutional Neural Networks for Resource Efficient Inference.* ICLR.
- Scardapane, Comminiello, Hussain & Uncini (2017). *Group Sparse Regularization for Deep Neural Networks.* Neurocomputing.
- Yuan & Lin (2006). *Model Selection and Estimation in Regression with Grouped Variables.* JRSS-B.
