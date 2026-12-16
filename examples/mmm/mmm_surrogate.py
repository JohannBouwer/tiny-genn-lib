"""Surrogate-based budget optimisation of a Bayesian MMM with pruned GENNs.

    cd examples/mmm
    uv run marimo edit mmm_surrogate.py      # or: uv run marimo run mmm_surrogate.py

The first run fits the MMM, samples it and runs the optimisation sweep (about 10-20 min).
Everything expensive is cached in examples/mmm/__marimo__/mmm_cache/, so later runs take
seconds. Delete that folder to start from scratch.
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="MMM budget optimisation with GENN surrogates")


@app.cell
def _():
    import logging
    import pickle
    import time
    import warnings
    from pathlib import Path

    import arviz as az
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    import xarray as xr
    from scipy.optimize import minimize

    from tiny_genn import TorchGENN, prune, refit

    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)  # tiny nets: about 2x faster, and a fair single-thread comparison
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    logging.getLogger("pymc").setLevel(logging.ERROR)

    BG, GRID, TEXT, MUTED, FAINT = "#0A0A0A", "#1F1F1F", "#F5F5F5", "#A1A1A1", "#6B6B6B"
    VIOLET, AMBER, GREEN, BLUE, GRAY = "#8B5CF6", "#F59E0B", "#10B981", "#3B82F6", "#6B7280"
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "font.family": ["Inter", "DejaVu Sans", "sans-serif"], "font.size": 10,
        "text.color": TEXT, "axes.labelcolor": MUTED, "axes.titlecolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.titlesize": 11, "axes.titleweight": 600, "axes.titlelocation": "left",
        "legend.frameon": False, "legend.labelcolor": TEXT, "figure.dpi": 100,
    })

    # One color per method, used in every chart
    C_HIST, C_PMM, C_MMM, C_GENN, C_TRUTH = GRAY, BLUE, AMBER, VIOLET, GREEN
    return (
        C_GENN, C_HIST, C_MMM, C_PMM, C_TRUTH, FAINT, MUTED, Path, TEXT, TorchGENN, az,
        minimize, mo, np, pd, pickle, plt, prune, refit, time, xr,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Budget optimisation on a Bayesian MMM, through GENN surrogates

    A Bayesian marketing-mix model (MMM) answers "how should I split my budget?" by pushing
    every candidate allocation through *all* posterior draws: adstock, saturation and the
    horizon, thousands of times per objective evaluation. For the model below one
    optimisation takes about a second. That cost grows with the number of draws, the horizon,
    and the number of channels and geographies, and every scenario (another budget, another
    risk appetite, a what-if) pays it again.

    **Surrogate route.** Sample the MMM once at a few hundred allocations $x$, recording for
    each one the posterior **mean** response $\mu(x)$, its **standard deviation** $\sigma(x)$,
    and the **exact gradients** of both. Fit one pruned gradient-enhanced network (GENN) to
    each. Then every question is answered on the GENNs in milliseconds:

    $$\max_x\; \mu(x) - \lambda\,\sigma(x) \quad \text{s.t.}\quad \textstyle\sum_c x_c = B,\;\; \ell_c \le x_c \le u_c$$

    where $\lambda \ge 0$ is the risk aversion ($\lambda = 0$: maximise expected response).
    The gradients carry 10 extra constraints per sample, which is why a few hundred samples
    are enough in 10 dimensions.

    **What this notebook measures, honestly:** surrogate accuracy, *regret* (how much true MMM
    response is lost by using the GENN's optimum, always scored on the MMM), and wall-clock
    time, **including** the one-off cost of building the surrogates. One optimisation alone does not
    pay for that cost. The question is after how many queries it does.
    """)
    return


@app.cell
def _(Path, mo, pickle):
    VERSION = "v1"
    CACHE = Path(mo.notebook_dir()) / "__marimo__" / "mmm_cache"
    CACHE.mkdir(parents=True, exist_ok=True)

    def cached(name, compute):
        """Load ``name`` from the on-disk cache, or compute it once and store it."""
        path = CACHE / f"{VERSION}_{name}.pkl"
        if path.exists():
            return pickle.loads(path.read_bytes())
        out = compute()
        path.write_bytes(pickle.dumps(out))
        return out

    return CACHE, VERSION, cached


@app.cell
def _(np, pd):
    # ---------------------------------------------------------------- ground truth
    N_CH, T, L_MAX, HORIZON = 10, 156, 8, 8
    CHANNELS = [f"ch{i}" for i in range(N_CH)]
    _rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-02", periods=T, freq="W-MON")
    spend_mean = np.geomspace(1_000, 50_000, N_CH)
    spend = np.stack([
        m * np.clip(1 + 0.4 * np.sin(2 * np.pi * (np.arange(T) / 52 + _rng.random()))
                    + 0.3 * _rng.standard_normal(T), 0.05, None)
        for m in spend_mean
    ], axis=1)
    true_alpha = np.linspace(0.1, 0.7, N_CH)                      # adstock decay
    true_lam = np.array([0.5, 4, 1, 6, 2, 0.8, 3, 5, 1.5, 2.5])     # saturation speed
    true_beta = _rng.uniform(0.03, 0.08, N_CH)                      # max effect
    Y_UNIT = 100_000

    def geometric_adstock(x, a):
        w = a ** np.arange(L_MAX)
        w = w / w.sum()
        out = np.zeros_like(x)
        for lag in range(L_MAX):
            out[lag:] += w[lag] * x[: len(x) - lag]
        return out

    def logistic_saturation(x, lam):
        return (1 - np.exp(-lam * x)) / (1 + np.exp(-lam * x))

    channel_max = spend.max(0)
    _xs = spend / channel_max
    true_contrib = np.stack([
        true_beta[c] * logistic_saturation(geometric_adstock(_xs[:, c], true_alpha[c]), true_lam[c])
        for c in range(N_CH)
    ], axis=1)
    _t = np.arange(T)
    _season = 0.04 * np.sin(2 * np.pi * _t / 52) + 0.02 * np.cos(2 * np.pi * _t / 52)
    sales = Y_UNIT * (0.5 + true_contrib.sum(1) + _season + 0.01 * _rng.standard_normal(T))

    X_df = pd.DataFrame(spend, columns=CHANNELS)
    X_df.insert(0, "date", dates)
    y_s = pd.Series(sales, name="y")
    return (
        CHANNELS, HORIZON, L_MAX, N_CH, X_df, Y_UNIT, channel_max, dates,
        logistic_saturation, sales, spend, spend_mean, true_alpha, true_beta, true_contrib,
        true_lam, y_s,
    )


@app.cell
def _(C_TRUTH, MUTED, N_CH, Y_UNIT, dates, mo, plt, sales, spend_mean, true_contrib):
    _fig, _ax = plt.subplots(figsize=(10, 3.2))
    _ax.plot(dates, sales / 1e3, color=MUTED, lw=1.5, label="sales")
    _ax.fill_between(dates, 0, true_contrib.sum(1) * Y_UNIT / 1e3, color=C_TRUTH, alpha=0.35,
                     lw=0, label="true media contribution")
    _ax.set_ylabel("thousands / week")
    _ax.set_ylim(0, None)
    _ax.set_title("Simulated weekly sales and the part driven by media")
    _ax.legend(loc="upper left", ncol=2)
    _fig.tight_layout()

    mo.vstack([
        mo.md(f"""
        ## 1 · A synthetic MMM with known truth

        Three years of weekly data for **{N_CH} channels** whose average spend ranges from
        {spend_mean[0]:,.0f} to {spend_mean[-1]:,.0f} per week. Each channel has a geometric
        adstock (decay α), a logistic saturation (speed λ: some channels saturate early,
        some are far from saturation) and a maximum effect β. Media drives
        **{true_contrib.sum() / (sales / Y_UNIT).sum():.0%}** of sales, and the rest is base
        sales, yearly seasonality and noise. Because the true parameters are known, the
        fitted posterior can be checked against them.
        """),
        _fig,
    ])
    return


@app.cell
def _(CACHE, CHANNELS, L_MAX, VERSION, X_df, mo, time, y_s):
    from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation

    DRAWS, TUNE, CHAINS = 1000, 1000, 4
    _path = CACHE / f"{VERSION}_mmm_d{DRAWS}.nc"
    if _path.exists():
        _t0 = time.perf_counter()
        mmm = MMM.load(str(_path))
        mmm_load_s = time.perf_counter() - _t0
        mmm_fit_s = float(_path.with_suffix(".seconds").read_text())
    else:
        mmm = MMM(date_column="date", channel_columns=CHANNELS,
                  adstock=GeometricAdstock(l_max=L_MAX), saturation=LogisticSaturation(),
                  yearly_seasonality=2)
        with mo.status.spinner(title=f"Fitting the MMM: {CHAINS} chains × {DRAWS} draws…"):
            _t0 = time.perf_counter()
            # cores=1: chains in one process. Windows starts processes by re-importing the
            # main module, which does not work from inside a notebook kernel.
            mmm.fit(X_df, y_s, chains=CHAINS, draws=DRAWS, tune=TUNE, target_accept=0.9,
                    random_seed=0, progressbar=False, cores=1)
            mmm_fit_s = time.perf_counter() - _t0
        mmm.save(str(_path))
        _path.with_suffix(".seconds").write_text(str(mmm_fit_s))
        mmm_load_s = float("nan")
    return CHAINS, DRAWS, mmm, mmm_fit_s, mmm_load_s


@app.cell
def _(
    CHANNELS, C_GENN, C_TRUTH, N_CH, Y_UNIT, az, mmm, mmm_fit_s, mo, np, plt, sales,
    true_alpha, true_beta, true_lam,
):
    post = mmm.idata.posterior.to_dataset()
    n_draws = post.sizes["chain"] * post.sizes["draw"]
    _vars = ["adstock_alpha", "saturation_lam", "saturation_beta"]
    _rhat = float(az.rhat(post[_vars]).to_array().max())
    _div = int(mmm.idata.sample_stats.to_dataset().diverging.sum())

    # β is estimated on the model's scaled target (sales / max sales)
    _truth = {"adstock_alpha": true_alpha, "saturation_lam": true_lam,
              "saturation_beta": true_beta * Y_UNIT / sales.max()}
    _names = {"adstock_alpha": "adstock decay α", "saturation_lam": "saturation speed λ",
              "saturation_beta": "max effect β (scaled)"}
    _fig, _axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    _y = np.arange(N_CH)
    for _ax, _v in zip(_axes, _vars):
        _d = post[_v].stack(s=("chain", "draw")).values  # (channel, draws)
        _lo, _hi = np.quantile(_d, [0.03, 0.97], axis=1)
        _ax.hlines(_y, _lo, _hi, color=C_GENN, lw=2, alpha=0.6, label="94 % posterior interval")
        _ax.scatter(_d.mean(1), _y, color=C_GENN, s=20, zorder=3, label="posterior mean")
        _ax.scatter(_truth[_v], _y, marker="x", color=C_TRUTH, s=40, zorder=4, label="truth")
        _ax.set_title(_names[_v])
        _ax.grid(True, axis="x")
        _ax.grid(False, axis="y")
    _axes[0].set_yticks(_y, CHANNELS)
    _axes[0].invert_yaxis()
    _axes[2].legend(loc="lower right", fontsize=8)
    _fig.tight_layout()

    mo.vstack([
        mo.md(f"""
        ### Fitted posterior vs truth

        `pymc_marketing.mmm.MMM` with geometric adstock (8-week window), logistic saturation and
        2 yearly Fourier modes, sampled with NUTS: **{n_draws:,} posterior draws**,
        max r̂ {_rhat:.3f}, {_div} divergences, fit time {mmm_fit_s / 60:.1f} min
        (cached after the first run). The MMM fit is a cost both routes share, so it is
        left out of every comparison below.
        """),
        _fig,
        mo.md("<span style='color:#6B6B6B'>Weakly identified pairs (λ vs β on channels far "
              "from saturation) are expected in an MMM. What matters for budgeting is the "
              "response the posterior implies, which is what the surrogates learn.</span>"),
    ])
    return (n_draws,)


@app.cell
def _(HORIZON, dates, mmm, np, time):
    from pymc_marketing.mmm import BudgetOptimizer, BudgetOptimizerWrapper
    from pymc_marketing.mmm.utility import as_xtensor, average_response

    def std_response(samples, budgets):
        """Utility = posterior standard deviation of the response."""
        return as_xtensor(samples).std(dim="sample")

    _start = (dates[-1] + np.timedelta64(7, "D")).strftime("%Y-%m-%d")
    _end = (dates[-1] + np.timedelta64(7 * HORIZON, "D")).strftime("%Y-%m-%d")
    wrapper = BudgetOptimizerWrapper(model=mmm, start_date=_start, end_date=_end)

    _t0 = time.perf_counter()
    bo_mu = BudgetOptimizer(num_periods=wrapper.num_periods, utility_function=average_response,
                            model=wrapper, compile_kwargs=wrapper.compile_kwargs)
    bo_sd = BudgetOptimizer(num_periods=wrapper.num_periods, utility_function=std_response,
                            model=wrapper, compile_kwargs=wrapper.compile_kwargs)
    oracle_compile_s = time.perf_counter() - _t0

    def mmm_mu(x):
        """Posterior mean response and its gradient at weekly spend x (pymc-marketing's
        own compiled objective; it minimises -utility, hence the sign flips)."""
        f, g = bo_mu._objective_and_grad(np.asarray(x, dtype=float))
        return -float(f), -np.asarray(g, dtype=float)

    def mmm_sd(x):
        f, g = bo_sd._objective_and_grad(np.asarray(x, dtype=float))
        return -float(f), -np.asarray(g, dtype=float)

    return bo_mu, mmm_mu, mmm_sd, oracle_compile_s, wrapper


@app.cell
def _(CHANNELS, bo_mu, mmm_mu, mmm_sd, mo, np, spend_mean, time, xr):
    # Self-checks: values against pymc-marketing's public evaluation, gradients against
    # central finite differences, at three different allocations.
    _checks = []
    for _k, _x in enumerate([spend_mean, spend_mean[::-1].copy(), np.full(10, spend_mean.mean())]):
        _dist = bo_mu.evaluate_response_distribution(
            xr.DataArray(_x, dims=["channel"], coords={"channel": CHANNELS}))
        _mu, _gmu = mmm_mu(_x)
        _sd, _gsd = mmm_sd(_x)
        _h = 1e-3 * _x
        _fd_mu = np.array([(mmm_mu(_x + _h[i] * np.eye(10)[i])[0] - mmm_mu(_x - _h[i] * np.eye(10)[i])[0]) / (2 * _h[i]) for i in range(10)])
        _fd_sd = np.array([(mmm_sd(_x + _h[i] * np.eye(10)[i])[0] - mmm_sd(_x - _h[i] * np.eye(10)[i])[0]) / (2 * _h[i]) for i in range(10)])
        _checks.append({
            "allocation": ["historical mean", "reversed", "equal split"][_k],
            "mean vs public API": f"{abs(_mu / float(_dist.mean()) - 1):.1e}",
            "std vs public API": f"{abs(_sd / float(_dist.std()) - 1):.1e}",
            "∇mean vs finite diff.": f"{np.abs(_gmu - _fd_mu).max() / np.abs(_fd_mu).max():.1e}",
            "∇std vs finite diff.": f"{np.abs(_gsd - _fd_sd).max() / np.abs(_fd_sd).max():.1e}",
        })

    def _per_call(fn, x, n=30):
        fn(x)
        t0 = time.perf_counter()
        for _ in range(n):
            fn(x)
        return (time.perf_counter() - t0) / n

    mmm_call_s = {"mean": _per_call(mmm_mu, spend_mean), "std": _per_call(mmm_sd, spend_mean)}
    checks_table = mo.ui.table(_checks, selection=None, pagination=False)
    return checks_table, mmm_call_s


@app.cell
def _(HORIZON, mmm_call_s, mo, n_draws, oracle_compile_s):
    mo.md(f"""
    ## 2 · The MMM as a function with gradients

    `BudgetOptimizer`, the engine behind `optimize_budget`, compiles the posterior response
    over an **{HORIZON}-week horizon**, together with its gradient with respect to the budget,
    into one PyTensor function. We build two of them: one whose utility is the posterior
    **mean** and one whose utility is the posterior **standard deviation** (a custom utility
    with an autodiff gradient). The input $x$ is the **weekly spend per channel**, held flat
    over the horizon. The output is the media contribution summed over those
    {HORIZON} weeks.

    These are exactly the functions pymc-marketing's own optimiser evaluates at every
    iteration: **{mmm_call_s["mean"] * 1e3:.1f} ms** (mean) and
    **{mmm_call_s["std"] * 1e3:.1f} ms** (std) per call with gradient, over
    {n_draws:,} draws. Compiling both took {oracle_compile_s:.1f} s.
    """)
    return


@app.cell
def _(checks_table, mo):
    mo.vstack([
        mo.md("**Self-check** (relative differences; values ≲ 1e-6 mean they agree):"),
        checks_table,
    ])
    return


@app.cell
def _(N_CH, np, spend_mean):
    # ------------------------------------------------------------ decision space
    LO, HI = 0.25 * spend_mean, 3.0 * spend_mean          # per-channel weekly bounds
    B_HIST = float(spend_mean.sum())                      # historical weekly total
    B_MIN, B_MAX = 0.6 * B_HIST, 1.4 * B_HIST
    assert LO.sum() < B_MIN and HI.sum() > B_MAX
    HIST_SHARE = spend_mean / B_HIST

    def project(x, B):
        """Scale x by t and clip to [LO, HI] so the result sums to B (bisection on t)."""
        lo_t, hi_t = 0.0, 1e3
        for _ in range(100):
            t = 0.5 * (lo_t + hi_t)
            s = np.clip(t * x, LO, HI).sum()
            lo_t, hi_t = (t, hi_t) if s < B else (lo_t, t)
        return np.clip(0.5 * (lo_t + hi_t) * x, LO, HI)

    def design(n, seed):
        """Allocations where optimisation happens: a total budget B in [B_MIN, B_MAX] and
        per-channel multipliers of historical spend in [0.25, 3] (Latin hypercube), projected
        onto sum = B within the bounds. Projection puts some points on the bounds."""
        rng = np.random.default_rng(seed)
        u = (np.argsort(rng.random((N_CH + 1, n)), axis=1).T + rng.random((n, N_CH + 1))) / n
        budgets = B_MIN + (B_MAX - B_MIN) * u[:, 0]
        mult = 0.25 + 2.75 * u[:, 1:]
        return np.array([project(m * spend_mean, b) for m, b in zip(mult, budgets)])

    def x0_for(B):
        return project(B * HIST_SHARE, B)

    return B_HIST, B_MAX, B_MIN, HI, LO, design, x0_for


@app.cell
def _(cached, design, mmm_mu, mmm_sd, mo, np, time):
    N_TRAIN, N_VAL, N_TEST = 150, 75, 200

    def _sample(x):
        out = {"x": x, "mu": [], "gmu": [], "sd": [], "gsd": []}
        for xi in mo.status.progress_bar(x, title="Sampling the MMM", remove_on_exit=True):
            m, gm = mmm_mu(xi)
            s, gs = mmm_sd(xi)
            out["mu"].append(m), out["gmu"].append(gm), out["sd"].append(s), out["gsd"].append(gs)
        return {k: np.asarray(v) for k, v in out.items()}

    def _compute():
        t0 = time.perf_counter()
        train, val = _sample(design(N_TRAIN, 1)), _sample(design(N_VAL, 2))
        seconds = time.perf_counter() - t0  # build cost: only train + val count
        return {"train": train, "val": val, "test": _sample(design(N_TEST, 3)),
                "seconds": seconds}

    samples = cached(f"samples_{N_TRAIN}_{N_VAL}_{N_TEST}", _compute)
    return N_TEST, N_TRAIN, N_VAL, samples


@app.cell
def _(TorchGENN, cached, np, prune, refit, samples, time):
    # Pruning starting points per GENN. 1 is fastest; the library default (5) gives a more
    # stable pruned size, at proportionally higher build cost.
    N_INITS = 1

    def _fit_one(target):
        tr, va = samples["train"], samples["val"]
        g = "g" + target
        t0 = time.perf_counter()
        wide = TorchGENN(hidden=[32, 32], group_lambd=1e-5).fit(tr["x"], tr[target], tr[g])
        small, history = prune(wide, va["x"], va[target], va[g], n_inits=N_INITS)
        final = refit(small, np.vstack([tr["x"], va["x"]]), np.concatenate([tr[target], va[target]]),
                      np.vstack([tr[g], va[g]]))
        return {"model": final, "wide_params": wide.n_params, "seconds": time.perf_counter() - t0}

    genn_mu = cached(f"genn_mu_i{N_INITS}", lambda: _fit_one("mu"))
    genn_sd = cached(f"genn_sd_i{N_INITS}", lambda: _fit_one("sd"))
    build_s = samples["seconds"] + genn_mu["seconds"] + genn_sd["seconds"]
    return N_INITS, build_s, genn_mu, genn_sd


@app.cell
def _(
    C_GENN, FAINT, N_INITS, N_TEST, N_TRAIN, N_VAL, build_s, genn_mu, genn_sd, mo, np, plt, samples,
):
    def _rel(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    _te = samples["test"]
    acc = {}
    for _name, _g in (("mu", genn_mu), ("sd", genn_sd)):
        _m = _g["model"]
        acc[_name] = {
            "value": _rel(_m.predict_values(_te["x"]).ravel(), _te[_name]),
            "grad": _rel(_m.predict_gradients(_te["x"]), _te["g" + _name]),
        }

    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for _ax, (_name, _g, _title) in zip(_axes, (("mu", genn_mu, "Mean response μ"),
                                               ("sd", genn_sd, "Std of response σ"))):
        _true = _te[_name] / 1e3
        _pred = _g["model"].predict_values(_te["x"]).ravel() / 1e3
        _ax.plot([_true.min(), _true.max()], [_true.min(), _true.max()], color=FAINT, lw=1)
        _ax.scatter(_true, _pred, s=12, color=C_GENN, alpha=0.7, edgecolors="none")
        _ax.set_title(f"{_title}: {acc[_name]['value']:.2%} error")
        _ax.set_xlabel("MMM (thousands)")
        _ax.set_ylabel("GENN (thousands)")
        _ax.grid(True, axis="x")
    _fig.tight_layout()

    _rows = [
        {"target": "mean μ", "wide → pruned": f"{genn_mu['wide_params']} → {genn_mu['model'].n_params} params",
         "architecture": str(genn_mu["model"].architecture),
         "value error": f"{acc['mu']['value']:.2%}", "gradient error": f"{acc['mu']['grad']:.2%}",
         "fit time (s)": round(genn_mu["seconds"], 1)},
        {"target": "std σ", "wide → pruned": f"{genn_sd['wide_params']} → {genn_sd['model'].n_params} params",
         "architecture": str(genn_sd["model"].architecture),
         "value error": f"{acc['sd']['value']:.2%}", "gradient error": f"{acc['sd']['grad']:.2%}",
         "fit time (s)": round(genn_sd["seconds"], 1)},
    ]
    mo.vstack([
        mo.md(f"""
        ## 3 · Two pruned GENNs

        {N_TRAIN} training + {N_VAL} validation allocations, each with μ, σ and their
        10-dimensional gradients from the MMM. That is 11 constraints per point. For each
        target, a wide `[32, 32]` GENN is fitted, pruned (validation set, 1-SE rule, {N_INITS}
        initialization{'s' if N_INITS > 1 else ''}) and refitted on all {N_TRAIN + N_VAL} points. Errors are relative L2
        errors on **{N_TEST} held-out allocations** sampled from the MMM.
        """),
        mo.ui.table(_rows, selection=None, pagination=False),
        _fig,
        mo.md(f"**Surrogate build cost: {build_s:.0f} s** (sampling the MMM at "
              f"{N_TRAIN + N_VAL} allocations: {samples['seconds']:.0f} s, fitting both GENNs: "
              f"{genn_mu['seconds'] + genn_sd['seconds']:.0f} s). This is the one-off price "
              "the surrogate route pays."),
    ])
    return (acc,)


@app.cell
def _(HI, LO, genn_mu, genn_sd, minimize, mmm_mu, mmm_sd, np, spend_mean, time):
    def mmm_objective(x, lam):
        m, gm = mmm_mu(x)
        if lam == 0:
            return m, gm
        s, gs = mmm_sd(x)
        return m - lam * s, gm - lam * gs

    _gm, _gs = genn_mu["model"], genn_sd["model"]

    def genn_objective(x, lam):
        xx = x[None, :]
        m, gm = float(_gm.predict_values(xx)[0, 0]), _gm.predict_gradients(xx)[0]
        if lam == 0:
            return m, gm
        s, gs = float(_gs.predict_values(xx)[0, 0]), _gs.predict_gradients(xx)[0]
        return m - lam * s, gm - lam * gs

    def optimise(objective, B, lam, x0):
        """Shared driver: SLSQP on max F = μ − λσ, sum(x) = B, LO ≤ x ≤ HI.
        Identical for the MMM and the GENNs; only ``objective`` differs.

        SLSQP runs in scaled variables u = x / historical spend (so u is O(1) for every
        channel) with the objective divided by |F(x0)| and the budget constraint divided
        by B. In raw spend units (~1e4) the gradient is ~1e-5 per unit, and SLSQP stops
        after a negligible first step and reports success."""
        scale = abs(objective(x0, lam)[0])

        def neg(u):
            f, g = objective(u * spend_mean, lam)
            return -f / scale, -g * spend_mean / scale

        t0 = time.perf_counter()
        res = minimize(neg, x0 / spend_mean, jac=True, method="SLSQP",
                       bounds=list(zip(LO / spend_mean, HI / spend_mean)),
                       constraints=[{"type": "eq", "fun": lambda u: (u * spend_mean).sum() / B - 1,
                                     "jac": lambda u: spend_mean / B}],
                       options={"ftol": 1e-10, "maxiter": 300})
        return {"x": res.x * spend_mean, "seconds": time.perf_counter() - t0, "nfev": res.nfev,
                "nit": res.nit, "success": bool(res.success), "message": res.message}

    def mmm_F(x, lam):
        """Objective scored on the MMM, the reference for regret."""
        return mmm_objective(x, lam)[0] if lam else mmm_mu(x)[0]

    return genn_objective, mmm_F, mmm_objective, optimise


@app.cell
def _(
    B_HIST, CHANNELS, HI, LO, channel_max, genn_objective, logistic_saturation,
    mmm_F, mmm_objective, np, optimise, pd, time, true_beta, true_lam, wrapper, x0_for, xr,
):
    _x0 = x0_for(B_HIST)
    single_mmm = optimise(mmm_objective, B_HIST, 0.0, _x0)
    single_genn = optimise(genn_objective, B_HIST, 0.0, _x0)

    # (a) pymc-marketing's own optimiser, same budget and bounds
    _bounds = xr.DataArray(np.column_stack([LO, HI]), dims=["channel", "bound"],
                           coords={"channel": CHANNELS, "bound": ["lower", "upper"]})
    _t0 = time.perf_counter()
    _res = wrapper.optimize_budget(budget=B_HIST, budget_bounds=_bounds)
    single_pmm = {"x": np.asarray(_res.budgets.sel(channel=CHANNELS).values, dtype=float),
                  "seconds": time.perf_counter() - _t0}

    # Reference only: optimum under the *true* parameters, steady state (adstock weights sum
    # to 1, so flat spend x gives adstocked x), same bounds and budget
    def _true_weekly(x, lam):
        z = x / channel_max
        s = logistic_saturation(z, true_lam)
        ds = true_lam * 2 * np.exp(-true_lam * z) / (1 + np.exp(-true_lam * z)) ** 2
        return float((true_beta * s).sum()), true_beta * ds / channel_max

    x_truth = optimise(_true_weekly, B_HIST, 0.0, _x0)["x"]

    single = pd.DataFrame({
        "historical mix": _x0, "pymc-marketing optimize_budget": single_pmm["x"],
        "SLSQP on MMM": single_mmm["x"], "SLSQP on GENNs": single_genn["x"],
        "true-parameter optimum": x_truth,
    }, index=CHANNELS)
    single_F = {k: mmm_F(single[k].values, 0.0) for k in single.columns}
    return single, single_F, single_genn, single_mmm, single_pmm


@app.cell
def _(
    B_HIST, C_GENN, C_HIST, C_MMM, C_PMM, C_TRUTH, CHANNELS, mo, np, plt, single, single_F,
    single_genn, single_mmm, single_pmm,
):
    _colors = [C_HIST, C_PMM, C_MMM, C_GENN, C_TRUTH]
    _fig, _ax = plt.subplots(figsize=(11, 3.8))
    _w = 0.16
    for _k, (_col, _c) in enumerate(zip(single.columns, _colors)):
        _ax.bar(np.arange(len(CHANNELS)) + (_k - 2) * _w, single[_col] / 1e3, _w, color=_c,
                label=_col, edgecolor="#0A0A0A", linewidth=0.5)
    _ax.set_xticks(np.arange(len(CHANNELS)), CHANNELS)
    _ax.set_ylabel("weekly spend (thousands)")
    _ax.set_title(f"Optimal allocation of {B_HIST / 1e3:,.0f}k per week (λ = 0)")
    _ax.legend(ncol=3, fontsize=8, loc="upper left")
    _fig.tight_layout()

    _agree = np.abs(single["pymc-marketing optimize_budget"] - single["SLSQP on MMM"]).max() / B_HIST
    _regret = (single_F["SLSQP on MMM"] - single_F["SLSQP on GENNs"]) / single_F["SLSQP on MMM"]
    _lift = single_F["SLSQP on GENNs"] / single_F["historical mix"] - 1
    mo.vstack([
        mo.md(f"""
        ## 4 · One optimisation: maximise expected response

        The same budget, bounds (0.25–3× each channel's historical spend) and starting
        point for every method. Our SLSQP driver on the MMM reproduces pymc-marketing's
        `optimize_budget` (largest difference {_agree:.2%} of the budget), so it is a fair
        stand-in for the MMM route in the sweep below.
        """),
        mo.hstack([
            mo.stat(f"{_regret:.3%}", label="regret of the GENN optimum",
                    caption="expected response lost, scored on the MMM", bordered=True),
            mo.stat(f"{single_mmm['seconds'] / single_genn['seconds']:.0f}×",
                    label="faster optimisation",
                    caption=f"MMM {single_mmm['seconds']:.1f} s · GENN {single_genn['seconds'] * 1e3:.0f} ms",
                    bordered=True),
            mo.stat(f"{_lift:+.1%}", label="vs historical mix",
                    caption="expected media response, scored on the MMM", bordered=True),
        ], widths="equal"),
        _fig,
        mo.md(f"<span style='color:#6B6B6B'>pymc-marketing's `optimize_budget` took "
              f"{single_pmm['seconds']:.1f} s. The green bars optimise the *true* "
              "parameters in steady state, a reference only: the MMM can only be as right "
              "as its posterior.</span>"),
    ])
    return


@app.cell
def _(B_MAX, B_MIN, N_INITS, cached, genn_objective, mmm_F, mmm_objective, mo, np, optimise, x0_for):
    SWEEP_B = np.linspace(B_MIN, B_MAX, 9)          # includes the historical total
    SWEEP_LAM = [0.0, 0.5, 1.0, 2.0]

    def _run():
        rows = []
        grid = [(b, lam) for lam in SWEEP_LAM for b in SWEEP_B]
        for b, lam in mo.status.progress_bar(grid, title="Optimisation sweep (MMM and GENN)",
                                              remove_on_exit=True):
            x0 = x0_for(b)
            r_m = optimise(mmm_objective, b, lam, x0)
            r_g = optimise(genn_objective, b, lam, x0)
            f_m, f_g = mmm_F(r_m["x"], lam), mmm_F(r_g["x"], lam)
            rows.append({"B": b, "lam": lam, "x_mmm": r_m["x"], "x_genn": r_g["x"],
                         "t_mmm": r_m["seconds"], "t_genn": r_g["seconds"],
                         "ok_mmm": r_m["success"], "ok_genn": r_g["success"],
                         "F_mmm": f_m, "F_genn": f_g, "regret": (f_m - f_g) / abs(f_m)})
        return {"rows": rows, "measured": np.datetime64("now").astype(str)}

    sweep = cached(f"sweep_scaled_{len(SWEEP_B)}x{len(SWEEP_LAM)}_i{N_INITS}", _run)
    return SWEEP_LAM, sweep


@app.cell
def _(C_GENN, C_MMM, MUTED, SWEEP_LAM, build_s, mo, np, plt, sweep):
    _rows = sweep["rows"]
    _t_m = np.array([r["t_mmm"] for r in _rows])
    _t_g = np.array([r["t_genn"] for r in _rows])
    _q = np.arange(1, len(_rows) + 1)
    _cum_m, _cum_g = np.cumsum(_t_m), build_s + np.cumsum(_t_g)
    _cross = np.flatnonzero(_cum_g <= _cum_m)
    breakeven = int(_q[_cross[0]]) if len(_cross) else None
    # Extrapolated break-even from average per-query times
    _be_avg = build_s / (_t_m.mean() - _t_g.mean())

    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
    _a1.plot(_q, _cum_m / 60, color=C_MMM, marker="o", ms=3, label="optimise on the MMM")
    _a1.plot(_q, _cum_g / 60, color=C_GENN, marker="o", ms=3,
             label="build GENNs, then optimise on them")
    if breakeven:
        _a1.axvline(breakeven, color=MUTED, lw=1, ls="--")
        _a1.annotate(f"break-even: query {breakeven}", (breakeven, _cum_m[breakeven - 1] / 60),
                     xytext=(8, -14), textcoords="offset points", color=MUTED, fontsize=9)
    _a1.set_xlabel("number of budget questions answered")
    _a1.set_ylabel("cumulative wall time (min)")
    _a1.set_title("Total time to answer the sweep")
    _a1.legend(loc="upper left")
    _a1.set_ylim(0, None)

    _reg = np.array([r["regret"] for r in _rows])
    _lam = np.array([r["lam"] for r in _rows])
    for _k, _l in enumerate(SWEEP_LAM):
        _v = np.clip(_reg[_lam == _l], 1e-6, None) * 100
        _a2.scatter(_v, np.full(len(_v), _k) + np.linspace(-0.15, 0.15, len(_v)), s=18,
                    color=C_GENN, alpha=0.75, edgecolors="none")
    _a2.set_yticks(range(len(SWEEP_LAM)), [f"λ = {_l:g}" for _l in SWEEP_LAM])
    _a2.set_xscale("log")
    _a2.set_xlabel("regret (% of the MMM optimum, log)")
    _a2.set_title("Regret of each GENN optimum")
    _a2.grid(True, axis="x")
    _fig.tight_layout()

    _fails = sum(not (r["ok_mmm"] and r["ok_genn"]) for r in _rows)
    mo.vstack([
        mo.md(f"""
        ## 5 · Many questions: the scenario sweep

        {len(_rows)} optimisations: 9 total budgets (0.6–1.4× the historical weekly total)
        × {len(SWEEP_LAM)} risk levels λ ∈ {{{", ".join(f"{_l:g}" for _l in SWEEP_LAM)}}}.
        Each one runs on the MMM and on the GENNs with the same driver and start point.
        The GENN line starts at the build cost. Timings were measured when the
        sweep was first computed ({sweep["measured"]}) and are then cached.
        """),
        mo.hstack([
            mo.stat(f"{np.median(_t_m):.1f} s", label="per optimisation, MMM", caption="median", bordered=True),
            mo.stat(f"{np.median(_t_g) * 1e3:.0f} ms", label="per optimisation, GENN", caption="median", bordered=True),
            mo.stat(f"{breakeven if breakeven else '>' + str(len(_rows))}", label="break-even query",
                    caption=f"≈ {_be_avg:.0f} from average times", bordered=True),
            mo.stat(f"{np.median(_reg):.3%}", label="median regret", caption=f"max {_reg.max():.2%}", bordered=True),
        ], widths="equal"),
        _fig,
        mo.md(f"Failed optimisations: **{_fails}** of {len(_rows)}."),
    ])
    return (breakeven,)


@app.cell
def _(
    B_HIST, C_GENN, C_MMM, FAINT, genn_mu, genn_objective, genn_sd, mmm_mu, mmm_sd, mo, np,
    optimise, plt, sweep, x0_for,
):
    # Efficient frontier at the historical budget: GENN optima for a fine λ grid (fast),
    # each scored on the MMM, plus the MMM's own optima from the sweep.
    _lams = np.linspace(0, 3, 16)
    _x0 = x0_for(B_HIST)
    _pred, _true = [], []
    for _l in _lams:
        _x = optimise(genn_objective, B_HIST, float(_l), _x0)["x"]
        _pred.append((float(genn_sd["model"].predict_values(_x[None])[0, 0]),
                      float(genn_mu["model"].predict_values(_x[None])[0, 0])))
        _true.append((mmm_sd(_x)[0], mmm_mu(_x)[0]))
    _pred, _true = np.array(_pred) / 1e3, np.array(_true) / 1e3
    _mm = np.array([(mmm_sd(r["x_mmm"])[0], mmm_mu(r["x_mmm"])[0]) for r in sweep["rows"]
                    if np.isclose(r["B"], B_HIST)]) / 1e3

    _fig, _ax = plt.subplots(figsize=(7.5, 4.2))
    _ax.plot(_pred[:, 0], _pred[:, 1], color=C_GENN, lw=1.5, ls="--", label="GENN prediction")
    _ax.plot(_true[:, 0], _true[:, 1], color=C_GENN, marker="o", ms=5,
             label="GENN optima, scored on the MMM")
    _ax.scatter(_mm[:, 0], _mm[:, 1], s=90, facecolors="none", edgecolors=C_MMM, linewidths=2,
                zorder=4, label="MMM optima (λ = 0, 0.5, 1, 2)")
    _ax.annotate("λ = 0", _true[0], xytext=(8, 4), textcoords="offset points", color=FAINT, fontsize=9)
    _ax.annotate(f"λ = {_lams[-1]:g}", _true[-1], xytext=(8, -10), textcoords="offset points",
                 color=FAINT, fontsize=9)
    _ax.set_xlabel("risk: posterior std of response (thousands)")
    _ax.set_ylabel("expected response (thousands)")
    _ax.set_title(f"Risk–return frontier at {B_HIST / 1e3:,.0f}k per week")
    _ax.grid(True, axis="x")
    _ax.legend(loc="lower right", fontsize=8)
    _fig.tight_layout()

    mo.vstack([
        mo.md("""
        ### Risk-aware allocation: the efficient frontier

        Raising λ trades expected response for certainty: the allocation moves budget
        toward channels the posterior is surer about. The GENN traces the whole frontier
        (16 optimisations) in well under a second. Each of its allocations is then
        scored on the MMM, and the MMM's own optima sit on the same curve.
        """),
        _fig,
    ])
    return


@app.cell
def _(B_HIST, B_MAX, B_MIN, mo):
    whatif_B = mo.ui.slider(round(B_MIN, -3), round(B_MAX, -3), step=1000, value=round(B_HIST, -3),
                            label="weekly budget", show_value=True, full_width=True)
    whatif_lam = mo.ui.slider(0, 3, step=0.1, value=0.0, label="risk aversion λ", show_value=True,
                              full_width=True)
    whatif_check = mo.ui.run_button(label="Check this allocation on the MMM")
    return whatif_B, whatif_check, whatif_lam


@app.cell
def _(
    C_GENN, C_HIST, CHANNELS, genn_mu, genn_objective, genn_sd, mmm_mu, mmm_sd, mo, np,
    optimise, plt, time, whatif_B, whatif_check, whatif_lam, x0_for,
):
    _B, _l = float(whatif_B.value), float(whatif_lam.value)
    _t0 = time.perf_counter()
    _x0 = x0_for(_B)
    _x = optimise(genn_objective, _B, _l, _x0)["x"]
    _mu = float(genn_mu["model"].predict_values(_x[None])[0, 0])
    _sd = float(genn_sd["model"].predict_values(_x[None])[0, 0])
    _ms = (time.perf_counter() - _t0) * 1e3

    _fig, _ax = plt.subplots(figsize=(10, 3.2))
    _i = np.arange(len(CHANNELS))
    _ax.bar(_i - 0.2, _x0 / 1e3, 0.4, color=C_HIST, label="historical mix")
    _ax.bar(_i + 0.2, _x / 1e3, 0.4, color=C_GENN, label="GENN optimum")
    _ax.set_xticks(_i, CHANNELS)
    _ax.set_ylabel("weekly spend (thousands)")
    _ax.legend(loc="upper left")
    _fig.tight_layout()

    if whatif_check.value:
        _m, _s = mmm_mu(_x)[0], mmm_sd(_x)[0]
        _check = mo.md(f"**MMM check:** μ = {_m:,.0f}, σ = {_s:,.0f} (GENN said "
                       f"{_mu:,.0f} ± {_sd:,.0f}; difference {_mu / _m - 1:+.2%} / {_sd / _s - 1:+.2%}).")
    else:
        _check = mo.md("<span style='color:#6B6B6B'>Click the button to score this allocation on the MMM.</span>")

    mo.vstack([
        mo.md("## 6 · What-if, instantly\nMove the sliders: each change re-optimises on the GENNs."),
        whatif_B, whatif_lam,
        mo.md(f"Expected media response over the horizon **{_mu:,.0f} ± {_sd:,.0f}** "
              f"(GENN) · optimised in **{_ms:.0f} ms**"),
        _fig,
        mo.hstack([whatif_check, _check], justify="start", align="center"),
    ])
    return


@app.cell
def _(acc, breakeven, mo):
    mo.md(f"""
    ## Summary and caveats

    - **Accuracy.** The GENNs reproduce the MMM's mean response to {acc['mu']['value']:.2%} and its
      posterior std to {acc['sd']['value']:.2%} on held-out allocations. The optimisation regret
      above is the number that matters, because it is scored on the MMM itself.
    - **Speed.** Each GENN optimisation takes milliseconds instead of seconds. Counting the
      one-off build, the surrogate route is ahead from query {breakeven if breakeven else "(beyond the sweep)"}.
      After that every scenario, frontier point or slider move is close to free.
    - **Validity domain.** The GENNs only know the region they were sampled in:
      total budgets 0.6–1.4× historical, each channel 0.25–3× its historical spend, an
      {8}-week horizon, flat weekly spend. Questions outside it need new samples.
      Refitting the MMM on new data also means rebuilding the surrogates, which
      costs minutes.
    - **What is not modelled.** Time-varying spend within the horizon, channel interactions
      beyond the MMM's own structure, and model uncertainty in the MMM specification itself.
      σ is the posterior uncertainty *given* this model.
    - **Timing caveat.** Both routes run on one CPU thread (PyTensor's compiled C vs PyTorch).
      The MMM evaluation scales with the number of posterior draws, the GENN does not.
    """)
    return


if __name__ == "__main__":
    app.run()
