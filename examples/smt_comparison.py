"""tiny-genn against SMT's GENN on SMT's benchmark problems (marimo notebook).

Edit:        uv run --group notebooks marimo edit examples/smt_comparison.py
Static HTML: uv run --group notebooks marimo export html examples/smt_comparison.py \
                 -o smt_comparison.html -- --run
             (--run computes with the default settings instead of waiting for the form)

Results are cached on disk per (problem, seed, settings) in __marimo__/cache, so a
second run with the same settings is instant.
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="tiny-genn vs SMT GENN")


@app.cell
def _():
    import logging
    import time

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from smt.problems import Branin, RobotArm, Rosenbrock, WaterFlow, WingWeight
    from smt.sampling_methods import LHS
    from smt.surrogate_models import GENN

    from tiny_genn import TorchGENN, prune, refit

    torch.set_num_threads(1)  # about 2x faster for tiny nets
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

    BG, GRID, TEXT, MUTED, FAINT = "#0A0A0A", "#1F1F1F", "#F5F5F5", "#A1A1A1", "#6B6B6B"
    VIOLET, AMBER, GREEN, BLUE = "#8B5CF6", "#F59E0B", "#10B981", "#3B82F6"
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "font.family": ["Inter", "DejaVu Sans", "sans-serif"], "font.size": 10,
        "text.color": TEXT, "axes.labelcolor": MUTED, "axes.titlecolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.titlesize": 11, "axes.titleweight": 600, "axes.titlelocation": "left",
        "legend.frameon": False, "legend.labelcolor": TEXT, "figure.dpi": 100,
    })
    return (
        AMBER, BLUE, Branin, FAINT, GENN, GREEN, LHS, RobotArm, Rosenbrock,
        TorchGENN, VIOLET, WaterFlow, WingWeight, mo, np, plt, prune, refit, time,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # tiny-genn vs SMT's GENN

    [SMT](https://smt.readthedocs.io) (the Surrogate Modeling Toolbox) ships its own
    gradient-enhanced neural network, `smt.surrogate_models.GENN`, and a set of standard
    test functions with analytic gradients. This notebook fits both libraries to the
    five SMT problems that `docs/pruning.md` uses and compares them on a held-out test
    set.

    **Models** (each sees the same $2n$ points with values and gradients):

    | Model | What it is |
    |---|---|
    | **SMT GENN [12, 12]** | SMT's GENN with its default settings, trained on train + validation |
    | **tiny-genn [12, 12]** | `TorchGENN` with the same architecture, trained on train + validation, no pruning. Same net as SMT's, so the gap between these two is the *training*: Adam then L-BFGS and the loss weighting |
    | **tiny-genn pruned** | the full pipeline: a wide net fitted on train, pruned with the validation set, then `refit` on train + validation |
    | **SMT GENN, pruned arch.** | SMT's GENN trained at the architecture pruning found. Shows whether the small net is good because of its *size* or because of how tiny-genn trains it |
    """)
    return


@app.cell
def _(Branin, RobotArm, Rosenbrock, WaterFlow, WingWeight, mo):
    import smt.problems as _smt_problems

    PROBLEMS = {
        "Rosenbrock": lambda: Rosenbrock(ndim=2),
        "Branin": lambda: Branin(ndim=2),
        "Robot arm": lambda: RobotArm(ndim=4),  # 2 arm segments: 4 inputs
        "Water flow": lambda: WaterFlow(),
        "Wing weight": lambda: WingWeight(),
    }
    MODELS = ["SMT GENN [12, 12]", "SMT GENN, pruned arch.", "tiny-genn [12, 12]", "tiny-genn pruned"]

    def _row(name):
        p = PROBLEMS[name]()
        return {"problem": name, "inputs": p.xlimits.shape[0],
                "domain": ", ".join(f"[{lo:g}, {hi:g}]" for lo, hi in p.xlimits[:4])
                + (" …" if p.xlimits.shape[0] > 4 else "")}

    mo.vstack([
        mo.md("## The test problems\nAll from `smt.problems`, with analytic gradients."),
        mo.ui.table([_row(n) for n in PROBLEMS], selection=None, pagination=False),
        mo.md(f"SMT has {len([n for n in dir(_smt_problems) if n[0].isupper()])} "
              "problem classes in all. These five are the smooth, continuous ones the pruning "
              "write-up was tuned on. Inputs are sampled by Latin hypercube in each "
              "problem's domain."),
    ])
    return MODELS, PROBLEMS


@app.cell
def _(PROBLEMS, mo):
    settings = mo.ui.dictionary({
        "problems": mo.ui.multiselect(list(PROBLEMS), value=list(PROBLEMS), label="problems"),
        "n_train": mo.ui.slider(20, 80, step=10, value=40, label="training points (validation: same number)"),
        "n_seeds": mo.ui.slider(1, 5, value=3, label="data sets (seeds) per problem"),
        "width": mo.ui.slider(16, 64, step=16, value=32, label="tiny-genn wide net: neurons per layer"),
        "n_inits": mo.ui.slider(1, 5, value=1, label="tiny-genn pruning: initializations (library default 5)"),
        "smt_iters": mo.ui.number(250, 10000, step=250, value=1000, label="SMT GENN: optimizer iterations (default 1000)"),
    }).form(submit_button_label="Run comparison", bordered=True)

    mo.vstack([
        mo.md("## Settings\nWith the defaults the first run takes about 8 minutes "
              "(about 30 s per problem and seed, nearly all of it pruning). "
              "Results are cached, so re-running with the same settings is instant."),
        settings,
    ])
    return (settings,)


@app.cell
def _(mo, settings):
    _defaults = {"problems": ["Rosenbrock", "Branin", "Robot arm", "Water flow", "Wing weight"],
                 "n_train": 40, "n_seeds": 3, "width": 32, "n_inits": 1, "smt_iters": 1000}
    cfg = settings.value or (_defaults if "run" in mo.cli_args() else None)
    mo.stop(cfg is None, mo.md("*Choose settings and click **Run comparison**.*"))
    mo.stop(not cfg["problems"], mo.md("*Pick at least one problem.*"))
    return (cfg,)


@app.cell
def _(GENN, LHS, PROBLEMS, TorchGENN, mo, np, prune, refit, time):
    def sample(problem, n, seed):
        x = LHS(xlimits=problem.xlimits, criterion="m", seed=seed)(n)
        y = problem(x)
        dy = np.column_stack([problem(x, kx=i)[:, 0] for i in range(x.shape[1])])
        return x, y, dy

    def n_params(sizes):
        return sum((a + 1) * b for a, b in zip(sizes[:-1], sizes[1:]))

    def fit_smt(hidden, x, y, dy, iters):
        m = GENN(print_global=False, hidden_layer_sizes=list(hidden), num_iterations=iters, seed=0)
        m.set_training_values(x, y)
        for i in range(x.shape[1]):
            m.set_training_derivatives(x, dy[:, i : i + 1], i)
        m.train()
        grads = lambda xs: np.column_stack(  # noqa: E731
            [m.predict_derivatives(xs, i)[:, 0] for i in range(xs.shape[1])]
        )
        return m.predict_values, grads

    def errors(predict_values, predict_gradients, x, y, dy, scale):
        """Relative L2 errors. Gradients are taken w.r.t. inputs scaled to the domain
        width (∂y/∂x_i · range_i), so an input with a tiny range cannot dominate."""
        ve = np.linalg.norm(predict_values(x) - y) / np.linalg.norm(y)
        g = predict_gradients(x)
        ge = np.linalg.norm((g - dy) * scale) / np.linalg.norm(dy * scale)
        return float(ve), float(ge)

    @mo.persistent_cache
    def run_case(name, seed, n_train, width, n_inits, smt_iters):
        """All four models on one data set. Returns plain records (cached to disk)."""
        p = PROBLEMS[name]()
        nx = p.xlimits.shape[0]
        scale = p.xlimits[:, 1] - p.xlimits[:, 0]
        xt, yt, dyt = sample(p, n_train, 3 * seed)
        xv, yv, dyv = sample(p, n_train, 3 * seed + 1)
        xs, ys, dys = sample(p, 1000, 3 * seed + 2)
        xa, ya, dya = np.vstack([xt, xv]), np.vstack([yt, yv]), np.vstack([dyt, dyv])
        out = []

        def record(model, hidden, seconds, pv, pg):
            ve, ge = errors(pv, pg, xs, ys, dys, scale)
            out.append({"problem": name, "seed": seed, "model": model,
                        "architecture": str([nx, *hidden, 1]),
                        "params": n_params([nx, *hidden, 1]),
                        "value_err": ve, "grad_err": ge, "fit_s": seconds})

        t = time.perf_counter()
        pv, pg = fit_smt([12, 12], xa, ya, dya, smt_iters)
        record("SMT GENN [12, 12]", [12, 12], time.perf_counter() - t, pv, pg)

        t = time.perf_counter()
        m = TorchGENN(hidden=[12, 12]).fit(xa, ya, dya)
        record("tiny-genn [12, 12]", [12, 12], time.perf_counter() - t,
               m.predict_values, m.predict_gradients)

        t = time.perf_counter()
        wide = TorchGENN(hidden=[width, width], group_lambd=1e-5).fit(xt, yt, dyt)
        small, _ = prune(wide, xv, yv, dyv, n_inits=n_inits)
        final = refit(small, xa, ya, dya)
        record("tiny-genn pruned", final.hidden, time.perf_counter() - t,
               final.predict_values, final.predict_gradients)

        t = time.perf_counter()
        pv, pg = fit_smt(final.hidden, xa, ya, dya, smt_iters)
        record("SMT GENN, pruned arch.", final.hidden, time.perf_counter() - t, pv, pg)
        return out

    return (run_case,)


@app.cell
def _(cfg, mo, run_case):
    _cases = [(n, s) for n in cfg["problems"] for s in range(cfg["n_seeds"])]
    results = []
    for _name, _seed in mo.status.progress_bar(
        _cases, title="Fitting and pruning", subtitle="cached cases return at once",
        remove_on_exit=True,
    ):
        results += run_case(_name, _seed, cfg["n_train"], cfg["width"], cfg["n_inits"],
                            cfg["smt_iters"])
    return (results,)


@app.cell
def _(AMBER, BLUE, GREEN, MODELS, VIOLET):
    # Color follows the model in every chart
    COLORS = dict(zip(MODELS, [AMBER, BLUE, GREEN, VIOLET]))
    return (COLORS,)


@app.cell
def _(COLORS, FAINT, MODELS, cfg, mo, np, plt, results):
    _probs = cfg["problems"]
    _metrics = [("value_err", "value error"), ("grad_err", "gradient error"), ("params", "parameters")]
    _fig, _axes = plt.subplots(len(_probs), 3, figsize=(11, 1.75 * len(_probs) + 0.9),
                               sharex="col", squeeze=False)
    for _i, _p in enumerate(_probs):
        for _j, (_key, _label) in enumerate(_metrics):
            _ax = _axes[_i, _j]
            for _k, _model in enumerate(MODELS):
                _v = np.array([r[_key] for r in results if r["problem"] == _p and r["model"] == _model])
                _jit = (np.arange(len(_v)) - (len(_v) - 1) / 2) * 0.12
                _ax.scatter(_v, _k + _jit, s=22, color=COLORS[_model], alpha=0.55,
                            edgecolors="none", zorder=2)
                _ax.scatter([np.median(_v)], [_k], s=110, marker="|", color=COLORS[_model],
                            linewidths=2.5, zorder=3)
            _ax.set_xscale("log")
            _ax.set_ylim(-0.7, len(MODELS) - 0.3)
            _ax.set_yticks(range(len(MODELS)))
            _ax.set_yticklabels(MODELS if _j == 0 else [], fontsize=8.5)
            _ax.tick_params(axis="y", length=0)
            _ax.set_title(f"{_p} · {_label}" if _j == 0 else _label, fontsize=9.5)
            if _i == len(_probs) - 1:
                _ax.set_xlabel(_label)
    _fig.text(0.99, 0.005, "errors: relative L2 on the test set · dots: one data set each · bar: median",
              ha="right", color=FAINT, fontsize=8)
    _fig.tight_layout(rect=(0, 0.02, 1, 1))

    mo.vstack([
        mo.md(f"""
        ## Results

        {len(_probs)} problems × {cfg["n_seeds"]} data sets, {cfg["n_train"]} training +
        {cfg["n_train"]} validation points each, 1000 test points. **Lower is better
        on every axis** (log scale). Gradient errors are w.r.t. inputs scaled to the domain
        width, the same scaling the pruning uses; otherwise one input of Water flow
        decides the whole gradient error.
        """),
        _fig,
    ])
    return


@app.cell
def _(MODELS, cfg, mo, np, results):
    def _median(p, model, key):
        return float(np.median([r[key] for r in results if r["problem"] == p and r["model"] == model]))

    table = []
    for _p in cfg["problems"]:
        for _model in MODELS:
            _rs = [r for r in results if r["problem"] == _p and r["model"] == _model]
            table.append({
                "problem": _p, "model": _model,
                "architectures": ", ".join(sorted({r["architecture"] for r in _rs})),
                "params (median)": int(_median(_p, _model, "params")),
                "value error": f"{_median(_p, _model, 'value_err'):.2%}",
                "gradient error": f"{_median(_p, _model, 'grad_err'):.2%}",
                "fit time (s)": round(_median(_p, _model, "fit_s"), 1),
            })

    # Head-to-head: pruned tiny-genn vs SMT's default, data set by data set
    def _wins(key):
        pairs = {}
        for r in results:
            pairs.setdefault((r["problem"], r["seed"]), {})[r["model"]] = r[key]
        return sum(d["tiny-genn pruned"] < d["SMT GENN [12, 12]"] for d in pairs.values()), len(pairs)

    _wv, _n = _wins("value_err")
    _wg, _ = _wins("grad_err")
    _ratio = np.median([
        _median(p, "SMT GENN [12, 12]", "grad_err") / _median(p, "tiny-genn pruned", "grad_err")
        for p in cfg["problems"]
    ])

    mo.vstack([
        mo.hstack([
            mo.stat(f"{_wv} / {_n}", label="lower value error", caption="tiny-genn pruned vs SMT GENN [12, 12], per data set", bordered=True),
            mo.stat(f"{_wg} / {_n}", label="lower gradient error", caption="same comparison", bordered=True),
            mo.stat(f"{_ratio:.1f}×", label="gradient error, SMT ÷ tiny-genn", caption="median over problems", bordered=True),
        ], widths="equal"),
        mo.md("### Medians per problem"),
        mo.ui.table(table, selection=None, pagination=False),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Reading the comparison fairly

    - **Same data, different budgets.** SMT's GENN runs a fixed number of Adam steps
      (`num_iterations`, default 1000) with L2 regularization `lambd=0.01`. tiny-genn
      runs 2000 Adam steps and then up to 200 L-BFGS steps, and its `lambd` is 1e-6. The
      *tiny-genn [12, 12]* row isolates this training difference: same architecture,
      same points. Raise SMT's iterations in the settings to see how much of the gap is
      budget.
    - **Fit time.** SMT's fit takes well under a second. The pruned pipeline takes tens of
      seconds because it fits a wide net and fine-tunes it at every pruning round. The
      cost buys a net that is usually smaller and is chosen by validation rather than
      fixed in advance. For an expensive simulator the fit time is negligible next to
      the samples.
    - **Size.** The *SMT GENN, pruned arch.* row trains SMT's GENN at the size pruning
      found. If it does about as well as tiny-genn pruned, the gain comes from finding
      the right size. If it does worse, it comes from tiny-genn's training.
    - **Validation points.** Both libraries see the same 2n points. Only tiny-genn uses
      half of them to choose the size before it refits on all of them.
    """)
    return


if __name__ == "__main__":
    app.run()
