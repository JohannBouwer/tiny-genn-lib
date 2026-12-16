"""Interactive marimo version of quickstart.py, with visuals of the pruning path.

Run with:  uv run --group notebooks marimo edit examples/quickstart_marimo.py
Or as an app:  uv run --group notebooks marimo run examples/quickstart_marimo.py
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="tiny-genn: fit, prune, refit, export")


@app.cell
def _():
    import logging

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from matplotlib.colors import Normalize

    from tiny_genn import TorchGENN, paired_bootstrap_se, prune, prune_path, refit

    torch.set_num_threads(1)  # about 2x faster for tiny nets
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

    # Dark theme: near-black background, off-white text, violet/amber accents.
    BG, GRID, TEXT, MUTED, FAINT = "#0A0A0A", "#1F1F1F", "#F5F5F5", "#A1A1A1", "#6B6B6B"
    VIOLET, AMBER, GREEN, GRAY = "#8B5CF6", "#F59E0B", "#10B981", "#6B7280"
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "font.family": ["Inter", "DejaVu Sans", "sans-serif"], "font.size": 10,
        "text.color": TEXT, "axes.labelcolor": MUTED, "axes.titlecolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.titlesize": 12, "axes.titleweight": 600, "axes.titlelocation": "left",
        "axes.titlepad": 10, "legend.frameon": False, "legend.labelcolor": TEXT,
        "lines.linewidth": 2.0, "figure.dpi": 100,
        "axes.prop_cycle": plt.cycler(color=[VIOLET, AMBER, GREEN, "#3B82F6", "#EC4899", GRAY]),
    })
    return (
        AMBER, BG, FAINT, GRAY, GREEN, MUTED, Normalize, TEXT, TorchGENN, VIOLET,
        mo, np, paired_bootstrap_se, plt, prune, prune_path, refit, torch,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # tiny-genn: from a wide net to a tiny one

    **tiny-genn** fits *gradient-enhanced neural networks* (GENNs): small tanh MLPs trained
    on function values **and** their gradients (Sobolev training). Each sample in $d$
    dimensions then carries $1 + d$ constraints instead of one. It then **prunes whole
    neurons** until the net is as small as it can be without losing accuracy, so the
    surrogate fits on small hardware.

    This notebook follows `examples/quickstart.py` and shows each step:

    1. sample the 2-D Rosenbrock function with its gradients,
    2. fit a **wide** GENN with a group-lasso penalty that drives unused neurons to zero,
    3. **prune** it round by round and watch the network shrink,
    4. **select** the smallest net that is as good as the best one, and **refit** it on all data,
    5. **export** it as a plain `torch.nn.Sequential`.
    """)
    return


@app.cell
def _(np):
    def rosenbrock(x):
        a, b = x[:, 0], x[:, 1]
        y = (1 - a) ** 2 + 100 * (b - a**2) ** 2
        dy = np.stack([-2 * (1 - a) - 400 * a * (b - a**2), 200 * (b - a**2)], axis=1)
        return y[:, None], dy

    def rel(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    # A grid for the surface plots
    g = np.linspace(-2, 2, 81)
    grid_a, grid_b = np.meshgrid(g, g)
    x_grid = np.column_stack([grid_a.ravel(), grid_b.ravel()])
    y_grid = rosenbrock(x_grid)[0].reshape(grid_a.shape)
    return grid_a, grid_b, rel, rosenbrock, x_grid, y_grid


@app.cell
def _(mo):
    settings = mo.ui.dictionary({
        "n_train": mo.ui.slider(10, 80, step=10, value=30, label="training points (validation: same number)"),
        "width": mo.ui.slider(8, 64, step=8, value=32, label="wide net: neurons per hidden layer"),
        "group_lambd": mo.ui.dropdown(["0", "1e-6", "1e-5", "1e-4"], value="1e-5", label="group-lasso strength λ_g"),
        "seed": mo.ui.number(0, 99, value=0, label="data seed"),
    }).form(submit_button_label="Fit and prune", bordered=True)

    mo.vstack([
        mo.md("## Settings\nThe defaults reproduce `quickstart.py`. "
              "Submitting refits and re-prunes (about 25 s with the defaults)."),
        settings,
    ])
    return (settings,)


@app.cell
def _(settings):
    _defaults = {"n_train": 30, "width": 32, "group_lambd": "1e-5", "seed": 0}
    cfg = settings.value or _defaults
    group_lambd = float(cfg["group_lambd"])
    return cfg, group_lambd


@app.cell
def _(cfg, np, rosenbrock):
    rng = np.random.default_rng(int(cfg["seed"]))
    _n = cfg["n_train"]
    x_train, x_val, x_test = (rng.uniform(-2, 2, (n, 2)) for n in (_n, _n, 1000))
    (y_train, dy_train), (y_val, dy_val), (y_test, dy_test) = map(
        rosenbrock, (x_train, x_val, x_test)
    )
    return dy_test, dy_train, dy_val, x_test, x_train, x_val, y_test, y_train, y_val


@app.cell
def _(AMBER, VIOLET, grid_a, grid_b, mo, np, plt, x_train, x_val, y_grid):
    def surface(ax, z, title, levels=None):
        """Filled contour of log10(1 + z), which shows the curved valley."""
        cs = ax.contourf(grid_a, grid_b, np.log10(1 + np.abs(z)), levels=levels if levels is not None else 20, cmap="viridis")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlabel("x₁")
        ax.set_ylabel("x₂")
        return cs

    _fig, _ax = plt.subplots(figsize=(5.2, 4.2))
    _cs = surface(_ax, y_grid, "Rosenbrock function, log₁₀(1 + y)")
    _fig.colorbar(_cs, ax=_ax, shrink=0.85)
    _ax.scatter(*x_train.T, s=36, c=VIOLET, edgecolors="#0A0A0A", linewidths=1.5, label="train")
    _ax.scatter(*x_val.T, s=36, c=AMBER, marker="D", edgecolors="#0A0A0A", linewidths=1.5, label="validation")
    _ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    _fig.tight_layout()

    mo.hstack([
        mo.md(f"""
        ## 1 · The data

        $$f(a, b) = (1 - a)^2 + 100\\,(b - a^2)^2$$

        A narrow curved valley that is hard to fit from few points. We sample
        **{len(x_train)} training** and **{len(x_val)} validation** points in $[-2, 2]^2$,
        each with its value *and* its 2-D gradient, plus 1000 test points.

        The validation set only decides *how small* the net can get. After pruning,
        `refit` trains on train + validation, so no expensive evaluation is wasted.
        """),
        _fig,
    ], widths=[1, 1.2], align="center")
    return (surface,)


@app.cell
def _(TorchGENN, cfg, dy_train, group_lambd, mo, x_train, y_train):
    with mo.status.spinner(title="Fitting the wide GENN…"):
        wide = TorchGENN(hidden=[cfg["width"]] * 2, group_lambd=group_lambd).fit(
            x_train, y_train, dy_train
        )
        # Same net without the group penalty, only to show what the penalty does
        plain = TorchGENN(hidden=[cfg["width"]] * 2, group_lambd=0.0).fit(
            x_train, y_train, dy_train
        )
    return plain, wide


@app.cell
def _(AMBER, GRAY, VIOLET, group_lambd, mo, np, plain, plt, wide):
    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for _h, _ax in enumerate(_axes):
        _with = np.sort(wide.group_norms()[_h].detach().numpy())[::-1]
        _without = np.sort(plain.group_norms()[_h].detach().numpy())[::-1]
        _r = np.arange(1, len(_with) + 1)
        _ax.plot(_r, _without, color=GRAY, marker="o", ms=4, label="λ_g = 0")
        _ax.plot(_r, _with, color=VIOLET, marker="o", ms=4, label=f"λ_g = {group_lambd:g}")
        _ax.set_yscale("log")
        _ax.set_title(f"Hidden layer {_h + 1}")
        _ax.set_xlabel("neuron, sorted by group norm")
    _axes[0].set_ylabel("group norm ‖g_j‖₂")
    _axes[1].legend(loc="upper right")
    _fig.tight_layout()

    mo.vstack([
        mo.md(f"""
        ## 2 · A wide fit with a group lasso

        `TorchGENN(hidden={wide.hidden}, group_lambd={group_lambd:g})` has
        **{wide.n_params} parameters**. Each hidden neuron $j$ owns one *group*
        $g_j$: its incoming weights, its bias and its outgoing weights. The penalty
        $\\lambda_g \\sum_j \\lVert g_j \\rVert_2$ pushes whole groups toward zero, so a
        neuron's group norm shows how much the net uses it. With the penalty
        (violet) the norms fall off faster than without it (gray): many neurons are
        close to unused, and removing them costs little.
        """),
        _fig,
    ])
    return


@app.cell
def _(dy_val, mo, np, paired_bootstrap_se, prune_path, wide, x_val, y_val):
    with mo.status.spinner(title="Pruning: greedy removal, fine-tune, debias, score…"):
        path = prune_path(wide, x_val, y_val, dy_val)

    # The default select="1se" rule, as in select_from_path: the smallest net whose
    # score gap to the best is within one paired-bootstrap standard error of that gap.
    path_models = [_p[0] for _p in path]
    scores = np.array([_p[3] for _p in path])
    i_best = int(scores.argmin())
    gap_se = paired_bootstrap_se(path_models, i_best, x_val, y_val, dy_val)
    eligible = scores - scores[i_best] <= gap_se
    eligible[i_best] = True
    chosen = min(np.flatnonzero(eligible), key=lambda i: path_models[i].n_params)
    return chosen, eligible, gap_se, i_best, path, path_models, scores


@app.cell
def _(chosen, mo, path):
    round_slider = mo.ui.slider(
        0, len(path) - 1, value=int(chosen), step=1, show_value=True, full_width=True,
        label="pruning round",
    )
    return (round_slider,)


@app.cell
def _(
    AMBER, FAINT, GREEN, MUTED, VIOLET, chosen, eligible, gap_se, i_best, mo, np,
    path_models, plt, round_slider, scores,
):
    _k = round_slider.value
    _rounds = np.arange(len(path_models))
    _widths = np.array([_m.hidden for _m in path_models])

    _fig, (_a1, _a2) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True,
                                    gridspec_kw={"height_ratios": [1, 1.2]})
    for _h, _c in enumerate([VIOLET, AMBER]):
        _a1.step(_rounds, _widths[:, _h], where="post", color=_c, label=f"layer {_h + 1}")
        _a1.annotate(f"layer {_h + 1}", (_rounds[-1], _widths[-1, _h]), xytext=(6, 0),
                     textcoords="offset points", va="center", color=MUTED, fontsize=9)
    _a1.set_ylabel("neurons")
    _a1.set_ylim(0, None)
    _a1.set_title("Layer widths along the pruning path")

    _a2.errorbar(_rounds, scores, yerr=np.nan_to_num(gap_se), fmt="none",
                 ecolor=FAINT, elinewidth=1, capsize=0)
    _a2.scatter(_rounds[~eligible], scores[~eligible], s=28, color=FAINT, zorder=3,
                label="worse than best by more than 1 SE")
    _a2.scatter(_rounds[eligible], scores[eligible], s=28, color=GREEN, zorder=3,
                label="within 1 SE of the best")
    _a2.axhline(scores[i_best], color=GREEN, lw=1, ls=":")
    _a2.scatter([chosen], [scores[chosen]], s=140, facecolors="none", edgecolors=AMBER,
                linewidths=2, zorder=4, label="selected: smallest within 1 SE")
    _a2.set_yscale("log")
    _a2.set_ylabel("validation score")
    _a2.set_xlabel("round")
    _a2.set_title("Validation score: ½ (value error + gradient error)")
    _a2.legend(loc="upper left", fontsize=8)
    for _ax in (_a1, _a2):
        _ax.axvline(_k, color=VIOLET, lw=1, ls="--")
    _fig.tight_layout()

    _m = path_models[_k]
    mo.vstack([
        mo.md(f"""
        ## 3 · Pruning, round by round

        Each round (`prune_path`) removes the neurons whose removal raises the training
        loss least, re-scoring the rest after every removal, until the loss has risen by
        10 %. It then **slices** the weight matrices, so the net really shrinks, fine-tunes
        with the penalty on, *debiases* with it off, and scores the net on the
        validation set. The path ran for **{len(path_models) - 1} rounds**.

        The best score is at round {i_best} ({path_models[i_best].n_params} params). The
        **1-SE rule** takes the smallest net whose gap to the best is within one
        paired-bootstrap standard error (gray bars): **round {chosen}, {path_models[chosen].hidden},
        {path_models[chosen].n_params} params**. Pruning often *improves* small-data fits, so
        the reference is the best net on the path, not the wide one.

        Move the slider to look at any round (it starts at the selected one).
        """),
        round_slider,
        mo.md(f"**Round {_k}:** hidden {_m.hidden} · **{_m.n_params} params** · "
              f"validation score {scores[_k]:.2e}"
              + (" · ⭐ selected" if _k == chosen else "")),
        _fig,
    ])
    return


@app.cell
def _(
    BG, FAINT, GRAY, MUTED, Normalize, TEXT, grid_a, grid_b, mo, np, path_models, plt,
    round_slider, surface, wide, x_grid, x_train, y_grid,
):
    def draw_network(ax, model, slots, norm):
        """Neurons as dots colored by group norm; removed neurons as hollow ghosts.

        Pruning reorders nothing it keeps, but which original slot a survivor came
        from is not recorded, so survivors are drawn centered and ghosts at the edges.
        """
        sizes = model.architecture
        n_slots = [sizes[0], *slots, sizes[-1]]
        span = max(n_slots)
        step = 2 / max(span - 1, 1)
        def ys(n):  # small layers (inputs) get wider spacing so labels don't collide
            return (np.arange(n) - (n - 1) / 2) * max(step, 0.4 if n <= 4 else 0)

        pos = []
        for li, (n_active, n_slot) in enumerate(zip(sizes, n_slots)):
            y_all = ys(n_slot)
            off = (n_slot - n_active) // 2
            pos.append(np.column_stack([np.full(n_active, li), y_all[off:off + n_active]]))
            ghost = np.r_[y_all[:off], y_all[off + n_active:]]
            ax.scatter(np.full(len(ghost), li), ghost, s=30, facecolors="none",
                       edgecolors=FAINT, linewidths=0.8, zorder=2)

        # Edges: opacity by |weight|, scaled per layer
        for li, layer in enumerate(model.layers):
            w = np.abs(layer.weight.detach().numpy())  # (out, in)
            w = w / (w.max() + 1e-12)
            src, dst = pos[li], pos[li + 1]
            for i in range(w.shape[0]):
                for j in range(w.shape[1]):
                    if w[i, j] > 0.1:
                        ax.plot([src[j, 0], dst[i, 0]], [src[j, 1], dst[i, 1]],
                                color=MUTED, lw=0.6, alpha=0.6 * w[i, j], zorder=1)

        cmap = plt.get_cmap("viridis")
        for li, g in enumerate(model.group_norms(), start=1):
            ax.scatter(*pos[li].T, s=48, c=cmap(norm(g.detach().numpy())),
                       edgecolors=BG, linewidths=1.5, zorder=3)
        for li in (0, len(sizes) - 1):
            ax.scatter(*pos[li].T, s=48, color=GRAY, edgecolors=BG, linewidths=1.5, zorder=3)
        for (x, y), name in zip(pos[0], ["x₁", "x₂"]):
            ax.annotate(name, (x, y), xytext=(-10, 0), textcoords="offset points",
                        ha="right", va="center", color=TEXT)
        ax.annotate("y", pos[-1][0], xytext=(10, 0), textcoords="offset points",
                    va="center", color=TEXT)
        ax.set_xlim(-0.4, len(sizes) - 0.6)
        ax.axis("off")

    _k = round_slider.value
    _m = path_models[_k]
    _all = np.concatenate([g.detach().numpy() for _mm in path_models for g in _mm.group_norms()])
    _norm = Normalize(vmin=0, vmax=_all.max())

    _fig, _ax = plt.subplots(figsize=(5.6, 4.6))
    draw_network(_ax, _m, wide.hidden, _norm)
    _ax.set_title(f"Round {_k}: {_m.architecture}, {_m.n_params} params")
    _cb = _fig.colorbar(plt.cm.ScalarMappable(norm=_norm, cmap="viridis"), ax=_ax,
                        shrink=0.6, location="bottom", pad=0.02)
    _cb.set_label("neuron group norm (hollow = pruned)", color=MUTED)
    _fig.tight_layout()

    _pred = _m.predict_values(x_grid).reshape(y_grid.shape)
    _levels = np.linspace(0, np.log10(1 + y_grid.max()), 21)
    _fig2, _axes = plt.subplots(1, 2, figsize=(7.6, 3.6))
    surface(_axes[0], _pred, "Network prediction", levels=_levels)
    _err = np.log10(np.abs(_pred - y_grid) / np.abs(y_grid).max() + 1e-12)
    _cs = _axes[1].contourf(grid_a, grid_b, _err, levels=np.linspace(-5, -1, 17),
                            cmap="magma", extend="both")
    _axes[1].set_title("log₁₀ |error| / max |y|")
    _axes[1].set_aspect("equal")
    _axes[1].grid(False)
    _axes[1].set_xlabel("x₁")
    _axes[1].scatter(*x_train.T, s=10, c="#F5F5F5", edgecolors="none", alpha=0.7)
    _fig2.colorbar(_cs, ax=_axes[1], shrink=0.8)
    _fig2.tight_layout()

    mo.hstack([_fig, _fig2], widths=[1, 1.35], align="center")
    return


@app.cell
def _(
    chosen, dy_test, dy_train, dy_val, mo, np, path_models, refit, rel, wide, x_test,
    x_train, x_val, y_test, y_train, y_val,
):
    small = path_models[chosen]
    with mo.status.spinner(title="Refitting the selected net on train + validation…"):
        final = refit(small, np.vstack([x_train, x_val]), np.vstack([y_train, y_val]),
                      np.vstack([dy_train, dy_val]))

    def _row(name, m):
        return {
            "model": name,
            "architecture": str(m.architecture),
            "params": m.n_params,
            "value error": f"{rel(m.predict_values(x_test), y_test):.2%}",
            "gradient error": f"{rel(m.predict_gradients(x_test), dy_test):.2%}",
        }

    _rows = [_row("wide", wide), _row("pruned", small), _row("pruned + refit", final)]

    mo.vstack([
        mo.md("""
        ## 4 · Refit and test

        `refit` keeps the selected architecture, warm-starts from its pruned weights,
        switches the group penalty off and trains on train + validation data.
        Errors are relative L2 errors on 1000 test points.
        """),
        mo.hstack([
            mo.stat(f"{wide.n_params / final.n_params:.1f}×", label="smaller than the wide net",
                    caption=f"{wide.n_params} → {final.n_params} params", bordered=True),
            mo.stat(f"{rel(final.predict_values(x_test), y_test):.2%}", label="value error, final",
                    caption=f"wide: {rel(wide.predict_values(x_test), y_test):.2%}", bordered=True),
            mo.stat(f"{rel(final.predict_gradients(x_test), dy_test):.2%}", label="gradient error, final",
                    caption=f"wide: {rel(wide.predict_gradients(x_test), dy_test):.2%}", bordered=True),
        ], widths="equal"),
        mo.ui.table(_rows, selection=None, pagination=False),
    ])
    return (final,)


@app.cell
def _(mo):
    run_inits = mo.ui.run_button(label="Run prune() over 3 initializations (about 1 min)")
    mo.vstack([
        mo.md("""
        ## 5 · Several initializations: `prune()`

        Above we pruned one wide net. The size the 1-SE rule picks depends mostly on
        the wide net's *initialization*, not on the data, so one path is noisy.
        `prune(wide, x_val, y_val, dy_val, n_inits=k)` retrains the wide net from
        `k − 1` other seeds, prunes each one and returns the **median-size** selection.
        This is what `quickstart.py` calls.
        """),
        run_inits,
    ])
    return (run_inits,)


@app.cell
def _(AMBER, MUTED, VIOLET, dy_val, mo, plt, prune, run_inits, wide, x_val, y_val):
    mo.stop(not run_inits.value, mo.md("*Click the button to run it.*"))

    with mo.status.spinner(title="Pruning 3 initializations…"):
        median_net, history = prune(wide, x_val, y_val, dy_val, n_inits=3)

    _fig, _ax = plt.subplots(figsize=(7, 3.4))
    _ax.plot([s.n_params for s in history], [s.score for s in history], color=VIOLET,
             marker="o", ms=4)
    _sel = next(s for s in history if s.selected)
    _ax.scatter([_sel.n_params], [_sel.score], s=140, facecolors="none", edgecolors=AMBER,
                linewidths=2, zorder=4)
    _ax.annotate(f"selected: {_sel.architecture}, {_sel.n_params} params",
                 (_sel.n_params, _sel.score), xytext=(10, 10), textcoords="offset points",
                 color=MUTED, fontsize=9)
    _ax.set_xscale("log")
    _ax.set_yscale("log")
    _ax.invert_xaxis()
    _ax.set_xlabel("parameters (pruning goes left → right)")
    _ax.set_ylabel("validation score")
    _ax.set_title("Path of the median-size run, from its history")
    _fig.tight_layout()

    mo.vstack([
        mo.md(f"Median-size selection over 3 initializations: **{median_net.architecture}, "
              f"{median_net.n_params} params**. `history` is a list of `PruneStep` records, "
              "ready to plot:"),
        _fig,
    ])
    return


@app.cell
def _(final, mo, np, torch, x_test):
    net = final.to_module()  # plain torch module, raw inputs -> raw outputs

    # Gradients come from autograd on the exported module and match the GENN's
    _x = torch.tensor(x_test[:5], requires_grad=True)
    (_dy,) = torch.autograd.grad(net(_x).sum(), _x)
    _match = np.allclose(_dy.numpy(), final.predict_gradients(x_test[:5]))

    mo.md(f"""
    ## 6 · Export

    `final.to_module()` returns a standalone `nn.Sequential` with the input and output
    scaling folded into the first and last layers. It needs neither tiny-genn nor NumPy
    and can go through `torch.jit.script`, `torch.export` or ONNX.

    ```
    {net}
    ```

    Autograd through the module gives the same gradients as `final.predict_gradients`:
    **{"yes ✓" if _match else "no ✗"}**.
    """)
    return


@app.cell
def _(final, mo, np, torch, wide):
    import io as _io
    import timeit as _timeit

    BATCH_SIZES = [1, 10, 100, 1_000, 10_000, 100_000]

    def stored_bytes(module, dtype):
        """Size of the module's state_dict saved with torch.save, in the given precision."""
        buf = _io.BytesIO()
        torch.save({k: v.to(dtype) for k, v in module.state_dict().items()}, buf)
        return buf.getbuffer().nbytes

    def seconds_per_point(module, n, with_grad, seed=0):
        """Best-of-3 time per input point. Each repeat runs for at least 0.2 s."""
        x = torch.as_tensor(np.random.default_rng(seed).uniform(-2, 2, (n, 2)))
        if with_grad:
            def call():
                xg = x.clone().requires_grad_(True)
                torch.autograd.grad(module(xg).sum(), xg)
        else:
            def call():
                with torch.inference_mode():
                    module(x)
        call()  # warm-up
        timer = _timeit.Timer(call)
        number, _ = timer.autorange()
        return min(timer.repeat(3, number)) / number / n

    nets = {"wide": wide.to_module(), "pruned + refit": final.to_module()}
    speed = []
    with mo.status.progress_bar(total=len(nets) * len(BATCH_SIZES) * 2,
                                title="Timing predictions…", remove_on_exit=True) as _bar:
        for _name, _net in nets.items():
            for _grad in (False, True):
                for _n in BATCH_SIZES:
                    speed.append({"model": _name, "with_grad": _grad, "batch": _n,
                                  "us_per_point": 1e6 * seconds_per_point(_net, _n, _grad)})
                    _bar.update()
    storage = {
        _name: {"float64": stored_bytes(_net, torch.float64),
                "float32": stored_bytes(_net, torch.float32)}
        for _name, _net in nets.items()
    }
    return BATCH_SIZES, speed, storage


@app.cell
def _(BATCH_SIZES, GRAY, MUTED, VIOLET, final, mo, plt, speed, storage, wide):
    def _t(model, grad, n):
        return next(r["us_per_point"] for r in speed
                    if r["model"] == model and r["with_grad"] == grad and r["batch"] == n)

    _colors = {"wide": GRAY, "pruned + refit": VIOLET}
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for _ax, _grad, _title in zip(_axes, (False, True), ("Values", "Values + gradients")):
        for _model, _c in _colors.items():
            _y = [_t(_model, _grad, n) for n in BATCH_SIZES]
            _ax.plot(BATCH_SIZES, _y, color=_c, marker="o", ms=5)
            _ax.annotate(_model, (BATCH_SIZES[-1], _y[-1]), xytext=(8, 0),
                         textcoords="offset points", va="center", color=MUTED, fontsize=9)
        _ax.set_xscale("log")
        _ax.set_yscale("log")
        _ax.set_xlim(None, BATCH_SIZES[-1] * 12)
        _ax.set_title(_title)
        _ax.set_xlabel("points per call (batch size)")
        _ax.grid(True, axis="both")
    _axes[0].set_ylabel("time per point (µs)")
    _fig.tight_layout()

    _big, _one = BATCH_SIZES[-1], BATCH_SIZES[0]
    _speedup = {g: _t("wide", g, _big) / _t("pruned + refit", g, _big) for g in (False, True)}
    _speedup_1 = _t("wide", False, _one) / _t("pruned + refit", False, _one)
    _macs = {n: sum(a * b for a, b in zip(m.architecture[:-1], m.architecture[1:]))
             for n, m in (("wide", wide), ("pruned", final))}

    _rows = [
        {"model": "wide", "architecture": str(wide.architecture), "params": wide.n_params,
         "multiply-adds per point": _macs["wide"],
         "raw weights, float32 (kB)": round(wide.n_params * 4 / 1024, 1),
         "stored, float64 (kB)": round(storage["wide"]["float64"] / 1024, 1),
         "stored, float32 (kB)": round(storage["wide"]["float32"] / 1024, 1)},
        {"model": "pruned + refit", "architecture": str(final.architecture), "params": final.n_params,
         "multiply-adds per point": _macs["pruned"],
         "raw weights, float32 (kB)": round(final.n_params * 4 / 1024, 1),
         "stored, float64 (kB)": round(storage["pruned + refit"]["float64"] / 1024, 1),
         "stored, float32 (kB)": round(storage["pruned + refit"]["float32"] / 1024, 1)},
    ]

    mo.vstack([
        mo.md("""
        ## 7 · Storage and prediction speed

        What pruning buys at deployment time. Both nets are timed as exported
        `nn.Sequential` modules (float64, one CPU thread) on batches from 1 to 100 000
        points. *Stored* is the size of the saved `state_dict`, including PyTorch's file
        overhead, in double and in single precision.
        """),
        mo.hstack([
            mo.stat(f"{wide.n_params / final.n_params:.1f}×", label="fewer parameters",
                    caption=f"{wide.n_params} → {final.n_params}", bordered=True),
            mo.stat(f"{storage['pruned + refit']['float32'] / 1024:.1f} kB",
                    label="stored, float32",
                    caption=f"wide: {storage['wide']['float32'] / 1024:.1f} kB", bordered=True),
            mo.stat(f"{_speedup[False]:.1f}×", label=f"faster values, batch {_big:,}",
                    caption=f"batch of 1: {_speedup_1:.1f}×", bordered=True),
            mo.stat(f"{_speedup[True]:.1f}×", label=f"faster values + gradients, batch {_big:,}",
                    bordered=True),
        ], widths="equal"),
        mo.ui.table(_rows, selection=None, pagination=False),
        _fig,
        mo.md(f"""
        **Reading the timings.** For a single point the time is mostly PyTorch's fixed
        per-call overhead (a few microseconds per layer), so the pruned net is barely
        faster ({_speedup_1:.1f}×). The arithmetic only dominates in large batches, and
        there the speed-up approaches, but stays below, the ratio of multiply-adds
        ({_macs['wide'] / _macs['pruned']:.1f}×): memory traffic and the tanh calls
        don't shrink as fast. The raw weights shrink exactly with the parameter count.
        A `torch.save` file adds about 2–3 kB of fixed overhead (zip headers and a few
        hundred bytes per tensor), which dominates files this small. A flat binary
        array or a C header would cost only the raw weights. On a
        microcontroller with a hand-written forward pass there is no per-call overhead,
        so the gain at batch size 1 would be closer to the multiply-add ratio.
        """),
    ])
    return


if __name__ == "__main__":
    app.run()
