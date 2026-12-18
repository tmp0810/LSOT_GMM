"""Density plots, method comparisons and solver timings for the grid."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import multivariate_normal


def density_grid(gmm, bounds, count):
    x = np.linspace(*bounds, count)
    xx, yy = np.meshgrid(x, x)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    density = np.zeros(len(points))
    for weight, mean, covariance in zip(gmm.weights.detach().cpu().numpy(),
                                        gmm.means.detach().cpu().numpy(),
                                        gmm.covariances.detach().cpu().numpy()):
        density += weight*multivariate_normal.pdf(points, mean=mean, cov=covariance)
    return x, density.reshape(count, count)


def draw_density(ax, x, values, *, show_axes=False, cmap="RdGy"):
    ax.contour(x, x, values, 8, cmap=cmap)
    ax.set_aspect("equal")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(x[0], x[-1])
    if not show_axes:
        ax.axis("off")


def save_gaussian_overlay(folder, case, barycenter):
    fig, ax = plt.subplots(figsize=(5, 5))
    for source in case.inputs:
        x, density = density_grid(source, case.bounds, case.density_grid)
        draw_density(ax, x, density, show_axes=True, cmap="viridis")
    x, density = density_grid(barycenter, case.bounds, case.density_grid)
    draw_density(ax, x, density, show_axes=True, cmap="plasma")
    fig.tight_layout()
    fig.savefig(folder / "gaussian_overlay.png", dpi=170)
    fig.savefig(folder / "gaussian_overlay.pdf")
    plt.close(fig)


def save_method_grid(folder, records, size):
    fig, axes = plt.subplots(size, size, figsize=(2.6*size, 2.6*size), squeeze=False)
    for record in records:
        path = folder / "barycenters" / f"r{record['row']:02d}_c{record['col']:02d}.npz"
        with np.load(path) as data:
            draw_density(axes[record["row"], record["col"]], data["x"], data["density"])
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=.02, wspace=.02)
    fig.savefig(folder / "barycenters.png", dpi=150)
    fig.savefig(folder / "barycenters.pdf")
    plt.close(fig)


PHASES = (
    ('tuple_setup_ms', 'Tuple enumeration'),
    ('gaussian_cost_ms', 'Gaussian costs'),
    ('constraint_setup_ms', 'LP constraints'),
    ('lp_ms', 'LP solve'),
    ('mw2_finalize_ms', 'GMM construction / overhead'),
    ('init_ms', 'Initialization'),
    ('optimizer_ms', 'Optimization + checkpoint selection'),
)


def save_case_plots(out, summary, models, *, grid_nodes=None, bounds=(0., 1.)):
    """Compare methods with common contour levels and separate timing scales."""
    preferred = ['MW2'] + [name for name in models if name != 'MW2']
    summary = summary.set_index('name').loc[[n for n in preferred if n in summary['name'].values]]
    order = summary.index.tolist()
    fig, ax = plt.subplots(figsize=(max(5, len(order)*1.35), 3.8), layout='constrained')
    total = 'total_ms' if grid_nodes is None else 'grid_total_ms'
    seconds = summary[total+'_mean']/1000
    bars = ax.bar(range(len(order)), seconds, yerr=summary[total+'_std'].fillna(0)/1000, capsize=4)
    ax.bar_label(bars, fmt='%.2f s', padding=4)
    ax.set_xticks(range(len(order)), order, rotation=20 if len(order)>3 else 0)
    ax.set_ylabel('Total solver time (s)' if grid_nodes is None else 'Total grid solver time (s)')
    ax.margins(y=.2)
    fig.savefig(out/'runtime.png', dpi=170)
    plt.close(fig)

    groups = [[n for n in order if n == 'MW2'], [n for n in order if n != 'MW2']]
    groups = [g for g in groups if g]
    fig, axes = plt.subplots(1, len(groups), figsize=(5*len(groups), 4.2),
                             squeeze=False, layout='constrained')
    for ax, group in zip(axes[0], groups):
        base = np.zeros(len(group))
        for key, title in PHASES:
            col = key + '_mean'
            if col in summary:
                values = summary.loc[group, col].fillna(0).to_numpy()*(grid_nodes or 1)/1000
                if np.any(values):
                    ax.bar(range(len(group)), values, bottom=base, label=title)
                    base += values
        ax.set_xticks(range(len(group)), group,
                      rotation=20 if len(group)>3 else 0)
        ax.set_ylabel('Mean time (s)' if grid_nodes is None else 'Mean time per grid (s)')
        ax.legend(fontsize=8)
    fig.savefig(out/'runtime_breakdown.png', dpi=170)
    plt.close(fig)

    # Full method grids remain available for comparisons with more than five methods.
    if len(models) > 5:
        return
    grids = [density_grid(models[n][0], bounds, 160) for n in preferred]
    levels = np.linspace(0, max(z.max() for _, z in grids), 10)[1:]
    fig, axes = plt.subplots(1, len(grids), figsize=(3*len(grids), 3.3),
                             squeeze=False, layout='constrained')
    for ax, name, (x, z) in zip(axes[0], preferred, grids):
        ax.contour(x, x, z, levels=levels, cmap='viridis')
        ax.set(xlim=bounds, ylim=bounds, aspect='equal', xticks=[], yticks=[],
               title=f'{name}\nMW2 objective: {models[name][1]:.6f}')
    for suffix in ('png', 'pdf'):
        fig.savefig(out/f'comparison.{suffix}', dpi=170)
    plt.close(fig)
