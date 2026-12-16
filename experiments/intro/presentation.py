"""Export interpolation panels, including the W2/MW2/min-LSMT-B1D grid."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
import numpy as np


DEFAULT_TIMES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
PAPER_LABELS = (r"$\mathrm{W}_2$", r"$\mathrm{MW}_2$",
                r"$\underline{\mathrm{LSMT}}_{1,\mathrm{B1D}}$")


def time_tag(t):
    tag = f"{t:.12g}"
    return tag if "." in tag else tag + ".0"


def validate_times(times):
    values = np.asarray(times, dtype=float)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values > 1) or np.any(np.diff(values) <= 0)
            or len({time_tag(t) for t in values}) != len(values)):
        raise ValueError("times must be finite, distinct, increasing values in [0, 1]")
    return values


def _panel(axis, case, x, values, t, vmax, *, axis_labels=True):
    if case == "1d":
        color = "#24952a" if t == 0 else "#e33333" if t == 1 else "#3489cd"
        axis.plot(x, values, color=color, linewidth=1.6)
        axis.set_ylim(0, vmax * 1.08)
    else:
        # The same levels apply to every method and t in this case.
        axis.contour(x, x, values.reshape(len(x), len(x)),
                     levels=np.linspace(0.08 * vmax, 0.92 * vmax, 8),
                     cmap="rainbow", linewidths=0.9)
        axis.set_ylim(x[0], x[-1])
        axis.set_aspect("equal")
    axis.set_xlim(x[0], x[-1])
    axis.tick_params(labelsize=7)
    if axis_labels:
        axis.set_xlabel("x", fontsize=8)
        if case == "2d":
            axis.set_ylabel("y", fontsize=8)


def _row_label(axis, label, fontsize):
    if label != PAPER_LABELS[-1]:
        axis.annotate(label, xy=(-0.38, 0.5), xycoords="axes fraction",
                      rotation=90, ha="center", va="center", fontsize=fontsize)
        return

    # Mathtext has no \underline command. Add a vector rule beneath LSMT so
    # PNG and PDF exports work without a system LaTeX installation.
    text = TextPath((0, 0), r"$\mathrm{LSMT}_{1,\mathrm{B1D}}$", size=fontsize)
    base = TextPath((0, 0), r"$\mathrm{LSMT}$", size=fontsize).get_extents()
    rule = MplPath.unit_rectangle().transformed(
        Affine2D().scale(base.width, 0.045 * fontsize)
        .translate(base.x0, base.y0 - 0.13 * fontsize))
    path = MplPath.make_compound_path(text, rule).transformed(Affine2D().rotate_deg(90))
    bounds = path.get_extents()
    path = path.transformed(Affine2D().translate(-bounds.x0, -bounds.y0))
    drawing = DrawingArea(bounds.width, bounds.height)
    drawing.add_artist(PathPatch(path, facecolor=plt.rcParams["text.color"], linewidth=0))
    axis.add_artist(AnnotationBbox(drawing, (-0.38, 0.5), xycoords="axes fraction",
                                  frameon=False, pad=0, annotation_clip=False))


def _strip(case, x, times, rows, labels, path, vmax, *, axis_labels=True, labelsize=10):
    compact = case == "2d"
    figsize = ((2.2 * len(times) + 0.8, 2.4 * len(rows) + 0.2) if compact
               else (2.7 * len(times) + 0.6, 2.8 * len(rows)))
    figure, axes = plt.subplots(len(rows), len(times),
                               figsize=figsize, squeeze=False,
                               layout="compressed" if compact else None)
    for r, (sequence, label) in enumerate(zip(rows, labels)):
        for column, t in enumerate(times):
            _panel(axes[r, column], case, x, sequence[column], t, vmax, axis_labels=axis_labels)
            if r == 0:
                axes[r, column].set_title(rf"$t={time_tag(t)}$", fontsize=16, pad=10)
        _row_label(axes[r, 0], label, labelsize)
    if compact:
        # Compress the unused space around equal-aspect 2D panels as well as
        # the subplot gutters; reducing wspace alone leaves the square axes apart.
        figure.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.02, hspace=0.04)
    else:
        figure.subplots_adjust(left=0.065, right=0.985, bottom=0.12,
                               top=0.83 if len(rows) == 1 else 0.90,
                               wspace=0.36, hspace=0.48)
    figure.savefig(path.with_suffix(".png"), dpi=170, bbox_inches="tight")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def _paper_folders(count):
    # Keep the historical output folder names so existing runs can be replotted.
    return ("grid-W2", "MW2", f"min-LSOT-B1D_L{count}")


def export_paper_comparison(case, x, times, rows, output):
    """Draw just the three paper rows, with a shared scale for each dimension."""
    times = validate_times(times)
    shape = (len(times), len(x) if case == "1d" else len(x)**2)
    if len(rows) != len(PAPER_LABELS) or any(
        values.shape != shape or not np.isfinite(values).all()
        or np.any(values < 0) or not np.allclose(values.sum(axis=1), 1)
        for values in rows
    ):
        raise ValueError(f"invalid {case} grid probabilities for the paper comparison")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{case}_interpolation_comparison"
    vmax = max(float(values.max()) for values in rows)
    _strip(case, x, times, rows, PAPER_LABELS, path, vmax, axis_labels=False, labelsize=18)
    print(f"Saved {path}.png and .pdf", flush=True)


def export_sequences(case, x, points, times, sequences, output, *, grid_w2=None):
    """Save one folder per method/case; every density is a normalized grid mass.

    ``sequences`` maps method names to arrays (n_times, n_grid_points).
    ``grid_w2`` is computed once per case and shared by all comparison strips.
    A common y-limit/contour scale makes panels comparable across methods/t.
    """
    times = validate_times(times)
    all_sequences = dict(sequences)
    if grid_w2 is not None:
        all_sequences["grid-W2"] = grid_w2
    shape = (len(times), len(points))
    for name, values in all_sequences.items():
        if (values.shape != shape or not np.isfinite(values).all()
                or np.min(values) < 0 or not np.allclose(values.sum(axis=1), 1)):
            raise ValueError(f"invalid interpolation grid probabilities for {name}")
    vmax = max(float(values.max()) for values in all_sequences.values())
    for name, values in all_sequences.items():
        folder = Path(output) / "methods" / name / case
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "sequence.npz", times=times, x=x, points=points,
                            probabilities=values)
        for index, t in enumerate(times):
            figure, axis = plt.subplots(figsize=(4.2, 3.5))
            _panel(axis, case, x, values[index], t, vmax, axis_labels=False)
            figure.tight_layout()
            figure.savefig(folder / f"t_{time_tag(t)}.png", dpi=170)
            plt.close(figure)
        label = "Grid W2 (regularized)" if name == "grid-W2" else name
        _strip(case, x, times, [values], [label], folder / "interpolation_strip", vmax)
        if grid_w2 is not None and name != "grid-W2":
            _strip(case, x, times, [grid_w2, values],
                   ["Grid W2 (regularized)", name], folder / "w2_vs_method", vmax)
        print(f"Saved {case} {name}: {len(times)} time images + strips in {folder}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("results/intro"))
    parser.add_argument("--output-dir", type=Path, help="Defaults to --input-dir")
    parser.add_argument("--L", type=int, default=100, help="Projection count used for the saved run")
    args = parser.parse_args(argv)
    if args.L < 1:
        parser.error("--L must be positive")
    for case in ("1d", "2d"):
        rows = []
        for folder in _paper_folders(args.L):
            path = args.input_dir / "methods" / folder / case / "sequence.npz"
            try:
                with np.load(path) as data:
                    if not rows:
                        x, times = data["x"], data["times"]
                    elif not (np.array_equal(x, data["x"]) and np.array_equal(times, data["times"])):
                        parser.error(f"{path} uses a different grid or time list; use one run's results")
                    rows.append(data["probabilities"])
            except (OSError, ValueError, KeyError) as error:
                parser.error(f"cannot read {path}: {error}")
        try:
            export_paper_comparison(case, x, times, rows, args.output_dir or args.input_dir)
        except ValueError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
