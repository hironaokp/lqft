#!/usr/bin/env python3
"""Calculate folded ensemble-averaged disconnected trace products from Bridge++ logs."""

import argparse
import math
import re
import sys
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING
from pathlib import Path

if TYPE_CHECKING:
    import numpy as np

TRACE_HEADER = "The propagator Sq.mult(gm)'s trace:"
FLAVOR_HEADER = re.compile(r"Flavor\s*=\s*(\d+)")


def read_trace(path, nx, flavor):
    """Read one flavor's complex trace at every spatial lattice point."""
    in_trace = False
    active = False
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if line == TRACE_HEADER:
                if active:
                    break
                in_trace = True
                continue
            if not in_trace:
                continue

            match = FLAVOR_HEADER.fullmatch(line)
            if match:
                if active:
                    break
                active = int(match.group(1)) == flavor
                continue
            if not active:
                continue
            if not line:
                if rows:
                    break
                continue
            if line.startswith("Elapsed time:"):
                break

            try:
                fields = line.split()
                if len(fields) != 3:
                    raise ValueError("expected x real imag")
                x = int(fields[0])
                real, imag = map(float, fields[1:])
                if not 0 <= x < nx or x in rows:
                    raise ValueError(f"invalid or duplicate x={x}")
                if not (math.isfinite(real) and math.isfinite(imag)):
                    raise ValueError("non-finite trace")
                rows[x] = complex(real, imag)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc

    if not rows:
        raise ValueError(f"{path}: trace for Flavor = {flavor} not found")
    missing = sorted(set(range(nx)) - rows.keys())
    if missing:
        raise ValueError(f"{path}: missing lattice points {missing}")
    return [rows[x] for x in range(nx)]


def folded_product(trace):
    """T(x)*T(0), followed by periodic reflection averaging."""
    nx = len(trace)
    c = [tx * trace[0] for tx in trace]
    return [(c[x] + c[(-x) % nx]) / 2 for x in range(nx // 2 + 1)]


def standard_error_real(folded, mean):
    """Standard error assuming statistically independent configurations."""
    n = len(folded)
    if n < 2:
        return None
    return [
        math.sqrt(math.fsum((c[x].real - m.real)**2 for c in folded)
                  / (n * (n - 1)))
        for x, m in enumerate(mean)
    ]


@dataclass
class Statistics:
    temperature: Optional[float]
    nconf: int
    indices: "np.ndarray"
    r: "np.ndarray"
    spacing: float
    mean: "np.ndarray"
    covariance: "np.ndarray"
    mean_covariance: "np.ndarray"
    correlation: "np.ndarray"


@dataclass
class Ensemble:
    input_dir: Path
    temperature: Optional[float]
    a_tpc: Optional[float]
    value_scale: float
    nconf: int
    mean: list
    stderr_real: Optional[list]
    statistics: Optional[Statistics] = None


def calculate_statistics(folded, temperature, a_tpc, value_scale, args, input_dir):
    """Calculate sample covariance and correlation from already folded configurations."""
    import numpy as np

    nconf = len(folded)
    if nconf < 2:
        raise ValueError(f"{input_dir}: at least two configurations are needed for covariance")
    spacing = 1.0 if a_tpc is None else a_tpc
    indices = np.arange(args.xmin, args.xmax + 1)
    r = indices * spacing
    mask = np.ones(len(r), dtype=bool)
    if args.rmin is not None:
        mask &= r >= args.rmin - 1e-12 * max(1.0, abs(args.rmin))
    if args.rmax is not None:
        mask &= r <= args.rmax + 1e-12 * max(1.0, abs(args.rmax))
    indices, r = indices[mask], r[mask]
    if not len(r):
        raise ValueError(f"{input_dir}: no lattice points in statistics range")
    samples = np.asarray([[c[i].real for i in indices] for c in folded], dtype=float)
    samples *= value_scale
    if not np.isfinite(samples).all():
        raise ValueError(f"{input_dir}: non-finite scaled samples")
    mean = samples.mean(axis=0)
    centered = samples - mean
    centered[:, np.all(samples == samples[0], axis=0)] = 0.0
    covariance = centered.T @ centered / (nconf - 1)
    if not np.isfinite(covariance).all():
        raise ValueError(f"{input_dir}: non-finite covariance")
    mean_covariance = covariance / nconf
    std = np.sqrt(np.diag(covariance))
    denominator = np.outer(std, std)
    correlation = np.full(covariance.shape, np.nan)
    np.divide(covariance, denominator, out=correlation, where=denominator > 0)
    correlation = np.clip(correlation, -1, 1)
    if np.any(std == 0):
        print(f"Warning: {input_dir}: correlation undefined at zero-variance points "
              f"{indices[std == 0].tolist()}", file=sys.stderr)
    return Statistics(temperature, nconf, indices, r, spacing, mean,
                      covariance, mean_covariance, correlation)


def calculate_ensemble(input_dir, temperature, args):
    """Calculate and scale a single temperature's ensemble independently."""
    a_tpc = None
    value_scale = 1.0
    if temperature is not None:
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be finite and positive")
        inverse_a_tpc = args.nt * temperature
        try:
            a_tpc = 1.0 / inverse_a_tpc
            value_scale = inverse_a_tpc ** 6
        except (OverflowError, ZeroDivisionError):
            raise ValueError("Temperature gives an invalid scale factor")
        if not (math.isfinite(a_tpc) and a_tpc > 0
                and math.isfinite(value_scale) and value_scale > 0):
            raise ValueError("Temperature gives an invalid scale factor")

    if not input_dir.is_dir():
        raise ValueError(f"{input_dir}: input directory does not exist")
    files = sorted(p for p in input_dir.glob(args.pattern) if p.is_file())
    if not files:
        raise ValueError(f"{input_dir}: no matching input files")

    # Fold within each configuration, then calculate the ensemble statistics.
    folded = [folded_product(read_trace(p, args.nx, args.flavor))
              for p in files]
    nconf = len(folded)
    mean = []
    for x in range(args.nx // 2 + 1):
        real = math.fsum(c[x].real for c in folded) / nconf
        imag = math.fsum(c[x].imag for c in folded) / nconf
        mean.append(complex(real, imag))

    stderr_real = standard_error_real(folded, mean) if not args.no_plot else None
    if a_tpc is not None:
        mean = [c * value_scale for c in mean]
        if stderr_real is not None:
            stderr_real = [e * value_scale for e in stderr_real]

    statistics = None
    if args.statistics or args.matrix is not None or args.heatmap is not None or args.csv_dir is not None:
        statistics = calculate_statistics(folded, temperature, a_tpc, value_scale,
                                          args, input_dir)
    return Ensemble(input_dir, temperature, a_tpc, value_scale,
                    nconf, mean, stderr_real, statistics)


def plot_real(ensembles, output, use_tex=True,
              xmin=0, xmax=None, ymin=None, ymax=None, show_nconf=False):
    """Overlay the real part of each ensemble mean on one figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "text.usetex": use_tex,
        "font.family": "serif",
        "mathtext.fontset": "cm",
    })

    if xmax is None:
        xmax = len(ensembles[0].mean) - 1
    selected = slice(xmin, xmax + 1)

    fig, ax = plt.subplots()
    for ensemble in ensembles:
        x = list(range(xmin, xmax + 1))
        if ensemble.a_tpc is not None:
            x = [n * ensemble.a_tpc for n in x]
        y = [c.real for c in ensemble.mean[selected]]
        yerr = (None if ensemble.stderr_real is None
                else ensemble.stderr_real[selected])

        label = (rf"$T={ensemble.temperature:.2f}\,T_{{\mathrm{{pc}}}}$"
                 if ensemble.temperature is not None else None)
        if show_nconf:
            count_label = rf"$N_{{\mathrm{{conf}}}}={ensemble.nconf}$"
            label = f"{label}, {count_label}" if label else count_label

        ax.errorbar(x, y, yerr=yerr, marker="o", linestyle="none",
                    capsize=4, markerfacecolor="none", label=label)

    ax.axhline(0, color="gray", linestyle="--")
    ax.grid()
    if ensembles[0].temperature is not None or show_nconf:
        ax.legend(loc="lower right", frameon=False)
    if ensembles[0].a_tpc is None:
        ax.set_xlabel(r"$x/a$")
        ax.set_ylabel(r"$\mathrm{Re}\,\overline{C}(x)$")
    else:
        ax.set_xlabel(r"$x\ [(T_{\mathrm{pc}})^{-1}]$", fontsize=15)
        ax.set_ylabel(r"Disconnected part $[(T_{\mathrm{pc}})^6]$", fontsize=15)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    if ymin is not None or ymax is not None:
        ax.set_ylim(bottom=ymin, top=ymax)
    fig.subplots_adjust(bottom=0.13)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def save_csv(results, directory):
    import numpy as np
    directory.mkdir(parents=True, exist_ok=True)
    for k, s in enumerate(results):
        prefix = f"ensemble{k+1}" if s.temperature is None else f"ensemble{k+1}_T{s.temperature:g}"
        for name in ("covariance", "mean_covariance", "correlation"):
            matrix = getattr(s, name)
            # First row and column carry the matching distance coordinates.
            table = np.empty((len(s.r)+1, len(s.r)+1))
            table[0, 0] = np.nan
            table[0, 1:] = s.r
            table[1:, 0] = s.r
            table[1:, 1:] = matrix
            np.savetxt(directory / f"{prefix}_{name}.csv", table,
                       delimiter=",", fmt="%.12e")
        table = np.column_stack((s.indices, s.r, s.mean,
                                 np.sqrt(np.diag(s.mean_covariance))))
        np.savetxt(directory / f"{prefix}_mean.csv", table,
                   delimiter=",", fmt="%.12e", comments="",
                   header="lattice_index,distance,mean,sem")


def plot_heatmaps(results, output, use_tex):
    """Plot one Pearson correlation matrix per temperature with a shared scale."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"text.usetex": use_tex, "font.family": "serif",
                         "mathtext.fontset": "cm"})
    physical = results[0].temperature is not None
    xlabel = r"$x\ [(T_{\mathrm{pc}})^{-1}]$" if physical else r"$x/a$"
    ylabel = r"$y\ [(T_{\mathrm{pc}})^{-1}]$" if physical else r"$y/a$"

    # A balanced diverging palette: deep blue for negative correlations,
    # ivory for zero, and warm rust for positive correlations.
    cmap = LinearSegmentedColormap.from_list(
        "blue_ivory_rust",
        ["#26456e", "#6492bc", "#b8d0e4", "#faf8f4",
         "#f3c6a3", "#d37d45", "#963e25"],
        N=257,
    )
    # Distinguish undefined (zero-variance) entries from zero correlation.
    cmap.set_bad("#a8a8a8")
    norm = Normalize(vmin=-1.0, vmax=1.0)

    fig, axes = plt.subplots(1, len(results), squeeze=False,
                             figsize=(4.15 * len(results) + 1.0, 4.6),
                             layout="constrained")
    fig.get_layout_engine().set(w_pad=0.20, h_pad=0.22,
                                wspace=0.12, hspace=0.08)
    for ax, s in zip(axes[0], results):
        edges = np.r_[s.r - s.spacing / 2, s.r[-1] + s.spacing / 2]
        im = ax.pcolormesh(edges, edges, np.ma.masked_invalid(s.correlation),
                           shading="flat", cmap=cmap, norm=norm)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=not physical))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=not physical))
        ax.tick_params(direction="out", length=3, width=0.7)
        for spine in ax.spines.values():
            spine.set_linewidth(0.7)
        title = ""
        if s.temperature is not None:
            title = rf"$T={s.temperature:.2f}\, T_{{\mathrm{{pc}}}}$"
        ax.set_title(title, pad=12)
        ax.set_xlabel(xlabel, labelpad=8)
        ax.set_ylabel(ylabel, labelpad=8)

    cbar = fig.colorbar(im, ax=axes[0].tolist(),
                        shrink=0.86 if len(results) == 1 else 0.72, pad=0.04,
                        ticks=[-1, -0.5, 0, 0.5, 1])
    cbar.set_label(r"Correlation coefficient [($T_\mathrm{pc})^{12}$]", labelpad=9)
    cbar.outline.set_linewidth(0.6)
    cbar.ax.tick_params(length=3, width=0.7)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, nargs="+",
                        help="One directory of Bridge++ logs per temperature")
    parser.add_argument("--nx", type=int, default=48, help="Spatial extent (default: 48)")
    parser.add_argument("--flavor", type=int, choices=(1, 2), default=1,
                        help="Flavor to read (default: 1)")
    parser.add_argument("--pattern", default="*.txt", help="Input glob (default: *.txt)")
    parser.add_argument("--plot", type=Path, default=Path("disc_ensemble.png"),
                        help="Plot output path (default: disc_ensemble.png)")
    parser.add_argument("--no-plot", action="store_true", help="Skip the original ensemble-mean plot (explicit statistics heatmaps are independent)")
    parser.add_argument("--no-tex", action="store_true",
                        help="Use Matplotlib mathtext instead of external LaTeX")
    parser.add_argument("--xmin", "--x-min", type=int, default=0,
                        help="First lattice point to plot (inclusive)")
    parser.add_argument("--xmax", "--x-max", type=int,
                        help="Last lattice point to plot (inclusive; default: Nx//2)")
    parser.add_argument("--ymin", "--y-min", type=float, help="Lower y-axis limit")
    parser.add_argument("--ymax", "--y-max", type=float, help="Upper y-axis limit")
    parser.add_argument("--temperature", "--t-over-tpc", "--T", type=float,
                        nargs="+",
                        help="Temperature ratios T/Tpc, in input directory order")
    parser.add_argument("--show-nconf", action="store_true",
                        help="Include each ensemble's sample count in its legend label")
    parser.add_argument("--statistics", action="store_true",
                        help="Add Pearson correlation heatmaps")
    parser.add_argument("--matrix", choices=("correlation",),
                        help="Draw correlation heatmaps (legacy option; same as --statistics)")
    parser.add_argument("--heatmap", type=Path,
                        help="Statistics heatmap output path (default: disc_statistics.pdf)")
    parser.add_argument("--csv-dir", type=Path,
                        help="Save covariance, mean covariance, correlation and statistical mean CSVs")
    parser.add_argument("--rmin", type=float, help="Statistics distance lower limit in plotted units")
    parser.add_argument("--rmax", type=float, help="Statistics distance upper limit in plotted units")
    parser.add_argument("--nt", type=int, default=4,
                        help="Temporal lattice extent (default: 4)")
    args = parser.parse_args()

    if args.nx <= 0:
        parser.error("--nx must be positive")
    if args.nt <= 0:
        parser.error("--nt must be positive")
    if args.temperature is None:
        if len(args.input_dir) != 1:
            parser.error("Specify one --temperature value per input directory")
        temperatures = [None]
    else:
        temperatures = args.temperature
        if len(temperatures) != len(args.input_dir):
            parser.error("Specify one --temperature value per input directory")
    if args.xmax is None:
        args.xmax = args.nx // 2
    if not 0 <= args.xmin <= args.xmax <= args.nx // 2:
        parser.error("Require 0 <= xmin <= xmax <= Nx//2")
    if any(v is not None and not math.isfinite(v) for v in (args.ymin, args.ymax)):
        parser.error("Y-axis limits must be finite")
    if args.ymin is not None and args.ymax is not None and args.ymin >= args.ymax:
        parser.error("Require ymin < ymax")
    draw_stats = args.statistics or args.matrix is not None or args.heatmap is not None
    if any(v is not None and (not math.isfinite(v) or v < 0) for v in (args.rmin, args.rmax)):
        parser.error("Statistics distance limits must be finite and nonnegative")
    if args.rmin is not None and args.rmax is not None and args.rmin > args.rmax:
        parser.error("Require rmin <= rmax")
    if (args.rmin is not None or args.rmax is not None) and not (draw_stats or args.csv_dir is not None):
        parser.error("--rmin and --rmax require statistical analysis")
    if draw_stats and not args.no_plot and (args.heatmap or Path("disc_statistics.pdf")).resolve() == args.plot.resolve():
        parser.error("Use different output paths for the ensemble plot and heatmap")
    # Validate and calculate every ensemble before writing output.
    try:
        ensembles = [
            calculate_ensemble(directory, temperature, args)
            for directory, temperature in zip(args.input_dir, temperatures)
        ]
    except ImportError:
        parser.exit(1, "Error: statistical analysis requires numpy.\n")
    except (OSError, ValueError, ArithmeticError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    if draw_stats or args.csv_dir is not None:
        results = [ensemble.statistics for ensemble in ensembles]
        try:
            if args.csv_dir is not None:
                save_csv(results, args.csv_dir)
                print(f"Statistics CSVs saved: {args.csv_dir}", file=sys.stderr)
            if draw_stats:
                heatmap = args.heatmap or Path("disc_statistics.pdf")
                plot_heatmaps(results, heatmap, not args.no_tex)
                print(f"Heatmap saved: {heatmap}", file=sys.stderr)
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            parser.exit(1, f"Error: statistics output: {exc}\n")

    if not args.no_plot:
        try:
            for ensemble in ensembles:
                if ensemble.stderr_real is None:
                    print(f"Warning: {ensemble.input_dir}: Nconf < 2; "
                          "standard error is undefined, plotting without error bars.",
                          file=sys.stderr)
            plot_real(ensembles, args.plot, use_tex=not args.no_tex,
                      xmin=args.xmin, xmax=args.xmax, ymin=args.ymin, ymax=args.ymax,
                      show_nconf=args.show_nconf)
        except ImportError:
            parser.exit(1, "Error: plotting requires matplotlib; install it or use --no-plot.\n")
        except RuntimeError as exc:
            parser.exit(1, f"Error: could not render plot: {exc}\n"
                        "Ensure LaTeX and its dependencies are installed, or use --no-tex.\n")
        except (OSError, ValueError) as exc:
            parser.exit(1, f"Error: could not save plot: {exc}\n")
        print(f"Plot saved: {args.plot}", file=sys.stderr)

    # Preserve the three-column format for a single ensemble.
    # For multiple ensembles, add a T/Tpc column.
    multiple = len(ensembles) > 1
    if multiple:
        print("# T/Tpc x*Tpc Re(C)/Tpc^6 Im(C)/Tpc^6")
    for ensemble in ensembles:
        for x, c in enumerate(ensemble.mean):
            if ensemble.a_tpc is None:
                row = f"{x:5d} {c.real: .12e} {c.imag: .12e}"
            else:
                row = (f"{x * ensemble.a_tpc: .12e} "
                       f"{c.real: .12e} {c.imag: .12e}")
            if multiple:
                row = f"{ensemble.temperature:.12g} {row}"
            print(row)

        if ensemble.a_tpc is not None:
            print(f"T/Tpc = {ensemble.temperature:g}, Nt = {args.nt}, "
                  f"a*Tpc = {ensemble.a_tpc:.12g}, C scale = {ensemble.value_scale:.12g} "
                  "(units: Tpc^-1, Tpc^6)", file=sys.stderr)
        print(f"Directory = {ensemble.input_dir}, Nconf = {ensemble.nconf}, "
              f"Nx = {args.nx}, Flavor = {args.flavor}, "
              f"folded points = {args.nx // 2 + 1}", file=sys.stderr)


if __name__ == "__main__":
    main()
