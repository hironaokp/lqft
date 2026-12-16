#!/usr/bin/env python3
"""Calculate folded ensemble-averaged connected correlators from Bridge++ logs."""

import argparse
import math
import re
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

CORR_HEADER = "Tr {GM4 GM5 Sq(x, 0) GM5 GM4 Sq(x, 0)^*}:"
FLAVOR_HEADER = re.compile(r"Flavor\s*=\s*(\d+)")


def read_correlator(path, nx, flavor):
    """Read one flavor's complex connected correlator at each spatial lattice point."""
    in_trace = False
    active = False
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if line == CORR_HEADER:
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
                    raise ValueError("non-finite correlator")
                rows[x] = complex(real, imag)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc

    if not rows:
        raise ValueError(f"{path}: connected correlator for Flavor = {flavor} not found")
    missing = sorted(set(range(nx)) - rows.keys())
    if missing:
        raise ValueError(f"{path}: missing lattice points {missing}")
    return [rows[x] for x in range(nx)]


def fold_correlator(c):
    """Average C(x) and C(-x) for each configuration."""
    nx = len(c)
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


def natural_log_real(mean, stderr_real):
    """Log of the real ensemble mean and its first-order propagated SEM."""
    values = []
    errors = [] if stderr_real is not None else None
    for i, c in enumerate(mean):
        positive = c.real > 0 and math.isfinite(c.real)
        values.append(math.log(c.real) if positive else math.nan)
        if errors is not None:
            errors.append(stderr_real[i] / c.real if positive else math.nan)
    return values, errors


@dataclass
class Ensemble:
    temperature: Optional[float]
    a_tpc: Optional[float]
    mean: list
    errors: Optional[list]
    log_values: Optional[list]
    nconf: int
    stderr_real: Optional[list]
    covariance_real: Optional[object] = None  # covariance of the real ensemble mean


@dataclass
class FitResult:
    A: float
    m: float
    A_error: float
    m_error: float
    chi2: float
    dof: int
    rmin: float
    rmax: float
    r0: float
    B: float
    alpha: float
    alpha_error: Optional[float]
    m_alpha_corr: Optional[float]
    kind: str = "combined"


def fit_weights(ensemble, mask, yscale, uncorrelated=False):
    """Return curve_fit sigma and a matching residual/Jacobian whitening function."""
    import numpy as np
    from scipy.linalg import cholesky, solve_triangular

    if uncorrelated:
        sigma = np.asarray(ensemble.stderr_real)[mask] / yscale
        if not np.all(np.isfinite(sigma) & (sigma > 0)):
            raise ValueError("Fit requires finite positive normalized standard errors")

        def whiten(v):
            return v / (sigma[:, None] if v.ndim == 2 else sigma)

        return sigma, whiten

    npoints = int(np.count_nonzero(mask))
    if ensemble.covariance_real is None:
        raise ValueError("Covariance of the ensemble mean is unavailable")
    if ensemble.nconf <= npoints:
        raise ValueError(f"Correlated fit requires more configurations than fit points "
                         f"(Nconf={ensemble.nconf}, points={npoints})")

    cov = ensemble.covariance_real[np.ix_(mask, mask)] / yscale / yscale
    if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) <= 0):
        raise ValueError("Selected covariance must be finite with positive variances")
    # Test numerical rank on the correlation matrix so different point
    # variances do not alone cause an apparent rank deficiency.
    std = np.sqrt(np.diag(cov))
    corr = cov / std[:, None] / std[None, :]
    if np.linalg.matrix_rank(corr, hermitian=True) < npoints:
        raise ValueError("Selected covariance is numerically rank deficient; "
                         "try a smaller fit range or more independent configurations. "
                         "No diagonal or pseudoinverse fallback is applied.")
    # Cholesky whitening implements v.T @ inv(cov) @ v without an explicit inverse.
    try:
        lower = cholesky(cov, lower=True)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Selected covariance is not positive definite; "
                         "try a smaller fit range or more independent configurations. "
                         "No diagonal or pseudoinverse fallback is applied.") from exc

    def whiten(v):
        return solve_triangular(lower, v, lower=True)

    return cov, whiten


def fit_ensemble(ensemble, args, rmin, rmax):
    """Chi-square fit to the real ensemble mean, in plot units."""
    import numpy as np
    from scipy.optimize import curve_fit

    if ensemble.stderr_real is None:
        raise ValueError("At least two configurations are required for fitting")
    r = np.arange(len(ensemble.mean), dtype=float)
    if ensemble.a_tpc is not None:
        r *= ensemble.a_tpc
    # Compare in the actual plotted coordinate (r*Tpc or r/a).
    lo = r[args.xmin] if rmin is None else rmin
    hi = r[args.xmax] if rmax is None else rmax
    tol = 1e-12 * max(abs(lo), abs(hi), 1.0)
    mask = (r > 0) & (r >= lo - tol) & (r <= hi + tol)
    r = r[mask]
    y = np.array([c.real for c in ensemble.mean])[mask]
    sigma = np.asarray(ensemble.stderr_real)[mask]
    free_alpha = args.fit_alpha
    fixed_alpha = 1.0 if args.alpha is None else args.alpha
    nparam = 3 if free_alpha else 2
    if len(r) <= nparam:
        raise ValueError(f"Fit needs at least {nparam + 1} nonzero-distance points")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(sigma) & (sigma > 0)):
        raise ValueError("Fit requires finite means and strictly positive standard errors")
    if not np.any(y):
        raise ValueError("All selected means are zero; mass is not identifiable")

    # Fit the amplitude at the first selected distance:
    # B = A exp(-m*r0) / r0**alpha. This improves conditioning.
    yscale = float(np.max(np.abs(y)))
    yn = y / yscale
    fit_sigma, whiten = fit_weights(ensemble, mask, yscale, args.uncorrelated)
    yw = whiten(yn)
    r0 = float(r[0])
    span = float(r[-1] - r[0])

    def model(x, b, m, alpha=fixed_alpha):
        return b * np.exp(-m * (x - r0) - alpha * np.log(x / r0))

    def jac(x, b, m, alpha=fixed_alpha):
        f = model(x, 1.0, m, alpha)
        columns = [f, -b * (x - r0) * f]
        if free_alpha:
            columns.append(-b * np.log(x / r0) * f)
        return np.column_stack(columns)

    # Initial guesses from the logarithm are only used to initialize the
    # nonlinear fit; the objective is always calculated on the original C.
    nonzero = yn != 0
    logy = np.log(np.abs(yn[nonzero]))
    rr = r[nonzero]
    seeds = []
    if free_alpha and len(rr) >= 3:
        design = np.column_stack((np.ones(len(rr)), -(rr - r0),
                                  -np.log(rr / r0)))
        coef = np.linalg.lstsq(design, logy, rcond=None)[0]
        seeds.append((float(np.clip(coef[1], 0, 100 / span)),
                      float(np.clip(coef[2], -20, 20))))
    for alpha0 in ([0.0, 1.0, 2.0] if free_alpha else [fixed_alpha]):
        m0 = 1.0 / span
        if len(rr) >= 2:
            slope = np.polyfit(rr, logy + alpha0 * np.log(rr / r0), 1)[0]
            m0 = float(np.clip(-slope, 0.01 / span, 20 / span))
        seeds.append((m0, alpha0))

    best = None
    last_error = None
    for m0, alpha0 in seeds:
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                f0 = model(r, 1.0, m0, alpha0)
                fw = whiten(f0)
                b0 = float((fw @ yw) / (fw @ fw))
                # B and A differ only by a positive factor. Use a positive
                # feasible initial amplitude even when the unconstrained
                # analytic amplitude is negative.
                if not math.isfinite(b0) or b0 <= 0:
                    b0 = max(float(np.max(yn)), 1e-3)
                p0 = [b0, m0, alpha0] if free_alpha else [b0, m0]
                lower = [0.0, 0.0, -np.inf] if free_alpha else [0.0, 0.0]
                upper = [np.inf] * nparam
                params, cov = curve_fit(
                    model, r, yn, p0=p0, sigma=fit_sigma, absolute_sigma=True,
                    bounds=(lower, upper), jac=jac,
                    x_scale="jac", max_nfev=20000,
                )
                residual = whiten(yn - model(r, *params))
                chi2 = float(residual @ residual)
            if math.isfinite(chi2) and (best is None or chi2 < best[0]):
                best = chi2, params, cov
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            last_error = exc

    if best is None:
        raise ValueError(f"Fit failed: {last_error}")
    chi2, params, cov = best
    b, m = map(float, params[:2])
    alpha = float(params[2]) if free_alpha else fixed_alpha
    if b <= 0:
        raise ValueError("Fit reached A=0; no strictly positive amplitude was found")
    if not np.all(np.isfinite(cov)):
        raise ValueError("Fit parameter covariance is not finite")
    if np.linalg.matrix_rank(whiten(jac(r, *params))) < nparam:
        raise ValueError(f"Fit parameters are not separately identifiable "
                         f"(normalized amplitude={b:.6g}, m={m:.6g}, alpha={alpha:.6g}); "
                         "the positive amplitude may be near zero")

    B = b * yscale
    factor = math.exp(m * r0 + alpha * math.log(r0))
    A = B * factor
    if A <= 0 or B <= 0:
        raise ValueError("Fit amplitude is zero at numerical precision; a positive fit is unavailable")
    # Propagate the full fit covariance when transforming B back to A.
    grad_A = [yscale * factor, r0 * A]
    if free_alpha:
        grad_A.append(math.log(r0) * A)
    grad_A = np.asarray(grad_A)
    A_error = math.sqrt(max(0.0, float(grad_A @ cov @ grad_A)))
    m_error = math.sqrt(max(0.0, float(cov[1, 1])))
    alpha_error = math.sqrt(max(0.0, float(cov[2, 2]))) if free_alpha else None
    m_alpha_corr = (float(np.clip(cov[1, 2] / (m_error * alpha_error), -1, 1))
                    if free_alpha and m_error > 0 and alpha_error > 0 else None)
    if not all(math.isfinite(v) for v in (A, m, alpha, A_error, m_error, chi2)):
        raise ValueError("Fit returned non-finite parameters or uncertainty")
    if alpha_error is not None and not math.isfinite(alpha_error):
        raise ValueError("Fit returned non-finite alpha uncertainty")
    return FitResult(A, m, A_error, m_error, chi2, len(r) - nparam,
                     r0, float(r[-1]), r0, B, alpha, alpha_error, m_alpha_corr)


def fit_power(ensemble, args, rmin, rmax, kind="short"):
    """Fit A*r**p on the original correlator, with a free signed exponent p."""
    import numpy as np
    from scipy.optimize import curve_fit

    region = "Short-distance fit" if kind == "short" else "Power-law fit"

    if ensemble.stderr_real is None:
        raise ValueError("At least two configurations are required for fitting")
    r = np.arange(len(ensemble.mean), dtype=float)
    if ensemble.a_tpc is not None:
        r *= ensemble.a_tpc
    lo = r[args.xmin] if rmin is None else rmin
    hi = r[args.xmax] if rmax is None else rmax
    tol = 1e-12 * max(abs(lo), abs(hi), 1.0)
    mask = (r > 0) & (r >= lo - tol) & (r <= hi + tol)
    r = r[mask]
    y = np.array([c.real for c in ensemble.mean])[mask]
    sigma = np.asarray(ensemble.stderr_real)[mask]
    if len(r) < 3:
        raise ValueError(f"{region} needs at least three nonzero-distance points")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(sigma) & (sigma > 0)):
        raise ValueError(f"{region} requires finite means and positive standard errors")
    if not np.any(y):
        raise ValueError(f"{region}: all selected means are zero")

    r0 = float(r[0])
    yscale = float(np.max(np.abs(y)))
    yn = y / yscale
    fit_sigma, whiten = fit_weights(ensemble, mask, yscale, args.uncorrelated)
    yw = whiten(yn)
    lr = np.log(r / r0)

    def model(x, b, power):
        return b * np.exp(power * np.log(x / r0))

    def jac(x, b, power):
        f = model(x, 1., power)
        return np.column_stack((f, b * np.log(x/r0) * f))

    nz = yn != 0
    seeds = [-6., -2., 0., 2.]
    if np.count_nonzero(nz) >= 2:
        seeds.insert(0, float(np.polyfit(lr[nz], np.log(np.abs(yn[nz])), 1)[0]))
    best = None
    last_error = None
    for power0 in seeds:
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                basis = model(r, 1., power0)
                fw = whiten(basis)
                b0 = float((fw @ yw) / (fw @ fw))
                # B and A differ only by a positive factor. Use a positive
                # feasible initial amplitude even when the unconstrained
                # analytic amplitude is negative.
                if not math.isfinite(b0) or b0 <= 0:
                    b0 = max(float(np.max(yn)), 1e-3)
                params, cov = curve_fit(model, r, yn, p0=(b0, power0),
                                        sigma=fit_sigma, absolute_sigma=True, jac=jac,
                                        bounds=([0.0, -np.inf], [np.inf, np.inf]),
                                        method="trf", x_scale="jac", max_nfev=20000)
                residual = whiten(yn - model(r, *params))
                chi2 = float(residual @ residual)
            if math.isfinite(chi2) and (best is None or chi2 < best[0]):
                best = chi2, params, cov
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            last_error = exc
    if best is None:
        raise ValueError(f"{region} failed: {last_error}")
    chi2, params, cov = best
    b, power = map(float, params)
    if b <= 0:
        raise ValueError(f"{region} reached A=0; no strictly positive amplitude was found")
    if not np.all(np.isfinite(cov)) or np.linalg.matrix_rank(whiten(jac(r, *params))) < 2:
        raise ValueError(f"{region} parameters are not separately identifiable "
                         f"(normalized amplitude={b:.6g}, alpha={power:.6g}); "
                         "the positive amplitude may be near zero")

    B = b * yscale
    factor = math.exp(-power * math.log(r0))
    A = B * factor
    if A <= 0 or B <= 0:
        raise ValueError("Fit amplitude is zero at numerical precision; a positive fit is unavailable")
    grad = np.asarray([yscale * factor, -math.log(r0)*A])
    A_error = math.sqrt(max(0., float(grad @ cov @ grad)))
    power_error = math.sqrt(max(0., float(cov[1,1])))
    if not all(math.isfinite(v) for v in (A, power, A_error, power_error, chi2)):
        raise ValueError(f"{region} returned non-finite results")
    # FitResult uses the denominator exponent internally, hence alpha=-power.
    return FitResult(A, 0., A_error, 0., chi2, len(r)-2, r0, float(r[-1]),
                     r0, B, -power, power_error, None, kind)


def fit_long_exponential(ensemble, args, rmin, rmax):
    """Fit A*exp(-m*r) independently of the short-distance fit."""
    import copy
    opts = copy.copy(args)
    opts.fit_alpha = False
    opts.alpha = 0.
    result = fit_ensemble(ensemble, opts, rmin, rmax)
    result.kind = "long"
    return result


def report_fit(ensemble, fit, input_dir, uncorrelated=False):
    unit = "m/Tpc" if ensemble.a_tpc is not None else "m*a"
    amp = (f"A/Tpc^({6 - fit.alpha:.10g})"
           if ensemble.a_tpc is not None else "A (lattice units)")
    nparam = 3 if fit.alpha_error is not None and fit.kind == "combined" else 2
    region = {"power": "Power-law fit", "short": "Short-distance power", "long": "Long-distance exponential"}.get(fit.kind, "Fit")
    method = "uncorrelated" if uncorrelated else "correlated"
    print(f"{region} ({method} chi-square): {input_dir}, T/Tpc={ensemble.temperature}, "
          f"r=[{fit.rmin:.8g}, {fit.rmax:.8g}], points={fit.dof + nparam}",
          file=sys.stderr)
    print(f"  {amp} = {fit.A:.10e} +/- {fit.A_error:.10e}", file=sys.stderr)
    if fit.kind in ("short", "power"):
        exponent_name = "b" if fit.kind == "power" else "alpha"
        print(f"  {exponent_name} = {-fit.alpha:.10g} +/- {fit.alpha_error:.10g}", file=sys.stderr)
    else:
        print(f"  {unit} = {fit.m:.10e} +/- {fit.m_error:.10e}", file=sys.stderr)
    if fit.kind != "combined":
        pass
    elif fit.alpha_error is None:
        print(f"  alpha = {fit.alpha:.10g} (fixed)", file=sys.stderr)
    else:
        print(f"  alpha = {fit.alpha:.10g} +/- {fit.alpha_error:.10g}", file=sys.stderr)
        if fit.m_alpha_corr is not None:
            print(f"  corr(m, alpha) = {fit.m_alpha_corr:.8g}", file=sys.stderr)
    print(f"  chi2 = {fit.chi2:.8g}, dof = {fit.dof}, "
          f"chi2/dof = {fit.chi2 / fit.dof:.8g}", file=sys.stderr)
    if fit.A <= fit.A_error:
        print("  Warning: positive amplitude is consistent with zero at the "
              "estimated one-standard-error level; shape parameters and "
              "symmetric errors may be unreliable near the A=0 boundary.",
              file=sys.stderr)
    if fit.kind not in ("short", "power") and fit.m * (fit.rmax - fit.rmin) < 1e-6:
        print("  Warning: m is at the nonnegative boundary; "
              "symmetric parameter errors may be unreliable.", file=sys.stderr)



def latex_number(value, precision=4):
    """Format a fitted parameter for a LaTeX/mathtext legend."""
    number = f"{value:.{precision}g}"
    if "e" in number:
        coefficient, exponent = number.split("e")
        return rf"{coefficient}\times 10^{{{int(exponent)}}}"
    return number


def fit_formula_label(fit):
    """Display the fitted function in the same units as the fit."""
    A = latex_number(fit.A)
    if fit.kind in ("short", "power"):
        power = latex_number(-fit.alpha)
        name = "f_s" if fit.kind == "short" else "f"
        return rf"${name}(r)={A}\,r^{{{power}}}$"
    m = latex_number(fit.m)
    alpha = latex_number(fit.alpha)
    decay = rf"e^{{-{m}r}}"
    if "\\times" in m:
        decay = rf"e^{{-({m})r}}"
    if fit.alpha == 0:
        expression = rf"{A}\,{decay}"
    else:
        denominator = "r" if fit.alpha == 1 else rf"r^{{{alpha}}}"
        expression = rf"\frac{{{A}\,{decay}}}{{{denominator}}}"
    name = "f_l" if fit.kind == "long" else "f"
    return rf"${name}(r)={expression}$"


def plot_real(ensembles, output, use_tex=True, xmin=0, xmax=None,
              ymin=None, ymax=None, fits=None, show_fit_formula=False,
              plot_min=None, plot_max=None):
    """Plot all temperature ensembles, using their own physical scales."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "text.usetex": use_tex,
        "font.family": "serif",
        "mathtext.fontset": "cm",
    })

    fig, ax = plt.subplots()
    for i, data in enumerate(ensembles):
        last = len(data.mean) - 1 if xmax is None else xmax
        selected = slice(xmin, last + 1)
        x = list(range(xmin, last + 1))
        if data.a_tpc is not None:
            x = [n * data.a_tpc for n in x]
        plot_left, plot_right = x[0], x[-1]
        y = ([c.real for c in data.mean[selected]] if data.log_values is None
             else data.log_values[selected])
        yerr = None if data.errors is None else data.errors[selected]
        if plot_min is not None or plot_max is not None:
            # Restrict data before plotting so hidden points do not affect
            # automatic y-axis limits. Distances are already in plot units.
            lo = plot_left if plot_min is None else max(plot_left, plot_min)
            hi = plot_right if plot_max is None else min(plot_right, plot_max)
            tol = 1e-12 * max(1.0, abs(lo), abs(hi))
            visible = [j for j, value in enumerate(x)
                       if lo - tol <= value <= hi + tol]
            if not visible:
                plt.close(fig)
                raise ValueError(f"No lattice points in plotting range for T/Tpc={data.temperature}")
            x = [x[j] for j in visible]
            y = [y[j] for j in visible]
            if yerr is not None:
                yerr = [yerr[j] for j in visible]
            # Curves are clipped to the plotting interval, not snapped to
            # the nearest visible data point.
            plot_left, plot_right = lo, hi
        if data.log_values is not None:
            valid = [i for i, value in enumerate(y) if math.isfinite(value)]
            if not valid:
                plt.close(fig)
                raise ValueError(f"No positive correlator values in plotting range "
                                 f"for T/Tpc={data.temperature}")
            x = [x[i] for i in valid]
            y = [y[i] for i in valid]
            if yerr is not None:
                yerr = [yerr[i] for i in valid]

        count_label = rf"N_{{\mathrm{{conf}}}}={data.nconf}"
        if data.temperature is not None:
            label = (rf"$T={data.temperature:.2f}\,T_{{\mathrm{{pc}}}}$")
        else:
            label = "$" + count_label + "$"
        points = ax.errorbar(x, y, yerr=yerr, marker="o", linestyle="none",
                             capsize=4, markerfacecolor="none", label=label)
        if fits is not None:
            import numpy as np
            group = fits[i] if isinstance(fits[i], (list, tuple)) else [fits[i]]
            for fit in group:
                left = max(fit.rmin, plot_left)
                right = min(fit.rmax, plot_right)
                if left < right:
                    rr = np.linspace(left, right, 300)
                    if data.log_values is None:
                        yy = fit.B * np.exp(-fit.m * (rr - fit.r0)
                                            - fit.alpha * np.log(rr / fit.r0))
                    elif fit.B > 0:
                        # Evaluate ln(C_fit) analytically, avoiding underflow.
                        yy = (np.log(fit.B) - fit.m * (rr - fit.r0)
                              - fit.alpha * np.log(rr / fit.r0))
                    else:
                        print(f"Warning: T/Tpc={data.temperature}: fitted curve is "
                              "non-positive and cannot be shown on the log plot.",
                              file=sys.stderr)
                        continue
                    fit_label = fit_formula_label(fit) if show_fit_formula else None
                    ax.plot(rr, yy, linestyle=":" if fit.kind == "short" else "--",
                            color=points.lines[0].get_color(),
                            label=fit_label)

    physical = ensembles[0].a_tpc is not None
    logarithmic = ensembles[0].log_values is not None
    if not logarithmic:
        ax.axhline(0, color="gray", linestyle="--")
    ax.grid()
    ax.legend(loc="upper right", frameon=False)
    if not physical:
        ax.set_xlabel(r"$x/a$")
    else:
        ax.set_xlabel(r"$x\ [(T_{\mathrm{pc}})^{-1}]$", fontsize=15)
    if logarithmic:
        ax.set_ylabel("Connected part", fontsize=15)
    else:
        unit = r"$(T_{\mathrm{pc}})^6$" if physical else r"$a^{-6}$"
        ax.set_ylabel(f"Connected part [{unit}]", fontsize=15)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    if plot_min is not None or plot_max is not None:
        ax.set_xlim(left=plot_min, right=plot_max)
    if ymin is not None or ymax is not None:
        ax.set_ylim(bottom=ymin, top=ymax)
    fig.subplots_adjust(bottom=0.13)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def calculate_ensemble(input_dir, temperature, args):
    """Read, fold, average and scale a single temperature independently."""
    a_tpc = None
    value_scale = 1.0
    if temperature is not None:
        inv_a_tpc = args.nt * temperature
        try:
            a_tpc = 1.0 / inv_a_tpc
            value_scale = inv_a_tpc ** 6
        except (OverflowError, ZeroDivisionError) as exc:
            raise ValueError("Temperature gives an invalid scale factor") from exc
        if not (math.isfinite(a_tpc) and a_tpc > 0
                and math.isfinite(value_scale) and value_scale > 0):
            raise ValueError("Temperature gives an invalid scale factor")

    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    files = sorted(p for p in input_dir.glob(args.pattern) if p.is_file())
    if not files:
        raise ValueError(f"No matching input files: {input_dir}")

    folded = [fold_correlator(read_correlator(path, args.nx, args.flavor))
              for path in files]
    nconf = len(folded)
    mean = []
    for x in range(args.nx // 2 + 1):
        real = math.fsum(c[x].real for c in folded) / nconf
        imag = math.fsum(c[x].imag for c in folded) / nconf
        mean.append(complex(real, imag))

    stderr_real = standard_error_real(folded, mean) if (args.log or not args.no_plot or args.fit) else None
    covariance_real = None
    if args.fit and not args.uncorrelated and nconf >= 2:
        import numpy as np
        # Fold per configuration first. The same configuration contributes
        # to every distance, so retain the cross-distance fluctuations.
        deviations = np.asarray([[c[x].real - mean[x].real
                                  for x in range(len(mean))] for c in folded])
        # Scale each fluctuation like the mean, and divide sample covariance
        # by Nconf to obtain covariance of the ensemble mean (not samples).
        deviations *= value_scale
        covariance_real = (deviations.T @ deviations) / (nconf * (nconf - 1))
    if a_tpc is not None:
        mean = [c * value_scale for c in mean]
        if stderr_real is not None:
            stderr_real = [e * value_scale for e in stderr_real]

    log_values = None
    plot_errors = stderr_real
    prefix = f"{input_dir} (T/Tpc={temperature})"
    if args.log:
        log_values, plot_errors = natural_log_real(mean, stderr_real)
        invalid = [x for x, value in enumerate(log_values) if not math.isfinite(value)]
        if len(invalid) == len(mean):
            raise ValueError(f"{prefix}: no positive real correlator values")
        if invalid:
            print(f"Warning: {prefix}: --log omits non-positive/invalid mean "
                  f"at lattice points {invalid}.", file=sys.stderr)
        if stderr_real is not None:
            large = [x for x, c in enumerate(mean) if c.real > 0 and stderr_real[x] >= c.real]
            if large:
                print(f"Warning: {prefix}: log error propagation may be unreliable "
                      f"at lattice points {large} (SEM >= mean).", file=sys.stderr)
    if stderr_real is None and not args.no_plot:
        print(f"Warning: {prefix}: Nconf < 2; plotting without error bars.", file=sys.stderr)

    if a_tpc is not None:
        print(f"T/Tpc = {temperature:g}, Nt = {args.nt}, "
              f"a*Tpc = {a_tpc:.12g}, C scale = {value_scale:.12g} "
              "(units: Tpc^-1, Tpc^6)", file=sys.stderr)
    print(f"{input_dir}: Nconf = {nconf}, Nx = {args.nx}, Flavor = {args.flavor}, "
          f"folded points = {args.nx // 2 + 1}", file=sys.stderr)
    return Ensemble(temperature, a_tpc, mean, plot_errors, log_values, nconf,
                    stderr_real, covariance_real)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, nargs="+", help="One or more directories of Bridge++ logs")
    parser.add_argument("--nx", type=int, default=48, help="Spatial extent (default: 48)")
    parser.add_argument("--flavor", type=int, choices=(1, 2), default=1,
                        help="Flavor to read (default: 1)")
    parser.add_argument("--pattern", default="*.txt", help="Input glob (default: *.txt)")
    parser.add_argument("--plot", type=Path,
                        help="Plot output path (default: conn_ensemble[_overlay][_log][_fit].png)")
    parser.add_argument("--log", action="store_true",
                        help="Output and plot ln(real ensemble mean), with propagated SEM")
    parser.add_argument("--no-plot", action="store_true", help="Skip plot generation")
    parser.add_argument("--no-tex", action="store_true",
                        help="Use Matplotlib mathtext instead of external LaTeX")
    parser.add_argument("--xmin", "--x-min", type=int, default=0,
                        help="First lattice point to plot (inclusive)")
    parser.add_argument("--xmax", "--x-max", type=int,
                        help="Last lattice point to plot (inclusive; default: Nx//2)")
    parser.add_argument("--plot-min", type=float,
                        help="Lower x-axis limit in plotted units (r*Tpc with temperature, otherwise r/a); drawing only")
    parser.add_argument("--plot-max", type=float,
                        help="Upper x-axis limit in plotted units (r*Tpc with temperature, otherwise r/a); drawing only")
    parser.add_argument("--ymin", "--y-min", type=float, help="Lower y-axis limit")
    parser.add_argument("--ymax", "--y-max", type=float, help="Upper y-axis limit")
    parser.add_argument("--temperature", "--t-over-tpc", "--T", type=float, nargs="+",
                        help="Temperature ratios T/Tpc, one per input directory, in matching order")
    parser.add_argument("--fit", action="store_true",
                        help="Fit A*exp(-m*r)/r**alpha to the real mean with A>0 (correlated by default)")
    parser.add_argument("--uncorrelated", action="store_true",
                        help="Use only the standard errors (diagonal covariance) for all fits")
    alpha_options = parser.add_mutually_exclusive_group()
    alpha_options.add_argument("--fit-alpha", action="store_true",
                               help="Enable fitting with alpha as a free parameter")
    alpha_options.add_argument("--alpha", type=float,
                               help="Fix alpha at the supplied value (default: 1); requires --fit")
    parser.add_argument("--show-fit-formula", "--fit-formula", action="store_true",
                        help="Show each fitted equation with numerical parameters in the legend")
    parser.add_argument("--fit-power", action="store_true",
                        help="Fit A*r**b with A>0 and free b on the selected distance range")
    parser.add_argument("--fit-piecewise", action="store_true",
                        help="Fit short-distance A*r**alpha and long-distance A*exp(-m*r) independently with A>0")
    for flag, description in (("short-min", "Short-distance lower"),
                              ("short-max", "Short-distance upper"),
                              ("long-min", "Long-distance lower"),
                              ("long-max", "Long-distance upper")):
        parser.add_argument("--" + flag, type=float, nargs="+",
                            help=description + " fit limit in plotted units; one or one per temperature")
    parser.add_argument("--fit-min", type=float, nargs="+",
                        help="Minimum fit distance in plotted units; one value or one per temperature")
    parser.add_argument("--fit-max", type=float, nargs="+",
                        help="Maximum fit distance in plotted units; one value or one per temperature")
    parser.add_argument("--nt", type=int, default=4,
                        help="Temporal lattice extent (default: 4)")
    args = parser.parse_args()
    if args.fit_power:
        if args.fit_piecewise or args.fit_alpha or args.alpha is not None:
            parser.error("--fit-power cannot be combined with --fit-piecewise, --fit-alpha or --alpha")
        args.fit = True
    if args.fit_piecewise:
        if args.fit_alpha or args.alpha is not None or args.fit_min is not None or args.fit_max is not None:
            parser.error("--fit-piecewise uses --short-min/--short-max and --long-min/--long-max, not combined-fit options")
        if args.short_max is None or args.long_min is None:
            parser.error("--fit-piecewise requires --short-max and --long-min")
        args.fit = True
    elif any(v is not None for v in (args.short_min, args.short_max, args.long_min, args.long_max)):
        parser.error("Short/long fit limits require --fit-piecewise")
    if args.fit_alpha:
        args.fit = True
    if args.uncorrelated and not args.fit:
        parser.error("--uncorrelated requires a fitting option")
    if args.show_fit_formula and not args.fit:
        parser.error("--show-fit-formula requires a fitting option")
    if args.alpha is not None:
        if not args.fit:
            parser.error("--alpha requires --fit")
        if not math.isfinite(args.alpha):
            parser.error("--alpha must be finite")
    multiple = len(args.input_dir) > 1
    if args.temperature is None:
        if multiple:
            parser.error("Specify a temperature ratio for each input directory")
        temperatures = [None]
    else:
        temperatures = args.temperature
        if len(temperatures) != len(args.input_dir):
            parser.error("Number of temperatures must match number of input directories")
        if any(not math.isfinite(t) or t <= 0 for t in temperatures):
            parser.error("Temperatures must be finite and positive")
    if args.plot is None:
        suffix = ("_overlay" if multiple else "") + ("_log" if args.log else "") + ("_fit" if args.fit else "")
        args.plot = Path(f"conn_ensemble{suffix}.png")

    if args.nx <= 0:
        parser.error("--nx must be positive")
    if args.nt <= 0:
        parser.error("--nt must be positive")
    if args.xmax is None:
        args.xmax = args.nx // 2
    if not 0 <= args.xmin <= args.xmax <= args.nx // 2:
        parser.error("Require 0 <= xmin <= xmax <= Nx//2")
    if any(v is not None and (not math.isfinite(v) or v < 0)
           for v in (args.plot_min, args.plot_max)):
        parser.error("Plot distance limits must be finite and nonnegative")
    if args.plot_min is not None and args.plot_max is not None and args.plot_min >= args.plot_max:
        parser.error("Require plot-min < plot-max")
    if any(v is not None and not math.isfinite(v) for v in (args.ymin, args.ymax)):
        parser.error("Y-axis limits must be finite")
    if args.ymin is not None and args.ymax is not None and args.ymin >= args.ymax:
        parser.error("Require ymin < ymax")
    if not args.fit and (args.fit_min is not None or args.fit_max is not None):
        parser.error("--fit-min and --fit-max require --fit")
    for limits in (args.fit_min, args.fit_max, args.short_min, args.short_max, args.long_min, args.long_max):
        if limits is not None:
            if len(limits) not in (1, len(args.input_dir)):
                parser.error("Give one fit limit or one per input directory")
            if any(not math.isfinite(v) or v < 0 for v in limits):
                parser.error("Fit limits must be finite and nonnegative")

    def expand_limits(limits):
        if limits is None:
            return [None] * len(args.input_dir)
        return limits * len(args.input_dir) if len(limits) == 1 else limits

    fit_min = expand_limits(args.fit_min)
    fit_max = expand_limits(args.fit_max)
    if any(lo is not None and hi is not None and lo >= hi
           for lo, hi in zip(fit_min, fit_max)):
        parser.error("Require fit-min < fit-max")

    short_min, short_max = expand_limits(args.short_min), expand_limits(args.short_max)
    long_min, long_max = expand_limits(args.long_min), expand_limits(args.long_max)
    if args.fit_piecewise:
        for smn, smx, lmn, lmx in zip(short_min, short_max, long_min, long_max):
            if ((smn is not None and smn >= smx)
                    or (lmx is not None and lmn >= lmx) or smx > lmn):
                parser.error("Require short-min < short-max <= long-min < long-max")

    # Process each ensemble separately, never mixing configurations across temperatures.
    try:
        ensembles = [calculate_ensemble(path, temp, args)
                     for path, temp in zip(args.input_dir, temperatures)]
    except ImportError:
        parser.exit(1, "Error: correlated fitting requires numpy and scipy.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    fits = None
    if args.fit:
        fits = []
        for i, (path, ensemble, lo, hi) in enumerate(zip(args.input_dir, ensembles, fit_min, fit_max)):
            try:
                if args.fit_piecewise:
                    short = fit_power(ensemble, args, short_min[i], short_max[i])
                    long = fit_long_exponential(ensemble, args, long_min[i], long_max[i])
                    fits.append([short, long])
                elif args.fit_power:
                    fits.append(fit_power(ensemble, args, lo, hi, kind="power"))
                else:
                    fits.append(fit_ensemble(ensemble, args, lo, hi))
            except ImportError:
                parser.exit(1, "Error: fitting requires numpy and scipy.\n")
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                parser.exit(1, f"Fit error ({path}): {exc}\n")
        for path, ensemble, fit in zip(args.input_dir, ensembles, fits):
            for result in (fit if isinstance(fit, list) else [fit]):
                report_fit(ensemble, result, path, args.uncorrelated)

    if not args.no_plot:
        try:
            plot_real(ensembles, args.plot, use_tex=not args.no_tex,
                      xmin=args.xmin, xmax=args.xmax, ymin=args.ymin, ymax=args.ymax,
                      fits=fits, show_fit_formula=args.show_fit_formula,
                      plot_min=args.plot_min, plot_max=args.plot_max)
        except ImportError:
            parser.exit(1, "Error: plotting requires matplotlib; install it or use --no-plot.\n")
        except RuntimeError as exc:
            parser.exit(1, f"Error: could not render plot: {exc}\n"
                        "Ensure LaTeX and its dependencies are installed, or use --no-tex.\n")
        except (OSError, ValueError) as exc:
            parser.exit(1, f"Error: could not save plot: {exc}\n")
        print(f"Plot saved: {args.plot}", file=sys.stderr)

    for data in ensembles:
        # Keep the original three columns for single-temperature runs.
        # For overlays, prepend the temperature ratio to identify each series.
        prefix = f"{data.temperature:.12g} " if multiple else ""
        for x, c in enumerate(data.mean):
            position = f"{x:5d}" if data.a_tpc is None else f"{x * data.a_tpc: .12e}"
            if args.log:
                if not math.isfinite(data.log_values[x]):
                    continue
                error = math.nan if data.errors is None else data.errors[x]
                print(f"{prefix}{position} {data.log_values[x]: .12e} {error: .12e}")
            else:
                print(f"{prefix}{position} {c.real: .12e} {c.imag: .12e}")


if __name__ == "__main__":
    main()
