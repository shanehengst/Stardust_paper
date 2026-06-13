#!/usr/bin/env python3
"""
Load a FITS image of Fomalhaut, detect the debris disc annulus, and compute
an average radial profile: flux vs radial distance (AU).

Outputs (saved next to this script by default):
- fomalhaut_disc_detection.pdf
- fomalhaut_radial_profile.pdf
- fomalhaut_radial_profile.csv

Notes
-----
- Default FITS path uses F2550W_finalsc.fits (found in this workspace).
- Flux units depend on FITS BUNIT (often Jy/pixel or MJy/sr for JWST products).
  The script reports BUNIT and computes profile values directly in image units.
  If BUNIT is Jy/pixel, annulus sum is in Jy.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import minimize


DEFAULT_DISTANCE_PC = 7.70  # Fomalhaut distance
DEFAULT_INCLINATION_DEG = 65.6
DEFAULT_PA_DEG = 337.9


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    default_fits = here / "F2550W_finalsc.fits"

    parser = argparse.ArgumentParser(
        description="Detect disc and build radial profile (flux vs AU) from a FITS image."
    )
    parser.add_argument(
        "--fits",
        type=Path,
        default=default_fits,
        help="Path to FITS file (default: F2550W_finalsc.fits in this folder).",
    )
    parser.add_argument(
        "--distance-pc",
        type=float,
        default=DEFAULT_DISTANCE_PC,
        help="Distance to target in parsec (default: 7.70 pc for Fomalhaut).",
    )
    parser.add_argument(
        "--pixel-scale-arcsec",
        type=float,
        default=None,
        help="Override pixel scale (arcsec/pixel). If omitted, read from FITS header.",
    )
    parser.add_argument(
        "--center",
        nargs=2,
        type=float,
        default=None,
        metavar=("X", "Y"),
        help="Manual center in pixel coordinates (x y). If omitted, auto-estimated.",
    )
    parser.add_argument(
        "--max-radius-pix",
        type=float,
        default=None,
        help="Maximum radius (pixels) for profile. Default uses image bounds.",
    )
    parser.add_argument(
        "--annulus-width-pix",
        type=float,
        default=1.0,
        help="Annulus width in pixels for radial profile (default: 1 pix).",
    )
    parser.add_argument(
        "--inclination-deg",
        type=float,
        default=DEFAULT_INCLINATION_DEG,
        help="Disc inclination in degrees (default: 65.6).",
    )
    parser.add_argument(
        "--pa-deg",
        type=float,
        default=DEFAULT_PA_DEG,
        help="Disc position angle east of north in degrees (default: 337.9).",
    )
    parser.add_argument(
        "--detect-min-au",
        type=float,
        default=30.0,
        help="Minimum AU used when searching for disc peak/bounds (default: 30).",
    )
    parser.add_argument(
        "--detect-max-au",
        type=float,
        default=200.0,
        help="Maximum AU used when searching for disc peak/bounds (default: 200).",
    )
    parser.add_argument(
        "--disc-sigma",
        type=float,
        default=3.0,
        help="Detection threshold in profile-noise sigma (default: 3).",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="fomalhaut",
        help="Prefix for output files (default: fomalhaut).",
    )
    parser.add_argument(
        "--y-mode",
        type=str,
        choices=["mean", "jy_per_pix", "jy_per_au", "jy_annulus"],
        default="jy_per_pix",
        help=(
            "Y-axis quantity for radial plot: mean (native units), "
            "jy_per_pix, jy_per_au, or jy_annulus (default: jy_per_pix)."
        ),
    )
    return parser.parse_args()


def first_2d_image_data(hdul: fits.HDUList) -> Tuple[np.ndarray, fits.Header, int]:
    """Return first usable 2D image array, header, and extension index."""
    for idx, hdu in enumerate(hdul):
        if getattr(hdu, "data", None) is None:
            continue
        data = np.asarray(hdu.data)
        if data.ndim == 2:
            return data.astype(float), hdu.header, idx
        if data.ndim > 2:
            # Take first plane for cube-like products
            slice_data = np.squeeze(data)
            if slice_data.ndim == 2:
                return slice_data.astype(float), hdu.header, idx
    raise ValueError("No 2D image data found in FITS file.")


def infer_pixel_scale_arcsec(header: fits.Header, user_override: Optional[float]) -> float:
    if user_override is not None:
        return float(user_override)

    # Common options
    if "PIXSCALE" in header:
        return float(abs(header["PIXSCALE"]))

    if "CDELT1" in header:
        return float(abs(header["CDELT1"]) * 3600.0)  # deg/pix -> arcsec/pix

    if "CD1_1" in header:
        return float(abs(header["CD1_1"]) * 3600.0)

    raise ValueError(
        "Could not infer pixel scale from header (need PIXSCALE, CDELT1, or CD1_1). "
        "Pass --pixel-scale-arcsec explicitly."
    )


def x_axis_points_west(header: fits.Header) -> bool:
    """Return True when +x is west (common in astronomical FITS images)."""
    if "CDELT1" in header:
        return float(header["CDELT1"]) < 0
    if "CD1_1" in header:
        return float(header["CD1_1"]) < 0
    # Conservative fallback: assume displayed +x is east if unknown
    return False


def pa_to_image_theta_deg(pa_deg: float, x_is_west: bool) -> float:
    """Convert PA (E of N) to matplotlib ellipse angle (deg from +x, CCW)."""
    # If x points east: theta = 90 - PA
    # If x points west (mirror in x): theta = 90 + PA
    return 90.0 + pa_deg if x_is_west else 90.0 - pa_deg


def build_radius_grid(
    shape: Tuple[int, int],
    cx: float,
    cy: float,
    inclination_deg: float,
    pa_deg: float,
    x_is_west: bool,
) -> np.ndarray:
    """Build deprojected elliptical radius grid in pixels.

    Position angle is interpreted as east of north (astronomical convention).
    """
    ny, nx = shape
    yy, xx = np.indices((ny, nx))

    dx = xx - cx
    dy = yy - cy

    # Convert PA (east of north) -> angle from +x axis, counter-clockwise
    theta = np.deg2rad(pa_to_image_theta_deg(pa_deg, x_is_west))
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # Rotate so x_major aligns with major axis, y_minor with minor axis
    x_major = dx * cos_t + dy * sin_t
    y_minor = -dx * sin_t + dy * cos_t

    cos_i = np.cos(np.deg2rad(inclination_deg))
    cos_i = np.clip(cos_i, 1e-6, None)

    return np.sqrt(x_major**2 + (y_minor / cos_i) ** 2)


def estimate_ring_center(data: np.ndarray, initial_center: Tuple[float, float]) -> Tuple[float, float]:
    """
    Estimate disc center by minimizing weighted radial spread of bright ring pixels.
    Falls back to initial center if robust ring pixels are insufficient.
    """
    finite = np.isfinite(data)
    clean = np.where(finite, data, np.nan)

    med = np.nanmedian(clean)
    mad = np.nanmedian(np.abs(clean - med))
    robust_sigma = 1.4826 * mad if mad > 0 else np.nanstd(clean)
    if not np.isfinite(robust_sigma) or robust_sigma <= 0:
        return initial_center

    # Emphasize likely disc pixels (bright structure)
    thresh = med + 3.0 * robust_sigma
    ring_mask = finite & (clean > thresh)
    if np.count_nonzero(ring_mask) < 200:
        return initial_center

    yy, xx = np.indices(data.shape)
    x_sel = xx[ring_mask].astype(float)
    y_sel = yy[ring_mask].astype(float)
    w_sel = (clean[ring_mask] - thresh).astype(float)
    w_sel = np.clip(w_sel, 1e-12, None)

    def objective(cxy: np.ndarray) -> float:
        cx, cy = cxy
        rr = np.sqrt((x_sel - cx) ** 2 + (y_sel - cy) ** 2)
        mu = np.average(rr, weights=w_sel)
        var = np.average((rr - mu) ** 2, weights=w_sel)
        return float(var)

    res = minimize(objective, np.array(initial_center), method="Nelder-Mead")
    if res.success:
        return float(res.x[0]), float(res.x[1])
    return initial_center


def radial_profile(
    data: np.ndarray,
    rgrid: np.ndarray,
    max_r: float,
    dr: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute mean/median/sum profile plus sigma-clipped 1-sigma uncertainty in annuli."""
    edges = np.arange(0.0, max_r + dr, dr)
    centers = 0.5 * (edges[:-1] + edges[1:])

    mean_prof = np.full_like(centers, np.nan, dtype=float)
    median_prof = np.full_like(centers, np.nan, dtype=float)
    sum_prof = np.full_like(centers, np.nan, dtype=float)
    std_prof = np.full_like(centers, np.nan, dtype=float)
    n_pix = np.zeros_like(centers, dtype=int)

    finite = np.isfinite(data)
    for i in range(len(centers)):
        m = (rgrid >= edges[i]) & (rgrid < edges[i + 1]) & finite
        n = int(np.count_nonzero(m))
        n_pix[i] = n
        if n == 0:
            continue
        vals = data[m]
        mean_prof[i] = float(np.mean(vals))
        median_prof[i] = float(np.median(vals))
        sum_prof[i] = float(np.sum(vals))
        _, _, sclip_std = sigma_clipped_stats(vals, sigma=3.0, maxiters=5)
        std_prof[i] = float(sclip_std)

    return centers, mean_prof, median_prof, sum_prof, std_prof, n_pix


def contiguous_bounds(mask_1d: np.ndarray, peak_idx: int) -> Tuple[int, int]:
    """Get contiguous True segment around peak index."""
    if not mask_1d[peak_idx]:
        return peak_idx, peak_idx

    left = peak_idx
    while left > 0 and mask_1d[left - 1]:
        left -= 1

    right = peak_idx
    while right < (len(mask_1d) - 1) and mask_1d[right + 1]:
        right += 1

    return left, right


def main() -> None:
    args = parse_args()

    script_dir = Path(__file__).resolve().parent
    candidate_paths = [
        args.fits,
        script_dir / "F2550W_finalsc.fits",
        script_dir / "F2250W_finalsc.fits",
        script_dir.parent / "F2550W_finalsc.fits",
        script_dir.parent / "F2250W_finalsc.fits",
    ]
    fits_path = next((p for p in candidate_paths if p.exists()), None)
    if fits_path is None:
        checked = "\n  - ".join(str(p) for p in candidate_paths)
        raise FileNotFoundError(
            f"FITS file not found. Checked:\n  - {checked}"
        )

    with fits.open(fits_path) as hdul:
        data, header, ext_idx = first_2d_image_data(hdul)

    bunit = header.get("BUNIT", "unknown")
    pix_arcsec = infer_pixel_scale_arcsec(header, args.pixel_scale_arcsec)
    x_is_west = x_axis_points_west(header)
    au_per_pix = pix_arcsec * args.distance_pc  # 1 arcsec at 1 pc = 1 au
    pix_sr = (pix_arcsec / 206265.0) ** 2
    bunit_norm = str(bunit).lower().replace(" ", "")
    is_mjy_sr = ("mjy" in bunit_norm) and ("sr" in bunit_norm)
    native_to_jy_per_pix = 1e6 * pix_sr if is_mjy_sr else np.nan

    ny, nx = data.shape
    init_center = ((nx - 1) / 2.0, (ny - 1) / 2.0)

    if args.center is not None:
        cx, cy = float(args.center[0]), float(args.center[1])
        center_method = "manual"
    else:
        smooth = gaussian_filter(np.nan_to_num(data, nan=np.nanmedian(data)), sigma=2.0)
        cx, cy = estimate_ring_center(smooth, init_center)
        center_method = "auto (ring-variance minimization)"

    rgrid = build_radius_grid(
        data.shape,
        cx,
        cy,
        args.inclination_deg,
        args.pa_deg,
        x_is_west,
    )

    if args.max_radius_pix is None:
        # Max radius fully inside image
        max_r = min(cx, cy, nx - 1 - cx, ny - 1 - cy)
    else:
        max_r = float(args.max_radius_pix)

    dr = float(args.annulus_width_pix)
    if dr <= 0:
        raise ValueError("--annulus-width-pix must be > 0")

    # Background estimate and profile on background-subtracted image
    mean_bg, med_bg, std_bg = sigma_clipped_stats(data, sigma=3.0, maxiters=5)
    data_sub = data - med_bg

    r_pix, prof_mean, prof_med, prof_sum, prof_std, n_pix = radial_profile(data_sub, rgrid, max_r, dr)

    # Noise from outer profile region
    valid = np.isfinite(prof_mean)
    if np.count_nonzero(valid) < 10:
        raise RuntimeError("Not enough valid radial bins to build profile.")

    cutoff = int(0.7 * len(r_pix))
    outer = prof_mean[cutoff:]
    outer = outer[np.isfinite(outer)]
    if len(outer) < 5:
        outer = prof_mean[np.isfinite(prof_mean)]

    med_outer = np.median(outer)
    mad_outer = np.median(np.abs(outer - med_outer))
    sigma_prof = 1.4826 * mad_outer if mad_outer > 0 else np.std(outer)
    sigma_prof = max(float(sigma_prof), 1e-20)

    prof_smooth = gaussian_filter1d(np.nan_to_num(prof_mean, nan=0.0), sigma=2.0)
    r_au = r_pix * au_per_pix
    detect_window = (r_au >= args.detect_min_au) & (r_au <= args.detect_max_au)
    if np.count_nonzero(detect_window) < 5:
        detect_window = np.isfinite(prof_smooth)

    peak_idx = np.where(detect_window, prof_smooth, -np.inf).argmax()
    peak_idx = int(peak_idx)
    threshold = max(args.disc_sigma * sigma_prof, 0.0)
    disc_mask_1d = (prof_smooth > threshold) & detect_window

    i0, i1 = contiguous_bounds(disc_mask_1d, peak_idx)
    r_in_pix = r_pix[i0]
    r_out_pix = r_pix[i1]

    # 2D disc mask from radial bounds
    disc_mask_2d = (rgrid >= r_in_pix - 0.5 * dr) & (rgrid <= r_out_pix + 0.5 * dr)

    # Convert radial axis to AU
    r_in_au = r_in_pix * au_per_pix
    r_out_au = r_out_pix * au_per_pix

    # Optional conversion from MJy/sr -> Jy using pixel solid angle
    # Jy/pix = (MJy/sr) * 1e6 * pix_sr
    if is_mjy_sr:
        prof_mean_jy_pix = prof_mean * native_to_jy_per_pix
        prof_med_jy_pix = prof_med * native_to_jy_per_pix
        prof_sum_jy_ann = prof_sum * native_to_jy_per_pix
        prof_std_jy_pix = prof_std * native_to_jy_per_pix
        # Approx uncertainty on annulus-summed flux from per-pixel scatter
        prof_std_jy_ann = prof_std_jy_pix * np.sqrt(np.maximum(n_pix, 1))
        dr_au = dr * au_per_pix
        prof_jy_per_au = prof_sum_jy_ann / dr_au
        prof_std_jy_per_au = prof_std_jy_ann / dr_au
    else:
        prof_mean_jy_pix = np.full_like(prof_mean, np.nan)
        prof_med_jy_pix = np.full_like(prof_med, np.nan)
        prof_sum_jy_ann = np.full_like(prof_sum, np.nan)
        prof_std_jy_pix = np.full_like(prof_std, np.nan)
        prof_std_jy_ann = np.full_like(prof_std, np.nan)
        prof_jy_per_au = np.full_like(prof_sum, np.nan)
        prof_std_jy_per_au = np.full_like(prof_std, np.nan)

    out_dir = Path(__file__).resolve().parent
    prefix = args.output_prefix

    # Save CSV
    csv_path = out_dir / f"{prefix}_radial_profile.csv"
    header_line = (
        "r_pix,r_au,mean_flux_image_units,median_flux_image_units,"
        "sum_flux_image_units,std_flux_image_units,"
        "mean_flux_jy_per_pix,median_flux_jy_per_pix,sum_flux_jy_per_annulus,std_flux_jy_per_pix,"
        "std_flux_jy_per_annulus,flux_jy_per_au,std_flux_jy_per_au,"
        "npix_per_annulus"
    )
    arr = np.column_stack([
        r_pix,
        r_au,
        prof_mean,
        prof_med,
        prof_sum,
        prof_std,
        prof_mean_jy_pix,
        prof_med_jy_pix,
        prof_sum_jy_ann,
        prof_std_jy_pix,
        prof_std_jy_ann,
        prof_jy_per_au,
        prof_std_jy_per_au,
        n_pix,
    ])
    np.savetxt(csv_path, arr, delimiter=",", header=header_line, comments="")

    # Plot: image + detected disc annulus
    fig1, ax1 = plt.subplots(figsize=(8, 7))
    vmin, vmax = np.nanpercentile(data_sub[np.isfinite(data_sub)], [5, 99.5])
    im = ax1.imshow(data_sub, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(im, ax=ax1, pad=0.01)
    cbar.set_label(f"Flux [{bunit}] (background-subtracted)")

    # Draw center and projected elliptical annulus
    angle_x_deg = pa_to_image_theta_deg(args.pa_deg, x_is_west)
    cos_i = np.cos(np.deg2rad(args.inclination_deg))
    cos_i = np.clip(cos_i, 1e-6, None)
    ell1 = Ellipse(
        (cx, cy),
        width=2.0 * r_in_pix,
        height=2.0 * r_in_pix * cos_i,
        angle=angle_x_deg,
        edgecolor="cyan",
        facecolor="none",
        lw=1.5,
        ls="--",
    )
    ell2 = Ellipse(
        (cx, cy),
        width=2.0 * r_out_pix,
        height=2.0 * r_out_pix * cos_i,
        angle=angle_x_deg,
        edgecolor="lime",
        facecolor="none",
        lw=1.5,
        ls="-",
    )
    ax1.add_patch(ell1)
    ax1.add_patch(ell2)
    ax1.plot(cx, cy, marker="+", color="white", ms=12, mew=2)

    ax1.set_title(
        f"Disc detection: {fits_path.name} (HDU {ext_idx})\n"
        f"center=({cx:.2f}, {cy:.2f}) pix ({center_method}), i={args.inclination_deg:.1f}°, PA={args.pa_deg:.1f}°"
    )
    ax1.set_xlabel("x [pix]")
    ax1.set_ylabel("y [pix]")

    det_pdf = out_dir / f"{prefix}_disc_detection.pdf"
    fig1.tight_layout()
    fig1.savefig(det_pdf)
    plt.close(fig1)

    # Plot: radial profile (log-log, restricted to detection window)
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    x_min_au, x_max_au = args.detect_min_au, args.detect_max_au
    x_window = (r_au >= x_min_au) & (r_au <= x_max_au)

    if args.y_mode == "mean":
        y_mean = prof_mean
        y_std = prof_std
        y_label = f"Flux [{bunit}] (annulus mean, background-subtracted)"
    elif args.y_mode == "jy_per_pix":
        y_mean = prof_mean_jy_pix
        y_std = prof_std_jy_pix
        y_label = "Flux [Jy/pix] (annulus mean, background-subtracted)"
    elif args.y_mode == "jy_annulus":
        y_mean = prof_sum_jy_ann
        y_std = prof_std_jy_ann
        y_label = "Flux [Jy] (annulus-integrated, background-subtracted)"
    else:  # jy_per_au
        y_mean = prof_jy_per_au
        y_std = prof_std_jy_per_au
        y_label = "Flux [Jy/au] (annulus-integrated / radial bin width)"

    # Smooth mean profile for plotting (as requested)
    y_smooth = gaussian_filter1d(np.nan_to_num(y_mean, nan=0.0), sigma=2.0)

    prof_mean_plot = np.where((y_smooth > 0) & x_window, y_smooth, np.nan)
    prof_low = y_smooth - 3.0 * y_std
    prof_high = y_smooth + 3.0 * y_std
    shade_mask = (prof_low > 0) & np.isfinite(prof_low) & np.isfinite(prof_high) & x_window
    prof_low_plot = np.where(shade_mask, prof_low, np.nan)
    prof_high_plot = np.where(shade_mask, prof_high, np.nan)

    ax2.fill_between(
        r_au,
        prof_low_plot,
        prof_high_plot,
        color="tab:blue",
        alpha=0.22,
        linewidth=0,
        label="_nolegend_",
    )
    ax2.plot(r_au, prof_mean_plot, color="tab:blue", lw=1.5, label="JWST/MIRI F2250W")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(x_min_au, x_max_au)

    ax2.set_xlabel("Stellodistance [au]")
    ax2.set_ylabel("Flux [Jy/au]")
    # ax2.set_title("Average radial profile (log-log)")
    ax2.legend(loc="best", fontsize=9)

    prof_pdf = out_dir / f"{prefix}_radial_profile.pdf"
    fig2.tight_layout()
    fig2.savefig(prof_pdf)
    plt.close(fig2)

    # Console summary
    print("=" * 72)
    print("FITS radial profile complete")
    print(f"Input FITS      : {fits_path}")
    print(f"BUNIT           : {bunit}")
    print(f"Pixel scale     : {pix_arcsec:.6f} arcsec/pix")
    print(f"Pixel area      : {pix_sr:.6e} sr/pix")
    print(f"Distance        : {args.distance_pc:.4f} pc")
    print(f"AU per pixel    : {au_per_pix:.6f} au/pix")
    print(f"Inclination     : {args.inclination_deg:.2f} deg")
    print(f"Position angle  : {args.pa_deg:.2f} deg E of N")
    print(f"Image +x axis   : {'west' if x_is_west else 'east'}")
    print(f"Center (x, y)   : ({cx:.3f}, {cy:.3f}) pix [{center_method}]")
    print(f"Disc radius pix : {r_in_pix:.2f} to {r_out_pix:.2f}")
    print(f"Disc radius au  : {r_in_au:.2f} to {r_out_au:.2f}")
    if is_mjy_sr:
        print(f"MJy/sr -> Jy/pix: x {native_to_jy_per_pix:.6e}")
        print(f"Radial bin width: {dr * au_per_pix:.6f} au")
    print(f"Y-axis mode     : {args.y_mode}")
    print(f"Outputs         : {det_pdf.name}, {prof_pdf.name}, {csv_path.name}")
    if "jy" not in str(bunit).lower():
        print("NOTE: BUNIT is not explicitly Jy-based. Profile values are in native image units.")
        print("      If needed, convert units first (e.g., MJy/sr -> Jy/pixel using pixel area).")
    print("=" * 72)


if __name__ == "__main__":
    main()
