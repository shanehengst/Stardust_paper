#!/usr/bin/env python3
"""
Visualize how deprojected annuli are used to extract the radial profile.

Shows:
1. Original FITS image (inclined) with detected annuli overlaid
2. The same annuli shown as colored regions (circular in deprojected space)
3. How the radial profile is extracted from these annuli

This mirrors fomalhaut_fits_radial_profile.py which creates the observation data.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import gaussian_filter1d
from pathlib import Path


def build_deprojected_radius(shape, cx, cy, inc_deg, pa_deg, x_is_west):
    """Build deprojected elliptical radius grid (following fomalhaut_fits_radial_profile.py)."""
    ny, nx = shape
    yy, xx = np.indices((ny, nx))
    
    dx = xx - cx
    dy = yy - cy
    
    # Convert PA (east of north) to image theta (CCW from +x)
    theta = np.deg2rad(90.0 + pa_deg if x_is_west else 90.0 - pa_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    
    # Rotate to major/minor axes
    x_major = dx * cos_t + dy * sin_t
    y_minor = -dx * sin_t + dy * cos_t
    
    cos_i = np.cos(np.deg2rad(inc_deg))
    cos_i = np.clip(cos_i, 1e-6, None)
    
    # Deprojected radius
    return np.sqrt(x_major**2 + (y_minor / cos_i) ** 2)


def x_axis_points_west(header):
    """Check if +x axis points west."""
    if "CDELT1" in header:
        return float(header["CDELT1"]) < 0
    if "CD1_1" in header:
        return float(header["CD1_1"]) < 0
    return False


def pa_to_image_theta_deg(pa_deg, x_is_west):
    """Convert PA (E of N) to matplotlib ellipse angle."""
    return 90.0 + pa_deg if x_is_west else 90.0 - pa_deg


def main():
    # Load FITS file
    script_dir = Path(__file__).resolve().parent
    fits_path = script_dir / "F2550W_finalsc.fits"
    
    if not fits_path.exists():
        print(f"FITS file not found at {fits_path}")
        return
    
    with fits.open(fits_path) as hdul:
        data = None
        for idx, hdu in enumerate(hdul):
            if getattr(hdu, "data", None) is not None:
                test_data = np.asarray(hdu.data).astype(float)
                if test_data.ndim == 2:
                    data = test_data
                    header = hdu.header
                    break
                if test_data.ndim > 2:
                    test_data = np.squeeze(test_data)
                    if test_data.ndim == 2:
                        data = test_data
                        header = hdu.header
                        break
    
    if data is None:
        print("No 2D image found in FITS")
        return
    
    # Parameters
    DISTANCE_PC = 7.70
    INCLINATION_DEG = 65.6
    PA_DEG = 337.9
    
    # Get pixel scale from header
    PIXEL_SCALE_ARCSEC = 0.1112
    if "PIXSCALE" in header:
        PIXEL_SCALE_ARCSEC = float(abs(header["PIXSCALE"]))
    elif "CDELT1" in header:
        PIXEL_SCALE_ARCSEC = float(abs(header["CDELT1"])) * 3600.0
    elif "CD1_1" in header:
        PIXEL_SCALE_ARCSEC = float(abs(header["CD1_1"])) * 3600.0
    
    AU_PER_PIX = PIXEL_SCALE_ARCSEC * DISTANCE_PC
    x_is_west = x_axis_points_west(header)
    
    ny, nx = data.shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    
    # Background subtraction
    mean_bg, med_bg, std_bg = sigma_clipped_stats(data, sigma=3.0, maxiters=5)
    data_sub = data - med_bg
    
    # Build deprojected radius grid
    rgrid = build_deprojected_radius(data.shape, cx, cy, INCLINATION_DEG, PA_DEG, x_is_west)
    
    max_r = min(cx, cy, nx - 1 - cx, ny - 1 - cy)
    
    # Compute radial profile to find disc bounds
    dr = 1.0
    edges = np.arange(0.0, max_r + dr, dr)
    centers = 0.5 * (edges[:-1] + edges[1:])
    
    prof_mean = np.full_like(centers, np.nan, dtype=float)
    finite = np.isfinite(data_sub)
    
    for i in range(len(centers)):
        m = (rgrid >= edges[i]) & (rgrid < edges[i + 1]) & finite
        if np.count_nonzero(m) > 0:
            prof_mean[i] = float(np.mean(data_sub[m]))
    
    # Smooth profile
    prof_smooth = gaussian_filter1d(np.nan_to_num(prof_mean, nan=0.0), sigma=2.0)
    
    # Detect disc bounds
    r_au = centers * AU_PER_PIX
    detect_window = (r_au >= 30.0) & (r_au <= 200.0)
    
    if np.count_nonzero(detect_window) > 0:
        peak_idx = np.where(detect_window, prof_smooth, -np.inf).argmax()
    else:
        peak_idx = np.argmax(prof_smooth)
    
    threshold = 3.0 * np.median(np.abs(prof_smooth[~detect_window] if np.count_nonzero(~detect_window) > 0 else prof_smooth))
    disc_mask_1d = (prof_smooth > threshold) & detect_window
    
    if np.count_nonzero(disc_mask_1d) > 0:
        indices = np.where(disc_mask_1d)[0]
        i0, i1 = indices[0], indices[-1]
        r_in_pix = centers[i0]
        r_out_pix = centers[i1]
    else:
        r_in_pix, r_out_pix = 20, max_r * 0.9
    
    print(f"Detected disc radius: {r_in_pix:.1f} to {r_out_pix:.1f} pix ({r_in_pix*AU_PER_PIX:.1f} to {r_out_pix*AU_PER_PIX:.1f} AU)")
    
    # Create annuli visualization in image frame
    annuli_img = np.zeros_like(data_sub)
    n_annuli = 8
    r_edges = np.linspace(r_in_pix, r_out_pix, n_annuli + 1)
    
    for i in range(n_annuli):
        mask = (rgrid >= r_edges[i]) & (rgrid < r_edges[i+1])
        annuli_img[mask] = i + 1
    
    # ============= FIGURE 1: Original with ellipses and annuli =============
    vmin, vmax = np.nanpercentile(data_sub[np.isfinite(data_sub)], [5, 99.5])
    
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    
    # Left: Original with detection ellipses
    ax1 = axes[0]
    im1 = ax1.imshow(data_sub, origin='lower', cmap='inferno', vmin=vmin, vmax=vmax)
    
    angle_x_deg = pa_to_image_theta_deg(PA_DEG, x_is_west)
    cos_i = np.cos(np.deg2rad(INCLINATION_DEG))
    
    ell_in = Ellipse((cx, cy), width=2.0 * r_in_pix, height=2.0 * r_in_pix * cos_i,
                    angle=angle_x_deg, edgecolor='cyan', facecolor='none', lw=2.5, ls='--',
                    label=f'r_in = {r_in_pix:.1f} pix')
    ell_out = Ellipse((cx, cy), width=2.0 * r_out_pix, height=2.0 * r_out_pix * cos_i,
                     angle=angle_x_deg, edgecolor='lime', facecolor='none', lw=2.5, ls='-',
                     label=f'r_out = {r_out_pix:.1f} pix')
    ax1.add_patch(ell_in)
    ax1.add_patch(ell_out)
    ax1.plot(cx, cy, marker='+', color='white', ms=15, mew=2.5, label='Center')
    
    ax1.set_title(f'Original FITS Image (Inclined)\ni={INCLINATION_DEG}°, PA={PA_DEG}°',
                 fontsize=12, fontweight='bold')
    ax1.set_xlabel('x [pix]', fontsize=11)
    ax1.set_ylabel('y [pix]', fontsize=11)
    ax1.legend(loc='upper right', fontsize=10)
    cbar1 = plt.colorbar(im1, ax=ax1, pad=0.02)
    cbar1.set_label('Flux [MJy/sr]', fontsize=11)
    
    # Middle: Annuli (circular in deprojected space)
    ax2 = axes[1]
    im2 = ax2.imshow(annuli_img, origin='lower', cmap='tab20', vmin=0, vmax=n_annuli)
    
    ax2.set_title(f'Annuli in Image Frame\n({n_annuli} circular bins tilted by i=65.6°)',
                 fontsize=12, fontweight='bold')
    ax2.set_xlabel('x [pix]', fontsize=11)
    ax2.set_ylabel('y [pix]', fontsize=11)
    cbar2 = plt.colorbar(im2, ax=ax2, pad=0.02, ticks=range(1, n_annuli+1))
    cbar2.set_label('Annulus index', fontsize=11)
    
    # Right: Deprojected face-on view
    ax3 = axes[2]
    theta = np.deg2rad(90.0 + PA_DEG if x_is_west else 90.0 - PA_DEG)
    cos_i = np.cos(np.deg2rad(INCLINATION_DEG))
    
    # Create perfect circular annuli in deprojected frame
    deproj_annuli = np.zeros_like(data_sub)
    for i in range(n_annuli):
        r_inner = r_edges[i]
        r_outer = r_edges[i+1]
        # Perfect circles at deprojected radii
        dist_from_center = np.sqrt((np.arange(ny)[:, None] - cy)**2 + 
                                   (np.arange(nx)[None, :] - cx)**2)
        mask = (dist_from_center >= r_inner) & (dist_from_center < r_outer)
        deproj_annuli[mask] = i + 1
    
    im3 = ax3.imshow(deproj_annuli, origin='lower', cmap='tab20', vmin=0, vmax=n_annuli)
    
    # Add circles to show they're perfectly circular
    for i, r in enumerate(r_edges[1:-1], 1):
        circle = plt.Circle((cx, cy), r, fill=False, edgecolor='white', 
                           linewidth=1.5, linestyle=':', alpha=0.6)
        ax3.add_patch(circle)
    
    ax3.set_title(f'Deprojected Face-On View\n({n_annuli} perfect circular bins)',
                 fontsize=12, fontweight='bold')
    ax3.set_xlabel('x [pix]', fontsize=11)
    ax3.set_ylabel('y [pix]', fontsize=11)
    cbar3 = plt.colorbar(im3, ax=ax3, pad=0.02, ticks=range(1, n_annuli+1))
    cbar3.set_label('Annulus index', fontsize=11)
    
    fig.suptitle('Fomalhaut MIRI 25 μm: From Inclined to Deprojected (Face-On) Frame',
                fontsize=14, fontweight='bold', y=0.98)
    fig.tight_layout()
    
    output_path = script_dir / 'fomalhaut_deprojection_visualization.pdf'
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved deprojection visualization: {output_path}")
    plt.close(fig)
    
    # ============= FIGURE 2: Radial profile extraction =============
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 11))
    
    # Top-left: Original with ellipses
    ax = axes2[0, 0]
    im = ax.imshow(data_sub, origin='lower', cmap='inferno', vmin=vmin, vmax=vmax)
    ell_in = Ellipse((cx, cy), width=2.0 * r_in_pix, height=2.0 * r_in_pix * cos_i,
                    angle=angle_x_deg, edgecolor='cyan', facecolor='none', lw=2)
    ell_out = Ellipse((cx, cy), width=2.0 * r_out_pix, height=2.0 * r_out_pix * cos_i,
                     angle=angle_x_deg, edgecolor='lime', facecolor='none', lw=2)
    ax.add_patch(ell_in)
    ax.add_patch(ell_out)
    ax.plot(cx, cy, marker='+', color='white', ms=12, mew=2)
    ax.set_title('1. Original Inclined Image', fontsize=11, fontweight='bold')
    ax.set_xlabel('x [pix]')
    ax.set_ylabel('y [pix]')
    plt.colorbar(im, ax=ax)
    
    # Top-right: Annuli visualization
    ax = axes2[0, 1]
    im = ax.imshow(annuli_img, origin='lower', cmap='tab20', vmin=0, vmax=n_annuli)
    ax.set_title(f'2. Deprojected Annuli\n({n_annuli} circular rings in face-on frame)', fontsize=11, fontweight='bold')
    ax.set_xlabel('x [pix]')
    ax.set_ylabel('y [pix]')
    cbar = plt.colorbar(im, ax=ax, ticks=range(1, n_annuli+1))
    cbar.set_label('Annulus index', fontsize=10)
    
    # Bottom-left: Radial profile with error bars from CSV
    ax = axes2[1, 0]
    
    # Load CSV to get consistent error bars
    csv_path = script_dir / 'fomalhaut_radial_profile.csv'
    if csv_path.exists():
        try:
            import pandas as pd
            obs_data = pd.read_csv(csv_path)
            r_au_csv = obs_data['r_au'].values
            flux_csv = obs_data['flux_jy_per_au'].values
            flux_err_csv = obs_data['std_flux_jy_per_au'].values
            
            # Filter to valid region (5-300 AU)
            valid_csv = (r_au_csv > 5) & (r_au_csv < 300) & np.isfinite(flux_csv) & np.isfinite(flux_err_csv)
            r_au_plot = r_au_csv[valid_csv]
            flux_plot = flux_csv[valid_csv]
            flux_err_plot = flux_err_csv[valid_csv]
            
            # Plot mean with uncertainty band (3-sigma like Stardust does)
            flux_upper = flux_plot + 3 * flux_err_plot
            flux_lower = flux_plot - 3 * flux_err_plot
            flux_lower = np.maximum(flux_lower, 1e-5)  # Ensure positive for log scale
            
            ax.fill_between(r_au_plot, flux_lower, flux_upper, 
                           alpha=0.25, color='navy', label='3-σ observational uncertainty')
            ax.semilogy(r_au_plot, flux_plot, 'o-', color='darkblue', markersize=4, 
                       linewidth=2, label='Mean flux (Jy/AU)')
        except Exception as e:
            print(f"Warning: Could not load CSV for error bars: {e}")
            valid = np.isfinite(prof_smooth) & (prof_smooth > 0)
            ax.semilogy(r_au[valid], prof_smooth[valid], 'b-', lw=2.5, label='FITS radial profile')
    else:
        valid = np.isfinite(prof_smooth) & (prof_smooth > 0)
        ax.semilogy(r_au[valid], prof_smooth[valid], 'b-', lw=2.5, label='FITS radial profile')
    
    ax.axvline(r_in_pix * AU_PER_PIX, color='cyan', ls='--', lw=2, alpha=0.5, label='Inner radius')
    ax.axvline(r_out_pix * AU_PER_PIX, color='lime', ls='-', lw=2, alpha=0.5, label='Outer radius')
    ax.set_xlabel('Deprojected Radius [AU]', fontsize=11)
    ax.set_ylabel('Flux [Jy/AU]', fontsize=11)
    ax.set_title('3. Radial Profile with 3-σ Observational Uncertainty', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8.5, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 200)
    
    # Bottom-right: Explanation
    ax = axes2[1, 1]
    ax.axis('off')
    explanation = (
        "Key Insight:\n\n"
        "• Annuli are CIRCULAR in deprojected (face-on) frame\n\n"
        "• In tilted image, appear distorted by inclination\n\n"
        "• Deprojection corrects for i=65.6° and PA=337.9°\n\n"
        "• Mean flux in each circular annulus → one point\n"
        "  in radial profile\n\n"
        "• This radial profile is the observation data that\n"
        "  Stardust model is compared to!\n\n"
        f"Detected: {r_in_pix:.1f}−{r_out_pix:.1f} pix\n"
        f"         ({r_in_pix*AU_PER_PIX:.1f}−{r_out_pix*AU_PER_PIX:.1f} AU)\n\n"
        f"Annuli: {n_annuli} circular bins"
    )
    ax.text(0.1, 0.5, explanation, fontsize=10.5, verticalalignment='center',
           family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    fig2.suptitle('How Deprojected Annuli Extract the Radial Profile',
                 fontsize=13, fontweight='bold')
    fig2.tight_layout()
    
    output_path2 = script_dir / 'fomalhaut_deprojection_process.pdf'
    fig2.savefig(output_path2, dpi=150, bbox_inches='tight')
    print(f"✓ Saved deprojection process diagram: {output_path2}")
    plt.close(fig2)
    
    print("\n" + "="*80)
    print("DEPROJECTION VISUALIZATION SUMMARY")
    print("="*80)
    print(f"FITS File          : {fits_path.name}")
    print(f"Image shape        : {data.shape}")
    print(f"Pixel scale        : {PIXEL_SCALE_ARCSEC:.4f} arcsec/pix")
    print(f"AU per pixel       : {AU_PER_PIX:.6f} AU/pix")
    print(f"Distance           : {DISTANCE_PC:.2f} pc")
    print(f"Inclination        : {INCLINATION_DEG}°")
    print(f"Position angle     : {PA_DEG}° (E of N)")
    print(f"Detected radius    : {r_in_pix:.1f} to {r_out_pix:.1f} pix ({r_in_pix*AU_PER_PIX:.1f} to {r_out_pix*AU_PER_PIX:.1f} AU)")
    print(f"\nKey insight:")
    print(f"  The annuli are CIRCULAR in deprojected (face-on) space")
    print(f"  In the inclined image frame, they appear distorted (shown in visualization)")
    print(f"  The mean flux in each circular annulus gives one point in the radial profile")
    print(f"  This is the observation data that Stardust model is compared against!")
    print("="*80)


if __name__ == "__main__":
    main()
