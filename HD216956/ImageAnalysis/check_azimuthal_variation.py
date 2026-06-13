#!/usr/bin/env python3
"""
Check the actual azimuthal brightness variation in the F2550W FITS image
at r~30 AU to understand if there's large-scale asymmetry beyond pixel noise.
"""

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.ndimage import map_coordinates

# Load FITS
hdul = fits.open('F2550W_finalsc.fits')
data = hdul[0].data
hdul.close()

# Parameters from Gaspar+2023
distance_pc = 7.70
pix_arcsec = 0.110  # MIRI pixel scale
au_per_pix = pix_arcsec * distance_pc
inclination_deg = 65.6
pa_deg = 337.9

# Image center (approximate from previous analysis)
cx, cy = 512, 512

# Target radius
r_target_au = 30.0
r_target_pix = r_target_au / au_per_pix

# Generate azimuthal angles (360 points around ring)
theta = np.linspace(0, 2*np.pi, 360)

# Deproject coordinates (account for inclination and PA)
inc_rad = np.radians(inclination_deg)
pa_rad = np.radians(pa_deg)

# Parametric ellipse in sky plane
x_ellipse = r_target_pix * np.cos(theta)
y_ellipse = r_target_pix * np.sin(theta) * np.cos(inc_rad)

# Rotate by PA (PA measured East of North, standard astronomical convention)
x_rot = cx + (x_ellipse * np.sin(pa_rad) + y_ellipse * np.cos(pa_rad))
y_rot = cy + (x_ellipse * np.cos(pa_rad) - y_ellipse * np.sin(pa_rad))

# Sample flux values along the ring
coords = np.array([y_rot, x_rot])
flux_values = map_coordinates(data, coords, order=1, mode='constant', cval=np.nan)

# Statistics
flux_mean = np.nanmean(flux_values)
flux_median = np.nanmedian(flux_values)
flux_std = np.nanstd(flux_values)
flux_min = np.nanmin(flux_values)
flux_max = np.nanmax(flux_values)
flux_p16 = np.nanpercentile(flux_values, 16)
flux_p84 = np.nanpercentile(flux_values, 84)

print(f"Azimuthal brightness profile at r = {r_target_au:.1f} AU:")
print(f"  Mean:   {flux_mean:.2f} MJy/sr")
print(f"  Median: {flux_median:.2f} MJy/sr")
print(f"  Std:    {flux_std:.2f} MJy/sr ({100*flux_std/flux_mean:.1f}% of mean)")
print(f"  Min:    {flux_min:.2f} MJy/sr")
print(f"  Max:    {flux_max:.2f} MJy/sr")
print(f"  Range:  {flux_max - flux_min:.2f} MJy/sr ({100*(flux_max-flux_min)/flux_mean:.1f}% of mean)")
print(f"  16-84%: {flux_p16:.2f} - {flux_p84:.2f} MJy/sr")
print(f"")
print(f"For literature comparison:")
print(f"  If showing ±1σ: {flux_mean - flux_std:.2f} - {flux_mean + flux_std:.2f} MJy/sr")
print(f"  If showing ±3σ: {flux_mean - 3*flux_std:.2f} - {flux_mean + 3*flux_std:.2f} MJy/sr")
print(f"  If showing min-max: {flux_min:.2f} - {flux_max:.2f} MJy/sr")
print(f"  If showing 16-84 percentile: {flux_p16:.2f} - {flux_p84:.2f} MJy/sr")

# Plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

# Azimuthal profile
ax1.plot(np.degrees(theta), flux_values, 'b-', alpha=0.7, lw=1)
ax1.axhline(flux_mean, color='red', ls='--', label=f'Mean = {flux_mean:.1f} MJy/sr')
ax1.axhline(flux_median, color='orange', ls=':', label=f'Median = {flux_median:.1f} MJy/sr')
ax1.fill_between([0, 360], flux_mean - flux_std, flux_mean + flux_std, 
                  color='red', alpha=0.2, label=f'±1σ = {flux_std:.1f} MJy/sr')
ax1.set_xlabel('Azimuthal angle (deg)')
ax1.set_ylabel('Surface brightness (MJy/sr)')
ax1.set_title(f'Azimuthal brightness at r = {r_target_au:.1f} AU')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Histogram
ax2.hist(flux_values, bins=30, color='blue', alpha=0.7, edgecolor='black')
ax2.axvline(flux_mean, color='red', ls='--', lw=2, label='Mean')
ax2.axvline(flux_median, color='orange', ls=':', lw=2, label='Median')
ax2.axvline(flux_p16, color='gray', ls='--', alpha=0.5, label='16/84 percentile')
ax2.axvline(flux_p84, color='gray', ls='--', alpha=0.5)
ax2.set_xlabel('Surface brightness (MJy/sr)')
ax2.set_ylabel('Count')
ax2.set_title('Distribution of pixel values')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('azimuthal_variation_30au.pdf', dpi=150, bbox_inches='tight')
print(f"\nSaved plot: azimuthal_variation_30au.pdf")
plt.close()
