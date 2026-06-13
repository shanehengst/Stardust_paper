import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter
#!/usr/bin/env python3
#!/usr/bin/env bash
# -*- coding: utf-8 -*-
"""
    Created on Thur Jan 9 2021
    Latest Version: Mon Apr 21 2021
    
    @author: Shane
    
    1-Dimensional model of debris discs
    Grains affected by radiation pressure (using beta = Frad/Fgrav)
    Optical Constants for grain: miepython
    """

#libraries
import miepython as mpy
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm
import random
import numpy as np
from numpy import unravel_index
import math
import subprocess
import os
from os import path
import time
from astropy.io import fits
from astropy.io import ascii
from astropy.convolution import CustomKernel
from astropy.convolution import convolve
from astropy.modeling.models import BlackBody as BBody
from astropy import units as u
from PyAstronomy.pyasl import planck
from scipy import interpolate
try:
    from scipy.integrate import quad, simps, trapz
except ImportError:
    # SciPy >= 1.14 removed simps/trapz aliases; keep legacy names used below.
    from scipy.integrate import quad, simpson as simps, trapezoid as trapz
import scipy.stats as st
from scipy.special import logit, expit
from scipy.interpolate import CubicSpline, RegularGridInterpolator, RectBivariateSpline
import argparse
import scipy.optimize as op
from csaps import csaps
#import fast_histrogram
from fast_histogram import histogram1d, histogram2d
import emcee
import corner
import h5py
import numba
from numba import njit, jit, prange
from multiprocessing import Pool
from multiprocessing import cpu_count
import warnings
import matplotlib.colors as mcolors
from matplotlib.colors import PowerNorm
from matplotlib.colors import Normalize
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import PowerNorm
from scipy.integrate import solve_ivp
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from scipy.signal import savgol_filter
from matplotlib.ticker import LogLocator, LogFormatterMathtext
from scipy.ndimage import gaussian_filter1d

# Set environment variables
#os.environ['OMPI_COMM_WORLD_SIZE'] = '10'
#os.environ['OMPI_COMM_WORLD_RANK'] = '0'
os.environ['OMP_NUM_THREADS'] = '1'

# ============================================================================
# COLLISION MODEL COMPARISON TOGGLE
# ============================================================================
# Set to True to run comparison between vectorized and explicit timestep methods
COMPARE_COLLISION_METHODS = True  # Toggle to True to compare methods
# ============================================================================

# Global mode flag used by DustyMM
# 'Grav' -> parent-belt profile only, anything else -> use redistributed profile f_sd
FP = 'RPPR'


#Constants (kg-m-s)
#Universal Contants
G = 6.673705*10**-11        #Gravitational constant
c = 299792458           #Speed of Light
h = 6.62607004*10**-34      #Planck's constant
kb = 1.38064852*10**-23     #boltzman constant

#Sun values (Note in Solar units L=M=R=1)
L_s = 3.845*10**26           #luminosity
M_s = 1.9885*10**30          #mass
R_s = 6.957*10**8             #radius
T_s = 5770                #surface temperature (K)

#Solar System Units
au = 149597870700           #astronomical unit defined by IAU [m] (https://cneos.jpl.nasa.gov/glossary/au.html)
Me = 5.972*10**24           #Earth Mass [kg]
pc = 3.086*10**16           #parsec [m]
cs = 63241.077              #speed of light [au/yr]

#Mathematical constants
pi = 3.1415926535       #pi (10 d.p.)

#initial time
t0 = time.time()

#Format tick labels
formatter = FuncFormatter(lambda y, _: '{:.16g}'.format(y))


def set_log_ylim_from_series(ax, series_list, lower_pad=0.8, upper_pad=1.25, min_positive=1e-30):
    """Set sensible log-scale y-limits from one or more positive-valued series."""
    positive = []
    for series in series_list:
        arr = np.asarray(series, dtype=float)
        mask = np.isfinite(arr) & (arr > min_positive)
        if np.any(mask):
            positive.append(arr[mask])

    if not positive:
        return

    vals = np.concatenate(positive)
    ymin = np.min(vals) * lower_pad
    ymax = np.max(vals) * upper_pad
    if ymin <= 0:
        ymin = np.min(vals[vals > 0])
    if ymax <= ymin:
        ymax = ymin * 10
    ax.set_ylim([ymin, ymax])


# -----------------------------------------------------------------#
# SciPy >=1.14 compatibility: interp2d was removed.
# Provide a lightweight drop-in replacement for the legacy call pattern
# used throughout this script: f = interpolate.interp2d(x, y, z);
# values = f(x_new, y_new) with output shape (len(y_new), len(x_new)).
def _interp2d_compat(x, y, z, kind='linear', bounds_error=False, fill_value=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    if z.shape != (len(y), len(x)):
        raise ValueError(
            f"interp2d-compatible grid expects z.shape == (len(y), len(x)); got {z.shape}, expected {(len(y), len(x))}"
        )

    # RectBivariateSpline (kx=ky=1 = bilinear) evaluates the full output grid
    # in compiled Fortran — much faster than point-by-point RegularGridInterpolator,
    # and much closer in performance to the original C-extension interp2d.
    k = 1 if kind == 'linear' else 3
    rbs = RectBivariateSpline(y, x, z, kx=k, ky=k)
    _x_min, _x_max = x.min(), x.max()
    _y_min, _y_max = y.min(), y.max()
    _fill = 0.0 if fill_value is None else float(fill_value)

    class _Interp2DCallable:
        def __call__(self, x_new, y_new):
            x_new = np.sort(np.atleast_1d(np.asarray(x_new, dtype=float)))
            y_new = np.sort(np.atleast_1d(np.asarray(y_new, dtype=float)))
            out = rbs(y_new, x_new)   # shape (len(y_new), len(x_new)) — Fortran speed
            if fill_value is not None:
                x_oor = (x_new < _x_min) | (x_new > _x_max)
                y_oor = (y_new < _y_min) | (y_new > _y_max)
                if x_oor.any():
                    out[:, x_oor] = _fill
                if y_oor.any():
                    out[y_oor, :] = _fill
            return out

    return _Interp2DCallable()


# Monkey-patch removed SciPy interp2d implementation if unavailable/broken.
try:
    _ = interpolate.interp2d([0, 1], [0, 1], [[0, 0], [0, 0]])
except Exception:
    interpolate.interp2d = _interp2d_compat

#-----------------------------------------------------------------#
##Function: Orbit
def orbit(a,b,e,P,dt):
    #input values:
    #a: semi-major distance [au]
    #b: semi-minor distance [au]
    #e: eccentricity [-] 0 < e < 1
    #P: Orbital Period [years]
    #dt: timestep [years]
    #Option to include: no: number of orbits (assumes grain is released from perihelion distance)
    
    tht = [] #new angle value as function of t
    rd = [] #empty array for distance values
    N = math.ceil(P/dt)#*(P/a) #number of timesteps
    #print(f'Number of Timesteps: {N}')
    ti = np.linspace(0,P,N)  #time step values
    th = 0 #inital theta angle
    
    for t in ti:
   
        rth = (a*(1-e**2)/(1+e*math.cos(th)))#/(au/100) #distance between orbiting bodies (r) in au
        thn = th + (a*b*2*pi)/(P*rth**2)*dt  #iterative step to determine next angle as a function of time

        rd.append(rth)   #append radial component
        tht.append(thn) #append angle component
        th = thn  #new angle for next iteration
    
    return  rd,tht,ti #rd: radial distance(au), tht: angle values (radians), ti: time [years]
#-----------------------------------------------------------------#
#Function: Bolometric Black Body function as a function of wavelength
def Blam(T,w):
  
    #Inputs:
    #T: Temperature (float) [Kelvin]
    #w: Wavelength range (array float) [metres]
    B = (2*h*c**2/(w**5))*(np.exp(h*c/(w*kb*T))-1)**-1
#    L = (8*pi*h*c**2/(w**5))*(np.exp(h*c/(w*kb*T))-1)**-1 #Spectral Irradiance
    
    #Ouput
    #Planck's Constant as function of wavelength: spectral radiance [SI units]
    
    return B

#-----------------------------------------------------------------#
#-----------------------------------------------------------------#
#Function: Planck Black Body, function of frequency with units of Jansky
def Planck_nu(A,T,w):
  
    #Inputs:
    #A: Amplitude [-]
    #T: Temperature (float) [Kelvin]
    #w: Wavelength range (array float) [metres]
    L = (2*h*c**2/(w**5))*(np.exp(h*c/(w*kb*T))-1)**-1
    F_nu = L*((w*10**-6)**2)/(c) #Total flux as a function of frequency [Jankys]
    F_nu = A*F_nu/np.max(F_nu)
    
    
    #Ouput
    #Luminosity as function of wavelength, Jy(nu) [normalised by peak flux]
    
    return F_nu

#-----------------------------------------------------------------#





##Function: probability function for orbit of grain with collisions
def prob_grain_rp_prc(be_values, rpi):
    #Inputs:
    #be_values: range of beta values that are available
    #rpi: initial launch location of grain in belt
    #Note: be_years is a global value and needs to defined before activating this function

    

    # Initialise result 2D array for all grains experience RP, PR drag, with collisions. , i.e. row (probability of finding the grain at a specific radial distance from star.  column: corresponds to grain size/beta value (or could the other way round :-P)
    g_prob_all = np.zeros((len(be_values), hd_max))
    
    #de/dt ODE funciton for solving
    def dedt(t, e):
        # ensure e stays positive and <1
        if e <= 0:
            return 0.0
        return A * (1.0 - e**2)**1.5 / (e**(0.6))


    for i, be in enumerate(be_values):
    
        if be < 0.5:  #Bound grain
        
            #Initial array
            g_time_rt_sum = np.zeros(hd_max) #initial array for population grain propablities as a function of distance
                #Initial array
            
            e = be / (1 - be)  # initial eccentricity [-]
#            e = 0.001 #to benchmark against Somer+2025 where grains are not experience RP effect

            #Initial grain orbit parameters
            ai = rpi / (1 - e)  # initial semi-major axis of the grain
            bi = ai * math.sqrt(1 - e ** 2)  # semi-minor value corresponding to af value
            P = ai ** (3 / 2) * Ms ** (-0.5)  # Period of grain for one orbit [years]
            rai = np.round(2 * ai - rpi,2) # apoastron distance for grain [au]
            
                    
            r_in = rpi if rpi % math.ceil(rpi) == 0 else math.ceil(rpi)
            r_min = rpi

            C = ai*e**(-4/5)*(1-e**2)  #Constant value for grains being dragged towards the star
            
            A = -5.0 * be * mu / (2.0 * cs * C**2)  #Gather values togother for dedt calculation

            #determine time steps to evaluate grain orbit
#            t_max = be_years(be)
            t_max = 1e9
            t_span = (0,t_max)
            t_eval = np.linspace(0,t_max,1000)

            #solving the ODE
            sol = solve_ivp(dedt, t_span, [e], t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10)  #method = 'RK45',

            #Values associated with grain size (original beta value) at specific times
            t = sol.t #time values
            e_t = sol.y[0] #eccentricity values
            e_t[e_t < 0] = 0 #replace negative values to be zero
            
            #Initial arrays of all grain orbit parameters
            a_t = []
            b_t = []
            rp_t = []
            ra_t = []
            P_t = []
#            tcoll = []
            
            
            #Create grain orbit parameters as functions of time
            for et in e_t:
                if et > 0:
                    at = C/(et**(-4/5)*(1-et**2)) #semi-major value
                    a_t.append(at) #append semi-major axis values
                    b_t.append(at*math.sqrt(1-et**2)) #append semi-minor axis values
                    rpt = C/(et**(-4/5)*(1+et)) #pericentre value
                    rp_t.append(rpt) #append pericentre values
                    ra_t.append(np.round(2*at - rpt,2)) #append apicentre values
                    Pt = at**(3/2)*Ms**(-0.5)
                    P_t.append(Pt) #append Period values


                else:  #Grain has hit the star and removed from system
                    a_t.append(0)
                    b_t.append(0)
                    rp_t.append(0)
                    ra_t.append(0)
                    P_t.append(0)
            
            
            for j,ra_time in enumerate(ra_t):

                if ra_t[j] - rp_t[j] > 1:  #Check to see if the grains have eccentricity
                    
                    #Set maximum distance of grain in model
                    if ra_t[j] > hd_max:  #Is the grain outside the model?
                        rat = hd_max
                        out_o = [] #there is no need to fill beyond apicentre value
                    else: #Set value closest to the bin value
                        idx_ra = np.abs(rbins_bins - ra_t[j]).argmin()
                        rat = rbins_bins[idx_ra]
                        out_o = np.zeros(np.int64(hd_max - rat)) #number of radial values from apicentre value to

                    
                    #Set minimum distance of grain
                    idx_rp = np.abs(rbins_bins - rp_t[j]).argmin()
                    rpt = rbins_bins[idx_rp]
                    
                    #set radial values
                    r_steps = np.int64((rat - rpt) / hd_bs + 1)
                    rad = np.linspace(rpt, rat, r_steps)

                    
                    #Determine angle values, deltaThetea = Theta_n - Theta_n-1
                    thi = (a_t[j] * (1 - e_t[j] ** 2) / rad - 1) / e_t[j]
                    thi = np.clip(thi,-1,1)  #clip values to be within -1 and 1 for doing the arrcos function
                    th1 = np.arccos(thi[:-1])
                    th2 = np.arccos(thi[1:])
                    
                    dth = (th2 - th1)
                    dt_i = np.multiply(dth, P_t[j] * rad[:-1] ** 2 / (a_t[j] * b_t[j] * 2 * pi))
                    
                    dt_i /= np.sum(dt_i)  #normalise probability of finding the grain at specific location
                
                    
                    #set up radial bins for grain size from minimum and maximum radial range to for time domain
                    inn_o = np.zeros(np.int64(rpt))  #fill up to but NOT including the pericentre value with zeros
                    
                    
                    #final radial distribution of grain at
                    g_time_rt = np.concatenate((inn_o, dt_i, out_o), axis=None)
           
                elif ra_t[j] - rp_t[j] < 1 and rp_t[j] > 1: #Grain has become circularised
                    #all grains at one location at pericentre
                    g_time_rt = np.zeros(hd_max)
                    idx_rp = np.abs(rbins_bins - rp_t[j]).argmin()
                    g_time_rt[idx_rp] = 1


                else:  #Grain has hit the star
                    g_time_rt = np.zeros(hd_max)  #There are no grains

                
                g_time_rt_sum += g_time_rt

            #smooth distribution
            span = 15
            g_time_smooth = savgol_filter(g_time_rt_sum, window_length=span*2+1, polyorder=3)
            # Replace negative values with zero
            g_time_smooth = np.clip(g_time_smooth, 0, None)

            #normalise distribution
            g_tsum = np.sum(g_time_smooth)
            #check in the off chance that the g_time_smooth is zero
            if g_tsum > 0:
                g_prob = g_time_smooth/np.sum(g_time_smooth)
            else:

                g_prob = g_time_smooth

            
            #stack array according to grain size/beta
            g_prob_all[i, :len(g_prob)] = g_prob
        
        if be >= 0.5:  #Blow out grains
            
            Vk = np.sqrt(mu/rpi)  #Keplerain velocity of parent body
            
            
            ro = math.floor(rpi)
            nsteps = np.int64((hd_max - ro)/hd_bs + 1)
            rvalues = np.linspace(ro,hd_max,nsteps)
            rvalz = np.zeros(ro - 1)
           

            if f_gauss(rpi) > 0.001:  #is it within the original belt locaiton
                Vsr = Vk*np.sqrt(2*(be - 0.5) + 2*(1 - be)*rpi/rvalues)
#                Vsr = np.sqrt(2*mu*((be - 0.5)/rpi)*(1 - rpi/rbins_bm))
                nsr = 1/(rvalues**2*Vsr)
                nsr /= np.sum(nsr)
                nr = np.concatenate((rvalz,nsr),axis = None)
            else:
                nr = np.zeros(hd_max)

#            nr = np.zeros(hd_max) #forcing unbound grains to be not present in the model
            
            #Calculate approximate distance of grain after a given time (e.g. age of Star)
            
            r_age = np.sqrt(mu*(2*be-1)/rpi)*Age  #note, only use when you DO NOT include stellar winds, gas drag, or time-variable radiation pressure
            
            g_prob_all[i, :len(nr)] = nr*(hd_max/r_age)



    
        
        
    return g_prob_all
    
##Function: probability function for orbit as a function of time
def prob_grain_rbins_gsize_time(be_values, belt_dist, age_time):
    #Inputs:
    #be_values: range of beta values that are available
    #belt_dist: initial launch location of grain in belt
    #age of system; years

    

    # Initialise result 2D array for all grains experience RP, PR drag, with collisions. , i.e. row (probability of finding the grain at a specific radial distance from star.  column: corresponds to grain size/beta value (or could the other way round :-P)
    g_prob_all = np.zeros((len(be_values), hd_max))
    
    #de/dt ODE funciton for solving
    def dedt(t, e):
        # ensure e stays positive and <1
        if e <= 0:
            return 0.0
        return A * (1.0 - e**2)**1.5 / (e**(0.6))


#    for i, be in enumerate(be_values):
    for rpi in belt_dist:
    
        if be < 0.5:  #Bound grain
        
            
        
            #Initial array
            g_time_rt_sum = np.zeros(hd_max) #initial array for population grain propablities as a function of distance
                #Initial array
            
            e = be / (1 - be)  # initial eccentricity [-]
#            e = 0.001 #to benchmark against Somer+2025 where grains are not experience RP effect

            #Initial grain orbit parameters
            ai = rpi / (1 - e)  # initial semi-major axis of the grain
            bi = ai * math.sqrt(1 - e ** 2)  # semi-minor value corresponding to af value
            P = ai ** (3 / 2) * Ms ** (-0.5)  # Period of grain for one orbit [years]
            rai = np.round(2 * ai - rpi,2) # apoastron distance for grain [au]
            
                    
            r_in = rpi if rpi % math.ceil(rpi) == 0 else math.ceil(rpi)
            r_min = rpi

            C = ai*e**(-4/5)*(1-e**2)  #Constant value for grains being dragged towards the star
            
            A = -5.0 * be * mu / (2.0 * cs * C**2)  #Gather values togother for dedt calculation

            #determine time steps to evaluate grain orbit
#            t_max = be_years(be)
            t_max = age_time
            t_span = (0,t_max)
            t_eval = np.linspace(0,t_max,1000)

            #solving the ODE
            sol = solve_ivp(dedt, t_span, [e], t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10)  #method = 'RK45',

            #Values associated with grain size (original beta value) at specific times
            t = sol.t #time values
            e_t = sol.y[0] #eccentricity values
            e_t[e_t < 0] = 0 #replace negative values to be zero
            
            #Initial arrays of all grain orbit parameters
            a_t = []
            b_t = []
            rp_t = []
            ra_t = []
            P_t = []
#            tcoll = []
            
            
            #Create grain orbit parameters as functions of time
            for et in e_t:
                if et > 0:
                    at = C/(et**(-4/5)*(1-et**2)) #semi-major value
                    a_t.append(at) #append semi-major axis values
                    b_t.append(at*math.sqrt(1-et**2)) #append semi-minor axis values
                    rpt = C/(et**(-4/5)*(1+et)) #pericentre value
                    rp_t.append(rpt) #append pericentre values
                    ra_t.append(np.round(2*at - rpt,2)) #append apicentre values
                    Pt = at**(3/2)*Ms**(-0.5)
                    P_t.append(Pt) #append Period values


                else:  #Grain has hit the star and removed from system
                    a_t.append(0)
                    b_t.append(0)
                    rp_t.append(0)
                    ra_t.append(0)
                    P_t.append(0)
            
            
            for j,ra_time in enumerate(ra_t):

                if ra_t[j] - rp_t[j] > 1:  #Check to see if the grains have eccentricity
                    
                    #Set maximum distance of grain in model
                    if ra_t[j] > hd_max:  #Is the grain outside the model?
                        rat = hd_max
                        out_o = [] #there is no need to fill beyond apicentre value
                    else: #Set value closest to the bin value
                        idx_ra = np.abs(rbins_bins - ra_t[j]).argmin()
                        rat = rbins_bins[idx_ra]
                        out_o = np.zeros(np.int64(hd_max - rat)) #number of radial values from apicentre value to

                    
                    #Set minimum distance of grain
                    idx_rp = np.abs(rbins_bins - rp_t[j]).argmin()
                    rpt = rbins_bins[idx_rp]
                    
                    #set radial values
                    r_steps = np.int64((rat - rpt) / hd_bs + 1)
                    rad = np.linspace(rpt, rat, r_steps)

                    
                    #Determine angle values, deltaThetea = Theta_n - Theta_n-1
                    thi = (a_t[j] * (1 - e_t[j] ** 2) / rad - 1) / e_t[j]
                    thi = np.clip(thi,-1,1)  #clip values to be within -1 and 1 for doing the arrcos function
                    th1 = np.arccos(thi[:-1])
                    th2 = np.arccos(thi[1:])
                    
                    dth = (th2 - th1)
                    dt_i = np.multiply(dth, P_t[j] * rad[:-1] ** 2 / (a_t[j] * b_t[j] * 2 * pi))
                    
                    dt_i /= np.sum(dt_i)  #normalise probability of finding the grain at specific location
                
                    
                    #set up radial bins for grain size from minimum and maximum radial range to for time domain
                    inn_o = np.zeros(np.int64(rpt))  #fill up to but NOT including the pericentre value with zeros
                    
                    
                    #final radial distribution of grain at
                    g_time_rt = np.concatenate((inn_o, dt_i, out_o), axis=None)
           
                elif ra_t[j] - rp_t[j] < 1 and rp_t[j] > 1: #Grain has become circularised
                    #all grains at one location at pericentre
                    g_time_rt = np.zeros(hd_max)
                    idx_rp = np.abs(rbins_bins - rp_t[j]).argmin()
                    g_time_rt[idx_rp] = 1


                else:  #Grain has hit the star
                    g_time_rt = np.zeros(hd_max)  #There are no grains

                
                g_time_rt_sum += g_time_rt

            #smooth distribution
            span = 15
            g_time_smooth = savgol_filter(g_time_rt_sum, window_length=span*2+1, polyorder=3)
            # Replace negative values with zero
            g_time_smooth = np.clip(g_time_smooth, 0, None)

            #normalise distribution
            g_tsum = np.sum(g_time_smooth)
            #check in the off chance that the g_time_smooth is zero
            if g_tsum > 0:
                g_prob = g_time_smooth/np.sum(g_time_smooth)
            else:

                g_prob = g_time_smooth

            
            #stack array according to grain size/beta
            g_prob_all[i, :len(g_prob)] = g_prob
        
        if be >= 0.5:  #Blow out grains
            
            Vk = np.sqrt(mu/rpi)  #Keplerain velocity of parent body
            
            
            ro = math.floor(rpi)
            nsteps = np.int64((hd_max - ro)/hd_bs + 1)
            rvalues = np.linspace(ro,hd_max,nsteps)
            rvalz = np.zeros(ro - 1)
           

            if f_gauss(rpi) > 0.001:  #is it within the original belt locaiton
                Vsr = Vk*np.sqrt(2*(be - 0.5) + 2*(1 - be)*rpi/rvalues)
#                Vsr = np.sqrt(2*mu*((be - 0.5)/rpi)*(1 - rpi/rbins_bm))
                nsr = 1/(rvalues**2*Vsr)
                nsr /= np.sum(nsr)
                nr = np.concatenate((rvalz,nsr),axis = None)
            else:
                nr = np.zeros(hd_max)

#            nr = np.zeros(hd_max) #forcing unbound grains to be not present in the model
            
            #Calculate approximate distance of grain after a given time (e.g. age of Star)
            
            r_age = np.sqrt(mu*(2*be-1)/rpi)*Age  #note, only use when you DO NOT include stellar winds, gas drag, or time-variable radiation pressure
            
            g_prob_all[i, :len(nr)] = nr*(hd_max/r_age)




    
        
        
    return g_prob_all

##Function: function to determine PR time and period for every beta grain at radial distance
def grain_PRP(be_values, rpi):
    #Inputs:
    #be_values: range of beta values that are available
    #rpi: initial launch location of grain in belt
    #Note: be_years is a global value and needs to defined before activating this function
    

    # Initialise result 2D array for all grains experience RP, PR drag, with collisions. for corresponding PR time and period as a function of radial distance
    g_time_all = np.zeros((len(be_values), hd_max))  #PR time
    g_period_all = np.zeros((len(be_values), hd_max))  #period
    
    
    #de/dt ODE funciton for solving
    def dedt(t, e):
        # ensure e stays positive and <1
        if e <= 0:
            return 0.0
        return A * (1.0 - e**2)**1.5 / (e**(0.6))
        


    for i, be in enumerate(be_values):
    
        if be < 0.5:  #Bound grain
        
            #Initial array
            g_time_rt_sum = np.zeros(hd_max) #initial array for population grain propablities as a function of distance
                #Initial array
            
            e = be / (1 - be)  # initial eccentricity [-]
#            e = 0.001 #to benchmark against Somer+2025 where grains are not experience RP effect

            #Initial grain orbit parameters
            ai = rpi / (1 - e)  # initial semi-major axis of the grain
#            bi = ai * math.sqrt(1 - e ** 2)  # semi-minor value corresponding to af value
#            P = ai ** (3 / 2) * Ms ** (-0.5)  # Period of grain for one orbit [years]
#            rai = np.round(2 * ai - rpi,2) # apoastron distance for grain [au]
                        

            C = ai*e**(-4/5)*(1-e**2)  #Constant value for grains being dragged towards the star
            
            A = -5.0 * be * mu / (2.0 * cs * C**2)  #Gather values togother for dedt calculation

            #determine time steps to evaluate grain orbit
#            t_max = be_years(be)
            t_max = Age
            t_span = (0,t_max)
            t_eval = np.linspace(0,t_max,100)

            #solving the ODE
            sol = solve_ivp(dedt, t_span, [e], t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10)  #method = 'RK45',

            #Values associated with grain size (original beta value) at specific times
            t = sol.t #time values
            e_t = sol.y[0] #eccentricity values
            e_t[e_t < 0] = 0 #replace negative values to be zero
            
            e_mask = e_t > 0  #mask all values that are not e = 0
#
#            if len(e_t[e_mask]) < 2:
#                print(e_mask)
#                print(t)
#                print(rpi)
###                print(zed)
            
            if len(e_t[e_mask]) > 1:
            
                rp_t = C/(e_t[e_mask]**(-4/5)*(1+e_t[e_mask])) #pericentre value of e_mask values
                a_t = C/(e_t[e_mask]**(-4/5)*(1-e_t[e_mask]**2)) #semi-major value
                P_t = a_t**(3/2)*Ms**(-0.5)  #Period of grain
                
                            
                #Interpolate pericentre values with time
                t_ft = interpolate.interp1d(rp_t,t[e_mask],  kind = 'linear', fill_value = 'extrapolate')

                #Find time values at each bin value
                t_rt = t_ft(rbins_bm)  #time values at each rp value
                t_rt = np.where(rbins_bm < rpi, t_rt, t_rt)
                t_rt = np.where(rbins_bm > rpi, 0, t_rt)

                r_circ = rbins_bm < rp_t[-1]
                
    #            print(r_circ)
    #            print(rp_t[-1])

                #Inpterpolate pericentre values with period
                P_fr = interpolate.interp1d(rp_t,P_t, kind = 'linear', fill_value = 'extrapolate')
    #            P_fr = interpolate.interp1d(rp_t,P_t, kind = 'linear', fill_value = 0, bounds_error = False)
                #Find period values at each bin value
                P_rp = P_fr(rbins_bm)  #time values at each rp value
    #            P_rp = np.where(rbins_bm < rpi, P_rp, P_rp)
    #            P_rp = np.where(rbins_bm < rp_t[0], , P_rp)
                P_rp[r_circ] = rbins_bm[r_circ]**(3/2)*Ms**(-0.5)
                
#                plt.clf()
#                plt.plot(rbins_bm,t_rt,'x')
#                plt.plot(rbins_bm,P_rp,'o')
##                P_rp[r_circ] = rbins_bm[r_circ]**(3/2)*Ms**(-0.5)
##                plt.plot(rbins_bm,P_rp,'ro')
#                plt.ylabel('Time [yr]')
#                plt.xlabel('Radial distance [au]')
#                plt.show()
#                print(zed)

            else:  #If grain starts at inner most radius (i.e. first radial bin).
                rp_t = (0, rpi)
                a_t = (0, ai)
                P_t = (0, ai**(3/2)*Ms**(-0.5) )
                t_rt = (t[0],t[1])
                
                #Interpolate pericentre values with time
                t_ft = interpolate.interp1d(rp_t,t_rt,  kind = 'linear', fill_value = 'extrapolate')
                
                #Find time values at each bin value
                t_rt = t_ft(rbins_bm)  #time values at each rp value
                t_rt = np.where(rbins_bm < rpi, t_rt, t_rt)
                t_rt = np.where(rbins_bm > rpi, 0, t_rt)
                
                #Inpterpolate pericentre values with period
                P_fr = interpolate.interp1d(rp_t,P_t, kind = 'linear', fill_value = 'extrapolate')
    #            P_fr = interpolate.interp1d(rp_t,P_t, kind = 'linear', fill_value = 0, bounds_error = False)
                #Find period values at each bin value
                P_rp = P_fr(rbins_bm)  #time values at each rp value
            
            g_time_all[i, :len(t_rt)] = t_rt
            g_period_all[i, :len(P_rp)] = P_rp
            


    return g_time_all.T, g_period_all.T


#-----------------------------------------------------------------#
#-----------------------------------------------------------------#
#Dust Migration model - FAST Method
#Revamping the original code to remove the reliance on dataframes
#Simply return a SED flux
# def DustyMM(smin,smax,dfrac,q,rm,rw,rin,rout,f_sd,n_sr_input=None,s_sr_input=None): #,belt,comp_grain):
def DustyMM(smin, dfrac,q,rm,rw,rin,rout,f_sd): #n_sr_input=None,s_sr_input=None): #,belt,comp_grain):
    ##Planestimal Belt Characteristics##
#    print(f'Min. Grain Size: {smin}, dfrac: {dfrac}, q: {q}, rmean: {rm}, rsigma: {rw}, belt: {belt}, grain composition: {comp_grain}')

#    if comp_grain == 'ASWI':
#        Tg_sr = Tg_srASW
#        Qpr_s = Qpr_sASW
#        Qabs_sw = Qabs_swASW
#        Qsca_sw = Qsca_swASW
#        rho = rho_ASW
#    if comp_grain == 'AS':
#        Tg_sr = Tg_srAS
#        Qpr_s = Qpr_sAS
#        Qabs_sw = Qabs_swAS
#        Qsca_sw = Qsca_swAS
#        rho = rho_AS

    
    #create grain size space where most grains are towards the smaller size (logarithmic spaced in linear fashion)
#    Number of grain sizes
    # no_s = 100
    # s_gs = np.geomspace(smin,smax,no_s)ƒ
    # s_gs = s_gs[active_mask] 
    sm_mask = s_gs >= smin


    #    print(f'Number of Grain Sizes: {len(s_gs)} ranging from {s_gs[0]} to {s_gs[-1]} microns')
    #Beta Values for scenario
    be_s = 0.574 * Ls * Qpr_s(s_gs[sm_mask]) / (Ms * rho * s_gs[sm_mask])
    be_mask = be_s > 0
#
#
#    r_steps = np.int64((rout-rin)/hd_bs + 1) #steps will be same size as rbins_bm values
#    r_belt = np.linspace(rin, rout, r_steps) #radial parametric space for belt
#
#    # Surface (area) density calculation
#    gauss_mask = (rbins_bm >= rin) & (rbins_bm <= rout)
#    ddgauss = np.where(gauss_mask, np.exp(-0.5 * ((rbins_bm - rm) / rw) ** 2), 0)
#    ddgauss /= np.sum(ddgauss)  # Normalise
#
#    f_gauss = interpolate.interp1d(rbins_bm, ddgauss)

#    if FP != 'Grav':
#        if belt == 'inner':
#            prob_densities = np.zeros((len(rbins_bm), len(s_gs)))
#            for idx, r in enumerate(r_belt):
##                prob_densities[:, be_mask] += f_gauss(r) * prob_grain_rp_ar(be_s[be_mask], r, Ms).T  # RP only
#                prob_densities[:, be_mask] += f_gauss(r) * prob_grain_rp_prc(be_s[be_mask], r, Ms, Age, tau).T #RP + PR + Colls #Original Time = 212e6
#
#            f_sd = interpolate.interp2d(s_gs[be_mask], rbins_bm, prob_densities[:, be_mask], kind='linear')
#        if belt == 'outer':
#            f_sd = f_sd_rpc

    
    ##Total Grain Mass##
    DiscMass = dfrac*Me*10**3 #Total grain mass as a fraction of Earth Mass (converted to grams) because denisty(rho) is given in g/cm^3

    gr_blowout = [0]
    grainsizes = []

    #Initiate variables
    dM_radial_nb = 0   #Mass of non-beta grains
    flux_nb = np.zeros(len(wr))        #flux of non-beta grains
 
    dM_radial_b = 0   #mass of beta grains
    flux_b = np.zeros(len(wr))         #flux of beta grains


    ##grain size distribution dN \propto s^-q ds #Power law mass distribution + pre-fill dataframes for later summing of angle release
    ##Determine Constant to find exact number and mass of grains according to size##
    #print(f'Calculating Mass proportional constant...')
    dMs = (s_gs[sm_mask]*1e-4)**-q*rho*(4/3)*pi*(s_gs[sm_mask]*1e-4)**3
    Msum = np.sum(dMs)      #unscaled mass component
    dNc = DiscMass/Msum    #finding constant

    # Optional: use externally supplied, collision-evolved size distribution (n_sr)
    # while enforcing mass consistency with DiscMass.
    # use_nsr = (n_sr_input is not None) and (s_sr_input is not None)
    # if use_nsr:
    #     n_sr_arr = np.asarray(n_sr_input, dtype=float)
    #     s_sr_arr = np.asarray(s_sr_input, dtype=float)

    #     valid_nsr = np.isfinite(n_sr_arr) & np.isfinite(s_sr_arr) & (n_sr_arr >= 0) & (s_sr_arr > 0)
    #     if np.any(valid_nsr):
    #         n_sr_arr = n_sr_arr[valid_nsr]
    #         s_sr_arr = s_sr_arr[valid_nsr]

    #         m_from_nsr = np.sum(n_sr_arr * rho * (4/3) * pi * (s_sr_arr*1e-4)**3)  # grams
    #         if m_from_nsr > 0:
    #             n_sr_arr = n_sr_arr * (DiscMass / m_from_nsr)
    #             f_nsr = interpolate.interp1d(
    #                 s_sr_arr,
    #                 n_sr_arr,
    #                 kind='linear',
    #                 bounds_error=False,
    #                 fill_value=0.0,
    #             )
    #         else:
    #             use_nsr = False
    #     else:
    #         use_nsr = False

    #print(f'Proportional Constant for dN proto s**-q: {dNc} where grain size (s) in units of cm')

    #Albedo initial arrays
    A_m = [] #unadjusted from Fnu
    A_sm = [] #weighted against intensity of thermal emission
    Ns_all = [] #number of grains per (s)
    s_all = [] #size of grains

    for s in s_gs[sm_mask]:
    # for s in s_gs[be_mask]:
 

        #Beta-grains model
        #Determine beta-value | considering radiation pressure on grains
#        be = 0.574*Ls*Qpr_s(s)/(Ms*rho*s) #beta-value in solar units.  Density of grain in g/cm^3
#         
#        if be == 0.5:
#            #blow out limit
#            print(f'Blowout grain size: {s}')
#            #ignores grain
#        if be > 0.5:
#            print(f'Grains with size: {s} micron & beta: {be} are on unbound orbits are ignored, i.e. blown out of system (be > 0.5)')
#            if gr_blowout[-1] != s:
#                gr_blowout.append(s)
#        if be < 0:
#            print(f'something is screwed (be < 0), beta = {be}, Ls = {Ls}, Qpr = {Qpr_s(s)}.  Exiting...')
#            # print(zed)
#        elif be >= 0 and be < 0.5:
#            #Bound grains
#            #Orbital values for 0 <= be < 0.5
#            #print(f'Grain size: {a} is on a bound orbit with be: {be} (0 < be < 0.5)')
            
        if FP == 'Grav':  #Gravity only affected grains
            dNb = f_gauss(rbins_bm)
        else:  #If RP and/or PR affected grains
            dNb = f_sd(s,rbins_bm)
            dNb = dNb.flatten()
       
        dNb_sum = np.sum(dNb)
        if dNb_sum <= 0:
            continue

        dNb = (dNb/dNb_sum)*dNc*(s*1e-4)**(1-q) #number of grains in each radial bin for grain size (s) according to power law distribution, normalised to the total mass of grains in the disc (DiscMass)
        dNbr = np.trim_zeros(dNb)  #remove zeroes from array

        #Summing mass values
        dM_radial_b = dM_radial_b + np.sum(dNb*rho*(4/3)*pi*(s*1e-4)**3)  #grams (density = g/cm**3)

        glocID = dNb/dNb  #this produces nan for zero values
        glocID[np.isnan(glocID)] = 0
        gloc = np.trim_zeros(rbins_bm*glocID)   #radial locations where grains of size (s) are present
        

        GTg = Tg_sr(s,gloc).flatten()           #Grain temperatures as a function of radial locations
    
        
        
#            BBfns = 4*pi*f_BBgT(GTg,wr)             #Kinda works
#            BBfns = pi*f_BBgT(GTg,wr)                #Morales+2011


        
        BBfns = f_BBgT(GTg,wr)  #note, this will sort columns by ascending GTg value (i.e. reverse gloc)

        
        mBBfns = np.multiply(BBfns,Qabs_sw(s,wr))  #modified blackbody
       
        Flam_all = np.multiply(mBBfns,dNbr[::-1]*2*pi*gloc[::-1])  #total grains weighted by annulus circumference
        # Flam_all = np.multiply(mBBfns,dNbr[::-1]*gloc[::-1])  #modified blackbody x number of grains corresponding in each annulus as a function of r
#            BBfns =np.multiply(np.multiply(BBfns,Qabs_sw(s,wr)),np.multiply(np.divide(dNbr[::-1],2*pi*gloc[::-1]*au*hd_bs*au),pi*(gloc[::-1]*au)**2))    #multiply blackbody fns by corresponding number density * radial distance
#            BBfns = np.multiply(np.multiply(BBfns,Qabs_sw(s,wr)),np.multiply(dNbr,gloc))

#            dNbr = np.divide(dNbr,2*hd_bs*au)
#            BBfns = np.multiply(,dNbr[::-1]*gloc[::-1])
        
        
#            BBfns = np.multiply(np.multiply(BBfns,Qabs_sw(s,wr)),np.divide(dNbr[::-1],gloc[::-1]))  #kinda works  #multiply blackbody fns by corresponding number density * radial distance
        
        Flam_sum = np.sum(Flam_all, axis = 1)     #sum all mBB functions together
        
       
        #Thermal Emission

#            Flam = 2*pi*BBfns_sum*(s*10**-6)**3*(dpc*pc)**-2 #kinda works
#            Flam = BBfns_sum*(s*10**-6)**3
        
        Flam = pi*Flam_sum*(s*1e-6)**2  #pi factor for grain cross-sectional area per Muller+2011
  
#                #Scattered light
#                Alam = Qsca_sw(s,1:)/(Qsca_sw(s,1:)+Qabs_sw(s,1:)) #Albedo for scattered light
#                Flsca = dNb*((Rs*R_s)/(dpc*pc))**2*pi*Blam(Ts,wr*10**-6)*Alam*Qsca_sw(s,1:)*(s*10**-6/(2*rg*au))**2 #Scattered Emission
#
        #Summing Fluxes
#                Flamtot = Flam + Flsca #Total flux as a function of wavelength

        #Convert to Jansky
        Fnu = 10**26*Flam*((wr*1e-6)**2)/(c) #Total flux as a function of frequency [Jankys] for a specific sized grain (s)


#
        flux_b = flux_b + Fnu #Add flux iteratively

        #Albedo Values
        Ns = np.sum(dNb)  #total number of grains for size (s)
        Qext_sw = Qabs_sw(s,wr) + Qsca_sw(s,wr)
        Alam_Ns = Qsca_sw(s,wr)/Qext_sw  #Albedo as a function of wavelength
#        print(np.array(Alam_Ns.flatten()))
#        print(np.shape(Alam_Ns))
   
        Fnu_scaled = Fnu/np.max(Fnu)
#        A_scmean = np.multiply(Alam_Ns.flatten(),Fnu_scaled)
#        Aplot = np.multiply(Alam_Ns.flatten(),Fnu)/np.sum(Fnu)
        A_scmean = np.sum(np.multiply(Alam_Ns.flatten(),Fnu))/np.sum(Fnu)  #Weighted by thermal emission to get singular for size (s)

        A_sm.append(A_scmean) #weighted against intensity of thermal emission
        Ns_all.append(Ns) #append number of grains as a function of size
        s_all.append(s)
        
#    flux_b = pi*ro**2*flux_b/(dpc*pc)**2 #kinda works
#    flux_b = flux_b#/((dpc*pc)**2)
    flux_b = flux_b/((dpc*pc)**2)  #flux taken into the distance to the object
    
    #Summing values
    #Grav only
#    #Mass
#    print(f'Total Disc Mass | Grav Only Model (dmSum): {dM_radial_nb} g ')
#    MPer = round((dM_radial_nb/DiscMass)*100,3)
#    #print(f'Fraction of Mass for dM values (all au): {MPer}%')
#
#    #Beta model
#    #Mass
#    print(f'Total Disc Mass | Beta Model (dmSum): {dM_radial_b} g ')
    MPerb = round((dM_radial_b/DiscMass)*100,3)
#    #print(f'Fraction of Mass for dM values (all au): {MPerb}%')
#
    SED_total = np.add(flux_b,flux_nu)
##    SED_totalnb = np.add(flux_nb,flux_sa)

    
    return SED_total,flux_b,MPerb, A_sm, Ns_all, s_all #returns SED Total for given set of initial conditions
#    return SED_total

##-----------------------------------##

def stellar_psf_radial_profile(rbins, stellar_flux_jy, wavelength_um, distance_pc=7.7, D_aperture_m=6.5):
    """
    Compute stellar PSF contribution to radial flux profile in Jy/AU.
    
    Models the stellar photosphere as a point source convolved with diffraction-limited PSF.
    For MIRI (λ~25.5 μm, D=6.5 m unobstructed), PSF has characteristic scale:
        θ_airy ≈ 1.22 * λ / D (in radians)
    
    The PSF falls off as (sin(x)/x)^2 for an Airy disk, approximately Gaussian at core.
    
    Parameters:
    -----------
    rbins : array, radial bins in AU
    stellar_flux_jy : float, total stellar flux in Jy in the wavelength band
    wavelength_um : float, central wavelength in microns (for PSF scale)
    distance_pc : float, distance to star in parsecs (default 7.7 for Fomalhaut)
    D_aperture_m : float, aperture diameter in meters (MIRI = 6.5 m primary)
    
    Returns:
    --------
    stellar_profile : array, stellar PSF contribution to each radial bin in Jy/AU
    """
    # First Airy minimum in radians, then convert to arcsec
    theta_airy_rad = 1.22 * (wavelength_um * 1e-6) / D_aperture_m  # radians
    theta_airy_arcsec = theta_airy_rad * 206265.0  # arcsec
    
    # At distance_pc, 1 arcsec corresponds to distance_pc AU
    # (since 1 pc = 206265 AU, so 1 arcsec at d pc = d AU)
    r_scale_au = theta_airy_arcsec * distance_pc  # AU
    
    # Use Gaussian approximation for Airy disk core
    # FWHM ≈ 1.03 * theta_airy for Airy disk, σ ≈ FWHM / 2.355
    sigma_au = r_scale_au / 2.355  # AU
    
    # For an unresolved point source in an annulus from r to r+dr:
    # Flux density per unit radius: dF/dr = (F_total / σ^2) * r * exp(-r^2 / (2σ^2))
    r = np.abs(np.asarray(rbins, dtype=float))
    stellar_profile = (stellar_flux_jy / (sigma_au ** 2)) * r * np.exp(-(r ** 2) / (2.0 * sigma_au ** 2))
    
    return np.maximum(stellar_profile, 0.0)


def DustyMM_w_regime(smin, dfrac, q, rm, rw, rin, rout, f_sd, wavelength_range=None, include_stellar=False, stellar_flux_jy=None, wavelength_um=None, mass_earth_masses=None):
    """
    Modified DustyMM that computes flux as function of radius, filtered by wavelength regime.
    IMPORTANT: Properly integrates over wavelength range accounting for log-spaced bin widths.
    
    Parameters:
    -----------
    smin, dfrac, q, rm, rw, rin, rout, f_sd : standard DustyMM parameters
    wavelength_range : tuple of (wl_min, wl_max) in microns, or None for full range
    include_stellar : bool, if True add stellar PSF contribution to radial profile
    stellar_flux_jy : float, total stellar flux in Jy in the wavelength band (required if include_stellar=True)
    wavelength_um : float, central wavelength in microns (required if include_stellar=True, for PSF scale)
    
    Returns:
    --------
    SED_total, flux_b, MPerb, A_sm, Ns_all, s_all, flux_b_regime, wr_regime, grain_flux_s, 
    flux_r_regime_per_au (flux density as function of radius in the regime, normalized per AU radial bin,
                          with stellar PSF added if include_stellar=True)
    
    Note: flux_r_regime_per_au is in Jy/AU for direct comparison with observation prof_jy_per_au
          When include_stellar=True, this includes both dust and stellar PSF contributions.
    """
    
    # Compute wavelength bin widths for the full array (needed for proper integration)
    # For log-spaced grid: dλ_i ≈ (λ_{i+1} - λ_{i-1}) / 2 for interior points
    dwr_full = np.zeros(len(wr))
    dwr_full[0] = wr[1] - wr[0]  # forward difference at start
    dwr_full[-1] = wr[-1] - wr[-2]  # backward difference at end
    dwr_full[1:-1] = (wr[2:] - wr[:-2]) / 2.0  # centered difference for interior
    
    # Use full wavelength range if not specified
    if wavelength_range is None:
        wr_regime = wr
        regime_mask = np.ones(len(wr), dtype=bool)
        dwr_regime = dwr_full  # use full bin widths
    else:
        wl_min, wl_max = wavelength_range
        regime_mask = (wr >= wl_min) & (wr <= wl_max)
        wr_regime = wr[regime_mask]
        dwr_regime = dwr_full[regime_mask]  # extract bin widths for selected wavelengths
    
    sm_mask = s_gs >= smin
    be_s = 0.574 * Ls * Qpr_s(s_gs[sm_mask]) / (Ms * rho * s_gs[sm_mask])
    be_mask = be_s > 0
    
    # Use provided mass if available, otherwise compute from dfrac
    if mass_earth_masses is not None:
        DiscMass = mass_earth_masses * Me * 10**3  # Convert to grams
    else:
        DiscMass = dfrac * Me * 10**3
    
    flux_b = np.zeros(len(wr))
    flux_b_regime = np.zeros(len(wr_regime))
    flux_r_regime = np.zeros(len(rbins_bm))  # Flux as function of radius in the regime
    dM_radial_b = 0
    
    grainsizes = []
    A_sm = []
    Ns_all = []
    s_all = []
    grain_flux_s = {}
    contributing_sizes = []  # Track which grain sizes actually emit in this regime
    
    dMs = (s_gs[sm_mask] * 1e-4) ** (-q) * rho * (4/3) * pi * (s_gs[sm_mask] * 1e-4) ** 3
    Msum = np.sum(dMs)
    dNc = DiscMass / Msum
    
    for s_idx, s in enumerate(s_gs[sm_mask]):
        if FP == 'Grav':
            dNb = f_gauss(rbins_bm)
        else:
            dNb = f_sd(s, rbins_bm)
            dNb = dNb.flatten()
        
        dNb_sum = np.sum(dNb)
        if dNb_sum <= 0:
            continue
        
        dNb = (dNb / dNb_sum) * dNc * (s * 1e-4) ** (1 - q)
        
        dM_radial_b = dM_radial_b + np.sum(dNb * rho * (4/3) * pi * (s * 1e-4) ** 3)
        
        # FIXED: Use FULL radial grid (rbins_bm), don't trim gloc
        # This ensures all radii are represented, with zeros where dNb=0
        # This way, flux from different grain sizes can properly sum at each radius
        gloc = rbins_bm  #radial locations (keep full grid)
        dNbr = dNb  # use full dNb array (includes zeros where no grains)
        
        GTg = Tg_sr(s, gloc).flatten()
        BBfns = f_BBgT(GTg, wr)
        mBBfns = np.multiply(BBfns, Qabs_sw(s, wr))
        Flam_all = np.multiply(mBBfns, dNbr[::-1] * 2*pi*gloc[::-1])
        
        Flam_sum = np.sum(Flam_all, axis=1)
        Flam = pi * Flam_sum * (s * 1e-6) ** 2  #pi factor for grain cross-sectional area per Muller+2011
        Fnu = 10 ** 26 * Flam * ((wr * 1e-6) ** 2) / c
        
        flux_b = flux_b + Fnu
        
        # Extract flux in the specified regime - WEIGHTED by bin width for proper integration
        Fnu_regime_weighted = Fnu[regime_mask] * dwr_regime  # apply bin width weighting
        flux_b_regime = flux_b_regime + Fnu_regime_weighted
        grain_flux_s[s] = Fnu_regime_weighted
        
        # Only record grain size if it has significant flux in regime
        if np.sum(Fnu_regime_weighted) > 0:
            contributing_sizes.append(s)
            # DIAGNOSTIC: Show grain size contributions
            n_nonzero_dNb = np.sum(dNb > 0)
            dNb_max = np.max(dNb) if np.any(dNb > 0) else 0
            dNb_min = np.min(dNb[dNb > 0]) if np.any(dNb > 0) else 0
            flux_total = np.sum(Fnu_regime_weighted)
            print(f"    s={s:10.2e} μm: flux={flux_total:12.4e} Jy, nonzero_dNb={n_nonzero_dNb:4d}, dNb_range=[{dNb_min:.2e}, {dNb_max:.2e}]")
        
        # Calculate flux per radius in the regime using the SAME wavelength-by-wavelength
        # conversion as DustyMM, BUT weighted by wavelength bin width for proper integration.
        # This ensures correct flux when integrating over a wavelength range.
        Flam_all_fnu = 10 ** 26 * (pi * Flam_all * (s * 1e-6) ** 2) * (((wr * 1e-6) ** 2)[:, None]) / c
        
        # Apply bin width weighting to properly integrate over wavelength
        # Shape of Flam_all_fnu: (len(wr), len(gloc))
        # We need to weight the wavelength dimension (axis 0) by dwr_full
        Flam_all_fnu_weighted = Flam_all_fnu * dwr_full[:, None]  # broadcast bin widths to all radii
        
        # Now sum only the wavelengths in the regime
        Fnu_per_radius_regime = np.sum(Flam_all_fnu_weighted[regime_mask, :], axis=0)
        
        # IMPORTANT: Flam_all was created with reversed radii (gloc[::-1]), so we need to reverse Fnu_per_radius_regime
        # to match the forward iteration through gloc
        Fnu_per_radius_regime_correct = Fnu_per_radius_regime[::-1]
        
        # Map back to rbins_bm
        for r_idx, r_val in enumerate(gloc):
            bin_idx = np.argmin(np.abs(rbins_bm - r_val))
            flux_r_regime[bin_idx] += Fnu_per_radius_regime_correct[r_idx]
        
        Ns = np.sum(dNb)
        Qext_sw = Qabs_sw(s, wr) + Qsca_sw(s, wr)
        Alam_Ns = Qsca_sw(s, wr) / Qext_sw
        Fnu_scaled = Fnu / np.max(Fnu)
        A_scmean = np.sum(np.multiply(Alam_Ns.flatten(), Fnu)) / np.sum(Fnu)
        
        A_sm.append(A_scmean)
        Ns_all.append(Ns)
        s_all.append(s)
    
    # DIAGNOSTIC: Summary of grain size contributions
    if len(contributing_sizes) > 0:
        print(f"  ✓ {len(contributing_sizes)} grain sizes contribute to regime flux")
        print(f"    Range: {min(contributing_sizes):.2e} - {max(contributing_sizes):.2e} μm")
    else:
        print(f"  ✗ WARNING: No grain sizes found with flux in this regime!")
    
    flux_b = flux_b / ((dpc * pc) ** 2)
    flux_b_regime = flux_b_regime / ((dpc * pc) ** 2)
    flux_r_regime = flux_r_regime / ((dpc * pc) ** 2)
    
    # Normalize flux_r_regime to flux density per AU radial width for direct comparison with observations
    # This makes it comparable to observation's prof_jy_per_au (Jy/AU)
    hd_bs_au = 1.0  # radial bin width in AU (same as hd_bs definition)
    flux_r_regime_per_au = flux_r_regime / hd_bs_au
    
    # Add stellar PSF contribution if requested
    # This accounts for the stellar photosphere included in the MIRI observation
    if include_stellar and stellar_flux_jy is not None and wavelength_um is not None:
        stellar_profile = stellar_psf_radial_profile(
            rbins_bm,
            stellar_flux_jy,
            wavelength_um,
            distance_pc=dpc,
        )
        flux_r_regime_per_au = flux_r_regime_per_au + stellar_profile
    
    MPerb = round((dM_radial_b / DiscMass) * 100, 3)
    SED_total = np.add(flux_b, flux_nu)
    
    return SED_total, flux_b, MPerb, A_sm, Ns_all, s_all, flux_b_regime, wr_regime, grain_flux_s, flux_r_regime_per_au, contributing_sizes



##-----------------------------------##




#-----------------------------------------------------------------#
##Function:
#Produces a grain temperature profile (s,r)
#Produce radiation pressure effiencienes from Mie Theory: Qpr (s) | Qsca(s,wavelength) | Qabs(s,wavelength)

def radpressure(Ls,Ms,Rs,Ts,rho,composition):
    #Inputs:
    #Ls: Stellar luminosity (float) [Solar Luminosity units] i.e. Bolemetric Luminosity values
    #Ms: Stellar mass (float) [Solar mass unit]
    #Ts: Stellar photospheric temperature (float) [Kelvin]
    #rho: grain density (float) [g/cm^3]
    #composition: grain composition (string) e.g. silicate_d03, dirty_ice [user defined]

    #set grain size regime
    n_gs = 100
    srgs = np.geomspace(0.01,10000,n_gs) #Set sizes

    #set wavelength regime
    wrange = np.geomspace(0.01,3000,101)    #wavelength range used for this calculation | note this is different from the user defined for determining overall SED
#    wrange = np.geomspace(0.01,7000,101)

    #flux for radiation pressure co-efficients
    f_10spek = fun_spek(np.log10(wrange))
    flux_sa = 10**(f_10spek)
    BB_star = Blam(Ts,wrange*10**-6)
    BStar = np.max(BB_star)*(flux_sa/np.max(flux_sa))
    
    
    #Grain temperatures from Stellar Spectrum + Optical Contants gt(s,r) = grain temp
    ##Grain Temperature range##
    #Check if temperature grid profile exists
    Tg_file = 'df_Tg_'+composition+'_Ts'+str(Ts)+'_ns_'+str(n_gs)+'_master.csv'
    ##Check for 'Optical' efficiency terms##
    Qpr_file = 'df_Qpr_'+composition+'_Ts_'+str(Ts)+'_rho'+str(rho)+'_ns_'+str(n_gs)+'_master.csv'
    Qabs_file = 'df_Qabs_'+composition+'_Ts_'+str(Ts)+'_rho'+str(rho)+'_ns_'+str(n_gs)+'_master.csv'
    Qsca_file = 'df_Qsca_'+composition+'_Ts_'+str(Ts)+'_rho'+str(rho)+'_ns_'+str(n_gs)+'_master.csv'

   
    if path.exists(Tg_file) == True and path.exists(Qpr_file) == True and path.exists(Qabs_file) == True and path.exists(Qsca_file) == True:
        #Read in file
        print(f'All temperature and optical constants files were discovered.')
        df_Tg = pd.read_csv(Tg_file)
        df_Qpr = pd.read_csv(Qpr_file)
        df_Qabs = pd.read_csv(Qabs_file)
        df_Qsca = pd.read_csv(Qsca_file)
            
    else:
        #Note: Blackbody (Luminosity values) should be a function WAVELENGTH (not frequency
        print(f'One or more of the following files: {Tg_file},{Qpr_file},{Qabs_file},{Qsca_file} were not found.  Creating the temperature profile and optical constant (Qpr,Qsca, and Qabs) efficiencies. This may take several minutes...')
        gtr = np.geomspace(2.5,1500,101) #initial temperature range
        fact = 0.5*Rs*R_s/au #Rs is in solar units | constant to help determine grain temperature
        nv = fn(wrange) #n optical constant as a function of the wavelength space
        kv = fk(wrange) #k optical constant as a function of the wavelength space

        #Temperature profile
        df_Tg = pd.DataFrame({'R': rbins_bm}) #temperature of the grains of size (s) for q to each bin: (Tg)

        #Qabs + Qsca profiles
        df_Qabs = pd.DataFrame({'Wavelength (um)': wrange}) #Dataframe for Qabs values
        df_Qsca = pd.DataFrame({'Wavelength (um)': wrange}) #Dataframe for Qsca values
        df_Qpr = pd.DataFrame(columns=['A'], index=range(1)) #Dataframe for Qpr values - summed over stellar spectrum
        

        for s in srgs:
            s_colname = str(round(s,4))
            #finding component for grain temperature (to determine later)
            x = 2*pi*s/wrange
            qext, qsca, qback, g = mpy.mie(nv-1.0j*kv,x)
            qabs = (qext - qsca)  #extinction - scattering coefficient
            qpr = qabs + qsca*(1-g)  #pressure coeficienct
            star = trapz(BStar*qabs,wrange)
#            print(f'star: {star}')
#            print(zed)
            
            #Fill dataframes
            df_Qpr[s_colname] = trapz(qpr*BStar,wrange)/trapz(BStar,wrange)
            df_Qabs[s_colname] = qabs
            df_Qsca[s_colname] = qsca

           
            #iterate through possible grain temperatures
            r_val = []
            for gt in gtr:
                BBFluxg = Blam(gt,wrange*10**-6) #blackbody temperature of grain
                dust = trapz(BBFluxg*qabs,wrange) #area underneath BB curve for grain
#                print(f'dust: {dust}')
                
                rgt = fact*np.sqrt(star/dust) #radial distance of grain [au]
                
                #print(f'temp: {gt}, distance: {rgt}')
                
                
                #print(dust)
                r_val.append(rgt) #append radial distance of grain at temperature
            
            #print(zed)

            frgt = interpolate.interp1d(r_val,gtr,kind = 'linear',fill_value='extrapolate')  #interpolate radial distance with grain temp
            df_Tg[s_colname] = frgt(rbins_bm) #Temperature profile as a function of radial distance for grain size

        #Save Temperature profile to csv
        df_Tg.to_csv(Tg_file,index=False)
        print(f'Temperature grid space created and saved as {Tg_file}')
        #Save Qpr file to csv
        df_Qpr.to_csv(Qpr_file,index=False)
        #Save Qsca + Qabs file to csv
        df_Qabs.to_csv(Qabs_file,index=False)
        df_Qsca.to_csv(Qsca_file,index=False)


    #Print results
    #Print Temperatures
    print(f'Temperature Grid space:')
    print(df_Tg)
    #Print Optical Efficiency values
    print(f'Absorption Coefficient (Qabs) values:')
    print(df_Qabs)
    print(f'Scattering Coefficent (Qsca) values:')
    print(df_Qsca)
    print(f'Pressure Coefficent (Qpr) values:')
    print(df_Qpr)
    
    #Interpolate 2D grid space for grain size regime and radial distance values
    f_Tg = interpolate.interp2d(srgs,rbins_bm,df_Tg.iloc[:,1:],kind='linear',bounds_error=False, fill_value=None)  #f_Tg{s,r) s: grain size / r: radial distance

    #2D Grid for Qabs
    f_Qabs = interpolate.interp2d(srgs,wrange,df_Qabs.iloc[:,1:].to_numpy(), kind = 'linear')
    #2D Grid for Qsca
    f_Qsca = interpolate.interp2d(srgs,wrange,df_Qsca.iloc[:,1:].to_numpy(), kind = 'linear')
    #1D grid for Qsca
    f_Qpr = interpolate.interp1d(srgs,df_Qpr.iloc[0,1:].to_numpy(), kind = 'linear')

    
    
    ##Determine blow out size(s)
    
    beta = []
    for s in srgs:
        s_colname = str(round(s,4))
        Qpr = df_Qpr[s_colname][0]
        beta.append(0.574*Ls*Qpr/(Ms*rho*s))

    #new s_range
    s_range = np.geomspace(0.01,3000,3000)
    b_fn = interpolate.interp1d(srgs,beta,kind = 'linear',fill_value='extrapolate')
    b_interp = b_fn(s_range)
    
    blowlim = 0.5*np.ones(len(s_range))
    idx = np.argwhere(np.diff(np.sign(blowlim - b_interp))).flatten()
    sblow = []
    for i in idx:
        sblow.append(s_range[i])
    
    #Outputs
    #f_Tg: function of grain temperature space (s,r) s: grain size [micron], radial distance [au]
    #f_Qpr: function of presssure efficiency (s)
    #f_Qabs: function of absorption coeficient (s,wavelength)
    #f_Qsca: function of scatter efficiency (s,wavelength)
    #sblow: blowout size(s) [micron]
    #beta: beta values as a fucntion of grain size
    
    return [f_Tg,f_Qpr, f_Qabs, f_Qsca, sblow,beta]

#-----------------------------------------------------------------#
def Ms_Ls(L):
    """
    Estimate the mass of a main-sequence star from its luminosity (in L_sun).
    Covers L ~ 0.07 to ~60 L_sun using piecewise mass-luminosity relation.
    
    Returns:
        Mass in solar masses (M_sun)
    """
    if L <= 0:
        raise ValueError("Luminosity must be positive.")

    if L < 0.43:
        M = (L / 0.23) ** (1 / 2.3)  # M-dwarfs Reid & Hawley (2005), Benedict+2016
    elif L < 2.0:
        M = L ** (1 / 4.0)  # Sun-like stars Duric2003
    elif L < 20.0:
        M = L ** (1 / 3.5)  # F–A–B stars, Cox2000, Carrol+Ostlie2017
    else:
        M = L ** (1 / 2.0)  # High-mass stars (radiation pressure dominates) Maeder2009, Hansen+2004, Torres+2010

    return M
#-----------------------------------------------------------------#

#-----------------------------------------------------------------#
##Function:Chi Squared Test ##
##Input: discreet values + uncertainty, function to fit
def Chi2(phot_wav,phot_flux,phot_unc,func_wav,func_flux):
    func_wf = interpolate.interp1d(func_wav,func_flux)
    flam = func_wf(phot_wav)
    #print(flam)
    c2 = 0
    for i in range(len(phot_wav)):
        c2 = c2 + (((phot_flux[i]-flam[i]))/phot_unc[i])**2

    return [c2]


def prob_grain_rp_prc_time_evolved_3d(be_values, rpi, sgs, timesteps):
    """
    Time-evolved grain orbital probability distribution without collisional destruction.
    Returns 3D array: (radial_bins, beta_values, time_steps)
    
    Tracks the orbital evolution of grains starting at birth ring rpi, 
    showing their radial distribution at each timestep.
    """
    
    # Initialize result array: (radial_bins, beta_values, time_steps)
    g_prob_all = np.zeros((len(rbins_bm), len(be_values), timesteps))

    t_eval = np.linspace(0, Age, timesteps)
    
    # CRITICAL FIX: Set birth distribution at t=0 (before evolution begins)
    # Grain distributions start naturally from orbital evolution
    # P-R drag and radiation pressure cause rapid drift from birth radius
    # No artificial birth distribution - let physics handle spatial evolution
    
    for i, be in enumerate(be_values):
        

        if be < 0.5:  # Bound grain
            
            # --- Initial orbital parameters ---
            e = be / (1 - be)
            ai = rpi / (1 - e)
            C = ai * e**(-4/5) * (1 - e**2)
            A_val = -5.0 * be * mu / (2.0 * cs * C**2)
            
            # --- Solve ODE for eccentricity evolution ---
            def dedt_local(t, e):
                if e <= 0:
                    return 0.0
                return A_val * (1.0 - e**2)**1.5 / (e**(0.6))
            
            
            sol = solve_ivp(dedt_local, (0, Age), [e], t_eval=t_eval, 
                          method='RK45', rtol=1e-8, atol=1e-10)
            
            t = sol.t
            e_t = sol.y[0]
            e_t[e_t < 0] = 0
            
            # NOTE: NOT setting birth_dist at t=0 anymore
            # Let orbital evolution naturally determine distribution
            
            # --- Iterate through timesteps ---
            for t_idx in range(len(t)):
                
                ecc = e_t[t_idx]
                time_val = t[t_idx]



                if ecc <= 0:
                    break  # Grain hit star
                
                # Current orbital parameters
                a_curr = C / (ecc**(-4/5) * (1 - ecc**2))
                rp_curr = C / (ecc**(-4/5) * (1 + ecc))
                ra_curr = 2 * a_curr - rp_curr
                P_curr = a_curr**(3/2) * Ms**(-0.5)
                b_curr = a_curr * np.sqrt(1 - ecc**2)
                
                # Construct orbital radial distribution
                if ra_curr - rp_curr > 1 and rp_curr > 1:
                    
            
                    # rmask = (rbins_bm >= rp_curr) & (rbins_bm <= ra_curr) #Mask for bins within current orbit

                    # g_prob_bert = rbins_bm[rmask]/((rbins_bm[rmask] - rp_curr)*(ra_curr - rbins_bm[rmask])) #redistribution of grain of size (s) as a function of radial location (r) at this time step,shape of distribution taken from Eq. 9 of Rafikov 2023


                    # if g_prob_bert[0] == np.inf:
                    #     g_prob_bert[0] = g_prob_bert[1]*1.5

                    # g_prob_all[rmask,i,t_idx] = g_prob_bert / np.sum(g_prob_bert) #normalise distribution at this timestep


                    ### OLD CODE ###
                    if ra_curr > hd_max:
                        rat = hd_max
                        out_o = []
                    else:
                        idx_ra = np.abs(rbins_bins - ra_curr).argmin()
                        rat = rbins_bins[idx_ra]
                        out_o = np.zeros(np.int64(hd_max - rat))
                    
                    #Set minimum distance of grain
                    idx_rp = np.abs(rbins_bins - rp_curr).argmin()
                    rpt = rbins_bins[idx_rp]
                    
                 

                    #set radial values
                    r_steps = np.int64((rat - rpt) / hd_bs + 1)
                    rad = np.linspace(rpt, rat, r_steps)

                    
                    #Determine angle values, deltaThetea = Theta_n - Theta_n-1
                    thi = (a_curr * (1 - ecc ** 2) / rad - 1) / ecc
                    thi = np.clip(thi,-1,1)  #clip values to be within -1 and 1 for doing the arrcos function
                    th1 = np.arccos(thi[:-1])
                    th2 = np.arccos(thi[1:])
                    
                    dth = (th2 - th1)
                    dt_i = np.multiply(dth, P_curr * rad[:-1] ** 2 / (a_curr * b_curr * 2 * pi))
                    
                    dt_i /= np.sum(dt_i)  #normalise probability of finding the grain at specific location
                
                    
                    #set up radial bins for grain size from minimum and maximum radial range to for time domain
                    inn_o = np.zeros(np.int64(rpt))  #fill up to but NOT including the pericentre value with zeros
                    
                    
                    #final radial distribution of grain at
                    g_time_rt = np.concatenate((inn_o, dt_i, out_o), axis=None)
                    # Smooth radially to reduce patchiness from discrete ODE time sampling
                    g_time_rt = gaussian_filter1d(g_time_rt.astype(float), sigma=3.0)
                    g_time_rt = np.clip(g_time_rt, 0, None)
                    if np.sum(g_time_rt) > 0:
                        g_time_rt /= np.sum(g_time_rt)
                    g_prob_all[:, i, t_idx] = g_time_rt

                elif ra_curr - rp_curr <= 1 and rp_curr > 1: #Grain's orbit has circularised or is very narrow, set to delta function at pericentre
                    g_time_rt = np.zeros(hd_max) #Set to zero everywhere
                    idx_rp = np.abs(rbins_bins - rp_curr).argmin() #    
                    g_time_rt[idx_rp] = 1.0 #Set to delta function at pericentre if orbit is too narrow to resolve (i.e. ra - rp <= 1 AU)
                    # Smooth the narrow-orbit delta spike to avoid single-bin patchiness
                    g_time_rt = gaussian_filter1d(g_time_rt, sigma=2.0)
                    if np.sum(g_time_rt) > 0:
                        g_time_rt /= np.sum(g_time_rt)
                    g_prob_all[:, i, t_idx] = g_time_rt #Set to delta function at pericentre if orbit is too narrow to resolve (i.e. ra - rp <= 1 AU)


                    # if rp_curr < 1:
                    #     rpt = 1
                    #     in_o = []
                    # else:
                    #     idx_rp = np.abs(rbins_bins - rp_curr).argmin()
                    #     rpt = rbins_bins[idx_rp]
                    #     in_o = np.zeros(np.int64(rpt - 1))
                    
                    # # Orbital distribution
                    # g_time_rt_current = np.zeros(hd_max)
                    # for r_idx, r_val in enumerate(rbins_bm):
                    #     if rpt <= r_val <= rat:
                    #         g_time_rt_current[r_idx] = 1.0 / (r_val * np.sqrt(1 - ((r_val - a_curr)/ (ra_curr - a_curr))**2))
                    
                    # if np.sum(g_time_rt_current) > 0:
                    #     g_time_rt_current /= np.sum(g_time_rt_current)
                    
                    # # Store distribution at this timestep
                    # g_prob_all[:, i, t_idx] = g_time_rt_current
                    
                # else:
                #     # If no valid orbit, set to zero or previous
                #     g_prob_all[:, i, t_idx] = g_prob_all[:, i, max(0, t_idx-1)] if t_idx > 0 else np.zeros(len(rbins_bm))
        
        else:  # Blow-out grains (be >= 0.5)
            
            Vk = np.sqrt(mu / rpi)
            ro = max(1, math.floor(rpi))
            nsteps = np.int64((hd_max - ro) / hd_bs + 1)
            rvalues = np.linspace(ro, hd_max, nsteps)
            rvalz = np.zeros(max(0, ro - 1))
            
            if f_gauss(rpi) > 0.001:
                Vsr = Vk * np.sqrt(np.maximum(2 * (be - 0.5) + 2 * (1 - be) * rpi / np.maximum(rvalues, 1e-10), 1e-10))
                nsr = 1.0 / (rvalues**2 * np.maximum(Vsr, 1e-10))
                if np.sum(nsr) > 0:
                    nsr /= np.sum(nsr)
                nr = np.concatenate((rvalz, nsr), axis=None)
            else:
                nr = np.zeros(hd_max)
            
            r_age = np.sqrt(mu * (2 * be - 1) / rpi) * Age #if be > 0.5 else hd_max

            # g_prob_all[i, :len(nr),:] = nr*(hd_max/r_age)

            if r_age > 0:
                # For blow-out grains: NOT setting birth distribution at t=0 anymore
                # Let time-dependent spreading naturally handle distribution
                for t_idx in range(timesteps):
                    time_factor = t_idx / (timesteps - 1) if timesteps > 1 else 1.0
                    scaled_nr = nr * (hd_max / r_age) * (1.0 + 0.1 * time_factor)  # Gradual spreading
                    g_prob_all[:len(nr), i, t_idx] = np.minimum(scaled_nr, 1.0)  # Clip to avoid overflow
            else:
                g_prob_all[:, i, :] = np.zeros((len(rbins_bm), timesteps))
                # NOTE: NOT setting birth_dist anymore


    # NOTE: Do NOT reverse - the indexing represents evolution timesteps, not age cohorts
    # g_prob_all[:,:,t_idx] = grains at evolution timestep t_idx
    # t_idx=0 means just born (at belt), t_idx=99 means oldest (far drifted)
    # The age weighting in compute_time_evolved_disc_from_3d maps timesteps to age cohorts
    
    return g_prob_all


def compute_time_evolved_disc_from_3d(be_values, pd_grt, sgs, m_o, q, timesteps, use_collisions=None):
    """
    Compute time-evolved debris disc distribution using pre-computed 3D orbital evolution.

    Algorithm:
    - At t=0: m_o injected, spreads over pd_grt[:,:,:] (all timesteps slices)
    - At t=1: m_o injected, spreads over pd_grt[:,:,:-1] (timesteps-1 slices)
    - ...
    - At t=N-1: m_o injected, spreads over pd_grt[:,:,0] (1 slice only)
    - Total injected mass = N × m_o (before collisions)
    - Each slice sums to 1 over radial axis (normalised probability distribution)
    - Each cohort contributes exactly m_o, spread evenly over its slices via slice_w = 1/base_w
    - Collision hazard computed from unweighted instantaneous OD (no slice weighting)
    - Final OD uses slice_w to correctly apportion m_o across each cohort's slices

    Parameters:
    -----------
    be_values : array
        Beta values for each grain size (< 0.5 = bound)
    pd_grt : array, shape (r, s, a)
        Pre-computed orbital distributions. pd_grt[:, s, a] is the normalised
        radial probability distribution for grain size s at age a.
        Each slice sums to 1 over the radial axis.
    sgs : array
        Grain sizes in microns
    m_o : float
        Mass injected per timestep in Earth masses
    q : float
        Grain size power law index
    timesteps : int
        Number of timesteps (= number of injection events = number of age slices)
    use_collisions : bool or None
        If None, uses global USE_COLLISIONS flag.
        If True, includes collisional attenuation via fixed-point iteration.
        If False, skips collision calculation.
    """

    if use_collisions is None:
        use_collisions = USE_COLLISIONS

    # Bound-grain mask
    be_bound = np.asarray(be_values) < 0.5

    # Size-dependent quantities
    # NsCSs[s] = total number of grains × cross-sectional area for one injection of m_o
    dMs   = (sgs * 1e-4)**-q * rho * (4/3) * pi * (sgs * 1e-4)**3
    dNc   = (m_o * Me * 1e3) / np.sum(dMs)
    Ns    = dNc * (sgs * 1e-4)**-q
    CSs   = (sgs * 1e-6)**2
    NsCSs = Ns * CSs

    # Radial annulus area (used to convert cross-section to optical depth)
    rdiff = (au * (rbins_bm + hd_bs / 2))**2 - (au * (rbins_bm - hd_bs / 2))**2

    # Orbital timescales
    dt      = Age / timesteps
    P_approx = rbins_bm**(3/2) * Ms**(-0.5)          # Keplerian period (bound grains)
    P_cross  = 2 * pi * np.sqrt(rbins_bm**3 / mu)     # Crossing time (unbound grains)

    # Age weighting for continuous injection:
    # Each timestep injects m_o. In steady state, each age cohort (0 to N-1) has m_o mass.
    # pd_grt[:,:,a] = spatial distribution of grains at evolution timestep a
    # a=0: just born (at parent belt), a=N-1: oldest (drifted far)
    # Total mass = N × m_o
    
    # Initial OD estimate: each age contributes m_o equally
    OD_sr = np.einsum('rsa,s->rs', pd_grt, NsCSs) / rdiff[:, None]
    OD_r  = np.sum(OD_sr, axis=1)

    # Default survival: all grains survive (overwritten if use_collisions=True)
    surv_sa = np.ones((len(sgs), timesteps))

    if use_collisions:
        # FIXED-POINT ITERATION:
        # Uses UNWEIGHTED OD during iteration to get the instantaneous grain density
        # (avoids artificial inflation that would arise from applying slice_w here).
        # slice_w is applied only in the final accumulation step below.
        max_iterations       = 10
        convergence_threshold = 1e-6
        OD_r_prev = OD_r.copy()

        for iteration in range(max_iterations):

            # Collision rate for each radial bin and grain size
            inv_t_eff = np.zeros((len(rbins_bm), len(sgs)))
            if np.any(be_bound):
                inv_t_eff[:, be_bound]  = (4 * pi * OD_r[:, None]) / P_approx[:, None]
            if np.any(~be_bound):
                inv_t_eff[:, ~be_bound] = (4 * pi * OD_r[:, None]) / P_cross[:, None]

            # Hazard rate per timestep: h_sa[s, a] = collision hazard for size s at age a
            # h_sa = np.log(2) * dt * np.einsum('rsa,rs->sa', pd_grt, inv_t_eff)
            h_sa = dt * np.einsum('rsa,rs->sa', pd_grt, inv_t_eff)
            h_sa = np.clip(h_sa, 0, None)

            # Cumulative hazard: cohort of age a has experienced hazard from timestep 0 to a
            Hcum_sa = np.cumsum(h_sa, axis=1)
            surv_sa = np.exp(-Hcum_sa)

            # OD for next iteration
            OD_sr = np.einsum('rsa,sa,s->rs', pd_grt, surv_sa, NsCSs) / rdiff[:, None]
            OD_r  = np.sum(OD_sr, axis=1)

            relative_change = np.max(np.abs(OD_r - OD_r_prev) / (OD_r_prev + 1e-30))
            if relative_change < convergence_threshold:
                break
            OD_r_prev = OD_r.copy()

    # Final OD: each age cohort contributes m_o × survival
    # surv_sa = ones (no collisions) or converged survival probabilities
    # Total mass without collisions = N × m_o  ✓
    OD_sr_final = np.einsum('rsa,sa,s->rs', pd_grt, surv_sa, NsCSs) / rdiff[:, None]
    # Smooth and clip
    for s_idx in range(OD_sr_final.shape[1]):
        col = OD_sr_final[:, s_idx]
        if np.any(col > 0):
            OD_sr_final[:, s_idx] = gaussian_filter1d(col, sigma=3.0)
    OD_sr_final = np.clip(OD_sr_final, 0, None)

    # Derived quantities
    CS_sr   = OD_sr_final * rdiff[:, None]                                    # Cross-section per size per bin
    CS_s    = CS_sr / CSs                                                     # Number of grains per size per bin
    n_sr    = np.sum(CS_sr, axis=0) / CSs                                     # Grains per size, integrated over radius
    m_final = np.sum(n_sr * rho * (4/3) * pi * (sgs * 1e-4)**3 / (Me * 1e3)) # Final mass (Earth masses)

    OD_r_final = np.sum(OD_sr_final, axis=1)

    return OD_sr_final, OD_r_final, CS_s, n_sr, m_final

#---------------#
##emcee functions###
def unpack_theta(theta, var_set):
    """Unpack theta values based on the selected variable set."""
    if var_set == 'sm_dfrac_q_logf':
        sm, dfrac, q, log_f = theta
    elif var_set == 'dfrac_q_logf':
        sm = 0.01  # Fixed minimum grain size
        dfrac, q, log_f = theta
    else:
        raise ValueError(f"Unknown variable set: {var_set}")
    return sm, dfrac, q, log_f

##Inlike() function for emcee
#def lnlike(phot_wav,phot_flux,phot_unc,func_wav,func_flux):
def lnlike(theta,phot_wav,phot_flux,phot_unc):
    sm, dfrac, q, log_f = unpack_theta(theta, EMCEE_VAR_SET)

    try:
        # Build active grain size mask: apply proposed smin cutoff on top of positive-beta mask
        smin_mask = s_gs >= sm
        active_mask = be_mask & smin_mask

        _ , _ , CS_s, _ , m_f = compute_time_evolved_disc_from_3d(
            be_s[active_mask],
            prob_densities_time[:, active_mask, :],
            s_gs[active_mask],
            10**dfrac, q, timesteps, use_collisions=USE_COLLISIONS
        )
        # OD_sr, OD_r, n_sr, m_f = compute_time_evolved_disc_from_3d(be_s[be_mask], prob_densities_time, s_gs, 10**dfrac, q, timesteps) #Use full size distribution without smin cutoff for likelihood evaluation, as the cutoff is effectively applied through the mass scaling and collisional grooming in the disc model itself.

        # Build spatial distribution interpolator for DustyMM.
        # DustyMM expects a radial occupancy/number-like profile per size, while OD_sr carries
        # an extra 1/area annulus factor. Remove that by multiplying by annulus area term.
        # Rp_disc_like = OD_sr * rdiff[:, None]
        f_sd = interpolate.interp2d(s_gs[active_mask], rbins_bm, CS_s, kind='linear') #Use cross-section distribution for interpolation, as DustyMM expects a number-like profile and CS_s is proportional to number of grains per size per bin. This also avoids issues with the annulus area factor in OD_sr.
        # f_sd = interpolate.interp2d(s_gs, rbins_bm, Rp_disc_like, kind='linear')

        # func_flux, _, _,_,_,_ = DustyMM(0.01,smax_r,m_f,q,rm,rw,rin,rout,f_sd,n_sr_input=n_sr,s_sr_input=s_gs)  #single belt only
        func_flux, _, _,_,_,_ = DustyMM(sm,m_f,q,rm,rw,rin,rout,f_sd) #,n_sr_input=n_sr,s_sr_input=s_gs[active_mask])  #single belt only

        #func_flux, _, _,_,_,_ = DustyMM(sm,smax_r,m_f,q,rm,rw,rin,rout,f_sd)  #single belt only

        func_wf = interpolate.interp1d(wr,func_flux)
        flam = func_wf(phot_wav)  #model data

        sigma2 = phot_unc**2 + flam**2 * np.exp(2 * log_f) #Total variance: observational uncertainty + model uncertainty (scaled by log_f)
        return -0.5 * np.sum((phot_flux - flam) ** 2 / sigma2 + np.log(sigma2)) #Maximum likelihood estimation

    except (ValueError, Exception) as e:
        print(f"Warning: lnlike failed with {type(e).__name__}: {e}")
        return -np.inf

def lnprior(theta):
    sm, dfrac, q, log_f = unpack_theta(theta, EMCEE_VAR_SET)
    
    # Different bounds depending on whether sm is being fitted
    if EMCEE_VAR_SET == 'sm_dfrac_q_logf':
        # When sm is a free parameter, check its bounds
        sm_check = 0.01 < sm < 20
    else:  # 'dfrac_q_logf'
        # When sm is fixed, don't check it (it's always 0.01)
        sm_check = True
    
    if sm_check and -5 < dfrac < -2 and 3.0 < q < 5.0 and -10.0 < log_f < 1.0:
        return 0.0
    else:
        return -np.inf

def lnprob(theta, wav, flx, unc):
    lp = lnprior(theta)
    if not np.isfinite(lp):
        return -np.inf
    try:
        return lp + lnlike(theta, wav, flx, unc)
    except (ValueError, Exception):
        return -np.inf

#-----------------------------------------------------------------#
## Wavelength Space##
wr = np.geomspace(0.1,3000,3000) # Wavelength space in microns  #Note: photometry goes up to ~6700 microns
#wr1 = np.geomspace(0.1,3000,3000) # Wavelength space in microns
#WRange = [1,10,100,1000] #Add specific wavelengths of interest???
#wr2 = np.array(WRange)
#wr3 = np.append(wr1,wr2)
#wr = np.sort(wr3)

#-----------------------------------------------------------------#
## Host Star Properties
object = 'HD216956'

#get current directory
direc = os.getcwd()

#Make directory
obj_dir = direc + '/' + object
#obj_dir = os.path.join(direc,object)
os.makedirs(obj_dir, exist_ok = True)


#Import photometric values
phot_colnames = ['obs_wavelength', 'obs_flux', 'obs_fluxerr']
photometry = ascii.read(object+'_photometry.txt', header_start = None, names = phot_colnames)
lam = photometry['obs_wavelength'].data
flx = photometry['obs_flux'].data
unc = photometry['obs_fluxerr'].data

###Host Star properties in Solar units##
#Read in available stellar and disc parameters
with open(object+'_stellar_disc_params.txt', 'r') as f:
    line = f.readline()

# Split and convert to floats
values = [float(val) for val in line.strip().split()]

# Unpack the values: #distance to star system [pc] #Luminosity of Star [Solar Luminosity] #star temperature [K]
#N Note: rm/rwidth values will be used to determine disc properties (see later in code)
dpc, Ls, Ts, rm, rwidth = values

## Additional data values not provided in 'json' file##
#Ms = Ms_Ls(Ls)    #Mass of Star [Solar Masses] | the mass-luminosity relationshiop given star type see def Ms_Ls
print(Ms_Ls(Ls))
Ms = 1.92
Rs = 1.89      #Radius of Star [Solar Radius]  > Reference: 2025Matra+

mu = 4*pi**2*Ms      #Standard graviational parameter of the Star: [au]^3/[yr]^2
Age = 440e6      #Age of System [years] > References: Chen+201s4 (presented in table in Matra+2025)
# Age = 10e5

##Star Flux values: Blackbody + Spectrum (if available)
##Blackbody Stellar spectrum (default)
bb = BBody(temperature=Ts*u.K)
d = dpc*pc   #distance to Star [m]
Rad = Rs*R_s   #Star Radius: Sun [m]
As = pi*(Rad/d)**2 #Amplitude of Star's blackbody planck fn (i.e. for this case: cross-section of Sun) and convert to Jansky (as BBody units are given in: erg / (cm2 Hz s sr))
flux_s = As*Blam(Ts,wr*1e-6)*10**26*((wr*1e-6)**2)/(c)

##Stellar Spectrum##
#Import Model Atmosphere (photosphere) values
#Note: we need bolemetric luminosity values for mie theory to produce Q_abs, Q_sca
#Note: we need Jansky values for emcee analysis and final output
photosphere_colnames = ['photosphere_wavelength', 'photoshere_flux']  #Define column names for import
photosphere = ascii.read(object+'_photosphere.txt', header_start = None, names = photosphere_colnames) #read in photosphere values
wave_star = photosphere['photosphere_wavelength'].data #grab wavelengths
fspek = photosphere['photoshere_flux'].data #grab fluxes in Janskys
fspek_bl = fspek * ( c / (wave_star*10**-6)**2 ) #Convert fluxes: Janskys to Bolemetric Luminosity

#Extrapolate/Interplate F(wave)
fun_spek = interpolate.interp1d(np.log10(wave_star),np.log10(fspek_bl),kind = 'linear', fill_value = 'extrapolate') #flux function (bolemetric luminosity) for Mie Theory calculations: def radpressure
fun_spektrum = interpolate.interp1d(np.log10(wave_star),np.log10(fspek),kind = 'linear', fill_value = 'extrapolate') #flux function for model calculation
f_10spek = fun_spektrum(np.log10(wr))
flux_nu = (10**f_10spek) #

#-----------------------------------------------------------------#
##Radial distance parameter space##
##distances are in au##
hd_bs = 1      #size of bin: recommened for debris discs: 1 au
hd_min = 0      #minimum radial distance
hd_max = 500  #maximum radial distance: typically 1000 au
hd_minm = hd_min + hd_bs/2   #minimum mid space  value + hd_bs/2
hd_maxm = hd_max - hd_bs/2  #maximum mid space value - hd_bs/2
print(f'Maximum distance of grain used in model: {hd_max} au')  #note smallest grains may go beyond this distance (depending on r_min)
hd_steps = np.int64((hd_maxm-hd_minm)/hd_bs + 1)
rbins_bm = np.linspace(hd_minm, hd_maxm,hd_steps)

# Annulus geometric factor (m^2): outer^2 - inner^2 for each radial bin.
# Used to convert optical depth maps back to cross-section/number-like radial profiles.
rdiff = (au*(rbins_bm + hd_bs/2))**2 - (au*(rbins_bm - hd_bs/2))**2

#bin space for histogram (binning radial values in orbit def)
bin_steps = np.int64(hd_max/hd_bs + 1)
rbins_bins = np.linspace(hd_min,hd_max,bin_steps)

#Integrate to a maximum heliocentric distance to save computational time for Ls = 1 r ~ 1000 au includes ~90% mass of disc
# #rmax = b_rmax - 1 #to include the entire disc use: rmax = b_rmax - 1
# rmax = 1600     #typically 1000 au
# print(f'Limiting the flux integration up to a stellar distance of: {rmax} au to save computational time')
#-----------------------------------------------------------------#
##Grain properties##
#set grain size regime
n_gs = 100  #number of grain sizes
s_gs = np.geomspace(0.01,10000,n_gs) #Set sizes
#set wavelength regime
wrange = np.geomspace(0.01,3000,101)    #wavelength range used for this calculation | note this is different from the user defined for determining overall SED
m_o = 1e-6  # Earth masses per timestep
q = 3.5


##Inner Belt##
rho = 3.3 #grain density
# rho = 3.3*0.5 + 1.8*0.5
rho = 3.3*0.5 + 2.0*0.5
###Grain Optical Constants
# composition = 'silicate_d03'
# comp = 'AS'
#composition = 'AS_Carbon_0.5'
#comp = 'Carb'
composition = 'AS_WaterIce_0.5'
comp = 'WIC'

#read in nk (optical constants file): 'text' file Col1: Wavelength (um) range: ~10^-5 to ~10^5 / Col2: n Col3: k
nk = pd.read_csv(composition+'.lnk', header = None, delim_whitespace=True)

#extract column information
nkw = nk.iloc[:,0].to_numpy() #if given as a function of wavelength
n = nk.iloc[:,1].to_numpy() #n values optical constants for dirty ice
k = nk.iloc[:,2].to_numpy() #k values optical constants for dirty ice

#create functions for n & k
fn = interpolate.interp1d(nkw,n,fill_value = 'extrapolate')
fk = interpolate.interp1d(nkw,k,fill_value = 'extrapolate')
nv = fn(wr) #n optical constant as a function of the wavelength space
kv = fk(wr) #k optical constant as a function of the wavelength space
#Determine Temperature,Qpr,Qabs,Qsca profiles
#Checks if temperate profile and mie theory files are present for host star and grain composition & density. If not, creates new files.
[Tg_sr,Qpr_s,Qabs_sw,Qsca_sw,sblowA,beta] = radpressure(Ls,Ms,Rs,Ts,rho,composition)


#-----------------------------------------------------------------#
#Create Blackbody Profiles for temperature range
gtr = np.geomspace(2.5,1500,500)
df_BBprofiles = pd.DataFrame({'Wavelength (um)': wr})
##Define column name: Wavelength
#df_wave = {'Wavelength (um)': wr}
## Compute all columns first and store in df_wave
#for gt in gtr:
#    df_wave[gt] = Blam(gt, wr * 10**-6)
df_BBprofiles = pd.DataFrame({'Wavelength (um)': wr})
for gt in gtr:
    df_BBprofiles[gt] = Blam(gt,wr*10**-6)

#Interpolate 2D grid space for grain size regime and radial distance values
f_BBgT = interpolate.interp2d(gtr,wr,df_BBprofiles.iloc[:,1:],kind='linear')  #f_BBgT (grain temperature, wavelength range)

#-----------------------------------------------------------------#
##Creating Density grid for grains released from 1au##
##To then be fitted any grain release at any distance
thr = np.linspace(0,pi,36000)  #angle space for radial function


#-----------------------------------------------------------------#
##Disc properties##

#Constant Input parameters for Outer belt not included in emcee analysis
smin_r = 10
smax_r = 10000
rin = 119.9 #Inner edge of disc (au) > Reference: Macgregor+2017
rout = 152.6 #outer edge of Fomalhaut's disc (au) > Reference: Macgregor+2017 
# rw = rwidth/2.35482 # Convert FWHM to Gaussian sigma for the radial profile width, using the provided rwidth value and dividing by 2.35482 to get sigma. This is based on the relation between FWHM and sigma for a Gaussian distribution: FWHM = 2.35482 * sigma.
#rw = 13.5/2.35482 #  Delta R = 13.5, Reference: Macgregor+2017, convert to Gaussian sigma by dividing by 2.35482
rw = 35/2.35482 # Delta R = 35, the reason for 'wider belt' due to eccentricity of Fomalhaut consistent with Somer+2025 Fomalhaut disc model, convert to Gaussian sigma by dividing by 2.35482
rm = 136.25 #best-fit belt semi-major axis of the disc (au) > Reference: Macgregor+2017



## TOGGLE: Radial profile shape
USE_FLAT_PROFILE = False  # Set to True for flat rectangular profile, False for original Gaussian

##Beta Values for scenario
be_s = 0.574 * Ls * Qpr_s(s_gs) / (Ms * rho * s_gs)
#be_mask = be_s > 0  #to be used to calculate f_sd (see DustyMM)
be_mask = be_s > 0


be_m = be_s < 0.5
be_bg = be_s[be_m] #beta values used in this scenarios

be_val = be_s[be_mask]
be_val = be_val[::-1]
np.savetxt("Beta_values_Fomalhaut.txt", be_val, fmt = "%0.3e")


## Surface area or number density calculation?
gauss_mask = (rbins_bm >= rin) & (rbins_bm <= rout)

if USE_FLAT_PROFILE:
    # Flat rectangular profile - constant value within [rin, rout]
    ddgauss = np.where(gauss_mask, 1.0, 0)
else:
    # Original Gaussian profile centered at rm with width rw
    ddgauss = np.where(gauss_mask, np.exp(-0.5 * ((rbins_bm - rm) / rw) ** 2), 0)

ddgauss /= np.sum(ddgauss)  # Normalise
ddgauss = np.where(ddgauss < 1e-4 * np.max(ddgauss), 0, ddgauss)  #remove very tiny values for computation ease

f_gauss = interpolate.interp1d(rbins_bm, ddgauss)
f_g = f_gauss
profile_type = "FLAT" if USE_FLAT_PROFILE else "GAUSSIAN"
print(f"✓ Using {profile_type} radial profile for parent belt")



# ============================================================================
# Time-evolved collisional grooming (replaces old ODCF function)
# ============================================================================


##Toggle for variable selection in emcee analysis##
# Options: 'sm_dfrac_q_logf' or 'dfrac_q_logf'
EMCEE_VAR_SET = 'sm_dfrac_q_logf' ## Change to 'dfrac_q_logf' to fix sm at 0.01 (v45: small grain analysis)


##Toggle for collision treatment in time-evolved disc model##
# Options: True (with collisions) or False (no collisions)
USE_COLLISIONS = True # Re-enabled with safety checks

# Create suffix strings for figure names based on toggle settings
def get_model_suffix():
    """Generate model suffix for figure names based on current settings."""
    coll_str = 'Coll' if USE_COLLISIONS else 'NoColl'
    var_str = 'sm_dfrac_q_lf' if EMCEE_VAR_SET == 'sm_dfrac_q_logf' else 'dfrac_q_lf'
    return f'{coll_str}_{var_str}'


timesteps = 100
prob_densities_time = np.zeros((len(rbins_bm), len(be_s), timesteps))
t_start_p3d = time.time()
for idx, r in enumerate(rbins_bm):
    if f_gauss(r) != 0:
        prob_3d = prob_grain_rp_prc_time_evolved_3d(be_s, r, s_gs, timesteps)

        prob_densities_time[:, be_mask, :] += f_gauss(r) * prob_3d
t_end_p3d = time.time()
print(f'prob_grain_rp_prc_time_evolved_3d (all belt radii): {t_end_p3d - t_start_p3d:.2f} s ({(t_end_p3d - t_start_p3d)/60:.2f} min)')

# # Compute optical depth from the same time-evolved 3D model (for verification plots)
t_start_ctd = time.time()
OD_sr, OD_r, CS_s, n_sr, m_f = compute_time_evolved_disc_from_3d(be_s[be_mask], prob_densities_time, s_gs, m_o, q, timesteps, use_collisions=USE_COLLISIONS)
t_end_ctd = time.time()
print(f'compute_time_evolved_disc_from_3d: {t_end_ctd - t_start_ctd:.2f} s ({(t_end_ctd - t_start_ctd)/60:.2f} min)')


# Generate mass-weighted survival fraction at final timestep for plotting
f_sr = prob_densities_time[:, :, -1]

# # Optional size-distance interpolator for verification
# f_sd = interpolate.interp2d(s_gs[be_mask], rbins_bm, f_sr[:, be_mask], kind='linear')

plt.clf()
plt.plot(s_gs,n_sr)
plt.xlabel("Grain Size [μm]")
plt.ylabel("Number of Grains")
plt.xscale('log')
plt.yscale('log')
plt.title("Grain Size Distribution from Time-Evolved Model")
plt.savefig(obj_dir + '/Grain_size_distribution_'+str(Age)+'.pdf')

CS_sr = n_sr * (s_gs * 1e-6)**2

plt.clf()
plt.plot(s_gs, CS_sr)
plt.xlabel("Grain Size [μm]")
plt.ylabel("Cross Section [$m^2$]")
plt.xscale('log')
plt.yscale('log')
plt.title("Cross Section Distribution from Time-Evolved Model")
plt.savefig(obj_dir + '/Cross_section_distribution_'+str(Age)+'.pdf')

OD_ss = np.sum(OD_sr, axis=0) #Sum over radial bins to get total optical depth per grain size

plt.clf()
plt.plot(s_gs, OD_ss)
plt.xlabel("Grain Size [μm]")
plt.ylabel("Optical Depth [-]")
plt.xscale('log')
plt.yscale('log')
plt.title("Optical Depth Grain Size from Time-Evolved Model")
plt.savefig(obj_dir + '/Optical_Depth_Grain_size'+str(Age)+'.pdf')
plt.close()

# Nss = len(s_gs)

# # Choose a few representative grain sizes to plot
# grain_indices = [0, Nss//4, Nss//2, 3*Nss//4, Nss-1]  # smallest, small, medium, large, largest

# plt.figure(figsize=(8,5))
# for idx in grain_indices:
#     plt.plot(rbins_bm, f_sr[:, idx], label=f's = {s_gs[idx]:.2f} μm')

plt.xlim([1, 200])  # AU
plt.ylim([0, 0.1])  # survival fraction
plt.xlabel("Radial distance (AU)")
plt.ylabel("Survival fraction")
plt.title("Grain Survival Fraction vs Radial Distance")
plt.axvline(rm, color='k', ls='--', label='Belt center')  # optional: mark belt center

# Shade parent belt region
plt.axvspan(rin, rout, color='orange', alpha=0.3, label='Parent belt')


plt.legend()
plt.grid(True)
plt.savefig(obj_dir + '/Survival_fraction_sizes_'+str(Age)+'.pdf')
plt.close()


# plt.clf()
# plt.plot(rbins_bm,f_sr[:,:10])  # Plot survival fraction for all grain sizes (or a subset if too dense)
# plt.xlim([1, 200])  # AU
# plt.ylim([0, 0.1])  # survival fraction
# plt.xlabel("Radial distance (AU)")
# plt.ylabel("Survival fraction")
# plt.title("Grain Survival Fraction vs Radial Distance")
# plt.axvline(rm, color='k', ls='--', label='Belt center')  # optional: mark belt center

# # Shade parent belt region
# plt.axvspan(rin, rout, color='orange', alpha=0.3, label='Parent belt')

# plt.savefig(obj_dir + '/Survival_fraction_allsizes_'+str(Age)+'_'+get_model_suffix()+'.pdf')

#    print(m_t)
#    print(m_t/m_g)

# OD_sr_ft = f_sr*OD_sr
# OD_r_ft = np.sum(OD_sr_ft, axis = 1)

plt.clf()
#fig, (ax1, ax2) = plt.subplots(nrows = 2, ncols = 1, figsize = (9,9),gridspec_kw={'height_ratios': [1, 3]})
    # ax1:ax2 ratio 3:1

fig = plt.figure(figsize=(9, 9))

gs = fig.add_gridspec(
    nrows=2,
    ncols=2,
    height_ratios=[1, 3],
    width_ratios=[1, 0.05],   # second column reserved for colorbar
    hspace=0.05,
    wspace=0.05
)

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[1, 0])

# Colorbar axis (bottom only)
cax = fig.add_subplot(gs[1, 1])

X2, Y2 = np.meshgrid(s_gs,rbins_bm)

Z = OD_sr

Z_plot = np.ma.masked_less_equal(Z, 0)

#    print(Z_plot.min())

#vmin = Z_plot.min()
vmin = 10**-16
vmax = 10**-5
# Clip zeros up to vmin
Z_vis = np.clip(OD_sr, vmin, None)

heatmap2 = ax2.pcolormesh(Y2,X2,Z_vis, shading = 'nearest', cmap = 'viridis', edgecolors = 'none', rasterized=True, norm = LogNorm(vmin=vmin,vmax=vmax))

ax2.set_xlabel('Radial distance [au]', fontsize = 16)
ax2.set_ylabel('Grain Size [$\mu$m]', fontsize = 16)
# ax2.set_xlim([2, 200])
ax2.set_yscale('log')
# ax2.set_xscale('log')
#    ax2.axhline(y=sm_mcmc[0]+1, linestyle='--', color = 'white',linewidth=2)
ax2.set_ylim([1,10000])
#ax2.yaxis.set_major_formatter(formatter)
ax2.set_facecolor(plt.cm.viridis(0.0))

# Add colorbar
#cbar2 = fig.colorbar(heatmap2, ax=ax2)
#divider = make_axes_locatable(ax2)
#cax = divider.append_axes("right", size="5%", pad=0.05)  # colorbar width and gap
cbar2 = fig.colorbar(heatmap2, cax=cax,extend = "min")
cbar2.locator = LogLocator(base=10)
cbar2.formatter = LogFormatterMathtext(base=10)
cbar2.update_ticks()
cbar2.set_label('Optical Depth', rotation=90, labelpad=15)  # customize label

ax2.text(0.02, 0.98, object, transform=ax1.transAxes,fontsize=14, va='top', ha='left', color = 'white')


# ax1.plot(rbins_bm,OD_r_ft)
ax1.plot(rbins_bm,OD_r)
ax1.tick_params(
    axis='y',
    which='both',
    left=True,
    right=True,
    labelleft=False,
    labelright=True
)
ax1.yaxis.set_label_position("right")
ax1.set_ylabel('Optical Depth', fontsize = 16)
ax1.set_yscale('log')
# ax1.set_xlim([2,200])
ax1.set_ylim([10**-7,10**-5])
# ax1.set_xscale('log')
ax1.set_xticklabels([])


plt.savefig(obj_dir + '/Comb_prob_od_'+str(Age)+'_'+object+'_'+get_model_suffix()+'.pdf')
plt.close()

print(f'Final mass of grain: {m_f} Earth masses')

        # prob_densities_time += f_gauss(r) * prob_3d
        # prob_densities_time[:, be_mask, :] += prob_3d

# alpha = 0.3  # smoothing strength
# # loop over time axis
# for t in range(1, timesteps): # start from 1 to avoid modifying the initial condition at t=0
#     prob_densities_time[:, :, t] = (
#         alpha * prob_densities_time[:, :, t]
#         + (1 - alpha) * prob_densities_time[:, :, t-1] # smooth with previous timestep to reduce noise
#     )

# p3_smooth = gaussian_filter1d(prob_densities_time, sigma=2.0, axis = 2)  #smooth out time evolution to reduce noise
# p3_sum = np.sum(p3_smooth, axis=0)

# span = 15 #smoothing span (must be odd)
# prob_densities_time = savgol_filter(prob_densities_time, window_length=span*2 + 1, polyorder=3, axis=0)

# prob_dt_sum = np.sum(prob_densities_time, axis=2)
# # prob_dt_sum = np.sum(p3_smooth, axis=2)
# prob_dt_sr = np.sum(prob_dt_sum, axis=1)

# plt.clf()

# plt.plot(prob_dt_sr)
# plt.xlim([1, 300])  # AU
# plt.show()
# print(zed)

# for time in range(timesteps):
#     print(time)
#     print(np.sum(prob_densities_time[:,:,time]))

# OD_sr = np.sum(prob_densities_time, axis=2)/100


# OD_sr = prob_densities_time[:,:,0]
# OD_r = np.sum(OD_sr, axis = 1)

##Start EMCEE analysis main code##
plt.ioff()
plt.close('all')
##Emcee Inputs##
# nwalkers = 45 #45 #36
niter = 10000  # Increased for better convergence with warm-start

# Resume from previous chain: set to version string (e.g., 'v22') or None to start fresh
RESUME_FROM_CHAIN = 'v55'  # Start fresh for unbiased test of corrected collision algorithm

# Set initial values based on selected variable set
if EMCEE_VAR_SET == 'sm_dfrac_q_logf':
    nwalkers = 80  # Keep same as v32 for continuity with warm-start
    initial = np.array([10, -3, 3.5, 0])  # sm, dfrac, q, log_f #no collisions
    p0 = [np.array(initial) + np.array([random.uniform(-9.99,9.99),random.uniform(-1,1),random.uniform(-0.5,0.5),random.uniform(-6,1)]) for i in range(nwalkers)]

elif EMCEE_VAR_SET == 'dfrac_q_logf':
    nwalkers = 60  # Keep same as v32
    initial = np.array([-5, 3.5, 0])  # dfrac, q, log_f (sm is fixed at 0.01)
    p0 = [np.array(initial) + np.array([random.uniform(-5,5),random.uniform(-0.5,0.5),random.uniform(-6,1)]) for i in range(nwalkers)]
else:
    raise ValueError(f"Unknown EMCEE_VAR_SET: {EMCEE_VAR_SET}")
            
ndim = len(initial)

# Resume from previous chain if specified - this OVERRIDES p0 if resume is enabled
if RESUME_FROM_CHAIN is not None:
    resume_filename = f"chaindata_{object}_{RESUME_FROM_CHAIN}.h5"
    resume_path = os.path.join(direc, resume_filename)  # Look in root directory where chaindata files are stored
    if os.path.exists(resume_path):
        with h5py.File(resume_path, 'r') as f:
            chain = f['mcmc/chain'][:]  # Shape: (iterations, nwalkers_old, ndim)
            resume_positions = chain[-1, :, :]  # Final positions from v32
        
        # Strategy: Use v32's positions as template for first N walkers, generate new ones for extras
        resume_nwalkers = resume_positions.shape[0]
        if nwalkers > resume_nwalkers:
            # Replicate v32 positions for first batch, add fresh initializations for new walkers
            print(f"✓ Resuming from {resume_filename}: {resume_nwalkers} walkers → expanding to {nwalkers} walkers")
            extra_walkers = nwalkers - resume_nwalkers
            # Keep v32 walkers and expand with new initializations from the random p0
            p0_fresh = np.array(p0)  # Fresh random initializations (nwalkers long)
            p0 = np.vstack([resume_positions, p0_fresh[-extra_walkers:, :]])
        else:
            # Resume chain has same or more walkers—just use its positions
            print(f"✓ Resumed from {resume_filename}: using final {resume_nwalkers} walker positions from {chain.shape[0]} iterations")
            p0 = resume_positions
            nwalkers = resume_nwalkers
    else:
        print(f"⚠ Resume file not found: {resume_path}")
        print(f"  Proceeding with fresh initial positions")
        # Convert list of arrays to 2D array for consistency
        p0 = np.array(p0)
else:
    print(f"Starting fresh EMCEE analysis with initial positions")
    # Convert list of arrays to 2D array for consistency
    p0 = np.array(p0)

#Filter wavelength values greater than 10 microns
indices = np.where(lam > 11)[0]
wi = indices[0] if indices.size > 0 else None

lam2 = lam[wi:]
flx2 = flx[wi:]/1e3
unc2 = unc[wi:]/1e3

#Define model array for emcee analysis
data = lam2,flx2,unc2

#Set name for chaindataversion e.g. 'v10'
version = 'v57'
version_dir = os.path.join(obj_dir, version)
os.makedirs(version_dir, exist_ok=True)
chaindata = os.path.join(version_dir, "chaindata_"+object+"_"+version+".h5")

# Options: 'yes' (run EMCEE), 'no' (analyze existing chain), 'compare' (fast comparison only)
Analysis = 'no' #if 'yes', will run emcee analysis and track convergence. If 'no', will skip to plotting results from emcee analysis. If 'compare', fast comparison mode only.

# Comparison model: minimum grain size for alternative scenario (microns)
sm_comp = 3.0535 # Set minimum grain size for comparison plot (e.g., 0.01, 0.1, 1.0, 2.5 microns)

# Parse command-line arguments (optional overrides for automation)
parser = argparse.ArgumentParser(description='Stardust debris disk modeling')
parser.add_argument('--compare-only', action='store_true', 
                    help='Fast comparison mode: skip MCMC, only compute comparison model')
parser.add_argument('--sm-comp', type=float, default=None,
                    help='Minimum grain size for comparison model (microns)')
parser.add_argument('--version', type=str, default=None,
                    help='Version number (e.g., v45, v49)')
args = parser.parse_args()

# Command-line overrides (only if explicitly provided)
if args.version is not None:
    version = args.version
    version_dir = os.path.join(obj_dir, version)
    os.makedirs(version_dir, exist_ok=True)
    chaindata = os.path.join(version_dir, "chaindata_"+object+"_"+version+".h5")

if args.compare_only:
    Analysis = 'compare'

if args.sm_comp is not None:
    sm_comp = args.sm_comp

# We'll track how the average autocorrelation time estimate changes (only needed for MCMC)
if Analysis == 'yes':
    max_n = niter
    index = 0
    autocorr = np.empty(max_n)
    old_tau = None
    sampling_factor = 50 #how often to check convergence (in terms of number of steps)

    if __name__ == '__main__':

        # Run emcee analysis
        backend = emcee.backends.HDFBackend(chaindata)

        n_cores = cpu_count()

        # print(f"\n[DIAG] About to initialize emcee with {n_cores} cores...")
        # print(f"[DIAG] Chaindata file: {chaindata}")
        # print(f"[DIAG] Starting Pool context manager now...", flush=True)

        with Pool(n_cores) as pool:
            sampler = emcee.EnsembleSampler(nwalkers, ndim, lnprob, pool = pool, args=data, backend = backend)
        
            # print(f"[DIAG] EnsembleSampler created successfully!", flush=True)
            # print(f"[DIAG] About to start sampling loop with {nwalkers} walkers, {ndim} dims, {max_n} iterations...", flush=True)
        
            #sampler.run_mcmc(p0, niter,progress=True)
            # Track convergence
            for sample in sampler.sample(p0, iterations=max_n, progress=True):
                # Only check every 100 steps
                if sampler.iteration % 100 != 0:
                    continue

                # Compute autocorrelation time at this point
                tau = sampler.get_autocorr_time(tol=0)
                autocorr[index] = np.mean(tau)  # Store the average autocorrelation time
                index += 1

                # Check for convergence:
                # 1. Autocorrelation time * 100 should be less than the number of iterations
                # 2. The change in autocorrelation time should be small (< 1%)
                converged = np.all(tau * sampling_factor < sampler.iteration)
                
                # Only check relative change if we have a previous estimate (not the first iteration)
                if old_tau is not None:
                    converged &= np.all(np.abs(old_tau - tau) / tau < 0.01)
            
                if converged:
                    print(f"Converged after {sampler.iteration} steps.")
                    break  # Stop sampling once convergence is detected

                # Update the previous tau for the next check
                old_tau = tau
        
            # Print convergence status
            if sampler.iteration < max_n:
                print(f"Sampling stopped at {sampler.iteration} steps (convergence reached)")
            else:
                print(f"Sampling completed {sampler.iteration} steps (maximum iterations reached without convergence)")
            
            n = 100 * np.arange(1, index + 1)
            y = autocorr[:index]
            valid = np.isfinite(y)
            if np.any(valid):
                n_plot = n[valid]
                y_plot = y[valid]
                plt.plot(n_plot, n_plot / 100.0, "--k")
                plt.plot(n_plot, y_plot)
                plt.xlim(0, n_plot.max())
                ypad = 0.1 * (y_plot.max() - y_plot.min()) if y_plot.max() > y_plot.min() else 1.0
                plt.ylim(0, y_plot.max() + ypad)
                plt.xlabel("number of steps")
                plt.ylabel(r"mean $\hat{\tau}$")
            else:
                print("Warning: no finite autocorrelation estimates; skipping tau plot scaling.")
        
            plt.savefig('ASAS_Autocorrelation_'+version+'_'+object+'_'+get_model_suffix()+'.pdf')
            plt.close()

            t1 = time.time()
            t = round((t1 - t0)/60,4)
            print(f'Total Time: {t} minutes')

elif Analysis == 'auto':  # Automated grid search for best-fit sm_comp
    print("\n" + "="*80)
    print("AUTO MODE: Automated grid search for best-fit minimum grain size (sm_comp)")
    print("="*80)

    # Load observed profile
    obs_profile_path = os.path.join("ImageAnalysis", "fomalhaut_radial_profile.csv")
    obs_data = pd.read_csv(obs_profile_path)
    r_au_obs = obs_data['r_au'].values
    flux_obs = obs_data['flux_jy_per_au'].values
    flux_err = obs_data['std_flux_jy_per_au'].values
    mask_obs = (r_au_obs > 30) & (r_au_obs < 300) & (flux_obs > 0)
    r_au_obs = r_au_obs[mask_obs]
    flux_obs = flux_obs[mask_obs]
    flux_err = flux_err[mask_obs]

    # Load MCMC results for other parameters
    burn_in = 2000
    sampler = emcee.backends.HDFBackend(chaindata, read_only=True)
    flat_samples = sampler.get_chain(discard=burn_in, flat=True)
    log_probs = sampler.get_log_prob(discard=burn_in)
    samples_non = sampler.get_chain(discard=burn_in, flat=False)
    indices = unravel_index(log_probs.argmax(), log_probs.shape)
    best_params = samples_non[indices[0], indices[1], :]
    if EMCEE_VAR_SET == 'sm_dfrac_q_logf':
        s_min_ml, dfrac_o_ml, q_ml, log_f_ml = best_params
    elif EMCEE_VAR_SET == 'dfrac_q_logf':
        dfrac_o_ml, q_ml, log_f_ml = best_params
        s_min_ml = 0.01
    else:
        raise ValueError(f"Unknown EMCEE_VAR_SET: {EMCEE_VAR_SET}")

    # Use posterior median for dfrac, q
    percentiles = np.percentile(flat_samples, [16, 50, 84], axis=0)
    if EMCEE_VAR_SET == 'sm_dfrac_q_logf':
        sm_mcmc, dfrac_mcmc, q_mcmc, log_f_mcmc = map(lambda v: (v[1], v[2]-v[1], v[1]-v[0]), zip(*percentiles))
    elif EMCEE_VAR_SET == 'dfrac_q_logf':
        dfrac_mcmc, q_mcmc, log_f_mcmc = map(lambda v: (v[1], v[2]-v[1], v[1]-v[0]), zip(*percentiles))
        sm_mcmc = (s_min_ml, 0.0, 0.0)


    # Prepare grid of sm_comp values (logarithmic, focused on 0.5–10 μm)
    sm_grid = np.geomspace(0.5, 10.0, 20)
    chi2_grid = []
    profiles = []
    model_flux_samples = []

    print("\nScanning sm_comp grid (diagnostics):")
    for sm in sm_grid:
        try:
            active_mask = be_mask & (s_gs >= sm)
            OD_sr, OD_r, CS_s, n_sr, m_t = compute_time_evolved_disc_from_3d(
                be_s[active_mask],
                prob_densities_time[:, active_mask, :],
                s_gs[active_mask],
                10**(dfrac_mcmc[0]), q_mcmc[0], timesteps, use_collisions=USE_COLLISIONS
            )
            f_sd = interpolate.interp2d(s_gs[active_mask], rbins_bm, CS_s, kind='linear')
            flux_nu_miri_regime_temp = np.mean(flux_nu[(wr >= 21.0) & (wr <= 30.0)])
            _, _, _, _, _, _, _, _, _, flux_r_miri, _ = DustyMM_w_regime(
                sm, 10**(dfrac_mcmc[0]), q_mcmc[0], rm, rw, rin, rout, f_sd,
                wavelength_range=(21.0, 30.0),
                include_stellar=True,
                stellar_flux_jy=flux_nu_miri_regime_temp,
                wavelength_um=25.5,
                mass_earth_masses=m_t
            )
            mask_miri_300 = (rbins_bm >= 30) & (rbins_bm <= 300)
            r_model = rbins_bm[mask_miri_300]
            flux_model = flux_r_miri[mask_miri_300]
            interp_flux = np.interp(r_au_obs, r_model, flux_model, left=0, right=0)
            chi2 = np.sum(((flux_obs - interp_flux) / flux_err) ** 2)
            chi2_grid.append(chi2)
            profiles.append(interp_flux)
            model_flux_samples.append(flux_model)
            print(f"  sm_comp = {sm:.3f} μm | chi2 = {chi2:.2f} | model flux (median) = {np.median(flux_model):.3e} | model flux (min,max) = ({np.min(flux_model):.2e}, {np.max(flux_model):.2e})")
        except Exception as e:
            print(f"  sm_comp = {sm:.3f} μm | FAILED ({e})")
            chi2_grid.append(np.inf)
            profiles.append(np.zeros_like(r_au_obs))
            model_flux_samples.append(np.zeros_like(r_model))

    # Plot a few model profiles for visual diagnostics
    try:
        import matplotlib.pyplot as plt
        fig_diag, ax_diag = plt.subplots(figsize=(8, 6))
        ax_diag.errorbar(r_au_obs, flux_obs, yerr=flux_err, fmt='o', label='Observed', color='navy', alpha=0.7)
        colors = plt.cm.viridis(np.linspace(0, 1, 4))
        for idx, sm_val in enumerate([0.5, 1.0, 3.0, 10.0]):
            # Find closest grid point
            grid_idx = np.argmin(np.abs(sm_grid - sm_val))
            ax_diag.plot(r_model, model_flux_samples[grid_idx], '-', label=f'Model sm_comp={sm_grid[grid_idx]:.2f} μm', color=colors[idx])
        ax_diag.set_xscale('log')
        ax_diag.set_yscale('log')
        ax_diag.set_xlabel('Radius (AU)')
        ax_diag.set_ylabel('Flux (Jy/AU)')
        ax_diag.set_title('Observed vs Model Profiles (diagnostic)')
        ax_diag.legend()
        fig_diag.tight_layout()
        fig_diag.savefig(os.path.join(version_dir, f'auto_diagnostic_profiles_{version}.pdf'))
        plt.close(fig_diag)
        print(f"Saved diagnostic profile plot to {os.path.join(version_dir, f'auto_diagnostic_profiles_{version}.pdf')}")
    except Exception as diag_e:
        print(f"Diagnostic plotting failed: {diag_e}")

    chi2_grid = np.array(chi2_grid)
    best_idx = np.argmin(chi2_grid)
    best_sm = sm_grid[best_idx]
    best_chi2 = chi2_grid[best_idx]
    best_profile = profiles[best_idx]

    # Estimate uncertainty: 1-sigma range (delta_chi2 = 1)
    chi2_min = best_chi2
    sm_1sig = sm_grid[chi2_grid <= chi2_min + 1]
    sm_lo = sm_1sig.min() if len(sm_1sig) > 0 else best_sm
    sm_hi = sm_1sig.max() if len(sm_1sig) > 0 else best_sm

    print("\n" + "="*80)
    print(f"Best-fit sm_comp = {best_sm:.3f} μm (chi2 = {best_chi2:.2f})")
    print(f"68% confidence interval: {sm_lo:.3f} - {sm_hi:.3f} μm")
    print("="*80)

    # Save results
    np.savetxt(os.path.join(version_dir, f'auto_bestfit_profile_{version}.txt'),
               np.column_stack([r_au_obs, flux_obs, flux_err, best_profile]),
               header='radius_AU  obs_flux_Jy_per_AU  obs_err  model_flux_Jy_per_AU')
    np.savetxt(os.path.join(version_dir, f'auto_chi2_grid_{version}.txt'),
               np.column_stack([sm_grid, chi2_grid]),
               header='sm_comp_micron  chi2')

    # Optional: plot chi2 vs sm_comp and overlay best-fit model
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(8, 8), sharex=False)
        ax[0].plot(sm_grid, chi2_grid, marker='o')
        ax[0].set_xscale('log')
        ax[0].set_ylabel('Chi-squared')
        ax[0].set_title('Chi-squared vs Minimum Grain Size (sm_comp)')
        ax[1].errorbar(r_au_obs, flux_obs, yerr=flux_err, fmt='o', label='Observed', color='navy')
        ax[1].plot(r_au_obs, best_profile, '-', label=f'Best-fit Model (sm_comp={best_sm:.3f} μm)', color='red')
        ax[1].set_xscale('log')
        ax[1].set_yscale('log')
        ax[1].set_xlabel('Radius (AU)')
        ax[1].set_ylabel('Flux (Jy/AU)')
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(os.path.join(version_dir, f'auto_bestfit_plot_{version}.pdf'))
        plt.close(fig)
        print(f"Saved plot to {os.path.join(version_dir, f'auto_bestfit_plot_{version}.pdf')}")
    except Exception as plot_e:
        print(f"Plotting failed: {plot_e}")

    print("\nAUTO mode completed!\n")
    import sys
    sys.exit(0)

elif Analysis == 'compare':  # Fast comparison mode - compute only comparison model
    print("\n" + "="*80)
    print("FAST COMPARISON MODE - Computing comparison model only")
    print(f"sm_comp = {sm_comp} μm")
    print("="*80)
    
    # Load existing MCMC results
    burn_in = 2000
    sampler = emcee.backends.HDFBackend(chaindata, read_only=True)
    flat_samples = sampler.get_chain(discard=burn_in, flat=True)
    log_probs = sampler.get_log_prob(discard=burn_in)
    samples_non = sampler.get_chain(discard=burn_in, flat=False)
    indices = unravel_index(log_probs.argmax(), log_probs.shape)
    
    # Get best-fit parameters
    best_params = samples_non[indices[0], indices[1], :]
    
    if EMCEE_VAR_SET == 'sm_dfrac_q_logf':
        s_min_ml, dfrac_o_ml, q_ml, log_f_ml = best_params
    elif EMCEE_VAR_SET == 'dfrac_q_logf':
        dfrac_o_ml, q_ml, log_f_ml = best_params
        s_min_ml = 0.01  # Fixed value
    else:
        raise ValueError(f"Unknown EMCEE_VAR_SET: {EMCEE_VAR_SET}")
    
    # Get posterior percentiles (median + 68% CI)
    mask = (flat_samples[:,1] >= -4.2) & (flat_samples[:,1] <= -3) & (flat_samples[:,2] >= 3.1) & (flat_samples[:,3] >= -6)
    filtered_samples = flat_samples[mask]
    
    if filtered_samples.shape[0] > 0:
        percentiles = np.percentile(filtered_samples, [16, 50, 84], axis=0)
    else:
        percentiles = np.percentile(flat_samples, [16, 50, 84], axis=0)
    
    if EMCEE_VAR_SET == 'sm_dfrac_q_logf':
        sm_mcmc, dfrac_mcmc, q_mcmc, log_f_mcmc = map(lambda v: (v[1], v[2]-v[1], v[1]-v[0]), zip(*percentiles))
    elif EMCEE_VAR_SET == 'dfrac_q_logf':
        dfrac_mcmc, q_mcmc, log_f_mcmc = map(lambda v: (v[1], v[2]-v[1], v[1]-v[0]), zip(*percentiles))
        sm_mcmc = (s_min_ml, 0.0, 0.0)  # Fixed value with zero uncertainty
    
    print(f"\nBest-fit parameters (median):")
    print(f"  s_min = {sm_mcmc[0]:.6f} μm")
    print(f"  dfrac = {dfrac_mcmc[0]:.6f} (10^{dfrac_mcmc[0]:.3f} = {10**dfrac_mcmc[0]:.3e})")
    print(f"  q = {q_mcmc[0]:.6f}")
    print(f"  log_f = {log_f_mcmc[0]:.6f}")
    
    # Compute time-evolved disc for comparison grain size (sm_comp)
    print(f"\nComputing time-evolved disc with sm_comp = {sm_comp} μm...")
    active_mask_comp = be_mask & (s_gs >= sm_comp)
    OD_sr_comp, OD_r_comp, CS_s_comp, n_sr_comp, m_t_comp = compute_time_evolved_disc_from_3d(
        be_s[active_mask_comp],
        prob_densities_time[:, active_mask_comp, :],
        s_gs[active_mask_comp],
        10**(dfrac_mcmc[0]), q_mcmc[0], timesteps, use_collisions=USE_COLLISIONS
    )
    
    f_sd_comp = interpolate.interp2d(s_gs[active_mask_comp], rbins_bm, CS_s_comp, kind='linear')
    
    # Compute MIRI F2550W regime (21-30 μm)
    print("\nComputing MIRI F2550W regime (21-30 μm)...")
    flux_nu_miri_regime_temp = np.mean(flux_nu[(wr >= 21.0) & (wr <= 30.0)])
    
    SED_tot_comp, flux_b_comp, MPerb_comp, A_sm_comp, Ns_all_comp, s_all_comp, \
        flux_b_miri_regime_comp, wr_miri_comp, grain_flux_miri_comp, flux_r_miri_comp, s_contrib_miri_comp = DustyMM_w_regime(
        sm_comp, 10**(dfrac_mcmc[0]), q_mcmc[0], rm, rw, rin, rout, f_sd_comp,
        wavelength_range=(21.0, 30.0),
        include_stellar=True,
        stellar_flux_jy=flux_nu_miri_regime_temp,
        wavelength_um=25.5,
        mass_earth_masses=m_t_comp
    )
    
    # Save radial profile
    output_file = os.path.join(version_dir, f'radial_profile_{version}_smin{sm_comp:.2f}_miri.txt')
    print(f"\nSaving radial profile to: {output_file}")
    
    # wr_miri_comp is wavelength array, flux_r_miri_comp is radial flux profile
    # Use rbins_bm for radial distances (matches flux_r_miri_comp size)
    mask_miri_300 = rbins_bm <= 300.0
    r_miri_masked = rbins_bm[mask_miri_300]
    flux_miri_masked = flux_r_miri_comp[mask_miri_300]
    
    # Save as simple two-column format: radius (AU), flux (MJy/sr)
    header = f"Radial profile for {object} {version} (sm_comp={sm_comp:.3f} μm)\n"
    header += "Column 1: Radius (AU)\n"
    header += "Column 2: Surface brightness (MJy/sr)\n"
    header += f"MIRI F2550W (21-30 μm), dfrac={dfrac_mcmc[0]:.3f}, q={q_mcmc[0]:.3f}"
    
    np.savetxt(output_file, np.column_stack([r_miri_masked, flux_miri_masked]),
               header=header, fmt='%.6f')
    
    print(f"Successfully saved radial profile:")
    print(f"  - {len(r_miri_masked)} radial points")
    print(f"  - Radial range: {r_miri_masked.min():.1f} - {r_miri_masked.max():.1f} AU")
    print(f"  - Flux range: {flux_miri_masked.min():.3e} - {flux_miri_masked.max():.3e} MJy/sr")
    print("\nFast comparison mode completed!")
    print("="*80)
    
    # Exit without plotting
    import sys
    sys.exit(0)

elif Analysis == 'no': #we must plot
    burn_in = 2000
    sampler = emcee.backends.HDFBackend(chaindata, read_only=True)
    flat_samples = sampler.get_chain(discard=burn_in, flat=True)
    log_probs = sampler.get_log_prob(discard=burn_in)
    samples_non = sampler.get_chain(discard=burn_in,flat=False)

    indices = unravel_index(log_probs.argmax(), log_probs.shape)

#    mask = (flat_samples[:,3] >= -4) & (flat_samples[:,3] <= -1) & (flat_samples[:,1] <= -0.16) & (flat_samples[:,1] >= -0.4) & (flat_samples[:,2] <= 4.1)

    # mask = (flat_samples[:,3] >= -4 ) & (flat_samples[:,1] <= -3.1) & (flat_samples[:,1] >= -3.4) &  (flat_samples[:,2] <= 4.2) & (flat_samples[:,0] <= 20) & (flat_samples[:,2] >= 3.5) & (flat_samples[:,3] <= -1.2 )
    #mask = (flat_samples[:,2] >= -4 ) & (flat_samples[:,1] <= -3.1) & (flat_samples[:,1] >= -3.4) &  (flat_samples[:,2] <= 4.2) & (flat_samples[:,0] <= 20) & (flat_samples[:,2] >= 3.5) & (flat_samples[:,3] <= -1.2 )
    mask = (flat_samples[:,1] >= -4.2 ) & (flat_samples[:,1] <= -3)  & (flat_samples[:,2] >= 3.1 ) & (flat_samples[:,3] >= -6)#Filter dfrac between -10 and -2
                                            #
    # mask = (flat_samples[:,0] >= -8.7) & (flat_samples[:,0] <= -5) & (flat_samples[:,2] >= -5) 
    filtered_samples = flat_samples[mask]
    ndim_corner = flat_samples.shape[1]

    # Use filtered samples for corner plot if available, otherwise use all samples
    if filtered_samples.shape[0] > 0:
        samples_for_corner = filtered_samples
        print(f"Using {filtered_samples.shape[0]} filtered samples for corner plot.")
    else:
        print(f"Warning: mask filtered out all samples. Using all {flat_samples.shape[0]} samples for corner plot.")
        samples_for_corner = flat_samples

    # Extract best-fit parameters (handles both 3-param and 4-param cases)
    best_params = samples_non[indices[0],indices[1],:] 
    
    if EMCEE_VAR_SET == 'sm_dfrac_q_logf':
        s_min_ml, dfrac_o_ml, q_ml, log_f_ml = best_params
    elif EMCEE_VAR_SET == 'dfrac_q_logf':
        dfrac_o_ml, q_ml, log_f_ml = best_params
        s_min_ml = 0.01  # Fixed value for v45
    else:
        raise ValueError(f"Unknown EMCEE_VAR_SET: {EMCEE_VAR_SET}")

    # Recompute time-evolved OD for ML parameters using the same pathway as lnlike()
    active_mask_ml = be_mask & (s_gs >= s_min_ml)
    OD_sr_ml, OD_r_ml, CS_s_ml, n_sr_ml, m_t_ml = compute_time_evolved_disc_from_3d(
        be_s[active_mask_ml],
        prob_densities_time[:, active_mask_ml, :],
        s_gs[active_mask_ml],
        10**(dfrac_o_ml), q_ml, timesteps, use_collisions=USE_COLLISIONS
    )

    # OD_sr_ml, OD_r_ml, n_sr_ml, m_t_ml = compute_time_evolved_disc_from_3d(be_s[be_mask], prob_densities_time, s_gs, 10**dfrac_o_ml, q_ml, timesteps)

    # Rp_disc_like_ml = OD_sr_ml * rdiff[:, None]
    # f_sd_ml = interpolate.interp2d(s_gs[active_mask_ml], rbins_bm, Rp_disc_like_ml, kind='linear')
    f_sd_ml = interpolate.interp2d(s_gs[active_mask_ml], rbins_bm, CS_s_ml, kind='linear')
    # f_sd_ml = interpolate.interp2d(s_gs, rbins_bm, Rp_disc_like_ml, kind='linear')


    # Set labels based on EMCEE_VAR_SET
    if EMCEE_VAR_SET == 'sm_dfrac_q_logf':
        labels = ['s_min','log_df','q','log_f']
        truths = [s_min_ml, dfrac_o_ml, q_ml, log_f_ml]
    elif EMCEE_VAR_SET == 'dfrac_q_logf':
        labels = ['log_df','q','log_f']
        truths = [dfrac_o_ml, q_ml, log_f_ml]

    fig = corner.corner(samples_for_corner, show_titles=True, truths=truths, labels=labels, plot_datapoints=True, quantiles=[0.16, 0.5, 0.84])

    # Extract posterior percentiles
    percentiles = np.percentile(samples_for_corner, [16, 50, 84], axis=0)
    
    if EMCEE_VAR_SET == 'sm_dfrac_q_logf':
        sm_mcmc, dfrac_mcmc, q_mcmc, log_f_mcmc = map(lambda v: (v[1], v[2]-v[1], v[1]-v[0]), zip(*percentiles))
        print("\n" + "="*80)
        print("EMCEE BEST-FIT PARAMETERS (median with 68% credible interval):")
        print("="*80)
        print(f"s_min (μm):           {sm_mcmc[0]:.6f} +{sm_mcmc[2]:.6f} -{sm_mcmc[1]:.6f}")
        print(f"dfrac (10^x):          {dfrac_mcmc[0]:.6f} +{dfrac_mcmc[2]:.6f} -{dfrac_mcmc[1]:.6f}  => mass fraction = {10**dfrac_mcmc[0]:.3e}")
        print(f"q (size distribution): {q_mcmc[0]:.6f} +{q_mcmc[2]:.6f} -{q_mcmc[1]:.6f}")
        print(f"log_f (flux scaling):  {log_f_mcmc[0]:.6f} +{log_f_mcmc[2]:.6f} -{log_f_mcmc[1]:.6f}")
    elif EMCEE_VAR_SET == 'dfrac_q_logf':
        dfrac_mcmc, q_mcmc, log_f_mcmc = map(lambda v: (v[1], v[2]-v[1], v[1]-v[0]), zip(*percentiles))
        print("\n" + "="*80)
        print("EMCEE BEST-FIT PARAMETERS (median with 68% credible interval):")
        print("="*80)
        print(f"s_min (μm):           {s_min_ml:.6f} (FIXED)")
        print(f"dfrac (10^x):          {dfrac_mcmc[0]:.6f} +{dfrac_mcmc[2]:.6f} -{dfrac_mcmc[1]:.6f}  => mass fraction = {10**dfrac_mcmc[0]:.3e}")
        print(f"q (size distribution): {q_mcmc[0]:.6f} +{q_mcmc[2]:.6f} -{q_mcmc[1]:.6f}")
        print(f"log_f (flux scaling):  {log_f_mcmc[0]:.6f} +{log_f_mcmc[2]:.6f} -{log_f_mcmc[1]:.6f}")
    print(f"\nInitial model used:   m_o = 1e-6 Me/step, q = {q}")
    print(f"EMCEE mass param:     10^dfrac = {10**dfrac_mcmc[0]:.3e} (compare to fixed m_o = 1e-6)")
    print("="*80 + "\n")

    # # Recompute time-evolved OD for posterior-median parameters
    active_mask_mcmc = be_mask & (s_gs >= sm_mcmc[0])
    OD_sr_ml_mcmc, OD_r_mcmc, CS_s_mcmc, n_sr_mcmc, m_t_mcmc = compute_time_evolved_disc_from_3d(
        be_s[active_mask_mcmc],
        prob_densities_time[:, active_mask_mcmc, :],
        s_gs[active_mask_mcmc],
        10**(dfrac_mcmc[0]), q_mcmc[0], timesteps, use_collisions=USE_COLLISIONS
    )

    # OD_sr_ml_mcmc, OD_r_mcmc, n_sr_mcmc, m_t_mcmc  = compute_time_evolved_disc_from_3d(be_s[be_mask], prob_densities_time, s_gs, 10**dfrac_mcmc[0], q_mcmc[0], timesteps)
    # Rp_disc_like_mcmc = OD_sr_ml_mcmc * rdiff[:, None]
    # f_sd_mcmc = interpolate.interp2d(s_gs[active_mask_mcmc], rbins_bm, Rp_disc_like_mcmc, kind='linear')
    f_sd_mcmc = interpolate.interp2d(s_gs[active_mask_mcmc], rbins_bm, CS_s_mcmc, kind='linear')
    # f_sd_mcmc = interpolate.interp2d(s_gs, rbins_bm, Rp_disc_like_mcmc, kind='linear')
    #Save corner figure
    cornerfig = os.path.join(version_dir, object+'_Emcee_corner_nwalkers_'+str(nwalkers)+'_niter'+str(niter)+'_'+comp+'_'+version+'_'+get_model_suffix()+'.pdf')
    fig.savefig(cornerfig)
    plt.close(fig)

    ##Plot chains
    fig, axes = plt.subplots(ndim, figsize=(10, 6), sharex=True)
    #samplesgc = sampler.get_chain()
    samples = sampler.get_chain()

    #s2 = np.concatenate((burnin, samplesgc), axis=0)

    for i in range(ndim):
        ax = axes[i]
        ax.plot(samples[:, :, i], "k", alpha=0.3)
        ax.plot(samples[0:burn_in, :, i], "r", alpha=0.3)  #plot burn-in independently
        ax.set_xlim(0, len(samples))
    
        ax.set_ylabel(labels[i])
        ax.yaxis.set_label_coords(-0.1, 0.5)

    axes[-1].set_xlabel("step number");

    #chains = object+'_Emcee_chains_nwalkers'+str(nwalkers)+'_niter'+str(niter)+'_2Comps'+ci+co+'.pdf'
    chains = os.path.join(version_dir, object+'_Emcee_chains_nwalkers'+str(nwalkers)+'_niter'+str(niter)+'_'+comp+'_'+version+'_'+get_model_suffix()+'.pdf')
    fig.savefig(chains)
    plt.close(fig)

    #Fast good function
#    SED_total,SED_disc,M_out, Albedo, Ns_all, s_all = DustyMM(sm_mcmc[0],smax_r,10**(dfrac_mcmc[0]),q_mcmc[0],rm,rw,rin,rout,f_sd_mcmc)#, 'outer', 'AS')
#    SED_total,SED_disc,M_out, Albedo, Ns_all, s_all = DustyMM(sm_mcmc[0],smax_r,m_t_mcmc,q_mcmc[0],rm,rw,rin,rout,f_sd_mcmc)#, 'outer', 'AS') Collisions
    SED_total,SED_disc,M_out, Albedo, Ns_all, s_all = DustyMM(sm_mcmc[0],m_t_mcmc,q_mcmc[0],rm,rw,rin,rout,f_sd_mcmc)#, 'outer', 'AS') Collisions
    # SED_total,SED_disc,M_out, Albedo, Ns_all, s_all = DustyMM(0.01,smax_r,m_t_mcmc,q_mcmc[0],rm,rw,rin,rout,f_sd_mcmc,n_sr_input=n_sr_mcmc,s_sr_input=s_gs)#, 'outer', 'AS') Collisions

    np.savetxt(os.path.join(version_dir, version+'_collisions.txt'), SED_disc)
    np.savetxt(os.path.join(version_dir, version+'_tot_collisions.txt'), SED_total)

    # SED_disc_coll = np.loadtxt('v7_coll_collisions.txt')
    # SED_total_coll = np.loadtxt('v7_coll_tot_collisions.txt')



    #Maximum Likilhood values
#    SED_total_ml,SED_disc_ml,M_out_ml,A_ml,N_ml,s_ml = DustyMM(s_min_ml,smax_r,10**(dfrac_o_ml),q_ml,rm,rw,rin,rout, f_sd_ml)#, 'outer', 'AS')
#    SED_total_ml,SED_disc_ml,M_out_ml,A_ml,N_ml,s_ml = DustyMM(s_min_ml,smax_r,m_t_ml,q_ml,rm,rw,rin,rout, f_sd_ml)#, 'outer', 'AS')  Collisions
    SED_total_ml,SED_disc_ml,M_out_ml,A_ml,N_ml,s_ml = DustyMM(s_min_ml,m_t_ml,q_ml,rm,rw,rin,rout, f_sd_ml)#, 'outer', 'AS')  Collisions

    # SED_total_ml,SED_disc_ml,M_out_ml,A_ml,N_ml,s_ml = DustyMM(0.01,smax_r,m_t_ml,q_ml,rm,rw,rin,rout, f_sd_ml,n_sr_input=n_sr_ml,s_sr_input=s_gs)#, 'outer', 'AS')  Collisions

    #Creating scenario for forcing minimum grain size to be 0.01 microns (for comparison) with ML dfrac, q, and f
        # # Recompute time-evolved OD for posterior-median parameters
    active_mask_all = be_mask & (s_gs >= sm_comp )
    OD_sr_ml_all, OD_r_all, CS_s_all, n_sr_all, m_t_all = compute_time_evolved_disc_from_3d(
        be_s[active_mask_all],
        prob_densities_time[:, active_mask_all, :],
        s_gs[active_mask_all],
        10**(dfrac_mcmc[0]), q_mcmc[0], timesteps, use_collisions=USE_COLLISIONS
    )

    f_sd_all = interpolate.interp2d(s_gs[active_mask_all], rbins_bm, CS_s_all, kind='linear')
    
    plt.clf()
    fig, ax = plt.subplots(nrows = 1, ncols = 1, figsize = (7,4.8))

    ax.plot(wr,flux_nu*1000, 'k:',linewidth = 1, label = 'Photosphere', zorder = 3)
    ax.plot(wr,SED_disc_ml*1000, 'b-.', label = 'Outer Belt', zorder = 4)
    ax.plot(wr,SED_total_ml*1000, 'k', linewidth = 1, label = 'Star+Belt', zorder = 5)
    # ax.plot(wr,SED_disc*1000, 'b-.', label = 'Outer Belt', zorder = 4)
    # ax.plot(wr,SED_disc*1000, 'b', label = 'Belt+NoColl', zorder = 4)
    # ax.plot(wr,SED_disc_coll*1000, 'b-.', label = 'Belt+Coll', zorder = 4)
    # ax.plot(wr,SED_total*1000, 'k', linewidth = 1, label = 'Star+Belt', zorder = 5)
    # ax.plot(wr,SED_total*1000, 'k', linewidth = 1, label = 'Star+Belt+NoColl', zorder = 5)
    # ax.plot(wr,SED_total_coll*1000, 'k-.', linewidth = 1, label = 'Star+Belt+Coll', zorder = 5)

    ax.errorbar(lam,flx,unc,fmt='.',mec='white',mfc='white',ecolor='black',capsize=4,capthick=1,zorder = 7)
    ax.plot(lam,flx, marker = 'o', markersize = 6, markerfacecolor = 'white', markeredgecolor = 'black', linestyle='', label = 'Photometry', zorder = 8)


    ax.set_xlim([0.3, 3000])
    ax.set_ylim([1, 2500000])
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.tick_params(axis='x', labelsize = 12)
    ax.tick_params(axis='y', labelsize = 12)
    ax.xaxis.set_major_formatter(formatter)
#    ax.yaxis.set_major_formatter(formatter)
    ax.set_xlabel('Wavelength [$\mu$m]', fontsize = 16)
    ax.set_ylabel('Flux Density [mJy]', fontsize = 16)

    ax.legend(loc = 'upper right')
    #plt.show()
    #print(zed)

    plt.savefig(os.path.join(version_dir, 'SED_Star+disc_para_models_'+object+'_'+str(nwalkers)+'_niter'+str(niter)+'_'+comp+'_'+version+'_'+get_model_suffix()+'.pdf'))
    plt.close()
    ax.plot(lam2,np.array(flx2)*1000, marker = 'o', markersize = 6, markerfacecolor = 'red', markeredgecolor = 'black', linestyle='', label = 'Photometry', zorder = 9)
    ax.set_xlim([10, 1300])
#    ax.set_ylim([40, 600])
    ax.set_ylim([0.1,20000])
    ax.legend([])
    plt.savefig(os.path.join(version_dir, 'SED_Star+disc_para_models_'+object+'_'+str(nwalkers)+'_niter'+str(niter)+'_'+comp+'_'+version+'_'+get_model_suffix()+'_subplot.pdf'))
    plt.close()


    #degrees of freedom (Dof) = #datapoints - free parameters (fitting parameters)
    Dof = len(lam2) - ndim  + 1

    #Emcee posterior 50% value
    c2 = Chi2(lam2,flx2,unc2,wr ,SED_total) #Minimum chi^2
    c2_red = c2[0]/Dof #Minimum chi^2 reduced
    print(c2)
    print(c2_red)

    #Maximum likelihood value
    c2_ml = Chi2(lam2,flx2,unc2,wr ,SED_total_ml)
    c2_red_ml = c2_ml[0]/Dof
    print(c2_ml)
    print(c2_red_ml)

    #Albedo Calculations
    #Emcee Values
    #Albedo [albedo as a function of s], Ns_all [number of grains as a function of s], s_all [s]
    Area_smc = pi*np.array(s_all)**2
    SA_mc = np.multiply(Ns_all,Area_smc)
    SA_mc_rel = SA_mc/np.sum(SA_mc)
    A_mc_weighted = np.multiply(Albedo,SA_mc_rel)

    A_mc_mean = np.sum(A_mc_weighted)/len(A_mc_weighted)  #Weighted Albedo
    print("Albedo mc")
    print(A_mc_mean)

    Area_sml = pi*np.array(s_ml)**2
    SA_ml = np.multiply(N_ml,Area_sml)
    SA_ml_rel = SA_ml/np.sum(SA_ml)
    A_ml_weighted = np.multiply(A_ml,SA_ml_rel) #Weighted Albedo

    A_ml_mean = np.sum(A_ml_weighted)/len(A_ml_weighted)
    print("Albedo ml")
    print(A_ml_mean)

    if len(sblowA) == 0:
        sblowA = 0

    DModel_emcee_values = os.path.join(version_dir, 'DModel_results_'+object+'_'+comp+'_'+version+'.txt')
    f = open(DModel_emcee_values,"w+")
    f.write(f"Grain Size blow out size(s): {sblowA} mu \n")
    f.write(f"Walkers: {nwalkers}, Steps: {niter} \n")
    f.write("Outer Belt \n")
    f.write("Maximum Likelihood Values\n")
    f.write("s_min_ml: {0:1.3f} mu \n".format(s_min_ml))
    f.write("q_ml: {0:1.3f} [-] \n".format(q_ml))
    f.write("M_ml: {0:1.8f} MEarth \n".format(10**(dfrac_o_ml)))
    f.write("M_ml_t: {0:1.8f} MEarth \n".format(m_t_ml))
    f.write("Albedo: {0:1.8f} [-] \n".format(A_ml_mean))
    f.write("Emcee percentile values[18,50,85] \n")
    f.write("s_min: {0:1.3f} (+{1:1.2f}, -{2:1.3f}) mu \n".format(sm_mcmc[0],sm_mcmc[1], sm_mcmc[2]))
    f.write("q: {0:1.3f} (+{1:1.2f}, -{2:1.3f}) [-] \n".format(q_mcmc[0],q_mcmc[1], q_mcmc[2]))
    f.write("M_s: {0:1.8f} (+{1:1.8f}, -{2:1.8f}) MEarth\n".format(10**(dfrac_mcmc[0]),10**(dfrac_mcmc[0] + dfrac_mcmc[1]) - 10**(dfrac_mcmc[0]), 10**(dfrac_mcmc[0]) - 10**(dfrac_mcmc[0] - dfrac_mcmc[2])))
    f.write("M_s_t: {0:1.8f} MEarth\n".format(m_t_mcmc))
    f.write("Albedo: {0:1.8f} [-] \n".format(A_mc_mean))
    f.write("Maximum Likelihood Values\n")
    f.write("chi^2: {0:1.5f} quality-of-fit Chi^2 [-] \n".format(c2_ml[0]))
    f.write("red_chi^2: {0:1.5f} reduced Chi^2 [-] \n".format(c2_red_ml))
    f.write("Emcee values - Chi Values\n")
    f.write("chi^2: {0:1.5f} quality-of-fit Chi^2 [-] \n".format(c2[0]))
    f.write("red_chi^2: {0:1.5f} reduced Chi^2 [-] \n".format(c2_red))
    f.close()

    # Build a bounded (0..1) proxy survival map for legacy plotting panels
    f_sr_mcmc = OD_sr_ml_mcmc / np.maximum(np.max(OD_sr_ml_mcmc, axis=0, keepdims=True), 1e-300)

    # OD_sr_f = OD_sr_ml_mcmc  #Collisions
    OD_sr_f = OD_sr_ml 
#    OD_sr_f = OD_sr_ml_mcmc  #No collisions
    OD_r_f = np.sum(OD_sr_f, axis = 1)

    # Use the actual grain-size axis of OD_sr_f (active_mask_mcmc columns)
    srange = s_gs[active_mask_ml]
    # srange = s_gs[active_mask_mcmc]
    # srange = s_gs
    
#    print(s_gs[be_mask])
#    print(srange)
#    print(len(s_gs[be_mask]))
#    print(len(srange))

    plt.clf()
    plt.plot(f_sr_mcmc)
    plt.xlim([1, 200])
    plt.yscale('log')
    plt.ylim([0.001, 1])
    plt.savefig(version_dir + '/OD_fraction_'+version+'_'+get_model_suffix()+'.pdf')

    plt.clf()
    #fig, (ax1, ax2) = plt.subplots(nrows = 2, ncols = 1, figsize = (9,9),gridspec_kw={'height_ratios': [1, 3]})
        # ax1:ax2 ratio 3:1

    fig = plt.figure(figsize=(9, 9))

    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        height_ratios=[1, 3],
        width_ratios=[1, 0.05],   # second column reserved for colorbar
        hspace=0.05,
        wspace=0.05
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])

    # Colorbar axis (bottom only)
    cax = fig.add_subplot(gs[1, 1])

    X2, Y2 = np.meshgrid(srange,rbins_bm)

    Z = OD_sr_f
    #z = OD_sr

    Z_plot = np.ma.masked_less_equal(Z, 0)

    #    print(Z_plot.min())

    #vmin = Z_plot.min()
    vmin = 10**-16
    # Clip zeros up to vmin
    Z_vis = np.clip(Z, vmin, None)
    
    # Set reasonable vmax - use percentile instead of absolute max to avoid outliers
    Z_nonzero = Z[Z > 0]
    if len(Z_nonzero) > 0:
        vmax = np.percentile(Z_nonzero, 95)  # Use 95th percentile for better scaling
    else:
        vmax = vmin * 10

    heatmap2 = ax2.pcolormesh(Y2,X2,Z_vis, shading = 'nearest', cmap = 'viridis', edgecolors = 'none', rasterized=True, norm = LogNorm(vmin=vmin, vmax=vmax))

    ax2.set_xlabel('Radial distance [au]', fontsize = 16)
    ax2.set_ylabel('Grain Size [$\mu$m]', fontsize = 16)
    ax2.set_xlim([30, 200])
    ax2.set_yscale('log')
    # ax2.set_xscale('log')
    #    ax2.axhline(y=sm_mcmc[0]+1, linestyle='--', color = 'white',linewidth=2)
    ax2.set_ylim([1,10000])
    #ax2.yaxis.set_major_formatter(formatter)
    ax2.set_facecolor(plt.cm.viridis(0.0))

    # Add colorbar
    #cbar2 = fig.colorbar(heatmap2, ax=ax2)
    #divider = make_axes_locatable(ax2)
    #cax = divider.append_axes("right", size="5%", pad=0.05)  # colorbar width and gap
    cbar2 = fig.colorbar(heatmap2, cax=cax, extend = "min")
    cbar2.locator = LogLocator(base=10)
    cbar2.formatter = LogFormatterMathtext(base=10)
    cbar2.update_ticks()
    cbar2.set_label('Optical Depth', rotation=90, labelpad=15)  # customize label

    ax2.text(0.02, 0.98, object, transform=ax1.transAxes, fontsize=14, va='top', ha='left', color = 'white')

    OD_r_f = np.sum(OD_sr_f, axis = 1)

    ax1.plot(rbins_bm, OD_r_f)
    #ax1.plot(rbins_bm,OD_r)
    ax1.tick_params(
        axis='y',
        which='both',
        left=True,
        right=True,
        labelleft=False,
        labelright=True
    )
    ax1.yaxis.set_label_position("right")
    ax1.set_ylabel('Optical Depth', fontsize = 16)
    ax1.set_yscale('log')
    ax1.set_xlim([30, 200])
    
    # Set lower y limit to the flux value at r=200 AU (right edge of plot)
    r_right_idx = np.argmin(np.abs(rbins_bm - 200))
    flux_at_right_edge = OD_r_f[r_right_idx]
    
    ax1.set_ylim([3e-5, 6e-5])
    
    # ax1.set_xscale('log')
    ax1.set_xticklabels([])


    plt.savefig(version_dir + '/Comb_prob_od_'+version+'_'+object+'_'+get_model_suffix()+'.pdf')
    plt.close()

    # ========================================================================
    # WAVELENGTH REGIME ANALYSIS - Grain-size dependent emission
    # ========================================================================
    print("\n" + "="*70)
    print("Computing SED for wavelength regimes (JWST/MIRI and ALMA Band 6)...")
    print("="*70)
    
    # Recompute OD structure for ML parameters
    active_mask_ml_no = be_mask & (s_gs >= sm_mcmc[0])
    OD_sr_ml_no, OD_r_ml_no, CS_s_ml_no, n_sr_ml_no, m_t_ml_no = compute_time_evolved_disc_from_3d(
        be_s[active_mask_ml_no],
        prob_densities_time[:, active_mask_ml_no, :],
        s_gs[active_mask_ml_no],
        10**(dfrac_mcmc[0]), q_mcmc[0], timesteps, use_collisions=USE_COLLISIONS
    )
    
    # JWST/MIRI F2550W filter regime (center 25.5 μm, bandwidth 3.67 μm, full range ~21-30 μm)
    print("\nComputing JWST/MIRI regime (F2550W, full wavelength range 21-30 μm) SED and OD...")
    print("\nComputing wavelength regime analysis...")
    print("  - MIRI F2550W (25.5 μm center, full range 21-30 μm)...")
    
    # Calculate stellar flux for MIRI band for PSF convolution
    flux_nu_miri_regime_temp = np.mean(flux_nu[(wr >= 21.0) & (wr <= 30.0)])
    
    SED_tot_miri, flux_b_miri, MPerb_miri, A_sm_miri, Ns_all_miri, s_all_miri, \
        flux_b_miri_regime, wr_miri, grain_flux_miri, flux_r_miri, s_contrib_miri = DustyMM_w_regime(
        sm_mcmc[0], 10**(dfrac_mcmc[0]), q_mcmc[0], rm, rw, rin, rout, f_sd_mcmc, 
        wavelength_range=(21.0, 30.0),
        include_stellar=True,
        stellar_flux_jy=flux_nu_miri_regime_temp,
        wavelength_um=25.5,
        mass_earth_masses=m_t_mcmc  # Pass the correct total mass from time-evolved model
    )
    
    # MIRI model with sm_comp and f_sd_all (comparison grain scenario)
    print(f"  - MIRI F2550W (smin={sm_comp} μm, f_sd_all from time-evolved model)...")
    SED_tot_miri_smin001, flux_b_miri_smin001, MPerb_miri_smin001, A_sm_miri_smin001, Ns_all_miri_smin001, s_all_miri_smin001, \
        flux_b_miri_regime_smin001, wr_miri_smin001, grain_flux_miri_smin001, flux_r_miri_smin001, s_contrib_miri_smin001 = DustyMM_w_regime(
        sm_comp, 10**(dfrac_mcmc[0]), q_mcmc[0], rm, rw, rin, rout, f_sd_all, 
        wavelength_range=(21.0, 30.0),
        include_stellar=True,
        stellar_flux_jy=flux_nu_miri_regime_temp,
        wavelength_um=25.5,
        mass_earth_masses=m_t_all  # Use mass from sm_comp scenario
    )
    
    # JWST/MIRI F2300C filter regime (center 22.75 μm, bandwidth 5.5 μm) - computes SED and regime-specific OD(r)
    print("  - MIRI F2300C (22.75 μm, BW 5.5 μm)...")
    SED_tot_miri_2300, flux_b_miri_2300, MPerb_miri_2300, A_sm_miri_2300, Ns_all_miri_2300, s_all_miri_2300, \
        flux_b_miri_2300_regime, wr_miri_2300, grain_flux_miri_2300, flux_r_miri_2300, s_contrib_miri_2300 = DustyMM_w_regime(
        sm_mcmc[0], 10**(dfrac_mcmc[0]), q_mcmc[0], rm, rw, rin, rout, f_sd_mcmc, 
        wavelength_range=(20.0, 25.5),
        mass_earth_masses=m_t_mcmc
    )
    
    # JWST/MIRI F1550C filter regime (center 15.50 μm, bandwidth 0.9 μm) - computes SED and regime-specific OD(r)
    print("  - MIRI F1550C (15.50 μm, BW 0.9 μm)...")
    SED_tot_miri_1550, flux_b_miri_1550, MPerb_miri_1550, A_sm_miri_1550, Ns_all_miri_1550, s_all_miri_1550, \
        flux_b_miri_1550_regime, wr_miri_1550, grain_flux_miri_1550, flux_r_miri_1550, s_contrib_miri_1550 = DustyMM_w_regime(
        sm_mcmc[0], 10**(dfrac_mcmc[0]), q_mcmc[0], rm, rw, rin, rout, f_sd_mcmc, 
        wavelength_range=(15.05, 15.95),
        mass_earth_masses=m_t_mcmc
    )
    
    # Herschel Blue regime (80-130 microns)
    print("  - Herschel Blue (80-130 μm)...")
    SED_tot_herschel, flux_b_herschel, MPerb_herschel, A_sm_herschel, Ns_all_herschel, s_all_herschel, \
        flux_b_herschel_regime, wr_herschel, grain_flux_herschel, flux_r_herschel, s_contrib_herschel = DustyMM_w_regime(
        sm_mcmc[0], 10**(dfrac_mcmc[0]), q_mcmc[0], rm, rw, rin, rout, f_sd_mcmc, 
        wavelength_range=(80.0, 130.0),
        mass_earth_masses=m_t_mcmc
    )
    
    # ALMA Band 6 regime (~1.1-1.3 mm = 1100-1300 microns)
    print("  - ALMA Band 6 (1.1-1.3 mm)...")
    SED_tot_alma, flux_b_alma, MPerb_alma, A_sm_alma, Ns_all_alma, s_all_alma, \
        flux_b_alma_regime, wr_alma, grain_flux_alma, flux_r_alma, s_contrib_alma = DustyMM_w_regime(
        sm_mcmc[0], 10**(dfrac_mcmc[0]), q_mcmc[0], rm, rw, rin, rout, f_sd_mcmc, 
        wavelength_range=(1100.0, 1300.0),
        mass_earth_masses=m_t_mcmc
    )
    
    # Print diagnostics
    print("\n" + "="*70)
    print("GRAIN SIZE DIAGNOSTICS FOR EACH WAVELENGTH REGIME")
    print("="*70)
    
    # Calculate flux-weighted mean grain size for each regime
    def calculate_weighted_grain_size(grain_flux_dict):
        """Calculate flux-weighted mean grain size"""
        total_flux = 0
        weighted_sum = 0
        for s, flux in grain_flux_dict.items():
            flux_total = np.sum(flux)
            weighted_sum += s * flux_total
            total_flux += flux_total
        if total_flux > 0:
            return weighted_sum / total_flux
        else:
            return 0
    
    s_weighted_miri = calculate_weighted_grain_size(grain_flux_miri)
    s_weighted_miri_2300 = calculate_weighted_grain_size(grain_flux_miri_2300)
    s_weighted_miri_1550 = calculate_weighted_grain_size(grain_flux_miri_1550)
    s_weighted_herschel = calculate_weighted_grain_size(grain_flux_herschel)
    s_weighted_alma = calculate_weighted_grain_size(grain_flux_alma)
    
    print(f"\nMIRI F2550W (21-30 μm, full filter range) - Flux-weighted grain size:")
    print(f"  {s_weighted_miri:.4f} μm")
    
    print(f"\nMIRI F2300C (22.75 μm, BW 5.5 μm) - Flux-weighted grain size:")
    print(f"  {s_weighted_miri_2300:.4f} μm")
    
    print(f"\nMIRI F1550C (15.50 μm, BW 0.9 μm) - Flux-weighted grain size:")
    print(f"  {s_weighted_miri_1550:.4f} μm")
    
    print(f"\nHerschel Blue (80-130 μm) - Flux-weighted grain size:")
    print(f"  {s_weighted_herschel:.4f} μm")
    
    print(f"\nALMA B6 (1.1-1.3 mm) - Flux-weighted grain size:")
    print(f"  {s_weighted_alma:.4f} μm")
    print("="*70 + "\n")
    
    # Simple linear-log flux vs radius plot for MIRI, Herschel, and ALMA
    plt.figure(figsize=(12, 8))
    
    mask_miri = flux_r_miri > 0
    mask_miri_2300 = flux_r_miri_2300 > 0
    mask_herschel = flux_r_herschel > 0
    mask_alma = flux_r_alma > 0
    
    plt.semilogy(rbins_bm[mask_miri], flux_r_miri[mask_miri], 'b-', linewidth=3, 
               label=f'MIRI F2550W (21-30 μm, full filter range), peak={np.max(flux_r_miri):.2e} Jy', alpha=0.8)
    plt.semilogy(rbins_bm[mask_miri_2300], flux_r_miri_2300[mask_miri_2300], 'c--', linewidth=2.5, 
               label=f'MIRI F2300C (22.75 μm, BW 5.5 μm), peak={np.max(flux_r_miri_2300):.2e} Jy', alpha=0.8)
    plt.semilogy(rbins_bm[mask_herschel], flux_r_herschel[mask_herschel], 'g-', linewidth=3, 
               label=f'Herschel (80-130 μm), peak={np.max(flux_r_herschel):.2e} Jy', alpha=0.8)
    plt.semilogy(rbins_bm[mask_alma], flux_r_alma[mask_alma], 'r--', linewidth=3, 
               label=f'ALMA B6 (1.1-1.3 mm), peak={np.max(flux_r_alma):.2e} Jy', alpha=0.8)
    
    # Highlight mean belt location
    plt.axvline(rm, color='black', linestyle=':', linewidth=2.5, alpha=0.7, label=f'Mean belt radius (rm={rm:.1f} AU)')
    
    plt.xlabel('Radius (AU)', fontsize=13, fontweight='bold')
    plt.ylabel('Flux (Jy)', fontsize=13, fontweight='bold')
    plt.title(f'Flux vs Radius: MIRI, Herschel Blue, ALMA - {object}', fontsize=14, fontweight='bold')
    plt.xlim([np.min(rbins_bm), 200])
    plt.xscale('log')
    set_log_ylim_from_series(plt.gca(), [
        flux_r_miri[mask_miri],
        flux_r_miri_2300[mask_miri_2300],
        flux_r_herschel[mask_herschel],
        flux_r_alma[mask_alma],
    ])
    plt.legend(fontsize=12, loc='best', framealpha=0.95)
    plt.tight_layout()
    plt.savefig(version_dir + '/Flux_vs_radius_MIRI_ALMA_'+version+'_'+object+'_'+get_model_suffix()+'.pdf', dpi=150)
    plt.close()
    print(f"✓ Saved: Flux_vs_radius_MIRI_ALMA_*.pdf")
    
    # ===== GENERATE COMPARISON PLOTS WITH FOMALHAUT OBSERVATIONS =====
    try:
        obs_csv = './ImageAnalysis/fomalhaut_radial_profile.csv'
        if os.path.exists(obs_csv):
            obs_data = pd.read_csv(obs_csv)
            r_au_obs = obs_data['r_au'].values
            
            # Load flux data - mean flux is already in flux_jy_per_au column
            flux_mean = obs_data['flux_jy_per_au'].values
            
            # CSV std_flux_jy_per_au is propagated uncertainty: std_pix × √N / dr_AU
            # This is uncertainty on the MEAN, not azimuthal scatter
            # To show azimuthal variation (literature convention), recover pixel-level std:
            # std_azimuthal = std_flux_jy_per_au × √N_pix / √N_pix = std_flux_jy_per_annulus / dr_AU
            # OR equivalently: std_azimuthal = std_flux_jy_per_au × √N_pix
            npix = obs_data['npix_per_annulus'].values
            std_propagated = obs_data['std_flux_jy_per_au'].values  # Uncertainty on mean
            # Recover annulus-level scatter (before √N factor)
            flux_err = std_propagated * np.sqrt(np.maximum(npix, 1))  # Azimuthal brightness scatter
            
            # Compute median flux from median_flux_jy_per_pix 
            # median flux per annulus = median_flux_per_pix * npix / annulus_width
            # For Jy/AU normalization: median_flux_jy_per_pix * npix_per_annulus / (2*pi*r_au)
            flux_median = (obs_data['median_flux_jy_per_pix'].values * 
                          obs_data['npix_per_annulus'].values / (2 * np.pi * r_au_obs + 1e-10))
            
            # Filter to 5-300 AU
            mask_obs = (r_au_obs > 5) & (r_au_obs < 300)
            r_au_obs = r_au_obs[mask_obs]
            flux_mean = flux_mean[mask_obs]
            flux_median = flux_median[mask_obs]
            flux_err = flux_err[mask_obs]
            
            # Use flux_r_miri directly for comparison (MIRI F2550W 21-30 μm filtered model)
            # This is the same flux shown in Flux_radius_MIRI_bands plot
            # Extend model to 300 AU for full comparison
            mask_miri_300 = (rbins_bm >= 5) & (rbins_bm <= 300)
            comparison_r = rbins_bm[mask_miri_300]
            comparison_model = flux_r_miri[mask_miri_300]
            
            # Save model radial profile for comparison
            radial_profile_file = os.path.join(version_dir, f'radial_profile_{version}_miri.txt')
            
            # DIAGNOSTIC: Print consistency check
            try:
                print(f"\n✓ RADIAL PROFILE DIAGNOSTICS FOR {version}:")
                print(f"  Using flux_r_miri (MIRI F2550W 21-30 μm filtered model)")
                print(f"  Peak comparison_model: {np.max(comparison_model):.6e} Jy/AU")
                print(f"  Radial range: {np.min(comparison_r):.1f} - {np.max(comparison_r):.1f} AU")
                
                # Integrate radial profile
                radial_integrated = np.trapz(comparison_model * 2 * np.pi * comparison_r, comparison_r)
                print(f"  Integrated (∫ f(r)*2πr dr): {radial_integrated:.6e} Jy")
                
                # Try to extract scalar from variables if they're arrays
                sed_tot_val = float(np.atleast_1d(SED_tot_miri)[0]) if hasattr(SED_tot_miri, '__len__') else float(SED_tot_miri)
                regime_val = float(np.atleast_1d(flux_b_miri_regime)[0]) if hasattr(flux_b_miri_regime, '__len__') else float(flux_b_miri_regime)
                
                print(f"  SED_tot_miri (total model flux at 21-30μm): {sed_tot_val:.6e} Jy")
                print(f"  SED_tot_miri regime only (from DustyMM_w_regime return): {regime_val:.6e} Jy")
                if regime_val > 0:
                    ratio = radial_integrated / regime_val
                    print(f"  Ratio (integrated_radial / SED_regime): {ratio:.6e}")
                else:
                    print(f"  Ratio (integrated_radial / SED_regime): inf (SED_regime=0)")
            except Exception as diag_e:
                print(f"⚠ Diagnostic error: {diag_e}")
            
            np.savetxt(radial_profile_file, 
                      np.column_stack((comparison_r, comparison_model)),
                      header='radius_AU  flux_Jy_per_AU',
                      fmt='%.6e')
            
            # Create comparison figure with 3 panels: model, residual, and parent belt profile
            fig = plt.figure(figsize=(14, 10))
            gs = fig.add_gridspec(3, 1, height_ratios=[2, 1, 1], hspace=0.3)
            ax_main = fig.add_subplot(gs[0])
            ax_res = fig.add_subplot(gs[1], sharex=ax_main)
            ax_gauss = fig.add_subplot(gs[2], sharex=ax_main)
            
            # MAIN PLOT: Observations + Model
            # Add 1σ azimuthal brightness variation band
            flux_upper = flux_mean + flux_err
            flux_lower = flux_mean - flux_err
            flux_lower = np.maximum(flux_lower, 1e-5)  # Ensure positive values on log scale
            
            # Plot uncertainty band first so it doesn't hide the lines (increased alpha for visibility)
            ax_main.fill_between(r_au_obs, flux_lower, flux_upper,
                                 alpha=0.25, color='lightblue', zorder=1)
            
            # Plot mean flux (line only, no markers)
            ax_main.plot(r_au_obs, flux_mean, '-', color='navy', alpha=0.9, 
                        linewidth=2.5, label='Fomalhaut Observations - Mean (MIRI 25.5 μm, ±1σ azimuthal)', zorder=3)
            
            # Plot PSF-convolved model (same extraction method as observations)
            ax_main.plot(comparison_r, comparison_model, '-', color='red', alpha=0.85, linewidth=2.5,
                        label=f'Stardust {version} Model (MIRI F2550W 21-30 μm)', zorder=4)
            
            # Add belt edges (from semi-major axis a=136 AU, e=0.12)
            a_mean = 136.0  # AU
            e_belt = 0.12
            r_inner = a_mean * (1 - e_belt)  # Pericenter
            r_outer = a_mean * (1 + e_belt)  # Apocenter
            
            ax_main.axvline(rin, color='gray', linestyle=':', alpha=0.6, linewidth=1.5)
            ax_main.axvline(rm, color='darkblue', linestyle=':', alpha=0.6, linewidth=1.5)
            ax_main.axvline(rout, color='gray', linestyle=':', alpha=0.6, linewidth=1.5)
            
            ax_main.set_ylabel('Flux per unit radius (Jy/AU)', fontsize=12, fontweight='bold')
            ax_main.set_title(f'Fomalhaut `Radial Profile: Observations vs Stardust {version} Model', 
                             fontsize=13, fontweight='bold')
            ax_main.set_xlim(30, 300)
            ax_main.set_ylim(1e-4, None)
            ax_main.set_xscale('log')
            ax_main.set_yscale('log')
            ax_main.grid(True, alpha=0.3, linestyle='--', which='both')
            ax_main.legend(loc='upper right', fontsize=11, framealpha=0.95)
            
            # RESIDUAL PLOT (in sigma units)
            flux_obs_interp = np.interp(comparison_r, r_au_obs, flux_mean)
            flux_err_interp = np.interp(comparison_r, r_au_obs, flux_err)
            residuals_sigma = (comparison_model - flux_obs_interp) / np.maximum(flux_err_interp, 1e-30)
            ax_res.plot(comparison_r, residuals_sigma, '-', color='darkred', linewidth=2, label='Model residuals')
            ax_res.axhline(0, color='navy', linestyle='-', linewidth=1.5, alpha=0.7)
            ax_res.axhline(1, color='navy', linestyle='--', linewidth=1, alpha=0.5, label='±1σ')
            ax_res.axhline(-1, color='navy', linestyle='--', linewidth=1, alpha=0.5)
            ax_res.axhline(3, color='orange', linestyle=':', linewidth=1, alpha=0.3, label='±3σ')
            ax_res.axhline(-3, color='orange', linestyle=':', linewidth=1, alpha=0.3)
            ax_res.fill_between([30, 300], -1, 1, alpha=0.1, color='navy')
            
            ax_res.set_ylabel('Residual (σ)', fontsize=12, fontweight='bold')
            ax_res.set_xlim(30, 300)
            ax_res.set_ylim(-5, 5)
            ax_res.set_xscale('log')
            ax_res.grid(True, alpha=0.3, linestyle='--')
            ax_res.legend(loc='upper right', fontsize=10, framealpha=0.95)
            
            # PARENT BELT PROFILE (f_gauss)
            r_gauss = np.linspace(30, 300, 1000)
            gauss_profile = f_gauss(r_gauss)
            try:
                belt_label = f'Parent Belt Profile (Gaussian, σ={float(rw)*2.35482:.1f} AU)'
            except:
                belt_label = f'Parent Belt Profile (Gaussian)'
            ax_gauss.plot(r_gauss, gauss_profile, '-', color='purple', linewidth=2.5, 
                         label=belt_label)
            ax_gauss.fill_between(r_gauss, gauss_profile, alpha=0.2, color='purple')
            
            ax_gauss.set_xlabel('Stellar Distance (AU)', fontsize=12, fontweight='bold')
            ax_gauss.set_ylabel('Normalized Density', fontsize=12, fontweight='bold')
            ax_gauss.set_xlim(30, 300)
            ax_gauss.set_xscale('log')
            ax_gauss.grid(True, alpha=0.3, linestyle='--')
            ax_gauss.legend(loc='upper right', fontsize=10, framealpha=0.95)
            
            plt.tight_layout()
            comparison_pdf = os.path.join(version_dir, f'Fomalhaut_vs_Stardust_{version}_Comparison_MIRI.pdf')
            plt.savefig(comparison_pdf, dpi=300, bbox_inches='tight', format='pdf')
            print(f"✓ Saved observation comparison plot: {comparison_pdf}")
            plt.close()
            
            # ===== GENERATE COMPARISON PLOT IN MJy/sr (LITERATURE STANDARD) =====
            # Convert model from Jy/AU to MJy/sr
            # MJy/sr = Jy/AU / (1e6 × annulus_area_sr / radial_width_AU)
            # where annulus_area_sr = 2π × r_arcsec × dr_arcsec / (206265)²
            pix_arcsec = 0.11  # MIRI F2550W pixel scale
            distance_pc = 7.7  # Fomalhaut
            au_per_arcsec = distance_pc  # 1 arcsec at d pc = d AU
            dr_au = 1.0  # Model radial bin width in AU
            
            # For each radius in AU, compute annulus area in steradians
            r_arcsec_model = comparison_r / au_per_arcsec  # radius in arcsec
            dr_arcsec = dr_au / au_per_arcsec  # radial width in arcsec
            # Annulus area: 2π r dr in solid angle units
            annulus_area_sr_model = 2.0 * np.pi * r_arcsec_model * dr_arcsec / (206265.0 ** 2)
            
            # Convert model flux: Jy/AU → MJy/sr
            comparison_model_mjy_sr = (comparison_model / annulus_area_sr_model) / 1e6
            
            # Observations are already provided in native units - need to back-convert from Jy/AU
            # Using the same conversion parameters from the fomalhaut_fits_radial_profile.py script
            r_arcsec_obs = r_au_obs / au_per_arcsec
            dr_arcsec_obs = 1.0 / au_per_arcsec  # Assuming 1 AU bins in observations
            annulus_area_sr_obs = 2.0 * np.pi * r_arcsec_obs * dr_arcsec_obs / (206265.0 ** 2)
            
            # Back-convert observations: Jy/AU → MJy/sr
            flux_mean_mjy_sr = (flux_mean / annulus_area_sr_obs) / 1e6
            flux_err_mjy_sr = (flux_err / annulus_area_sr_obs) / 1e6
            flux_upper_mjy_sr = flux_mean_mjy_sr + flux_err_mjy_sr
            flux_lower_mjy_sr = np.maximum(flux_mean_mjy_sr - flux_err_mjy_sr, 1e-5)
            
            # ===== FLUX-SCALED MODEL (normalize to observed integrated flux) =====
            # Integrate observed flux over common radial range to get total flux
            # Use trapezoidal rule: ∫ f(r) × 2πr dr
            common_r_min = max(r_au_obs.min(), comparison_r.min())
            common_r_max = min(r_au_obs.max(), comparison_r.max())
            
            # Mask for common radial range
            mask_common_obs = (r_au_obs >= common_r_min) & (r_au_obs <= common_r_max)
            mask_common_model = (comparison_r >= common_r_min) & (comparison_r <= common_r_max)
            
            # Integrate observations: convert from Jy/AU back to total Jy
            # Jy = ∫ (Jy/AU) × 2πr dr (integrate flux density over annuli)
            r_obs_common = r_au_obs[mask_common_obs]
            flux_obs_common_jy_per_au = flux_mean[mask_common_obs]
            integrated_obs_jy = np.trapz(flux_obs_common_jy_per_au * 2.0 * np.pi * r_obs_common, r_obs_common)
            
            # Integrate model over same range
            r_model_common = comparison_r[mask_common_model]
            flux_model_common_jy_per_au = comparison_model[mask_common_model]
            integrated_model_jy = np.trapz(flux_model_common_jy_per_au * 2.0 * np.pi * r_model_common, r_model_common)
            
            # Compute scaling factor
            if integrated_model_jy > 0:
                flux_scale_factor = integrated_obs_jy / integrated_model_jy
            else:
                flux_scale_factor = 1.0
                print("⚠ Warning: Model integrated flux is zero, cannot scale")
            
            # Apply scaling to full model radial profile
            comparison_model_scaled_jy_per_au = comparison_model * flux_scale_factor
            comparison_model_scaled_mjy_sr = comparison_model_scaled_jy_per_au / annulus_area_sr_model / 1e6
            
            # Convert sm_comp comparison model to MJy/sr (extend to 300 AU same as main model)
            comparison_r_smin001 = rbins_bm[mask_miri_300]
            comparison_model_smin001 = flux_r_miri_smin001[mask_miri_300]
            r_arcsec_model_smin001 = comparison_r_smin001 / au_per_arcsec
            annulus_area_sr_model_smin001 = 2.0 * np.pi * r_arcsec_model_smin001 * dr_arcsec / (206265.0 ** 2)
            comparison_model_smin001_mjy_sr = (comparison_model_smin001 / annulus_area_sr_model_smin001) / 1e6
            
            # Compute flux scaling factor for sm_comp model
            mask_common_smin001 = (comparison_r_smin001 >= common_r_min) & (comparison_r_smin001 <= common_r_max)
            r_smin001_common = comparison_r_smin001[mask_common_smin001]
            flux_smin001_common_jy_per_au = comparison_model_smin001[mask_common_smin001]
            integrated_smin001_jy = np.trapz(flux_smin001_common_jy_per_au * 2.0 * np.pi * r_smin001_common, r_smin001_common)
            
            if integrated_smin001_jy > 0:
                flux_scale_factor_smin001 = integrated_obs_jy / integrated_smin001_jy
            else:
                flux_scale_factor_smin001 = 1.0
                print(f"⚠ Warning: sm_comp model integrated flux is zero, cannot scale")
            
            # Apply scaling to sm_comp model
            comparison_model_smin001_scaled_jy_per_au = comparison_model_smin001 * flux_scale_factor_smin001
            comparison_model_smin001_scaled_mjy_sr = comparison_model_smin001_scaled_jy_per_au / annulus_area_sr_model_smin001 / 1e6
            
            # Print diagnostics
            print(f"\n✓ FLUX SCALING DIAGNOSTICS:")
            print(f"  Common radial range: {common_r_min:.1f} - {common_r_max:.1f} AU")
            print(f"  Integrated observed flux: {integrated_obs_jy:.6e} Jy")
            print(f"  Integrated MCMC model flux: {integrated_model_jy:.6e} Jy")
            print(f"  MCMC scaling factor: {flux_scale_factor:.4f}")
            print(f"  Scaled MCMC model peak: {np.max(comparison_model_scaled_mjy_sr):.6e} MJy/sr")
            print(f"  Integrated sm_comp model flux: {integrated_smin001_jy:.6e} Jy")
            print(f"  sm_comp scaling factor: {flux_scale_factor_smin001:.4f}")
            print(f"  Scaled sm_comp model peak: {np.max(comparison_model_smin001_scaled_mjy_sr):.6e} MJy/sr")
            
            # Create comparison figure in MJy/sr units
            fig, ax_main = plt.subplots(figsize=(8, 4.8))
            
            # MAIN PLOT: Observations + Model in MJy/sr
            # Add 1σ azimuthal brightness variation band
            flux_upper_mjy_sr = flux_mean_mjy_sr + flux_err_mjy_sr
            flux_lower_mjy_sr = flux_mean_mjy_sr - flux_err_mjy_sr
            ax_main.fill_between(r_au_obs, flux_lower_mjy_sr, flux_upper_mjy_sr,
                                 alpha=0.3, color='navy')
            ax_main.plot(r_au_obs, flux_mean_mjy_sr, '-', color='navy', alpha=0.9, 
                        linewidth=2.5, label='F2550W MIRI Mean (±1σ)', zorder=3)
            ax_main.plot(comparison_r, comparison_model_mjy_sr, '-', color='red', alpha=0.85, linewidth=2.5,
                        label='Stardust (MCMC best-fit)', zorder=4)
            ax_main.plot(comparison_r, comparison_model_scaled_mjy_sr, '--', color='red', alpha=0.85, linewidth=2.5,
                        label='Stardust (MCMC scaled)', zorder=5)
            ax_main.plot(comparison_r_smin001, comparison_model_smin001_mjy_sr, '-', color='green', alpha=0.85, linewidth=2.5,
                        label=f'Stardust (smin={sm_comp} μm)', zorder=6)
            ax_main.plot(comparison_r_smin001, comparison_model_smin001_scaled_mjy_sr, '--', color='green', alpha=0.85, linewidth=2.5,
                        label=f'Stardust (smin={sm_comp} μm scaled)', zorder=7)
            
            # Add belt edges
            ax_main.axvline(r_inner, color='gray', linestyle=':', alpha=0.6, linewidth=1.5)
            ax_main.axvline(a_mean, color='darkblue', linestyle=':', alpha=0.6, linewidth=1.5)
            ax_main.axvline(r_outer, color='gray', linestyle=':', alpha=0.6, linewidth=1.5)
            
            ax_main.set_xlabel('Stellar Distance (AU)', fontsize=12, fontweight='bold')
            ax_main.set_ylabel('Surface Brightness (MJy/sr)', fontsize=12, fontweight='bold')
            ax_main.set_xlim(30, 300)
            ax_main.set_ylim(1e0, 5e3)
            ax_main.set_xscale('log')
            ax_main.set_yscale('log')
            ax_main.grid(True, alpha=0.3, linestyle='--', which='both')
            ax_main.legend(loc='upper right', fontsize=11, framealpha=0.95)
            
            plt.tight_layout()
            comparison_pdf_mjy = os.path.join(version_dir, f'Fomalhaut_vs_Stardust_{version}_Comparison_MIRI_MJy_sr_{comp}_.pdf')
            plt.savefig(comparison_pdf_mjy, dpi=300, bbox_inches='tight', format='pdf')
            print(f"✓ Saved MJy/sr comparison plot: {comparison_pdf_mjy}")
            plt.close()
            
        else:
            print(f"⚠ Observation file not found: {obs_csv}")
    except Exception as e:
        print(f"⚠ Could not generate comparison plot: {e}")
    
    # Calculate stellar flux contribution in each regime
    wl_miri_regime = wr[(wr >= 5) & (wr <= 28)]
    wl_herschel_regime = wr[(wr >= 80) & (wr <= 130)]
    wl_alma_regime = wr[(wr >= 1100) & (wr <= 1300)]
    
    flux_nu_miri_regime = np.mean(flux_nu[(wr >= 5) & (wr <= 28)])
    flux_nu_herschel_regime = np.mean(flux_nu[(wr >= 80) & (wr <= 130)])
    flux_nu_alma_regime = np.mean(flux_nu[(wr >= 1100) & (wr <= 1300)])
    
    # Create total flux (stellar + disc) vs radius plot
    plt.figure(figsize=(12, 8))
    
    # NOTE: MIRI flux_r_miri already includes stellar PSF contribution
    # For Herschel/ALMA, stellar contribution is negligible so we add constant stellar flux for reference
    flux_total_miri = flux_r_miri  # Already includes stellar PSF from DustyMM_w_regime
    flux_total_miri_2300 = flux_r_miri_2300 + flux_nu_miri_regime  # Add constant stellar for this band
    flux_total_herschel = flux_r_herschel + flux_nu_herschel_regime
    flux_total_alma = flux_r_alma + flux_nu_alma_regime
    
    mask_total_miri = flux_total_miri > 0
    mask_total_miri_2300 = flux_total_miri_2300 > 0
    mask_total_herschel = flux_total_herschel > 0
    mask_total_alma = flux_total_alma > 0
    
    plt.semilogy(rbins_bm[mask_total_miri], flux_total_miri[mask_total_miri], 'b-', linewidth=3, 
               label=f'MIRI F2550W (21-30 μm, full filter range), star+disc peak={np.max(flux_total_miri):.2e} Jy', alpha=0.8)
    plt.semilogy(rbins_bm[mask_total_miri_2300], flux_total_miri_2300[mask_total_miri_2300], 'c--', linewidth=2.5, 
               label=f'MIRI F2300C (22.75 μm, BW 5.5 μm), star+disc peak={np.max(flux_total_miri_2300):.2e} Jy', alpha=0.8)
    plt.semilogy(rbins_bm[mask_total_herschel], flux_total_herschel[mask_total_herschel], 'g-', linewidth=3, 
               label=f'Herschel Blue (80-130 μm), star+disc peak={np.max(flux_total_herschel):.2e} Jy', alpha=0.8)
    plt.semilogy(rbins_bm[mask_total_alma], flux_total_alma[mask_total_alma], 'r--', linewidth=3, 
               label=f'ALMA B6 (1.1-1.3 mm), star+disc peak={np.max(flux_total_alma):.2e} Jy', alpha=0.8)
    
    # Add horizontal lines showing stellar contribution
    plt.axhline(flux_nu_miri_regime, color='b', linestyle=':', linewidth=2, alpha=0.5, label=f'MIRI F2550W (21-30 μm, full filter range) stellar only: {flux_nu_miri_regime:.2e} Jy')
    plt.axhline(flux_nu_herschel_regime, color='g', linestyle=':', linewidth=2, alpha=0.5, label=f'Herschel stellar only: {flux_nu_herschel_regime:.2e} Jy')
    plt.axhline(flux_nu_alma_regime, color='r', linestyle=':', linewidth=2, alpha=0.5, label=f'ALMA stellar only: {flux_nu_alma_regime:.2e} Jy')
    
    # Highlight mean belt location
    plt.axvline(rm, color='black', linestyle=':', linewidth=2.5, alpha=0.7, label=f'Mean belt radius (rm={rm:.1f} AU)')
    
    plt.xlabel('Radius (AU)', fontsize=13, fontweight='bold')
    plt.ylabel('Flux (Jy)', fontsize=13, fontweight='bold')
    plt.title(f'Total Flux (Star + Disc) vs Radius: What Instruments See - {object}', fontsize=14, fontweight='bold')
    plt.xlim([np.min(rbins_bm), 200])
    set_log_ylim_from_series(plt.gca(), [
        flux_total_miri[mask_total_miri],
        flux_total_miri_2300[mask_total_miri_2300],
        flux_total_herschel[mask_total_herschel],
        flux_total_alma[mask_total_alma],
        [flux_nu_miri_regime, flux_nu_herschel_regime, flux_nu_alma_regime],
    ])
    plt.legend(fontsize=11, loc='best', framealpha=0.95, ncol=2)
    plt.tight_layout()
    plt.savefig(version_dir + '/Total_flux_vs_radius_MIRI_ALMA_'+version+'_'+object+'_'+get_model_suffix()+'.pdf', dpi=150)
    plt.close()
    print(f"✓ Saved: Total_flux_vs_radius_MIRI_ALMA_*.pdf (star + disc)")
    
    print("\n" + "="*70)
    print("GENERATING DIAGNOSTIC PLOTS")
    print("="*70)
    
    # Create plot showing grain size contribution to each regime
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Grain Size Distribution by Wavelength Regime - {object} ({get_model_suffix()})', 
                 fontsize=14, fontweight='bold')
    
    regimes = [
        (grain_flux_miri, 'MIRI F2550W (21-30 μm, full filter range)', s_weighted_miri, 'blue'),
        (grain_flux_miri_2300, 'MIRI F2300C (22.75 μm, BW 5.5 μm)', s_weighted_miri_2300, 'cyan'),
        (grain_flux_herschel, 'Herschel Blue (80-130 μm)', s_weighted_herschel, 'green'),
        (grain_flux_alma, 'ALMA B6 (1.1-1.3 mm)', s_weighted_alma, 'red')
    ]
    
    for ax_idx, (grain_flux, label, s_weighted, color) in enumerate(regimes):
        ax = axes[ax_idx // 2, ax_idx % 2]
        
        # Extract grain sizes and their total flux contribution
        sizes = []
        fluxes = []
        for s, flux in sorted(grain_flux.items()):
            sizes.append(s)
            fluxes.append(np.sum(flux))
        
        sizes = np.array(sizes)
        fluxes = np.array(fluxes)
        
        # Normalize for visualization
        fluxes_norm = fluxes / np.max(fluxes)
        
        ax.loglog(sizes, fluxes_norm, 'o-', color=color, linewidth=2, markersize=6, alpha=0.7, label='Flux distribution')
        ax.axvline(s_weighted, color=color, linestyle='--', linewidth=2.5, label=f'Weighted mean: {s_weighted:.2f} μm')
        ax.set_xlabel('Grain Size (μm)', fontsize=11)
        ax.set_ylabel('Normalized Flux Contribution', fontsize=11)
        ax.set_title(label, fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, which='both')
        ax.legend(fontsize=10)
        ax.set_ylim([1e-4, 1.5])
    
    plt.tight_layout()
    plt.savefig(version_dir + '/Grain_size_distribution_by_regime_'+version+'_'+object+'_'+get_model_suffix()+'.pdf', dpi=150)
    plt.close()
    print(f"✓ Saved: Grain_size_distribution_by_regime_*.pdf")
    
    sample_radii = np.linspace(rbins_bm[0], rbins_bm[-1], 8)
    smin_analysis = sm_mcmc[0]
    sample_sizes = np.logspace(np.log10(smin_analysis), 
                               np.log10(smin_analysis * 1e4), 6)
    
    # Create temperature vs grain size plot at select radii
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle(f'Grain Temperature vs Grain Size - {object} ({get_model_suffix()})', 
                 fontsize=14, fontweight='bold')
    
    for ax_idx, ax in enumerate(axes.flat):
        r_sample = sample_radii[ax_idx * 2] if ax_idx * 2 < len(sample_radii) else sample_radii[-1]
        
        temps = []
        for s in sample_sizes:
            T = Tg_sr(s, r_sample)
            temps.append(T if np.isscalar(T) else T[0])
        
        ax.loglog(sample_sizes * 1e4, temps, 'ko-', linewidth=2, markersize=8, label=f'r={r_sample:.1f} AU')
        ax.fill_between([21.0, 30.0], 1, 1e5, alpha=0.2, color='blue', label='MIRI F2550W (21-30 μm, full filter range)')
        ax.fill_between([20.0, 25.5], 1, 1e5, alpha=0.15, color='cyan', label='MIRI F2300C (22.75 μm, BW 5.5 μm)')
        ax.axvspan(1.1e-3, 1.3e-3, alpha=0.2, color='red', label='ALMA (1.1-1.3 mm)')
        ax.set_xlabel('Grain Size (μm)', fontsize=11)
        ax.set_ylabel('Temperature (K)', fontsize=11)
        ax.set_title(f'At Radius: {r_sample:.1f} AU', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, which='both')
        ax.legend(fontsize=9)
        ax.set_xlim([1e-2, 1e2])
        ax.set_ylim([10, 1000])
    
    plt.tight_layout()
    plt.savefig(version_dir + '/Temperature_vs_grain_size_'+version+'_'+object+'_'+get_model_suffix()+'.pdf', dpi=150)
    plt.close()
    print(f"✓ Saved: Temperature_vs_grain_size_*.pdf")
    
    # Additional diagnostic: Plot grain number density vs radius for key grain sizes
    print("\n" + "="*70)
    print("GRAIN DISTRIBUTION DIAGNOSTIC")
    print("="*70)
    
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle(f'Grain Number Distribution vs Radius - {object} ({get_model_suffix()})', 
                 fontsize=14, fontweight='bold')
    
    # Plot for grain sizes representative of each regime
    grain_sizes_to_plot = [
        (sm_mcmc[0] * 2, 'Small (MIRI-like)', 'blue'),
        (sm_mcmc[0] * 100, 'Medium', 'green'),
        (sm_mcmc[0] * 1000, 'Large (ALMA-like)', 'red'),
        (sm_mcmc[0] * 5000, 'Very large', 'purple')
    ]
    
    for ax_idx, (s_sample, label, color) in enumerate(grain_sizes_to_plot):
        ax = axes.flat[ax_idx]
        
        # Compute number distribution for this grain size
        dNb_sample = f_sd_mcmc(s_sample, rbins_bm).flatten()
        dNb_sample_norm = dNb_sample / np.max(dNb_sample) if np.max(dNb_sample) > 0 else dNb_sample
        
        ax.semilogy(rbins_bm, dNb_sample_norm, 'o-', color=color, linewidth=2.5, markersize=5, label=f's={s_sample:.2f} μm')
        ax.fill_between([50, 200], 1e-10, 1, alpha=0.15, color='gray', label='Main belt (50-200 AU)')
        ax.set_xlabel('Radius (AU)', fontsize=11)
        ax.set_ylabel('Normalized Grain Number Density', fontsize=11)
        ax.set_title(label, fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, which='both')
        ax.legend(fontsize=10)
        ax.set_xlim([np.min(rbins_bm), np.max(rbins_bm)])
        ax.set_ylim([1e-4, 1.5])
    
    plt.tight_layout()
    plt.savefig(version_dir + '/Grain_distribution_vs_radius_'+version+'_'+object+'_'+get_model_suffix()+'.pdf', dpi=150)
    plt.close()
    print(f"✓ Saved: Grain_distribution_vs_radius_*.pdf")
    
    # New diagnostic: Show temperature and flux scaling with radius
    print("\n" + "="*70)
    print("TEMPERATURE AND FLUX SCALING DIAGNOSTIC")
    print("="*70)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Temperature and Flux Scaling with Radius - {object} ({get_model_suffix()})', 
                 fontsize=14, fontweight='bold')
    
    sample_sizes_temp = [
        (sm_mcmc[0] * 2, 'Small (MIRI)', 'blue'),
        (sm_mcmc[0] * 1000, 'Large (ALMA)', 'red')
    ]
    
    # Top left: Temperature vs radius for different grain sizes
    ax1 = axes[0, 0]
    for s_sample, label, color in sample_sizes_temp:
        temps = []
        valid_radii = []
        for r in rbins_bm:
            T = Tg_sr(s_sample, r)
            if np.isscalar(T):
                temps.append(T)
                valid_radii.append(r)
            elif len(T) > 0:
                temps.append(T[0])
                valid_radii.append(r)
        ax1.semilogy(valid_radii, temps, 'o-', color=color, linewidth=2.5, markersize=5, label=label)
    ax1.fill_between([50, 200], 1, 1e4, alpha=0.15, color='gray', label='Main belt')
    ax1.set_xlabel('Radius (AU)', fontsize=11)
    ax1.set_ylabel('Grain Temperature (K)', fontsize=11)
    ax1.set_title('Equilibrium Temperature vs Radius', fontsize=11, fontweight='bold')
    ax1.grid(True, alpha=0.3, which='both')
    ax1.legend(fontsize=10)
    ax1.set_xlim([np.min(rbins_bm), np.max(rbins_bm)])
    
    # Top right: Blackbody flux scaling (T^4) vs radius
    ax2 = axes[0, 1]
    for s_sample, label, color in sample_sizes_temp:
        flux_scales = []
        valid_radii = []
        for r in rbins_bm:
            T = Tg_sr(s_sample, r)
            if np.isscalar(T):
                flux_scales.append(T**4)
                valid_radii.append(r)
            elif len(T) > 0:
                flux_scales.append(T[0]**4)
                valid_radii.append(r)
        flux_scales = np.array(flux_scales) / np.max(flux_scales)
        ax2.loglog(valid_radii, flux_scales, 'o-', color=color, linewidth=2.5, markersize=5, label=label)
    ax2.fill_between([50, 200], 1e-5, 1, alpha=0.15, color='gray', label='Main belt')
    ax2.set_xlabel('Radius (AU)', fontsize=11)
    ax2.set_ylabel('Blackbody Flux Scaling (T⁴, normalized)', fontsize=11)
    ax2.set_title('Flux Scaling with Temperature', fontsize=11, fontweight='bold')
    ax2.grid(True, alpha=0.3, which='both')
    ax2.legend(fontsize=10)
    ax2.set_xlim([np.min(rbins_bm), np.max(rbins_bm)])
    
    # Bottom left: Grain number density vs radius
    ax3 = axes[1, 0]
    for s_sample, label, color in sample_sizes_temp:
        dNb_sample = f_sd_mcmc(s_sample, rbins_bm).flatten()
        dNb_sample_positive = np.maximum(dNb_sample, 1e-30)  # Avoid log(0)
        ax3.semilogy(rbins_bm, dNb_sample_positive, 'o-', color=color, linewidth=2.5, markersize=5, label=label)
    ax3.fill_between([50, 200], 1e-40, 1e10, alpha=0.15, color='gray', label='Main belt')
    ax3.set_xlabel('Radius (AU)', fontsize=11)
    ax3.set_ylabel('Grain Number Density (arbitrary units)', fontsize=11)
    ax3.set_title('Grain Number Density vs Radius', fontsize=11, fontweight='bold')
    ax3.grid(True, alpha=0.3, which='both')
    ax3.legend(fontsize=10)
    ax3.set_xlim([np.min(rbins_bm), np.max(rbins_bm)])
    
    # Bottom right: Combined effect - flux per grain (T^4 × number density)
    ax4 = axes[1, 1]
    for s_sample, label, color in sample_sizes_temp:
        temps = []
        flux_scales = []
        grain_density = []
        valid_radii = []
        for r in rbins_bm:
            T = Tg_sr(s_sample, r)
            dNb = f_sd_mcmc(s_sample, r)
            if np.isscalar(T) and np.isscalar(dNb):
                temps.append(T)
                flux_scales.append(T**4 * dNb)
                grain_density.append(dNb)
                valid_radii.append(r)
            elif isinstance(T, np.ndarray) and isinstance(dNb, np.ndarray):
                if len(T) > 0 and len(dNb) > 0:
                    temps.append(T[0])
                    flux_scales.append(T[0]**4 * dNb[0])
                    grain_density.append(dNb[0])
                    valid_radii.append(r)
        flux_scales = np.array(flux_scales)
        flux_scales_positive = np.maximum(flux_scales, 1e-40)
        flux_scales_norm = flux_scales_positive / np.max(flux_scales_positive)
        ax4.loglog(valid_radii, flux_scales_norm, 'o-', color=color, linewidth=2.5, markersize=5, label=label)
    ax4.fill_between([50, 200], 1e-5, 1, alpha=0.15, color='gray', label='Main belt')
    ax4.set_xlabel('Radius (AU)', fontsize=11)
    ax4.set_ylabel('Combined Effect (T⁴ × N, normalized)', fontsize=11)
    ax4.set_title('Expected Flux ∝ Temperature⁴ × Grain Density', fontsize=11, fontweight='bold')
    ax4.grid(True, alpha=0.3, which='both')
    ax4.legend(fontsize=10)
    ax4.set_xlim([np.min(rbins_bm), np.max(rbins_bm)])
    
    plt.tight_layout()
    plt.savefig(version_dir + '/Temperature_flux_scaling_'+version+'_'+object+'_'+get_model_suffix()+'.pdf', dpi=150)
    plt.close()
    print(f"✓ Saved: Temperature_flux_scaling_*.pdf")
    
    # Diagnostic: Grain lifetime analysis
    print("\n" + "="*70)
    print("GRAIN LIFETIME AND COLLISION DIAGNOSTICS")
    print("="*70)
    
    # Recreate sm_mask for access to s_gs range (use MCMC minimum grain size)
    sm_mask_local = s_gs >= sm_mcmc[0]
    
    # Use grain sizes that are within the interpolation range
    grain_sizes_lifetime = [
        (sm_mcmc[0] * 2, 'Small (MIRI-like ~45 μm)', 'blue'),
        (sm_mcmc[0] * 50, 'Medium (~500 μm)', 'green'),
        (min(sm_mcmc[0] * 1000, 5000), 'Large (ALMA-like ~800 μm)', 'red'),  # Cap at max available
    ]
    
    for s_sample, label, color in grain_sizes_lifetime:
        dNb_density = f_sd_mcmc(s_sample, rbins_bm).flatten()
        dNb_density_positive = np.maximum(dNb_density, 1e-40)
        ax.semilogy(rbins_bm, dNb_density_positive, 'o-', color=color, linewidth=2.5, markersize=4, label=label, alpha=0.8)
    
    ax.axvline(rm, color='green', linestyle=':', linewidth=2.5, alpha=0.7, label=f'Mean belt (rm={rm:.1f} AU)')
    ax.fill_between([rm - 20, rm + 20], 1e-40, 1e10, alpha=0.1, color='green')
    ax.set_xlabel('Radius (AU)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Grain Number Density', fontsize=12, fontweight='bold')
    ax.set_title(f'Total Grain Number Density vs Radius - {object}', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=11, loc='best')
    ax.set_xlim([np.min(rbins_bm), 200])
    
    plt.tight_layout()
    plt.savefig(version_dir + '/Grain_number_density_vs_radius_'+version+'_'+object+'_'+get_model_suffix()+'.pdf', dpi=150)
    plt.close()
    print(f"✓ Saved: Grain_number_density_vs_radius_*.pdf")
    
    # Plot 2: PR drag timescale vs Collision timescale
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Get valid grain size range from s_gs where Qpr_s is defined
    s_gs_min = np.min(s_gs[sm_mask_local])
    s_gs_max = np.max(s_gs[sm_mask_local])
    
    for s_sample, label, color in grain_sizes_lifetime:
        # Clip grain size to valid interpolation range
        s_sample_clipped = np.clip(s_sample, s_gs_min, s_gs_max)
        
        # PR drag timescale: t_PR = a / |beta * c / (2 * L_star / r^2)|
        # where beta = be_s (computed earlier in main code)
        # For this grain size, compute be value
        be_sample = 0.574 * Ls * Qpr_s(s_sample_clipped) / (Ms * rho * s_sample_clipped)
        
        if be_sample > 0:
            # PR timescale ~ r / (beta * c) roughly, or more precisely relates to orbital decay
            # t_PR ~ 2 * r^2 / (3 * beta * c) for particles in circular orbits
            t_pr_array = []
            valid_radii = []
            
            for r in rbins_bm:
                if r > 0 and be_sample > 0:
                    # Characteristic timescale for PR drag: t ~ r / (v_orbital * beta)
                    # Simplified: t_PR ~ (r in cm) / (c * beta)
                    r_cm = r * au
                    v_orb = np.sqrt(G * Ms / (r_cm * 1e-2))  # orbital velocity in cm/s
                    t_pr = r_cm / (c * be_sample) / (365.25 * 24 * 3600)  # convert to years
                    if t_pr > 0:
                        t_pr_array.append(t_pr)
                        valid_radii.append(r)
            
            if len(t_pr_array) > 0:
                ax.semilogy(valid_radii, t_pr_array, 'o-', color=color, linewidth=2.5, markersize=4, 
                          label=f'{label} (PR drag)', alpha=0.7)
    
    # Add collision timescale reference (constant for illustration)
    t_coll_ref = 1e6  # approximate collision timescale in years
    ax.axhline(t_coll_ref, color='black', linestyle='--', linewidth=2, alpha=0.5, label=f'Collision timescale ~{t_coll_ref:.0e} yr (approx)')
    ax.axvline(rm, color='green', linestyle=':', linewidth=2.5, alpha=0.7, label=f'Mean belt (rm={rm:.1f} AU)')
    
    ax.set_xlabel('Radius (AU)', fontsize=12, fontweight='bold')
    ax.set_ylabel('PR Drag Timescale (years)', fontsize=12, fontweight='bold')
    ax.set_title(f'PR Drag Timescale vs Radius - {object}', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=10, loc='best')
    ax.set_xlim([np.min(rbins_bm), 200])
    
    plt.tight_layout()
    plt.savefig(version_dir + '/PR_drag_timescale_vs_radius_'+version+'_'+object+'_'+get_model_suffix()+'.pdf', dpi=150)
    plt.close()
    print(f"✓ Saved: PR_drag_timescale_vs_radius_*.pdf")
    
    # Plot 3: Grain survival probability (based on relative timescales)
    fig, ax = plt.subplots(figsize=(12, 7))
    
    for s_sample, label, color in grain_sizes_lifetime:
        be_sample = 0.574 * Ls * Qpr_s(s_sample) / (Ms * rho * s_sample)
        
        if be_sample > 0:
            survival_factor = []
            valid_radii = []
            
            for r in rbins_bm:
                if r > 0:
                    r_cm = r * au
                    # PR timescale
                    t_pr = r_cm / (c * be_sample)
                    
                    # Collision timescale (simplified: depends on grain density and collision cross-section)
                    dNb = f_sd_mcmc(s_sample, r)
                    dNb_val = dNb if np.isscalar(dNb) else dNb[0] if len(np.atleast_1d(dNb)) > 0 else 1e-30
                    
                    # Simplified collision timescale: t_coll ~ 1 / (n * sigma * v)
                    sigma = np.pi * (s_sample * 1e-4) ** 2  # cm^2
                    v_rel = np.sqrt(G * Ms / (r_cm * 1e-2))  # relative velocity ~ orbital velocity
                    
                    if dNb_val > 0 and v_rel > 0:
                        t_coll = 1.0 / (dNb_val * sigma * v_rel)
                        # Survival factor: if t_PR < t_coll, grain drifts out before collision
                        survival = t_pr / (t_coll + t_pr)  # normalized: 0=collisions dominant, 1=PR drag dominant
                        survival_factor.append(survival)
                        valid_radii.append(r)
            
            if len(survival_factor) > 0:
                ax.plot(valid_radii, survival_factor, 'o-', color=color, linewidth=2.5, markersize=4, 
                       label=label, alpha=0.8)
    
    ax.axvline(rm, color='green', linestyle=':', linewidth=2.5, alpha=0.7, label=f'Mean belt (rm={rm:.1f} AU)')
    ax.fill_between([rm - 20, rm + 20], 0, 1, alpha=0.1, color='green')
    ax.axhline(0.5, color='black', linestyle='--', linewidth=1.5, alpha=0.5)
    ax.set_xlabel('Radius (AU)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Survival Factor (0=collisions dominant, 1=PR drag dominant)', fontsize=12, fontweight='bold')
    ax.set_title(f'Grain Survival: PR Drag vs Collisions - {object}', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=10, loc='best')
    ax.set_xlim([np.min(rbins_bm), 200])
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(version_dir + '/Grain_survival_PR_vs_collisions_'+version+'_'+object+'_'+get_model_suffix()+'.pdf', dpi=150)
    plt.close()
    print(f"✓ Saved: Grain_survival_PR_vs_collisions_*.pdf")
    print("="*70 + "\n")
    
    # Plot Flux(ν) as a function of radius for MIRI vs ALMA
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Flux vs Radius by Wavelength Regime - {object} ({get_model_suffix()})', fontsize=14, fontweight='bold')
    
    # Left: MIRI Flux(r)
    ax1 = axes[0]
    mask_miri = flux_r_miri > 0
    ax1.semilogy(rbins_bm[mask_miri], flux_r_miri[mask_miri], 'b-', linewidth=2.5, marker='o', markersize=5, label='MIRI (21-30 μm, full filter range)')
    ax1.set_xlabel('Radius (AU)', fontsize=12)
    ax1.set_ylabel('Flux (Jy)', fontsize=12)
    ax1.set_title('JWST/MIRI Regime', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, which='both')
    ax1.legend(fontsize=11)
    ax1.set_xlim([np.min(rbins_bm), np.max(rbins_bm)])
    set_log_ylim_from_series(ax1, [flux_r_miri[mask_miri]])
    
    # Right: ALMA Flux(r)
    ax2 = axes[1]
    mask_alma = flux_r_alma > 0
    ax2.semilogy(rbins_bm[mask_alma], flux_r_alma[mask_alma], 'r-', linewidth=2.5, marker='s', markersize=5, label='ALMA B6 (1.1-1.3 mm)')
    ax2.set_xlabel('Radius (AU)', fontsize=12)
    ax2.set_ylabel('Flux (Jy)', fontsize=12)
    ax2.set_title('ALMA Band 6 Regime', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, which='both')
    ax2.legend(fontsize=11)
    ax2.set_xlim([np.min(rbins_bm), np.max(rbins_bm)])
    set_log_ylim_from_series(ax2, [flux_r_alma[mask_alma]])
    
    plt.tight_layout()
    plt.savefig(version_dir + '/Flux_radius_MIRI_vs_ALMA_'+version+'_'+object+'_'+get_model_suffix()+'.pdf', dpi=150)
    plt.close()
    print(f"✓ Saved: Flux_radius_MIRI_vs_ALMA_*.pdf")
    
    # Combined Flux(r) comparison
    plt.figure(figsize=(12, 6))
    mask_miri = flux_r_miri > 0
    mask_miri_2300 = flux_r_miri_2300 > 0
    mask_herschel = flux_r_herschel > 0
    mask_alma = flux_r_alma > 0
    
    plt.semilogy(rbins_bm[mask_miri], flux_r_miri[mask_miri], 'b-', linewidth=2.5, marker='o', markersize=4, label='MIRI F2550W (21-30 μm, full filter range)', alpha=0.8)
    plt.semilogy(rbins_bm[mask_miri_2300], flux_r_miri_2300[mask_miri_2300], 'c--', linewidth=2.5, marker='D', markersize=4, label='MIRI F2300C (22.75 μm, BW 5.5 μm)', alpha=0.8)
    plt.semilogy(rbins_bm[mask_herschel], flux_r_herschel[mask_herschel], 'g-', linewidth=2.5, marker='^', markersize=4, label='Herschel Blue (80-130 μm)', alpha=0.8)
    plt.semilogy(rbins_bm[mask_alma], flux_r_alma[mask_alma], 'r-', linewidth=2.5, marker='s', markersize=4, label='ALMA B6 (1.1-1.3 mm)', alpha=0.8)
    
    plt.xlabel('Radius (AU)', fontsize=12)
    plt.ylabel('Flux (Jy)', fontsize=12)
    plt.title(f'Filtered Flux vs Radius Comparison - {object} ({get_model_suffix()})', fontsize=13)
    plt.grid(True, alpha=0.3, which='both')
    plt.legend(fontsize=11, loc='best')
    plt.xlim([np.min(rbins_bm), np.max(rbins_bm)])
    set_log_ylim_from_series(plt.gca(), [
        flux_r_miri[mask_miri],
        flux_r_miri_2300[mask_miri_2300],
        flux_r_herschel[mask_herschel],
        flux_r_alma[mask_alma],
    ])
    plt.tight_layout()
    plt.savefig(version_dir + '/Flux_radius_all_regimes_'+version+'_'+object+'_'+get_model_suffix()+'.pdf', dpi=150)
    plt.close()
    print(f"✓ Saved: Flux_radius_all_regimes_*.pdf")
    
    # # MIRI PSF beam solid angles (Gaussian: Omega = pi * FWHM^2 / (4*ln2))
    # # JWST FWHM ~ 0.033 * lambda_um arcsec (diffraction limit, D=6.5m)
    # # F1550C: FWHM ~ 0.49 arcsec
    # # F2300C: FWHM ~ 0.72 arcsec  
    # # F2550W: FWHM ~ 0.80 arcsec
    # arcsec_to_rad = 4.848e-6  # radians per arcsec

    # fwhm_1550 = 0.49 * arcsec_to_rad  # radians
    # fwhm_2300 = 0.72 * arcsec_to_rad  # radians
    # fwhm_2550 = 0.80 * arcsec_to_rad  # radians

    # import numpy as np
    # Omega_1550 = np.pi * fwhm_1550**2 / (4 * np.log(2))  # ~2.44e-11 sr
    # Omega_2300 = np.pi * fwhm_2300**2 / (4 * np.log(2))  # ~5.27e-11 sr
    # Omega_2550 = np.pi * fwhm_2550**2 / (4 * np.log(2))  # ~6.50e-11 sr

    # # Use radial bins in AU
    # rbins_au = rbins_bm

    # # Define masks for positive flux values
    mask_miri_1550 = flux_r_miri_1550 > 0
    mask_miri_2300 = flux_r_miri_2300 > 0
    mask_miri      = flux_r_miri > 0

    # -----------------------------------------------------------------
    # Full 2D PSF convolution pipeline for F2550W
    # Pipeline:
    #   1. Project 1D radial model onto a 2D surface-brightness image at
    #      MIRI pixel scale, with disc inclination & PA applied.
    #   2. Convolve 2D image with a 2D Gaussian PSF kernel
    #      (FWHM from WebbPSF: 0.804 arcsec at F2550W).
    #   3. Extract 1D profile from the convolved image using the same
    #      deprojected-elliptical-annulus method as the observed data.
    #
    # Disc geometry (Matra+2025 / Holland+2017):
    #   Inclination = 65.6 deg,  PA = 337.9 deg (east of north)
    # -----------------------------------------------------------------
    from scipy.ndimage import gaussian_filter as _gauss2d
    from scipy.interpolate import interp1d as _interp1d_conv

    _inc_deg  = 65.6          # disc inclination [deg]
    _pa_deg   = 337.9         # disc position angle east of north [deg]
    _pix_arcsec = 0.11        # MIRI F2550W native pixel scale [arcsec/pix]
    _psf_fwhm_arcsec = 0.804  # MIRI F2550W PSF FWHM from WebbPSF [arcsec]
    _psf_fwhm_au     = _psf_fwhm_arcsec * dpc

    # ---- 1. Build 2D model image ----------------------------------------
    # Image size: cover rbins_bm extent + generous padding, in arcsec
    _r_max_arcsec = (np.max(rbins_bm) + 20.0) / dpc   # arcsec
    _n_half       = int(np.ceil(_r_max_arcsec / _pix_arcsec)) + 5
    _n_pix        = 2 * _n_half + 1
    _cx = _cy_img = _n_half   # image centre pixel

    # Pixel coordinate grids
    _yy, _xx  = np.indices((_n_pix, _n_pix))
    _dx       = (_xx - _cx) * _pix_arcsec   # arcsec, x east (+)
    _dy       = (_yy - _cy_img) * _pix_arcsec  # arcsec, y north (+)

    # Rotate to disc frame: major axis along PA
    _theta    = np.deg2rad(90.0 - _pa_deg)   # PA east-of-north → angle from +x CCW
    _cos_t    = np.cos(_theta)
    _sin_t    = np.sin(_theta)
    _x_maj    =  _dx * _cos_t + _dy * _sin_t
    _y_min    = -_dx * _sin_t + _dy * _cos_t

    # Deproject minor axis by cos(inclination) → deprojected radius [arcsec]
    _cos_i    = np.cos(np.deg2rad(_inc_deg))
    _r_deproj_arcsec = np.sqrt(_x_maj**2 + (_y_min / _cos_i)**2)
    _r_deproj_au     = _r_deproj_arcsec * dpc   # au

    # Interpolate model flux onto every pixel via its deprojected radius
    # flux_r_miri is flux per radial bin (Jy); treat as surface brightness ~ flux/bin
    _flux_interp = _interp1d_conv(rbins_bm, flux_r_miri, kind='linear',
                                   bounds_error=False, fill_value=0.0)
    _model_2d    = _flux_interp(_r_deproj_au)
    _model_2d    = np.maximum(_model_2d, 0.0)

    # ---- 2. Convolve with 2D Gaussian PSF ----------------------------------
    _psf_sigma_pix = (_psf_fwhm_arcsec / _pix_arcsec) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    _model_2d_conv = _gauss2d(_model_2d, sigma=_psf_sigma_pix)

    # ---- Save 2D images as PDF side-by-side comparison (log stretch) ------
    _stem = version_dir + '/MIRI_F2550W_2Dmodel_' + version + '_' + object + '_' + get_model_suffix()
    _vmin = np.nanpercentile(_model_2d[_model_2d > 0], 1)  if np.any(_model_2d > 0) else 1e-30
    _vmax = np.nanpercentile(_model_2d[_model_2d > 0], 99) if np.any(_model_2d > 0) else 1.0
    _norm = plt.matplotlib.colors.LogNorm(vmin=_vmin, vmax=_vmax)
    _extent_arcsec = np.array([-_cx, _n_pix - _cx - 1,
                                -_cy_img, _n_pix - _cy_img - 1]) * _pix_arcsec

    fig2d, (ax2d_l, ax2d_r) = plt.subplots(1, 2, figsize=(14, 6),
                                             constrained_layout=True)
    fig2d.suptitle(f'MIRI F2550W 2D Disc Model — {object} ({get_model_suffix()})',
                   fontsize=13, fontweight='bold')

    im_l = ax2d_l.imshow(_model_2d, origin='lower', norm=_norm,
                          extent=_extent_arcsec, cmap='inferno', aspect='equal')
    ax2d_l.set_title('Unconvolved model', fontsize=11)
    ax2d_l.set_xlabel('Δ RA [arcsec]', fontsize=10)
    ax2d_l.set_ylabel('Δ Dec [arcsec]', fontsize=10)
    plt.colorbar(im_l, ax=ax2d_l, label='Flux (Jy/bin)', fraction=0.046, pad=0.04)

    im_r = ax2d_r.imshow(_model_2d_conv, origin='lower', norm=_norm,
                          extent=_extent_arcsec, cmap='inferno', aspect='equal')
    ax2d_r.set_title(f'PSF-convolved (FWHM={_psf_fwhm_arcsec:.2f}″)', fontsize=11)
    ax2d_r.set_xlabel('Δ RA [arcsec]', fontsize=10)
    ax2d_r.set_ylabel('Δ Dec [arcsec]', fontsize=10)
    plt.colorbar(im_r, ax=ax2d_r, label='Flux (Jy/bin)', fraction=0.046, pad=0.04)

    fig2d.savefig(_stem + '.pdf', dpi=150)
    plt.close(fig2d)
    print(f"✓ Saved: MIRI_F2550W_2Dmodel_*.pdf")

    # ---- 3. Extract 1D profile (same deprojected-annulus method as obs) ----
    _dr_au   = hd_bs              # au, match model radial bin size
    _dr_arcsec = _dr_au / dpc
    _dr_pix    = _dr_arcsec / _pix_arcsec

    _r_edges_au = np.arange(0.0, np.max(rbins_bm) + _dr_au, _dr_au)
    _r_cen_au   = 0.5 * (_r_edges_au[:-1] + _r_edges_au[1:])
    _r_edges_pix = _r_edges_au / dpc / _pix_arcsec   # convert to pix in deprojected frame

    _conv_profile = np.zeros(len(_r_cen_au))
    for _i in range(len(_r_cen_au)):
        _annulus = (_r_deproj_arcsec / _pix_arcsec >= _r_edges_pix[_i]) & \
                   (_r_deproj_arcsec / _pix_arcsec <  _r_edges_pix[_i + 1])
        if np.any(_annulus):
            _conv_profile[_i] = np.mean(_model_2d_conv[_annulus])

    # Only keep radii that overlap with the model extent
    _conv_mask = (_r_cen_au >= np.min(rbins_bm)) & (_conv_profile > 0)

    plt.figure(figsize=(12, 6))

    plt.semilogy(rbins_bm[mask_miri],         flux_r_miri[mask_miri],               'b-',  linewidth=2.5, label='MIRI F2550W model (21-30 μm, full filter range)', alpha=0.85)
    plt.semilogy(_r_cen_au[_conv_mask],       _conv_profile[_conv_mask],             'b--', linewidth=2.0,
                 label=f'MIRI F2550W convolved 2D→1D (PSF FWHM={_psf_fwhm_arcsec:.2f}″ = {_psf_fwhm_au:.1f} au)', alpha=0.85)
    # Highlight mean belt location
    plt.axvline(rm, color='black', linestyle=':', linewidth=2.5, alpha=0.7, label=f'Mean belt radius (rm={rm:.1f} AU)')
    
    plt.xlabel('Radial Distance (AU)', fontsize=12, fontweight='bold')
    plt.ylabel('Flux (Jy)', fontsize=12, fontweight='bold')
    plt.title(f'MIRI Filter Comparison: Flux vs Radius - {object} ({get_model_suffix()})', fontsize=13, fontweight='bold')
    plt.xscale('log')
    plt.grid(True, alpha=0.3, which='both')
    plt.legend(fontsize=11, loc='best')
    plt.xlim([20, 200])
    plt.ylim([1e-4, 1e-1])
    plt.tight_layout()
    plt.savefig(version_dir + '/Flux_radius_MIRI_bands_'+version+'_'+object+'_'+get_model_suffix()+'.pdf', dpi=150)
    plt.close()
    print(f"✓ Saved: Flux_radius_MIRI_bands_*.pdf")
    
    # Save radial profile data for comparison plots
    np.savetxt(version_dir + f'/radial_profile_miri_{version}.txt', 
               np.column_stack((rbins_bm[mask_miri], flux_r_miri[mask_miri])),
               header='radius_AU  flux_Jy_per_AU', fmt='%.6f')
    print(f"✓ Saved: radial_profile_miri_{version}.txt")
    
    print("\n" + "="*70)
    print("Wavelength regime analysis complete!")
    print("  - Flux profile plots saved (Flux vs Radius for MIRI, ALMA, and Full)")
    print("  - Dedicated MIRI filter comparison plot saved")
    print("  - SED comparison plot saved")
    print("="*70 + "\n")

    # # ========================================================================
    # # COLLISION METHOD COMPARISON (Optional)
    # # ========================================================================
    # if COMPARE_COLLISION_METHODS:
    #     print("\n" + "="*80)
    #     print("INITIATING COLLISION MODEL COMPARISON")
    #     print("="*80)
    
    #     try:
    #         from collision_method_comparison import compare_methods
        
    #         # Use the same inputs as the main analysis
    #         active_mask_compare = be_mask & (s_gs >= s_min_ml)
        
    #         comparison_results = compare_methods(
    #             prob_densities_time[:, active_mask_compare, :],  # pd_grt
    #             s_gs[active_mask_compare],  # sgs
    #             10**(dfrac_o_ml),  # m_o
    #             q_ml,  # q
    #             timesteps,
    #             Age / 1e6,  # Convert years to Myr
    #             Ms,
    #             rho,
    #             Ls,
    #             rbins_bm,
    #             hd_bs,
    #             Qpr_s,
    #             au,
    #             mu,
    #             be_s[active_mask_compare]  # be_values
    #         )
        
    #         print("\n✓ Comparison completed successfully!")
    #         print("  Results saved to: collision_method_comparison.png")
        
    #     except ImportError as e:
    #         print(f"\n✗ Could not import comparison module: {e}")
    #         print("  Make sure collision_method_comparison.py is in the same directory")
    #     except Exception as e:
    #         print(f"\n✗ Comparison failed with error: {e}")
    #         import traceback
    #         traceback.print_exc()

    # # ========================================================================