#!/usr/bin/env python3
#!/usr/bin/env bash
# -*- coding: utf-8 -*-
"""
    Created on Thur 9 Jan 2021
    Latest Version: Wed 15 Oct 2025  
    
    @author: Shane
    
    1-Dimensional model of debris discs
    Grains affected by radiation pressure (using beta = Frad/Fgrav)
        + PR Effect compared with collisional time dependent on optical depth
    Optical Constants for grain: miepython
    """

#libraries
import miepython as mpy
import re
import pandas as pd
import astropy
from astropy.io import ascii
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.ticker import ScalarFormatter, FixedFormatter, FuncFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable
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
from joblib import Parallel, delayed
from scipy.integrate import quad, simps, trapz
import scipy.stats as st
from scipy.special import logit, expit
from scipy.interpolate import CubicSpline
import scipy.optimize as op
from csaps import csaps
#import fast_histrogram
from fast_histogram import histogram1d, histogram2d
import emcee
import corner
#import h5py
import numba
from numba import njit, jit, prange
from multiprocessing import Pool
from multiprocessing import cpu_count
from matplotlib.colors import PowerNorm
from scipy.integrate import solve_ivp
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d, gaussian_filter
from matplotlib.ticker import LogLocator, LogFormatterMathtext


# Set environment variables
#os.environ['OMPI_COMM_WORLD_SIZE'] = '10'
#os.environ['OMPI_COMM_WORLD_RANK'] = '0'
os.environ['OMP_NUM_THREADS'] = '1'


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

#get current directory
direc = os.getcwd()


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
    
    return [rd,tht,ti] #rd: radial distance(au), tht: angle values (radians), ti: time [years]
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

###-probability of finding grain at r, accepting an array of beta values ####
def prob_grain_rp_ar(be_values, rp, Ms):
    # Input values:
    # be_values: array-like, beta values [-]
    # rp: initial periastron distance [au]
    # Ms: mass of the star [solar masses]
    # Returns:
    # g_prob: probability of finding beta sized grains as a function of 'r'

    # Constants
    hd_max = 1600  # Maximum radial distance: typically 1000 au
    
    #Convert rp to an integer
    rp = int(rp)

    # Initialize result array
    g_prob_all = np.zeros((len(be_values), hd_max))
    
   
    
    for i, be in enumerate(be_values):
        if be < 0.5: #unbound grains
            # Calculate eccentricity
            e = be / (1 - be)

            # Calculate semi-major axis
            a = rp / (1 - e)

            # Calculate semi-minor axis
            b = a * math.sqrt(1 - e ** 2)

            # Calculate apostron distance
            ra = a * (1 + e)

            # Calculate period of grain
            P = a ** (3 / 2) * Ms ** (-0.5)

            # Find inner values dependent on where rp lies | r_in: innermost bin value, r_min: actual rp
            if rp % math.ceil(rp) == 0:
                r_in = rp
                r_min = rp
            else:
                r_in = math.ceil(rp)
                r_min = rp

            # Find outer values dependent on where ra lies | r_out: outermost bin value, r_out: actual ra
            if ra > hd_max:
                # The ra value is beyond the scope of the model, therefore maximum radial value is hd_max
                r_out = hd_max
                r_max = hd_max
                

                # Define radial values between r_in and r_out
                rad = np.linspace(r_in, r_out, r_out - r_in + 1)

                # Add true r_min
                if r_in != rp:
                    rad = np.insert(rad, 0, r_min)

            else:
                r_out = math.floor(ra)
                r_max = ra
                

                # Define radial values between r_in and r_out
                rad = np.linspace(r_in, r_out, r_out - r_in + 1)

                # Add true r_max
                if r_out != r_max:
                    rad = np.append(rad, r_max)

                # Add true r_min
                if r_in != rp:
                    rad = np.insert(rad, 0, r_min)

            # Determine angles th1 and th2 at radial values
            th1 = np.arccos(np.round((a * (1 - e ** 2) / rad[:-1] - 1) / e, 8))
            th2 = np.arccos(np.round((a * (1 - e ** 2) / rad[1:] - 1) / e, 8))

            # Find difference between th1 and th2
            dth = (th2 - th1)

            # Find the time taken from th1 to th2
            dt_i = np.multiply(dth, P * rad[:-1] ** 2 / (a * b * 2 * math.pi))

            # Fill remaining radial values in spatial model with zeros
            inn_o = np.zeros(np.int64(np.floor(rp)))
            out_o = np.zeros(np.int64(hd_max - np.ceil(r_max)))
            g_r = np.concatenate((inn_o, dt_i, out_o), axis=None)

            # Calculate probability of finding grain at a specific location
            g_prob = g_r / np.sum(g_r)

            g_prob_all[i, :len(g_prob)] = g_prob
        
        if be >= 0.5:  #blow out grains
            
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

            
            #Calculate approximate distance of grain after a given time (e.g. age of Star)
            
            r_age = np.sqrt(mu*(2*be-1)/rpi)*Age  #note, only use when you DO NOT include stellar winds, gas drag, or time-variable radiation pressure
            
            g_prob_all[i, :len(nr)] = nr*(hd_max/r_age)

    return g_prob_all
##---------------------------------------------##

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
            t_eval = np.linspace(0,t_max,100)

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


            #Calculate approximate distance of grain after a given time (e.g. age of Star)
            
            r_age = np.sqrt(mu*(2*be-1)/rpi)*Age  #note, only use when you DO NOT include stellar winds, gas drag, or time-variable radiation pressure
            
            g_prob_all[i, :len(nr)] = nr*(hd_max/r_age)

#        if be >= 0.5:  # Blow-out grains
#
#            Vk = np.sqrt(mu / rpi)  # Keplerian velocity of parent body
#
#            ro = int(np.floor(rpi))
#            nsteps = int((hd_max - ro) / hd_bs) + 1
#            rvalues = np.linspace(ro, hd_max, nsteps)
#
#            if f_gauss(rpi) > 0.001:
#
#                # Radial velocity
#                Vsr = Vk * np.sqrt(2 * (be - 0.5) + 2 * (1 - be) * rpi / rvalues)
#
#                # Distance after Age
#                r_travel = rpi + Vsr * Age
#
#                # Survival fraction for being inside grid
#                p_survive = np.clip(hd_max / r_travel, 0, 1)
#
#                # Mask bins within domain
#                mask = rvalues <= hd_max
#
#                # Residence-time distribution
#                nsr = 1.0 / (rvalues[mask]**2 * Vsr[mask])
#                nsr /= np.sum(nsr)  # normalise
#                nsr *= p_survive    # scale by survival fraction
#
#                # Full grid array
#                nr = np.zeros(hd_max)
#                nr[ro-1 : ro-1 + nsr.size] = nsr
#
#            else:
#                nr = np.zeros(hd_max)
#
#            g_prob_all[i, :] = nr


    
        
        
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

            #Initial grain orbit parameters
            ai = rpi / (1 - e)  # initial semi-major axis of the grain
#            bi = ai * math.sqrt(1 - e ** 2)  # semi-minor value corresponding to af value
#            P = ai ** (3 / 2) * Ms ** (-0.5)  # Period of grain for one orbit [years]
#            rai = np.round(2 * ai - rpi,2) # apoastron distance for grain [au]
                        

            C = ai*e**(-4/5)*(1-e**2)  #Constant value for grains being dragged towards the star
            
            A = -5.0 * be * mu / (2.0 * cs * C**2)  #Gather values togother for dedt calculation

            #determine time steps to evaluate grain orbit
            t_max = be_years(be)
            t_span = (0,t_max)
            t_eval = np.linspace(0,t_max,60)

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
                
#                plt.clf()
#                plt.plot(rbins_bm,t_rt,'x')
#                plt.plot(rbins_bm,P_rp,'o')
##                P_rp[r_circ] = rbins_bm[r_circ]**(3/2)*Ms**(-0.5)
##                plt.plot(rbins_bm,P_rp,'ro')
#                plt.ylabel('Time [yr]')
#                plt.xlabel('Radial distance [au]')
#                plt.show()
##                print(zed)



            
#            else:
#                rp_t = (0, rpi)
#                a_t = (0, ai)
#                P_t = (0, ai**(3/2)*Ms**(-0.5) )
#                t_rt = (t[0],t[1])
#                
                
#                P_rp =
            
#

#            

            g_time_all[i, :len(t_rt)] = t_rt
            g_period_all[i, :len(P_rp)] = P_rp
            


    return g_time_all.T, g_period_all.T


#-----------------------------------------------------------------#
#-----------------------------------------------------------------#
#Radiative Transfer Model: DustyMM
def DustyMM(smin, dfrac,q,rm,rw,rin,rout,f_sd):
    ##Planestimal Belt Characteristics##
    
    #create grain size space where most grains are towards the smaller size (logarithmic spaced in linear fashion)
#    Number of grain sizes
    sm_mask = s_gs >= smin


    #    print(f'Number of Grain Sizes: {len(s_gs)} ranging from {s_gs[0]} to {s_gs[-1]} microns')
    #Beta Values for scenario
    be_s = 0.574 * Ls * Qpr_s(s_gs[sm_mask]) / (Ms * rho * s_gs[sm_mask])
    be_mask = be_s > 0

    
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

    #Albedo initial arrays
    A_m = [] #unadjusted from Fnu
    A_sm = [] #weighted against intensity of thermal emission
    Ns_all = [] #number of grains per (s)
    s_all = [] #size of grains

    for s in s_gs[sm_mask]:

 
        if FP == 'Grav':  #Gravity only affected grains
            dNb = f_gauss(rbins_bm)
        else:  #If RP and/or PR affected grains
            dNb = f_sd(s,rbins_bm)
            dNb = dNb.flatten()
       
        dNb_sum = np.sum(dNb)
        if dNb_sum <= 0:
            continue

        dNb = (dNb/dNb_sum)*dNc*(s*1e-4)**(1-q)
        dNbr = np.trim_zeros(dNb)  #remove zeroes from array
   
        #Summing mass values
        dM_radial_b = dM_radial_b + np.sum(dNb*rho*(4/3)*pi*(s*1e-4)**3)  #grams (density = g/cm**3)
        

        glocID = dNb/dNb                       #Mask for grain locations
        glocID[np.isnan(glocID)] = 0            #Remove NaN
                               
        gloc = np.trim_zeros(rbins_bm*glocID)   #radial locations where grains of size (s) are present
        

        GTg = Tg_sr(s,gloc).flatten()           #Grain temperatures as a function of radial locations


        
        BBfns = f_BBgT(GTg,wr)  #note, this will sort columns by ascending GTg value (i.e. reverse gloc)

        
        mBBfns = np.multiply(BBfns,Qabs_sw(s,wr))  #modified blackbody
       
        Flam_all = np.multiply(mBBfns,dNbr[::-1]*2*pi*gloc[::-1])  #modified blackbody x number of grains corresponding in each annulus as a function of r

        
        Flam_sum = np.sum(Flam_all, axis = 1)     #sum all mBB functions together
        
       
        #Thermal Emission

#            Flam = 2*pi*BBfns_sum*(s*10**-6)**3*(dpc*pc)**-2 #kinda works
#            Flam = BBfns_sum*(s*10**-6)**3
        
        Flam = 4*pi*Flam_sum*(s*1e-6)**2
  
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

   
        Fnu_scaled = Fnu/np.max(Fnu)

        A_scmean = np.sum(np.multiply(Alam_Ns.flatten(),Fnu))/np.sum(Fnu)  #Weighted by thermal emission to get singular for size (s)

        A_sm.append(A_scmean) #weighted against intensity of thermal emission
        Ns_all.append(Ns) #append number of grains as a function of size
        s_all.append(s)

    flux_b = flux_b/((dpc*pc)**2)  #flux taken into the distance to the object

    MPerb = round((dM_radial_b/DiscMass)*100,3)
#    #print(f'Fraction of Mass for dM values (all au): {MPerb}%')
#
    SED_total = np.add(flux_b,flux_nu)
##    SED_totalnb = np.add(flux_nb,flux_sa)

    
    return SED_total,flux_b,MPerb, A_sm, Ns_all, s_all #returns SED Total for given set of initial conditions

def prob_grain_grav(be_values, rp, Ms):
    # Input values:
    # be_values: array-like, beta values [-] forcing be = 0 to compare directly with RP
    # rp: initial periastron distance [au]
    # Ms: mass of the star [solar masses]
    # Returns:
    # g_prob: probability of finding beta sized grains as a function of 'r'
    be_len = len(be_values)
    
    be_values = np.full(be_len,0.001)

    # Constants
    hd_max = 1600  # Maximum radial distance: typically 1000 au
    
    #Convert rp to an integer
    rp = int(rp)

    # Initialize result array
    g_prob_all = np.zeros((len(be_values), hd_max))

    for i, be in enumerate(be_values):
        # Calculate eccentricity
        e = be / (1 - be)

        # Calculate semi-major axis
        a = rp / (1 - e)

        # Calculate semi-minor axis
        b = a * math.sqrt(1 - e ** 2)

        # Calculate apostron distance
        ra = a * (1 + e)

        # Calculate period of grain
        P = a ** (3 / 2) * Ms ** (-0.5)

        # Find inner values dependent on where rp lies | r_in: innermost bin value, r_min: actual rp
        if rp % math.ceil(rp) == 0:
            r_in = rp
            r_min = rp
        else:
            r_in = math.ceil(rp)
            r_min = rp

        # Find outer values dependent on where ra lies | r_out: outermost bin value, r_out: actual ra
        if ra > hd_max:
            # The ra value is beyond the scope of the model, therefore maximum radial value is hd_max
            r_out = hd_max
            r_max = hd_max
            

            # Define radial values between r_in and r_out
            rad = np.linspace(r_in, r_out, r_out - r_in + 1)

            # Add true r_min
            if r_in != rp:
                rad = np.insert(rad, 0, r_min)

        else:
            r_out = math.floor(ra)
            r_max = ra
            

            # Define radial values between r_in and r_out
            rad = np.linspace(r_in, r_out, r_out - r_in + 1)

            # Add true r_max
            if r_out != r_max:
                rad = np.append(rad, r_max)

            # Add true r_min
            if r_in != rp:
                rad = np.insert(rad, 0, r_min)

        # Determine angles th1 and th2 at radial values
        th1 = np.arccos(np.round((a * (1 - e ** 2) / rad[:-1] - 1) / e, 8))
        th2 = np.arccos(np.round((a * (1 - e ** 2) / rad[1:] - 1) / e, 8))

        # Find difference between th1 and th2
        dth = (th2 - th1)

        # Find the time taken from th1 to th2
        dt_i = np.multiply(dth, P * rad[:-1] ** 2 / (a * b * 2 * math.pi))


        # Fill remaining radial values in spatial model with zeros
        inn_o = np.zeros(np.int64(np.floor(rp)))
        out_o = np.zeros(np.int64(hd_max - np.ceil(r_max)))
        g_r = np.concatenate((inn_o, dt_i, out_o), axis=None)

        # Calculate probability of finding grain at a specific location
        g_prob = g_r / np.sum(g_r)

        g_prob_all[i, :len(g_prob)] = g_prob

    return g_prob_all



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
    srgs = np.geomspace(0.01,3000,n_gs) #Set sizes

    #set wavelength regime
    wrange = np.geomspace(0.01,3000,101)    #wavelength range used for this calculation | note this is different from the user defined for determining overall SED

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
    f_Tg = interpolate.interp2d(srgs,rbins_bm,df_Tg.iloc[:,1:],kind='linear')  #f_Tg{s,r) s: grain size / r: radial distance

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
#-----------------------------------------------------------------#



def OD_slope(R, Y, r_min=None, r_max=None, return_A=False):
    """
    Compute power-law exponent x from Y vs R assuming Y = A * R^x.

    Parameters
    ----------
    R : array-like
        Radial values
    Y : array-like
        Corresponding Y values
    r_min : float, optional
        Minimum R to include in fit
    r_max : float, optional
        Maximum R to include in fit
    return_A : bool, optional
        If True, also return normalization constant A

    Returns
    -------
    x : float
        Power-law exponent
    A : float (optional)
        Normalization constant
    """

    R = np.asarray(R)
    Y = np.asarray(Y)

    # Mask radial range
    mask = np.ones_like(R, dtype=bool)
    if r_min is not None:
        mask &= (R >= r_min)
    if r_max is not None:
        mask &= (R <= r_max)

    # Require positive values for log
    mask &= (Y > 0) & (R > 0)

    r_fit = R[mask]
    y_fit = Y[mask]

    if len(r_fit) < 2:
        raise ValueError("Not enough valid data points to fit.")

    # Fit in log10 space
    coeffs = np.polyfit(np.log10(r_fit), np.log10(y_fit), 1)

    x = coeffs[0]
    A = 10**coeffs[1]

    if return_A:
        return x, A
    else:
        return x
        
#-----------------------------------------------------------------#
##3D Time-Evolved Debris Disc Functions##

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
                
                    # Interpolate the orbital distribution smoothly onto the full rbins_bm grid
                    # This avoids sharp discontinuities from concatenation
                    rad_centers = rad[:-1]  # Radial centers where dt_i is defined
                    
                    # Check if we have enough points for interpolation
                    if len(rad_centers) >= 2:
                        # Create interpolator for the orbital distribution
                        # Always use linear to avoid cubic spline ringing (Gibbs oscillations)
                        # near the sharp apocentre pile-up, which creates circular streak artifacts
                        f_interp = interpolate.interp1d(rad_centers, dt_i, kind='linear', 
                                                        bounds_error=False, fill_value=0.0)
                        
                        # Evaluate on full radial bin grid
                        g_time_rt = np.maximum(f_interp(rbins_bm), 0.0)  # Ensure non-negative
                    else:
                        # Only one point: use delta function at that location
                        g_time_rt = np.zeros(len(rbins_bm))
                        idx_closest = np.abs(rbins_bm - rad_centers[0]).argmin()
                        g_time_rt[idx_closest] = dt_i[0]
                    
                    # Smooth radially to reduce any remaining patchiness from discrete ODE time sampling
                    g_time_rt = gaussian_filter1d(g_time_rt.astype(float), sigma=2.0)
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
                g_prob_all[:len(nr), i, :] = nr[:, np.newaxis]*(hd_max/r_age)
            else:
                g_prob_all[:, i, :] = np.zeros((len(rbins_bm), timesteps))


    
    return g_prob_all


def prob_grain_gravity_only_time_evolved_3d(rpi, sgs, timesteps):
    """
    Time-evolved grain orbital probability distribution for GRAVITY ONLY (no radiation pressure).
    Returns 3D array: (radial_bins, grain_sizes, time_steps)
    
    For gravity-only grains:
    - No radiation pressure, so be = 0 (or equivalently, no RP acceleration)
    - Grains remain in circular orbits at birth radius rpi
    - Orbital distribution shows where grain spends time along circular path
    - No eccentricity growth, no inward spiral
    """
    
    # Initialize result array: (radial_bins, grain_sizes, time_steps)
    # Note: For gravity-only, all grains have same orbital evolution (constant circular orbit)
    g_prob_all = np.zeros((len(rbins_bm), len(sgs), timesteps))
    
    # For gravity-only grains, the orbital elements are constant:
    # - Semi-major axis: a = rpi (circular orbit)
    # - Eccentricity: e = 0 (circular orbit)
    # - Orbital period: P = 2π√(a³/μ)
    
    a_orbit = rpi  # Circular orbit at birth radius
    e_orbit = 0.0   # No eccentricity for gravity-only grains
    b_orbit = a_orbit * np.sqrt(1 - e_orbit**2)  # This equals a_orbit for circular orbit
    P_orbit = a_orbit**(3/2) * Ms**(-0.5)
    
    # For a circular orbit, the grain is always at distance r = a from the star
    # The "orbital distribution" shows temporal distribution around the circular orbit
    # In physical space (r), this manifests as a delta-function at r = rpi
    # But since grains spend time in different orbital regions, we can approximate
    # the distribution as concentrated at the semi-major axis
    
    # Create radial distribution: all probability at birth radius for all timesteps
    g_time_rt = np.zeros(len(rbins_bm))
    
    # Find the bin closest to rpi
    idx_rpi = np.abs(rbins_bm - rpi).argmin()
    
    if idx_rpi < len(rbins_bm):
        # Distribute probability around birth radius (slightly wider than point)
        # to account for orbital motion in non-inertial frame
        g_time_rt[idx_rpi] = 1.0
        
        # Smooth slightly to represent orbital motion
        g_time_rt = gaussian_filter1d(g_time_rt.astype(float), sigma=2.0)
        g_time_rt = np.clip(g_time_rt, 0, None)
        if np.sum(g_time_rt) > 0:
            g_time_rt /= np.sum(g_time_rt)
    
    # For gravity-only grains, distribution is constant across all timesteps
    # since orbits don't evolve (no eccentricity growth, no inward spiral)
    for t_idx in range(timesteps):
        for grain_idx in range(len(sgs)):
            g_prob_all[:, grain_idx, t_idx] = g_time_rt
    
    return g_prob_all


def prob_grain_gravity_rp_time_evolved_3d(be_values, rpi, sgs, timesteps):
    """
    Time-evolved grain orbital probability distribution for GRAVITY + RADIATION PRESSURE (NO Poynting-Robertson).
    Returns 3D array: (radial_bins, beta_values, time_steps)
    
    For gravity + RP grains (without PR effect):
    - Radiation pressure modifies orbital eccentricity via: e = be / (1 - be)
    - Semi-major axis: a = rpi / (1 - e) [remains constant without PR drag]
    - Orbital distribution spreads from pericentre (rpi) to apocentre (ra)
    - Distribution is CONSTANT across all timesteps (no time evolution)
    - Based on prob_grain_rp_ar(...) steady-state radiation pressure equations.
    """
    
    # Initialize result array: (radial_bins, beta_values, time_steps)
    g_prob_all = np.zeros((len(rbins_bm), len(be_values), timesteps))
    
    # For RP without PR: orbital distribution is steady-state (same for all timesteps)
    # Compute once and replicate across timesteps
    
    for i, be in enumerate(be_values):
        if be < 0.5:  # Bound grain with radiation pressure
            # Calculate eccentricity from radiation pressure balance
            e = be / (1 - be)
            
            # Calculate semi-major axis (remains constant without PR effect)
            a = rpi / (1 - e)
            
            # Calculate semi-minor axis
            b = a * np.sqrt(1 - e ** 2)
            
            # Calculate apostron distance
            ra = a * (1 + e)
            
            # Calculate orbital period
            P = a ** (3 / 2) * Ms ** (-0.5)
            
            # Find indices for pericentre and apocentre
            rp_idx = np.abs(rbins_bm - rpi).argmin()
            ra_idx = np.abs(rbins_bm - ra).argmin()
            
            if rp_idx <= ra_idx:
                # Extract radial segment within orbit
                rad_segment = rbins_bm[rp_idx:ra_idx+1]
                
                if len(rad_segment) > 1:
                    # Calculate orbital phase angles at bin boundaries
                    thi = (a * (1 - e ** 2) / rad_segment - 1) / e
                    thi = np.clip(thi, -1, 1)  # Ensure valid arccos input
                    th1 = np.arccos(thi[:-1])
                    th2 = np.arccos(thi[1:])
                    
                    # Calculate time spent in each radial bin (normalized probability)
                    dth = (th2 - th1)
                    dt_i = dth * P * rad_segment[:-1] ** 2 / (a * b * 2 * np.pi)
                    
                    # Normalize probability distribution
                    if np.sum(dt_i) > 0:
                        dt_i /= np.sum(dt_i)
                        
                        # Smooth to reduce patchiness
                        dt_i = gaussian_filter1d(dt_i.astype(float), sigma=2.0)
                        dt_i = np.clip(dt_i, 0, None)
                        if np.sum(dt_i) > 0:
                            dt_i /= np.sum(dt_i)
                        
                        # Assign distribution to all timesteps (constant across time)
                        for t_idx in range(timesteps):
                            g_prob_all[rp_idx:rp_idx+len(dt_i), i, t_idx] = dt_i
        
        elif be >= 0.5:  # Blow-out grains (unbound)
            # Blow-out grains escape immediately and don't contribute to debris disc
            g_prob_all[:, i, :] = 0.0
    
    return g_prob_all
    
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
            h_sa = np.log(2) * dt * np.einsum('rsa,rs->sa', pd_grt, inv_t_eff)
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
# def compute_time_evolved_disc_from_3d(be_values, pd_grt, sgs, m_o, q, timesteps, use_collisions=None):
#     """
#     Compute time-evolved debris disc distribution using pre-computed 3D orbital evolution.

#     Algorithm:
#     - Mass is injected continuously throughout the Age (m_o per timestep)
#     - Each age cohort (grains of same birth time) experiences collisional destruction
#     - Destruction hazard is computed from the cumulative OD, which includes:
#       * All previously injected grains (from younger ages, with more time in disc)
#       * Current age cohort itself (self-collisions)
#     - Uses age-weighted contraction: grains born at age t contribute (timesteps-t) times
#     - Vectorized self-consistent implementation with fixed-point refinement
    
#     Parameters:
#     -----------
#     use_collisions : bool or None
#         If None, uses global USE_COLLISIONS flag. If True, includes collisional attenuation.
#         If False, skips collision calculation for faster computation.
    
#     Sequence of operations:
#     1. For each size and age cohort, compute orbital evolution from pd_grt
#     2. Weight by age (older grains spent more time in disc)
#     3. Apply collision survival correction if enabled (uses current OD state)
#     4. Repeat refinement until convergence (3 iterations)
#     """
    
#     # Use global toggle if not specified
#     if use_collisions is None:
#         use_collisions = USE_COLLISIONS

#     # Local bound-grain mask
#     be_bound = np.asarray(be_values) < 0.5

#     # Size-dependent quantities
#     # Recalculate normalization from provided grain sizes
#     dMs = (sgs*1e-4)**-q * rho * (4/3) * pi * (sgs*1e-4)**3
#     dNc = (m_o * Me * 1e3) / np.sum(dMs)
#     Ns = dNc * (sgs*1e-4)**-q
#     CSs = (sgs * 1e-6)**2
#     NsCSs = Ns * CSs # Number of grains times cross-sectional area for each size bin, used for OD calculation

#     # Radial annulus geometric factor
#     rdiff = (au*(rbins_bm + hd_bs/2))**2 - (au*(rbins_bm - hd_bs/2))**2

#     # Time/orbital scales
#     dt = Age / timesteps

#     P_approx = rbins_bm**(3/2) * Ms**(-0.5) #Keplerian period approximation for bound grains
#     P_cross = 2 * pi * np.sqrt(rbins_bm**3 / mu)

#     # Triangular age weights for continuous injection history:
#     # At each timestep, m_o is injected. Grains of age t have been in disc for (Age - t) time
#     # In this discrete formulation:
#     # - age=0 means injected at t=0, survived full Age, contributes timesteps times
#     # - age=1 means injected at t=dt, survived Age-dt, contributes timesteps-1 times
#     # - age=timesteps-1 means just injected, contributes 1 time
#     ages = np.arange(timesteps, dtype=float)
#     base_w = timesteps - ages 

#     # Initial OD estimate: sum all age cohorts with their weights (no collisions yet)
#     # This represents all injected mass at each location
#     OD_sr = np.einsum('ijk,k,j->ij', pd_grt, base_w, NsCSs) / rdiff[:, None]
#     OD_r = np.sum(OD_sr, axis=1)

#     # Apply collision refinement if enabled
#     # This iteratively applies collision survival based on the cumulative OD
#     if use_collisions:
#         # FIXED-POINT ITERATION (NOT a timestep loop):
#         # 
#         # IMPORTANT DISTINCTION FROM TIMESTEP ITERATION:
#         # This is NOT the same as stepping through time (t=0, t=dt, t=2dt, ...).
#         # Instead, this is a VECTORISED calculation that handles all timesteps simultaneously:
#         # - All age cohorts are calculated in one pass
#         # - Age weights (base_w) implicitly account for continuous injection
#         # - Fixed-point iteration refines the self-consistent collision attenuation
#         # 
#         # A true timestep loop would:
#         # 1. At t=0: inject m_o, compute OD_0, calculate collisions
#         # 2. At t=dt: inject m_o, add to survivors from t=0, compute OD_dt, calculate collisions
#         # 3. Continue through all timesteps explicitly
#         # 
#         # The current method achieves similar results faster by:
#         # - Pre-computing all orbital distributions (in pd_grt)
#         # - Using age weights as a proxy for continuous injection history
#         # - Iteratively refining collision losses until self-consistency
        
#         # Fixed-point iteration with convergence tracking
#         max_iterations = 10
#         convergence_threshold = 1e-6
#         OD_r_prev = OD_r.copy()
        
#         for iteration in range(max_iterations):
#             # For each location and size, compute effective collision timescale
#             inv_t_eff = np.zeros((len(rbins_bm), len(sgs)))
#             if np.any(be_bound):
#                 inv_t_eff[:, be_bound] = (4 * pi * OD_r[:, None]) / P_approx[:, None]
#             if np.any(~be_bound):
#                 inv_t_eff[:, ~be_bound] = (4 * pi * OD_r[:, None]) / P_cross[:, None]

#             # Hazard accumulated over time for each age cohort
#             # h_sa[s,a] = hazard for size s at age a (age index from 0 to timesteps-1)
#             # Note: pd_grt has all timesteps embedded; this sums hazards across the age dimension
#             h_sa = np.log(2) * dt * np.einsum('rsa,rs->sa', pd_grt, inv_t_eff)
#             h_sa = np.clip(h_sa, 0, None)

#             # Cumulative hazard for each age cohort (grains of age a experience all hazards from age 0 to a)
#             Hcum_sa = np.cumsum(h_sa, axis=1)
#             # Survival probability: exp(-cumulative_hazard)
#             surv_sa = np.exp(-Hcum_sa)

#             # CRITICAL FIX (2024-12-28): Do NOT apply age weighting during collision iteration!
#             # The age weights (base_w ranging 1-100) were artificially inflating the OD during 
#             # collision force calculations, causing unrealistic hazards.
#             # The fixed-point iteration should use ONLY the unweighted survival for self-consistency.
#             # Age weighting applies only when computing steady-state total grain count (final result).
            
#             # Recompute OD with collision survival applied (NO age weighting in iteration)
#             OD_sr = np.einsum('rsa,sa,s->rs', pd_grt, surv_sa, NsCSs) / rdiff[:, None]
#             OD_r = np.sum(OD_sr, axis=1)
            
#             # Check convergence: if OD changed by less than threshold, we're converged
#             relative_change = np.max(np.abs(OD_r - OD_r_prev) / (OD_r_prev + 1e-30))
            
#             # Track convergence (removed debug output for production)
            
#             if iteration > 0 and relative_change < convergence_threshold:
#                 break
            
#             OD_r_prev = OD_r.copy()
#         else:
#             pass  # Completed max iterations without full convergence

#     # CRITICAL FIX (2024-12-28): Separate collision-iteration logic from final OD calculation
#     # - During iteration: use UNWEIGHTED OD to compute realistic collision forces
#     # - Final result: use UNWEIGHTED OD (don't double-count with age weighting!)
#     if use_collisions:
#         # Recompute final OD using ONLY survival (no age weighting) for grain counting
#         # Age weighting is a theoretical construct for steady-state distribution representation,
#         # but when converting OD back to actual grain counts and mass, we must use unweighted OD
#         OD_sr_final = np.einsum('rsa,sa,s->rs', pd_grt, surv_sa, NsCSs) / rdiff[:, None]
#     else:
#         # Without collisions, use unweighted distribution directly (no age weighting for mass!)
#         OD_sr_final = np.einsum('rsa,s->rs', pd_grt, NsCSs) / rdiff[:, None]
    
#     # Smooth the final OD as well
#     for s_idx in range(OD_sr_final.shape[1]):
#         col = OD_sr_final[:, s_idx]
#         if np.any(col > 0):
#             OD_sr_final[:, s_idx] = gaussian_filter1d(col, sigma=3.0)
#     OD_sr_final = np.clip(OD_sr_final, 0, None)

#     CS_sr = OD_sr_final * rdiff[:, None]  #Cross section per grain size per bin (using unweighted OD)
#     CS_s = CS_sr / CSs #Number of grains per size per bin
#     n_sr = np.sum(CS_sr, axis=0) / CSs #Number of grains per size (integrated over radius, no age weighting)
#     m_final = np.sum(n_sr * rho * (4/3) * pi * (sgs*1e-4)**3 / (Me * 1e3)) #Final mass in Earth masses

#     # Calculate OD_r_final for consistency with m_final
#     OD_r_final = np.sum(OD_sr_final, axis=1)
    
#     # Return unweighted final OD values (consistent with m_final)
#     return OD_sr_final, OD_r_final, CS_s, n_sr, m_final

#-----------------------------------------------------------------#
##Radial distance parameter space##
##distances are in au##
hd_bs = 1      #size of bin: recommened for debris discs: 1 au
hd_min = 0      #minimum radial distance
hd_max = 1600  #maximum radial distance: typically 1000 au
hd_minm = hd_min + hd_bs/2   #minimum mid space  value + hd_bs/2
hd_maxm = hd_max - hd_bs/2  #maximum mid space value - hd_bs/2
print(f'Maximum distance of grain used in model: {hd_max} au')  #note smallest grains may go beyond this distance (depending on r_min)
hd_steps = np.int64((hd_maxm-hd_minm)/hd_bs + 1)
rbins_bm = np.linspace(hd_minm, hd_maxm,hd_steps)

#bin space for histogram (binning radial values in orbit def)
bin_steps = np.int64(hd_max/hd_bs + 1)
rbins_bins = np.linspace(hd_min,hd_max,bin_steps)
#-----------------------------------------------------------------#

## Wavelength Space##
wr = np.geomspace(0.1,3000,3000) # Wavelength space in microns

#-----------------------------------------------------------------#

#===============================================
# STELLAR PROPERTIES - Toggle by setting object
#===============================================
# Options: 'Sun', 'AStar', 'FStar', 'MStar'
object = 'MStar'

# Stellar parameters dictionary
stellar_params = {
    'Sun': {
        'ST': 'G',
        'Ls': 1.0,          # Luminosity (Solar Luminosity)
        'Ms': 1.0,          # Mass (Solar Mass)
        'Rs': 1.0,          # Radius (Solar Radii)
        'Ts': 5770,          # Temperature (Kelvin)
        'm_im': 10**-2       # Injection mass of dust grains per timestep (in Earth masses)
    },
    'AStar': {
        'ST': 'A',
        'Ls': 30.9,
        'Ms': 2.05,
        'Rs': 2.14,
        'Ts': 9300,
        'm_im': 10**-2       
    },
    'FStar': {
        'ST': 'F',
        'Ls': 4.68,
        'Ms': 1.44,
        'Rs': 1.58,
        'Ts': 6750,
        'm_im': 10**-2       
    },
    'MStar': {
        'ST': 'M',
        'Ls': 0.02,
        'Ms': 0.10,
        'Rs': 0.14,
        'Ts': 3900,
        'm_im': 10**-6       
    }
}

# Set stellar properties based on object selection
if object not in stellar_params:
    raise ValueError(f"Invalid object '{object}'. Choose from: {', '.join(stellar_params.keys())}")

params = stellar_params[object]
ST = params['ST']
Ls = params['Ls']
Ms = params['Ms']
Rs = params['Rs']
Ts = params['Ts']
m_im = params['m_im']

#Make directory
obj_dir = direc + '/' + object
#obj_dir = os.path.join(direc,object)
os.makedirs(obj_dir, exist_ok = True)

mu = 4*pi**2*Ms      #Standard graviational parameter of the Star: [au]^3/[yr]^2
Age = 100e6         #Age of Star: Years [yr]
dpc = 10      #Distance to star: parsecs [pc]

##Star Flux values: Blackbody + Spectrum (if available)
##Blackbody Stellar spectrum (default)
bb = BBody(temperature=Ts*u.K)
d = dpc*pc   #distance to Star [m]
Rad = Rs*R_s   #Star Radius: Sun [m]
As = pi*(Rad/d)**2 #Amplitude of Star's blackbody planck fn (i.e. for this case: cross-section of Sun) and convert to Jansky (as BBody units are given in: erg / (cm2 Hz s sr))
flux_s = As*Blam(Ts,wr*10**-6)*10**26*((wr*10**-6)**2)/(c)

##Stellar Spectrum##
#Import Model Atmosphere (photosphere) values
#Note: we need bolemetric luminosity values for mie theory to produce Q_abs, Q_sca
#Note: we need Jansky values for emcee analysis and final output
#photosphere_colnames = ['photosphere_wavelength', 'photoshere_flux']  #Define column names for import
#photosphere = ascii.read(object+'_photosphere.txt', header_start = None, names = photosphere_colnames) #read in photosphere values
#wave_star = photosphere['photosphere_wavelength'].data/1e4 #grab wavelengths
#fspek = photosphere['photoshere_flux'].data #grab fluxes in Janskys
#fspek /= np.max(fspek)/10
#fspek_bl = fspek * ( c / (wave_star*10**-6)**2 ) #Convert fluxes: Janskys to Bolemetric Luminosity
#
##Extrapolate/Interplate F(wave)
#fun_spek = interpolate.interp1d(np.log10(wave_star),np.log10(fspek_bl),kind = 'linear', fill_value = 'extrapolate') #flux function (bolemetric luminosity) for Mie Theory calculations: def radpressure
#fun_spektrum = interpolate.interp1d(np.log10(wave_star),np.log10(fspek),kind = 'linear', fill_value = 'extrapolate') #flux function for model calculation
#f_10spek = fun_spektrum(np.log10(wr))
#flux_nu = (10**f_10spek) #
f_spek = np.loadtxt(object+'_photosphere.txt', dtype=[('wave', float),('fspek', float)])

#Convert, Extrapolate and Calibrate with Blackbody Spectrum of similar temperature
wave = f_spek["wave"]*0.0001 #Convert from Angstroms to Microns
fspek = f_spek["fspek"]

#Extrapolate/Interplate F(wave)
fun_spek = interpolate.interp1d(np.log10(wave),np.log10(fspek),kind = 'linear', fill_value = 'extrapolate')

#Convert flux (wave) to flux (frequency)
sc_flux = 10*Ls #taken from StellarAtmFit function
f_10spek = fun_spek(np.log10(wr))
flux_nu = (10**f_10spek)*((wr*10**-6)**2)/(c)  #unscaled flux (frequency)
flux_nu = sc_flux*flux_nu/np.max(flux_nu) #scaled photosphere flux

#Set maximum y limit for plotting
ylim = 10 ** np.ceil(np.log10(np.max(flux_nu)))*1000



#Set Y upper limit on SED plotting

#ylim_SED = np.ceil(np.max(flux_nu)*1000 )
#
#print(np.max(flux_nu)*1000)
#print(ylim_SED)
#print(zed)

#-----------------------------------------------------------------#

##Grain properties##
#set grain size regime
n_gs = 100  #number of grain sizes
s_min = 0.01 #minimum grain size [micron]
s_max = 3000 #maximum grain size [micron]
s_gs = np.geomspace(s_min,s_max,n_gs) #Set sizes
#m_g = 0.01 #Mass of grains [Me]  (initial mass of grains, i.e. the primordial mass.
# m_g = 0.01

rho = 3.3 #grain density

###Grain Optical Constants
composition = 'silicate_d03'
comp = 'AS'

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
cols = {f"T={gt}K": Blam(gt, wr*1e-6) for gt in gtr}
cols["Wavelength (um)"] = wr
df_BBprofiles = pd.DataFrame(cols)

#Interpolate 2D grid space for grain size regime and radial distance values
f_BBgT = interpolate.interp2d(gtr,wr,df_BBprofiles.iloc[:,1:],kind='linear')  #f_BBgT (grain temperature, wavelength range)

#-----------------------------------------------------------------#

#-----------------------------------------------------------------#
#Grain Forces

#FP = 'Grav' #No additional forces
#FP = 'RP' #Radiation Pressure only
#FP = 'RPPR' #Radiation Pressure and PR Drag
FP = 'RPPRC' #Radiation Pressure / PR Drag / Collisions
#BO = 'Y'    #Include Blowout grains?

#------------#

#Disc characteristics - fiducial (default) values
rin = 1
rout = 350
rm = 100
rw = rm*0.1/2.3548
q = 3.5

##Beta Values for scenario
be_s = 0.574 * Ls * Qpr_s(s_gs) / (Ms * rho * s_gs)
be_mask = be_s > 0  #to be used to calculate f_sd (see DustyMM)

be_m = be_s < 0.5
be_bg = be_s[be_m] #beta values used in this scenarios


plt.clf()
plt.plot(s_gs,be_s,'b')
plt.plot(s_gs[be_mask],be_s[be_mask],'rx')
plt.xlabel(r'Grain size [$\mu$m]')
plt.ylabel(r'$\beta$')
plt.xscale('log')
plt.yscale('log')
plt.gca().xaxis.set_major_formatter(formatter)
plt.gca().yaxis.set_major_formatter(formatter)
plt.savefig(obj_dir+'/Grains size vs beta BO.pdf')



N = s_gs[be_mask]**-q


plt.clf()
plt.plot(s_gs[be_mask],N)
plt.xlabel('Grain size [$\mu$m]')
plt.ylabel('Relative nubmer of grains q [#]')
#plt.ylabel(r'$\beta$')
plt.xscale('log')
plt.yscale('log')
plt.gca().xaxis.set_major_formatter(formatter)
plt.gca().yaxis.set_major_formatter(formatter)
plt.savefig(obj_dir + '/Grains size vs N BO.pdf')

plt.clf()
plt.plot(be_s[be_mask],N)
plt.xlabel(r'$\beta$')
plt.ylabel('Relative nubmer of grains q [#]')
#plt.ylabel(r'$\beta$')
#plt.xscale('log')
plt.yscale('log')
#plt.gca().xaxis.set_major_formatter(formatter)
plt.gca().yaxis.set_major_formatter(formatter)
plt.savefig(obj_dir + '/Beta vs N BO.pdf')

r_steps = np.int64((rout-rin)/hd_bs + 1) #steps will be same size as rbins_bm values
r_belt = np.linspace(rin, rout, r_steps) #radial parametric space for belt


## Surface area or number density calculation?
gauss_mask = (rbins_bm >= rin) & (rbins_bm <= rout)
ddgauss = np.where(gauss_mask, np.exp(-0.5 * ((rbins_bm - rm) / rw) ** 2), 0)
ddgauss /= np.sum(ddgauss)  # Normalise
ddgauss = np.where(ddgauss < 1e-4 * np.max(ddgauss), 0, ddgauss)  #remove very tiny values for computation ease

f_gauss = interpolate.interp1d(rbins_bm, ddgauss)
f_g = f_gauss

#Timestep determination
t_s = []
rpi = rm + 3*rw

## Testing Scenarios ##

## Set up Mass loss file record ##
fmass = open(obj_dir + '/Mass_loss_'+object+'.txt',"w+")

##Lower limit for M Star SED plots
MS_low = 10**-5



#Different forces
#Gravity only
#Grav + RP
#All forces + collisions
    

##Setting initial parameters input values
##Minimum grain size
if len(sblowA) > 0:
    sbm = np.max(sblowA)
    sm_range = [0.01,sbm*0.5,sbm,2*sbm]  #smallest grain possible, 50% size reduce of blowout, blowout, twice the size of blowout range
#    sm_range = [0.01,sbm,10,1000]  #smallest grain possible, 50% size reduce of blowout, blowout, twice the size of blowout range
else:
    sm_range = [0.01,0.1,1,10]
#    sm_range = [0.01]

rm_range = [50,100,150,200] #Mean distance
#rm_range = [100]
rw_range = [0.1,0.25,0.5,0.75,1] #FWHM = delR / widths
rwa_range = [0.01,0.5,1,10]
q_range = [3,3.5,4] #size exponents


# ============================================================================
# Time-evolved collisional grooming (replaces old ODCF function)
# ============================================================================

##Toggle for collision treatment in time-evolved disc model##
# Options: True (with collisions) or False (no collisions)
USE_COLLISIONS = False

##Toggle for parallelization##
# Options: True (use all available CPUs) or False (sequential processing)
USE_PARALLEL = True


##Beta Values for scenario
be_s = 0.574 * Ls * Qpr_s(s_gs) / (Ms * rho * s_gs)
be_mask = be_s > 0  #to be used to calculate f_sd (see DustyMM)

timesteps = 100

prob_densities_time = np.zeros((len(rbins_bm), len(be_s), timesteps))
print("Computing 3D time-evolved orbital distributions...")
t_start_p3d = time.time()
for idx, r in enumerate(rbins_bm):
    if f_gauss(r) != 0:
        prob_3d = prob_grain_rp_prc_time_evolved_3d(be_s[be_mask], r, s_gs, timesteps)
        prob_densities_time[:, be_mask, :] += f_gauss(r) * prob_3d
t_end_p3d = time.time()
print(f'Orbital evolution (all belt radii): {t_end_p3d - t_start_p3d:.2f} s ({(t_end_p3d - t_start_p3d)/60:.2f} min)')

print("Computing optical depths from 3D distributions...")
t_start_ctd = time.time()
OD_sr, OD_r, CS_s, n_sr, m_final = compute_time_evolved_disc_from_3d(be_s[be_mask], prob_densities_time, s_gs, m_im, q, timesteps, use_collisions=USE_COLLISIONS)
t_end_ctd = time.time()
print(f'Collision-groomed distribution: {t_end_ctd - t_start_ctd:.2f} s ({(t_end_ctd - t_start_ctd)/60:.2f} min)')

# For compatibility with rest of code, create 2D prob_densities by summing over time
prob_densities = np.zeros((len(rbins_bm), len(be_s)))
prob_densities[:, be_mask] = np.sum(prob_densities_time, axis=2)
# Normalize so each radial bin (row) has probabilities that sum to 1 across grain sizes
prob_densities_norm = prob_densities / np.sum(prob_densities, axis=0, keepdims=True)    

# Compute CS_sr from OD_sr for compatibility with parametric loop code
rdiff = (au*(rbins_bm + hd_bs/2))**2 - (au*(rbins_bm - hd_bs/2))**2
CS_sr = OD_sr * rdiff[:, None]

# Create spatial distribution interpolator for DustyMM using 3D collision-groomed CS_s
# CS_s is proportional to number of grains per size per bin
# DustyMM expects a number-like profile, so CS_s is appropriate
f_sd = interpolate.interp2d(s_gs[be_mask], rbins_bm, CS_s[:, be_mask ], kind='linear')

# OD_sr, OD_r already computed from 3D collision grooming
# m_final already contains the mass from collision-groomed distribution
# No need for ODCF function - all calculations done in compute_time_evolved_disc_from_3d()

plt.clf()
fig, (ax1, ax2) = plt.subplots(nrows = 1, ncols = 2, figsize = (25,8))

X, Y = np.meshgrid(s_gs[be_mask],rbins_bm)

norm = mcolors.PowerNorm(gamma=0.2)
#prob_densities_time[:, be_mask, -1] 
#Probability
# Smooth display data only (physics arrays unchanged).
# sigma=(2,1): moderate radial smoothing, minimal in log grain-size direction.
# 'nearest' shading avoids gouraud double-interpolating the already-smoothed data.
prob_display = gaussian_filter(prob_densities / timesteps, sigma=(2, 1))
heatmap = ax1.pcolormesh(Y, X, prob_display, shading='nearest', cmap='inferno', edgecolors='none', rasterized=True, norm=norm)
ax1.set_xlabel('Stellar distance [au]', fontsize = 14)
ax1.set_ylabel('Grain Size [$\mu$m]', fontsize = 14)
ax1.set_xlim([10, 200])
ax1.set_yscale('log')
ax1.yaxis.set_major_formatter(formatter)
# Add colorbar
cbar = fig.colorbar(heatmap, ax=ax1)
cbar.set_label('Probability', rotation=270, labelpad=15, fontsize = 14)  # customize label

Z = OD_sr
#    Z = f_sr

Z_plot = np.ma.masked_less_equal(Z,0)
vmin = Z_plot.min()
# vmin = 10**-6
vmax = Z.max()
Z_vis = np.clip(Z,vmin, None)
#    heatmap2 = ax2.pcolormesh(Y2,X2,f_optdep*t_scale, shading = 'gouraud', cmap = 'viridis', edgecolors = 'none', rasterized=True, norm = norm2)
#    heatmap2 = ax2.pcolormesh(Y2,X2,Z_vis, shading = 'gouraud', cmap = 'viridis', edgecolors = 'none', rasterized=True, norm = LogNorm(vmin=vmin, vmax=Z.max()))
heatmap2 = ax2.pcolormesh(Y,X,Z_vis, shading = 'gouraud', cmap = 'viridis', edgecolors = 'none', rasterized=True, norm = LogNorm(vmin=vmin,vmax=Z.max()))
ax2.set_xlabel('Stellar distance [au]', fontsize = 14)
ax2.set_ylabel('Grain Size [$\mu$m]', fontsize = 14)
ax2.set_xlim([5, 200])
ax2.set_yscale('log')
ax2.yaxis.set_major_formatter(formatter)


cbar2 = fig.colorbar(heatmap2, ax=ax2, extend = "min")
cbar2.locator = LogLocator(base=10)
cbar2.formatter = LogFormatterMathtext(base=10)
cbar2.update_ticks()


cbar2.set_label('Optical Depth', rotation=270, labelpad=15, fontsize = 14)  # customize label

ax1.text(0.02, 0.98, ST+'-Star', transform=ax1.transAxes,fontsize=14, va='top', ha='left', color = 'white')

plt.savefig(obj_dir+'/Combined_prob_od_'+object+'.pdf')


m_t = m_final

# Write header to mass loss file
fmass.write(f"={'='*80}\n")
fmass.write(f"Debris Disc Model Results: {object} ({ST}-type Star)\n")
fmass.write(f"{'='*80}\n")
fmass.write(f"Stellar Properties:\n")
fmass.write(f"  Luminosity: {Ls:.2f} L_sun\n")
fmass.write(f"  Mass: {Ms:.2f} M_sun\n")
fmass.write(f"  Radius: {Rs:.4f} R_sun\n")
fmass.write(f"  Temperature: {Ts:.0f} K\n")
fmass.write(f"\nDust Injection Parameters for Fiducial Model:\n")
fmass.write(f"  Injection rate (m_im): {m_im:.6e} Earth masses per timestep\n")
fmass.write(f"  Total timesteps: {timesteps}\n")
fmass.write(f"  Total mass injected (m_i): {m_im * timesteps:.6e} Earth masses\n")
fmass.write(f"  Grain distribution: Power-law (dN ∝ s^-{q})\n")
fmass.write(f"  Number of grain sizes: {n_gs}\n")
fmass.write(f"  Grain size range: {s_min} to {s_max} μm\n")
fmass.write(f"\nSystem Geometry for Fiducial Model:\n")
fmass.write(f"  Mean orbital radius (r_m): {rm:.2f} au\n")
fmass.write(f"  Radial width (r_w): {rw:.4f} au\n")
fmass.write(f"  Inner radius (r_in): {rin:.2f} au\n")
fmass.write(f"  Outer radius (r_out): {rout:.2f} au\n")
fmass.write(f"\nParametric Loop Results:\n")
fmass.write(f"{'-'*80}\n")
m_i_total = m_im * timesteps
mass_loss_baseline = m_i_total - m_t
mass_loss_pct_baseline = (1.0 - m_t / m_i_total) * 100.0
fmass.write(f"Baseline Model - Final Mass: {m_t:.6e} Earth masses\n")
fmass.write(f"  Total injected: {m_i_total:.6e} Earth masses\n")
fmass.write(f"  Mass lost: {mass_loss_baseline:.6e} Earth masses\n")
fmass.write(f"  Mass loss percentage: {mass_loss_pct_baseline:.1f}%\n")
fmass.write(f"{'-'*80}\n\n")

##Toggle for collision treatment in time-evolved disc model##
# Options: True (with collisions) or False (no collisions)
USE_COLLISIONS = True

#Varying minimum grain sizes
# NOTE: Same m_im (dust mass injection) for all scenarios
# Differences in SEDs arise from different grain size distributions and their optical properties

# Helper function for parallelization
def compute_sm_scenario(sm, be_s, be_mask, s_gs, prob_densities_time, m_im, q, timesteps, rbins_bm, wr, m_i_total, rm, rw, rin, rout, Ns_baseline):
    """Compute single SM scenario - suitable for parallelization"""
    smin_mask = s_gs >= sm
    active_mask = be_mask & smin_mask
    
    # CRITICAL: Use Ns_baseline (calculated from FULL distribution) even for subset
    # This ensures consistent mass across all scenarios
    Ns_subset = Ns_baseline[active_mask]
    
    # Recalculate m_i_total for the SUBSET of grains
    n_grains_subset = np.sum(active_mask)
    n_grains_full = len(s_gs)
    m_i_total_sm = m_i_total * (n_grains_subset / n_grains_full)
    
    OD_sr, OD_r, CS_s, n_sr, m_f = compute_time_evolved_disc_from_3d(
        be_s[active_mask],
        prob_densities_time[:, active_mask, :],
        s_gs[active_mask],
        m_im, q, timesteps
    )
    
    f_sd = interpolate.interp2d(s_gs[active_mask], rbins_bm, CS_s, kind='linear')
    SED_total, flux_b, _, _, _, _ = DustyMM(sm, m_f, q, rm, rw, rin, rout, f_sd)
    
    mass_loss_sm = m_i_total_sm - m_f
    mass_loss_pct_sm = (1.0 - m_f / m_i_total_sm) * 100.0
    
    return {
        'sm': sm,
        'OD_r': OD_r,
        'flux_b': flux_b,
        'm_f': m_f,
        'mass_loss': mass_loss_sm,
        'mass_loss_pct': mass_loss_pct_sm
    }

# Run SM scenarios in parallel or sequential based on toggle
# First, calculate Ns from FULL grain distribution for consistent normalization across subsets
dMs_full = (s_gs*1e-4)**-q * rho * (4/3) * pi * (s_gs*1e-4)**3 
dNc_full = (m_im * Me * 1e3) / np.sum(dMs_full)
Ns_baseline = dNc_full * (s_gs*1e-4)**-q

fmass.write("\n### MINIMUM GRAIN SIZE VARIATION (SM LOOP) ###\n")
if USE_PARALLEL:
    print("SM Loop: Running in parallel mode...")
    sm_results = Parallel(n_jobs=-1, backend='loky')(
        delayed(compute_sm_scenario)(sm, be_s, be_mask, s_gs, prob_densities_time, m_im, q, timesteps, rbins_bm, wr, m_i_total, rm, rw, rin, rout, Ns_baseline)
        for sm in sm_range
    )
else:
    print("SM Loop: Running in sequential mode...")
    sm_results = [
        compute_sm_scenario(sm, be_s, be_mask, s_gs, prob_densities_time, m_im, q, timesteps, rbins_bm, wr, m_i_total, rm, rw, rin, rout, Ns_baseline)
        for sm in sm_range
    ]

# Plot and log results (sequential)
plt.clf()
fig, (ax1, ax2) = plt.subplots(nrows = 1, ncols = 2, figsize = (16,4.8))

for result in sm_results:
    ax1.plot(rbins_bm, result['OD_r'])
    ax2.plot(wr, result['flux_b']*1000, label = 's$_{min}$: '+str(np.round(result['sm'],2))+' $\mu$m', zorder = 4)
    fmass.write(f"s_min: {result['sm']:.4f} um  |  m_f: {result['m_f']:.6e} Earth masses  |  m_loss: {result['mass_loss']:.6e} ({result['mass_loss_pct']:.1f}%)\n")


ax2.plot(wr,flux_nu*1000, 'k',linewidth = 1, label = 'Photosphere', zorder = 3)
ax2.set_xlim([0.3, 3000])

# Set ylim to accommodate all plotted data with adequate margin
# Find maximum from all lines in the plot
max_flux = np.nanmax(flux_nu*1000)
for line in ax2.get_lines():
    y_data = line.get_ydata()
    if len(y_data) > 0:
        line_max = np.nanmax(y_data[y_data > 0])
        if not np.isnan(line_max):
            max_flux = max(max_flux, line_max)

# Set upper limit with 10x margin above max flux for visibility
ylim_adjusted = 10 ** np.ceil(np.log10(max_flux)) * 10

if ST == 'M':
    ax2.set_ylim([MS_low, ylim_adjusted])
else:
    ax2.set_ylim([1, ylim_adjusted])
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.tick_params(axis='x', labelsize = 12)
ax2.tick_params(axis='y', labelsize = 12)
ax2.xaxis.set_major_formatter(formatter)
#ax2.yaxis.set_major_formatter(formatter)
ax2.set_xlabel('Wavelength [$\mu$m]',fontsize = 16)
ax2.set_ylabel('Flux Density [mJy]', fontsize = 16)
#ax2.set_title(object)
ax2.legend()


ax1.set_xlabel('Radial Distance [au]', fontsize = 16)
ax1.set_xlim([1,200])
# Dynamically set y-axis limits: min one order below smallest peak, max one order above largest peak
peaks = np.array([np.nanmax(result['OD_r']) for result in sm_results])
min_peak = np.nanmin(peaks)
od_ylim_min = 10 ** (np.floor(np.log10(min_peak)) - 1)
od_ylim_max = 10 ** np.ceil(np.log10(np.nanmax(peaks)))
ax1.set_ylim([od_ylim_min, od_ylim_max])
#ax1.set_ylim([10**-8,10**-1])
#ax1.set_ylabel('Normalised number density [-]')
ax1.set_ylabel('Geometric Optical Depth [-]', fontsize = 16)
#ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.xaxis.set_major_formatter(formatter)
ax1.text(0.02, 0.98, ST+'-Star', transform=ax1.transAxes,fontsize=14, va='top', ha='left')
#ax1.text(0.02,0.98, 'M-Star', fontsize = 14)
plt.savefig(obj_dir + '/SEDs_smin_'+object+'.pdf')

#Stellar distance
plt.clf()
fig, (ax1, ax2) = plt.subplots(nrows = 1, ncols = 2, figsize = (16,4.8))

fmass.write("\n### STELLAR DISTANCE VARIATION (RM LOOP) ###\n")

# Helper function for RM parallelization
def compute_rm_scenario(r_m, be_s, be_mask, s_gs, timesteps, rbins_bm, rin, rout, rw, wr, m_im, q, s_min, m_i_total):
    """Compute single RM scenario - suitable for parallelization"""
    # Recompute 3D time-evolved distribution for this r_m value
    gauss_mask = (rbins_bm >= rin) & (rbins_bm <= rout)
    ddgauss = np.where(gauss_mask, np.exp(-0.5 * ((rbins_bm - r_m) / rw) ** 2), 0)
    ddgauss /= np.sum(ddgauss)
    ddgauss = np.where(ddgauss < 1e-4 * np.max(ddgauss), 0, ddgauss)
    f_gauss_param = interpolate.interp1d(rbins_bm, ddgauss)

    prob_densities_time = np.zeros((len(rbins_bm), len(be_s), timesteps))
    for idx, r in enumerate(rbins_bm):
        if f_gauss_param(r) != 0:
            prob_3d = prob_grain_rp_prc_time_evolved_3d(be_s[be_mask], r, s_gs, timesteps)
            prob_densities_time[:, be_mask, :] += f_gauss_param(r) * prob_3d
    
    OD_sr, OD_r, CS_s, n_sr, m_f = compute_time_evolved_disc_from_3d(
        be_s[be_mask],
        prob_densities_time,
        s_gs,
        m_im, q, timesteps
    )
    
    f_sd = interpolate.interp2d(s_gs, rbins_bm, CS_s, kind='linear')
    SED_total, flux_b, _, _, _, _ = DustyMM(s_min, m_f, q, r_m, rw, rin, rout, f_sd)
    
    mass_loss_rm = m_i_total - m_f
    mass_loss_pct_rm = (1.0 - m_f / m_i_total) * 100.0
    
    return {
        'r_m': r_m,
        'OD_r': OD_r,
        'flux_b': flux_b,
        'm_f': m_f,
        'mass_loss': mass_loss_rm,
        'mass_loss_pct': mass_loss_pct_rm
    }

# Run RM scenarios in parallel or sequential
if USE_PARALLEL:
    print("RM Loop: Running in parallel mode...")
    rm_results = Parallel(n_jobs=-1, backend='loky')(
        delayed(compute_rm_scenario)(r_m, be_s, be_mask, s_gs, timesteps, rbins_bm, rin, rout, rw, wr, m_im, q, s_min, m_i_total)
        for r_m in rm_range
    )
else:
    print("RM Loop: Running in sequential mode...")
    rm_results = [
        compute_rm_scenario(r_m, be_s, be_mask, s_gs, timesteps, rbins_bm, rin, rout, rw, wr, m_im, q, s_min, m_i_total)
        for r_m in rm_range
    ]

# Plot and log results (sequential)
for result in rm_results:
    ax1.plot(rbins_bm, result['OD_r'])
    ax2.plot(wr, result['flux_b']*1000, label = 'r$_{m}$: '+str(result['r_m'])+' au', zorder = 4)
    fmass.write(f"r_m: {result['r_m']:.2f} au  |  m_f: {result['m_f']:.6e} Earth masses  |  m_loss: {result['mass_loss']:.6e} ({result['mass_loss_pct']:.1f}%)\n")


ax2.plot(wr,flux_nu*1000, 'k',linewidth = 1, label = 'Photosphere', zorder = 3)
ax2.set_xlim([0.3, 3000])

# Set ylim to accommodate all plotted data with adequate margin
max_flux = np.nanmax(flux_nu*1000)
for line in ax2.get_lines():
    y_data = line.get_ydata()
    if len(y_data) > 0:
        line_max = np.nanmax(y_data[y_data > 0])
        if not np.isnan(line_max):
            max_flux = max(max_flux, line_max)

ylim_adjusted = 10 ** np.ceil(np.log10(max_flux)) * 10

if ST == 'M':
    ax2.set_ylim([MS_low, ylim_adjusted])
else:
    ax2.set_ylim([1, ylim_adjusted])
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.tick_params(axis='x', labelsize = 12)
ax2.tick_params(axis='y', labelsize = 12)
ax2.xaxis.set_major_formatter(formatter)
#ax2.yaxis.set_major_formatter(formatter)
ax2.set_xlabel('Wavelength [$\mu$m]', fontsize = 16)
ax2.set_ylabel('Flux Density [mJy]', fontsize = 16)
#ax2.set_title(object)
ax2.legend()


ax1.set_xlabel('Radial Distance [au]', fontsize = 16)
ax1.set_xlim([1,300])
# Dynamically set y-axis limits: min one order below smallest peak, max one order above largest peak
peaks = np.array([np.nanmax(result['OD_r']) for result in rm_results])
min_peak = np.nanmin(peaks)
od_ylim_min = 10 ** (np.floor(np.log10(min_peak)) - 1)
od_ylim_max = 10 ** np.ceil(np.log10(np.nanmax(peaks)))
ax1.set_ylim([od_ylim_min, od_ylim_max])
#ax1.set_ylim([10**-8,10**-1])
#ax1.set_ylabel('Normalised number density [-]')
ax1.set_ylabel('Geometric Optical Depth [-]', fontsize = 16)
#ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.xaxis.set_major_formatter(formatter)
#ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.text(0.02, 0.98, ST+'-Star', transform=ax1.transAxes,fontsize=14, va='top', ha='left')
ax1.xaxis.set_major_formatter(formatter)

plt.savefig(obj_dir + '/SED_radial_flux_rmean_'+object+'.pdf')


#Changing radial width
plt.clf()
fig, (ax1, ax2) = plt.subplots(nrows = 1, ncols = 2, figsize = (16,4.8))

fmass.write("\n### RADIAL WIDTH VARIATION (RW LOOP) ###\n")

# Helper function for RW parallelization
def compute_rw_scenario(r_w, be_s, be_mask, s_gs, timesteps, rbins_bm, rin, rout, rm, wr, m_im, q, s_min, m_i_total):
    """Compute single RW scenario - suitable for parallelization"""
    rwtest = r_w * rm / 2.3548
    gauss_mask = (rbins_bm >= rin) & (rbins_bm <= rout)
    ddgauss = np.where(gauss_mask, np.exp(-0.5 * ((rbins_bm - rm) / rwtest) ** 2), 0)
    ddgauss /= np.sum(ddgauss)
    ddgauss = np.where(ddgauss < 1e-4 * np.max(ddgauss), 0, ddgauss)
    f_gauss_param = interpolate.interp1d(rbins_bm, ddgauss)

    prob_densities_time = np.zeros((len(rbins_bm), len(be_s), timesteps))
    for idx, r in enumerate(rbins_bm):
        if f_gauss_param(r) != 0:
            prob_3d = prob_grain_rp_prc_time_evolved_3d(be_s[be_mask], r, s_gs, timesteps)
            prob_densities_time[:, be_mask, :] += f_gauss_param(r) * prob_3d
    
    OD_sr, OD_r, CS_s, n_sr, m_f = compute_time_evolved_disc_from_3d(
        be_s[be_mask],
        prob_densities_time,
        s_gs,
        m_im, q, timesteps
    )
    
    f_sd = interpolate.interp2d(s_gs, rbins_bm, CS_s, kind='linear')
    SED_total, flux_b, _, _, _, _ = DustyMM(s_min, m_f, q, rm, r_w, rin, rout, f_sd)
    
    mass_loss_rw = m_i_total - m_f
    mass_loss_pct_rw = (1.0 - m_f / m_i_total) * 100.0
    
    return {
        'r_w': r_w,
        'OD_r': OD_r,
        'flux_b': flux_b,
        'm_f': m_f,
        'mass_loss': mass_loss_rw,
        'mass_loss_pct': mass_loss_pct_rw
    }

# Run RW scenarios in parallel or sequential
if USE_PARALLEL:
    print("RW Loop: Running in parallel mode...")
    rw_results = Parallel(n_jobs=-1, backend='loky')(
        delayed(compute_rw_scenario)(r_w, be_s, be_mask, s_gs, timesteps, rbins_bm, rin, rout, rm, wr, m_im, q, s_min, m_i_total)
        for r_w in rw_range
    )
else:
    print("RW Loop: Running in sequential mode...")
    rw_results = [
        compute_rw_scenario(r_w, be_s, be_mask, s_gs, timesteps, rbins_bm, rin, rout, rm, wr, m_im, q, s_min, m_i_total)
        for r_w in rw_range
    ]

# Plot and log results (sequential)
for result in rw_results:
    ax1.plot(rbins_bm, result['OD_r'])
    ax2.plot(wr, result['flux_b']*1000, label = 'r$_{w}$: '+str(result['r_w'])+' au', zorder = 4)
    fmass.write(f"r_w: {result['r_w']:.4f} au  |  m_f: {result['m_f']:.6e} Earth masses  |  m_loss: {result['mass_loss']:.6e} ({result['mass_loss_pct']:.1f}%)\n")

ax2.plot(wr,flux_nu*1000, 'k',linewidth = 1, label = 'Photosphere', zorder = 3)
ax2.set_xlim([0.3, 3000])

# Set ylim to accommodate all plotted data with adequate margin
max_flux = np.nanmax(flux_nu*1000)
for line in ax2.get_lines():
    y_data = line.get_ydata()
    if len(y_data) > 0:
        line_max = np.nanmax(y_data[y_data > 0])
        if not np.isnan(line_max):
            max_flux = max(max_flux, line_max)

ylim_adjusted = 10 ** np.ceil(np.log10(max_flux)) * 10

if ST == 'M':
    ax2.set_ylim([MS_low, ylim_adjusted])
else:
    ax2.set_ylim([1, ylim_adjusted])
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.tick_params(axis='x', labelsize = 16)
ax2.tick_params(axis='y', labelsize = 16)
ax2.xaxis.set_major_formatter(formatter)
#ax2.yaxis.set_major_formatter(formatter)
ax2.set_xlabel('Wavelength [$\mu$m]', fontsize = 16)
ax2.set_ylabel('Flux Density [mJy]', fontsize = 16)
#ax.set_title(object)
ax2.legend()


ax1.set_xlabel('Radial Distance [au]', fontsize = 16)
ax1.set_xlim([1,300])
# Dynamically set y-axis limits: min one order below smallest peak, max one order above largest peak
peaks = np.array([np.nanmax(result['OD_r']) for result in rw_results])
min_peak = np.nanmin(peaks)
od_ylim_min = 10 ** (np.floor(np.log10(min_peak)) - 1)
od_ylim_max = 10 ** np.ceil(np.log10(np.nanmax(peaks)))
ax1.set_ylim([od_ylim_min, od_ylim_max])
#ax1.set_ylim([10**-8,10**-1])
#ax1.set_ylabel('Normalised number density [-]')
ax1.set_ylabel('Geometric Optical Depth [-]', fontsize = 16)
#ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.xaxis.set_major_formatter(formatter)
#ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.text(0.02, 0.98, ST+'-Star', transform=ax1.transAxes,fontsize=14, va='top', ha='left')
ax1.xaxis.set_major_formatter(formatter)


plt.savefig(obj_dir+'/SED_radial_flux_rwidth_'+object+'.pdf')
rwthin = 0.01 #very narrow ring
#Changing asymmetric
# Helper function for RWA parallelization
def compute_rwa_scenario(r_wr, be_s, be_mask, s_gs, m_im, q, timesteps, rbins_bm, wr, s_min, rm, rw, rin, rout, m_i_total):
    """Compute single RWA (asymmetric width) scenario - suitable for parallelization"""
    rwtest = r_wr * rm / 2.3548
    gauss_mask = (rbins_bm >= rin) & (rbins_bm <= rout)
    
    ddgauss = np.where(
        rbins_bm < rm,
        np.exp(-0.5 * ((rbins_bm - rm) / rwthin)**2),
        np.where((rbins_bm >= rm) & (rbins_bm <= rout), np.exp(-0.5 * ((rbins_bm - rm) / rwtest)**2), 0.0)
    )
    
    ddgauss /= np.sum(ddgauss)
    ddgauss = np.where(ddgauss < 1e-4 * np.max(ddgauss), 0, ddgauss)
    f_gauss_param = interpolate.interp1d(rbins_bm, ddgauss)
    
    prob_densities_time = np.zeros((len(rbins_bm), len(be_s), timesteps))
    for idx, r in enumerate(rbins_bm):
        if f_gauss_param(r) != 0:
            prob_3d = prob_grain_rp_prc_time_evolved_3d(be_s[be_mask], r, s_gs, timesteps)
            prob_densities_time[:, be_mask, :] += f_gauss_param(r) * prob_3d
    
    OD_sr, OD_r, CS_s, n_sr, m_f = compute_time_evolved_disc_from_3d(
        be_s[be_mask],
        prob_densities_time,
        s_gs,
        m_im, q, timesteps
    )
    
    f_sd = interpolate.interp2d(s_gs, rbins_bm, CS_s, kind='linear')
    SED_total, flux_b, _, _, _, _ = DustyMM(s_min, m_f, q, rm, rw, rin, rout, f_sd)
    
    mass_loss_asy = m_i_total - m_f
    mass_loss_pct_asy = (1.0 - m_f / m_i_total) * 100.0
    
    return {
        'r_wr': r_wr,
        'OD_r': OD_r,
        'flux_b': flux_b,
        'm_f': m_f,
        'mass_loss': mass_loss_asy,
        'mass_loss_pct': mass_loss_pct_asy
    }

plt.clf()
fig, (ax1, ax2) = plt.subplots(nrows = 1, ncols = 2, figsize = (16,4.8))

fmass.write("\n### ASYMMETRIC PROFILE VARIATION (ASYMMETRIC LOOP) ###\n")

if USE_PARALLEL:
    print("RWA Loop: Running in parallel mode...")
    rwa_results = Parallel(n_jobs=-1, backend='loky')(
        delayed(compute_rwa_scenario)(r_wr, be_s, be_mask, s_gs, m_im, q, timesteps, rbins_bm, wr, s_min, rm, rw, rin, rout, m_i_total)
        for r_wr in rwa_range
    )
else:
    print("RWA Loop: Running in sequential mode...")
    rwa_results = [compute_rwa_scenario(r_wr, be_s, be_mask, s_gs, m_im, q, timesteps, rbins_bm, wr, s_min, rm, rw, rin, rout, m_i_total) for r_wr in rwa_range]

for result in rwa_results:
    ax1.plot(rbins_bm, result['OD_r'])
    ax2.plot(wr, result['flux_b']*1000, label = 'r$_{wr}$: '+str(result['r_wr'])+' au', zorder = 4)
    fmass.write(f"r_wr (asymmetric width): {result['r_wr']:.4f} au  |  m_f: {result['m_f']:.6e} Earth masses  |  m_loss: {result['mass_loss']:.6e} ({result['mass_loss_pct']:.1f}%)\n")

#Plotting parameters
ax2.plot(wr,flux_nu*1000, 'k',linewidth = 1, label = 'Photosphere', zorder = 3)
ax2.set_xlim([0.3, 3000])

# Set ylim to accommodate all plotted data with adequate margin
max_flux = np.nanmax(flux_nu*1000)
for line in ax2.get_lines():
    y_data = line.get_ydata()
    if len(y_data) > 0:
        line_max = np.nanmax(y_data[y_data > 0])
        if not np.isnan(line_max):
            max_flux = max(max_flux, line_max)

ylim_adjusted = 10 ** np.ceil(np.log10(max_flux)) * 10

if ST == 'M':
    ax2.set_ylim([MS_low, ylim_adjusted])
else:
    ax2.set_ylim([1, ylim_adjusted])
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.tick_params(axis='x', labelsize = 12)
ax2.tick_params(axis='y', labelsize = 12)
ax2.xaxis.set_major_formatter(formatter)
#ax2.yaxis.set_major_formatter(formatter)
ax2.set_xlabel('Wavelength [$\mu$m]', fontsize = 16)
ax2.set_ylabel('Flux Density [mJy]', fontsize = 16)
#ax.set_title(object)
ax2.legend()


ax1.set_xlabel('Radial Distance [au]', fontsize = 16)
ax1.set_xlim([1,300])
# Dynamically set y-axis limits: min one order below smallest peak, max one order above largest peak
peaks = np.array([np.nanmax(result['OD_r']) for result in rwa_results])
min_peak = np.nanmin(peaks)
od_ylim_min = 10 ** (np.floor(np.log10(min_peak)) - 1)
od_ylim_max = 10 ** np.ceil(np.log10(np.nanmax(peaks)))
ax1.set_ylim([od_ylim_min, od_ylim_max])
#ax1.set_ylim([10**-8,10**-1])
#ax1.set_ylabel('Normalised number density [-]')
ax1.set_ylabel('Geometric Optical Depth [-]', fontsize = 16)
#ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.xaxis.set_major_formatter(formatter)
#ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.text(0.02, 0.98, ST+'-Star', transform=ax1.transAxes,fontsize=14, va='top', ha='left')
ax1.xaxis.set_major_formatter(formatter)


plt.savefig(obj_dir+'/SED_radial_flux_agaussian_'+object+'.pdf')

# Close mass loss file - will be closed after all loops

#Change q
plt.clf()
fig, (ax1, ax2) = plt.subplots(nrows = 1, ncols = 2, figsize = (16,4.8))

fmass.write("\n### POWER-LAW EXPONENT VARIATION (Q LOOP) ###\n")

#Reset the radial profile to the original Gaussian for q variation testing
gauss_mask = (rbins_bm >= rin) & (rbins_bm <= rout)
ddgauss = np.where(gauss_mask, np.exp(-0.5 * ((rbins_bm - rm) / rw) ** 2), 0)
ddgauss /= np.sum(ddgauss)  # Normalise
ddgauss = np.where(ddgauss < 1e-4 * np.max(ddgauss), 0, ddgauss)  #remove very tiny values for computation ease


f_gauss = interpolate.interp1d(rbins_bm, ddgauss)

prob_densities_time = np.zeros((len(rbins_bm), len(be_s), timesteps))
for idx, r in enumerate(rbins_bm):
    if f_gauss(r) != 0:
        prob_3d = prob_grain_rp_prc_time_evolved_3d(be_s[be_mask], r, s_gs, timesteps)
        prob_densities_time[:, be_mask, :] += f_gauss(r) * prob_3d





# Helper function for q parallelization
def compute_q_scenario(q_i, be_s, be_mask, s_gs, prob_densities_time, m_im, timesteps, rbins_bm, wr, s_min, rm, rw, rin, rout, m_i_total):
    """Compute single q scenario - suitable for parallelization"""
    OD_sr, OD_r, CS_s, n_sr, m_f = compute_time_evolved_disc_from_3d(
        be_s[be_mask],
        prob_densities_time,
        s_gs,
        m_im, q_i, timesteps
    )
    
    f_sd = interpolate.interp2d(s_gs, rbins_bm, CS_s, kind='linear')
    SED_total, flux_b, _, _, _, _ = DustyMM(s_min, m_f, q_i, rm, rw, rin, rout, f_sd)
    
    mass_loss_q = m_i_total - m_f
    mass_loss_pct_q = (1.0 - m_f / m_i_total) * 100.0
    
    return {
        'q_i': q_i,
        'OD_r': OD_r,
        'flux_b': flux_b,
        'm_f': m_f,
        'mass_loss': mass_loss_q,
        'mass_loss_pct': mass_loss_pct_q
    }

# Run q scenarios in parallel or sequential
if USE_PARALLEL:
    print("q Loop: Running in parallel mode...")
    q_results = Parallel(n_jobs=-1, backend='loky')(
        delayed(compute_q_scenario)(q_i, be_s, be_mask, s_gs, prob_densities_time, m_im, timesteps, rbins_bm, wr, s_min, rm, rw, rin, rout, m_i_total)
        for q_i in q_range
    )
else:
    print("q Loop: Running in sequential mode...")
    q_results = [
        compute_q_scenario(q_i, be_s, be_mask, s_gs, prob_densities_time, m_im, timesteps, rbins_bm, wr, s_min, rm, rw, rin, rout, m_i_total)
        for q_i in q_range
    ]

# Plot and log results (sequential)
for result in q_results:
    ax1.plot(rbins_bm, result['OD_r'])
    ax2.plot(wr, result['flux_b']*1000, label = 'q: '+str(result['q_i']), zorder = 4)
    fmass.write(f"Power-law exponent (q): {result['q_i']:.2f}  |  m_f: {result['m_f']:.6e} Earth masses  |  m_loss: {result['mass_loss']:.6e} ({result['mass_loss_pct']:.1f}%)\n")

#    ax.plot(wr,SED_total_ml*1000, 'k', linewidth = 1, label = 'Star+Belt', zorder = 5)



##ax.set_title(object)
#ax.legend(loc = 'lower left')
ax2.plot(wr,flux_nu*1000, 'k',linewidth = 1, label = 'Photosphere', zorder = 3)
ax2.set_xlim([0.3, 3000])
if ST == 'M':
    ax2.set_ylim([MS_low, ylim])
else:
    ax2.set_ylim([1, ylim])
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.tick_params(axis='x', labelsize = 12)
ax2.tick_params(axis='y', labelsize = 12)
ax2.xaxis.set_major_formatter(formatter)
#ax2.yaxis.set_major_formatter(formatter)
ax2.set_xlabel('Wavelength [$\mu$m]', fontsize = 16)
ax2.set_ylabel('Flux Density [mJy]', fontsize = 16)
#ax.set_title(object)
ax2.legend()




ax1.set_xlabel('Radial Distance [au]', fontsize = 16)
ax1.set_xlim([1,300])
# Dynamically set y-axis limits: min one order below smallest peak, max one order above largest peak
peaks = np.array([np.nanmax(result['OD_r']) for result in q_results])
min_peak = np.nanmin(peaks)
od_ylim_min = 10 ** (np.floor(np.log10(min_peak)) - 1)
od_ylim_max = 10 ** np.ceil(np.log10(np.nanmax(peaks)))
ax1.set_ylim([od_ylim_min, od_ylim_max])
#ax1.set_ylim([10**-8,10**-1])
#ax1.set_ylabel('Normalised number density [-]')
ax1.set_ylabel('Geometric Optical Depth [-]', fontsize = 16)
#ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.xaxis.set_major_formatter(formatter)
#ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.text(0.02, 0.98, ST+'-Star', transform=ax1.transAxes,fontsize=14, va='top', ha='left')
ax1.xaxis.set_major_formatter(formatter)


plt.savefig(obj_dir+'/SED_radial_flux_q_'+object+'.pdf')




#############Different forces
#Fiducial system
#reset parent planetesimal belt location
rm = 100
rw = 0.1*rm/2.3548
q = 3.5
gauss_mask = (rbins_bm >= rin) & (rbins_bm <= rout)
ddgauss = np.where(gauss_mask, np.exp(-0.5 * ((rbins_bm - rm) / rw) ** 2), 0)
ddgauss /= np.sum(ddgauss)  # Normalise
ddgauss = np.where(ddgauss < 1e-4 * np.max(ddgauss), 0, ddgauss)  #remove very tiny values for computation ease


f_gauss = interpolate.interp1d(rbins_bm, ddgauss)


## Set up Mass loss file record ##
OD_Slopes = open(obj_dir + '/OD_Slopes_'+object+'.txt',"w+")




# Helper function for force parallelization
def compute_force_scenario(force_model, be_s, be_mask, s_gs, m_im, q, timesteps, rbins_bm, wr, s_min, rm, rw, rin, rout, m_i_total, f_gauss):
    """Compute single force model scenario - suitable for parallelization"""
    force_colors = {'All Forces': 'g', 'Gravity Only': 'b', 'Radiation Pressure': 'r'}
    force_labels = {
        'All Forces': 'All Forces (RP+PR+Collisions)',
        'Gravity Only': 'Gravity Only',
        'Radiation Pressure': 'Gravity + Radiation Pressure (No PR)'
    }
    
    if force_model == 'All Forces':
        prob_densities_time = np.zeros((len(rbins_bm), len(be_s), timesteps))
        for idx, r in enumerate(rbins_bm):
            if f_gauss(r) != 0:
                prob_3d = prob_grain_rp_prc_time_evolved_3d(be_s[be_mask], r, s_gs, timesteps)
                prob_densities_time[:, be_mask, :] += f_gauss(r) * prob_3d
    elif force_model == 'Gravity Only':
        prob_densities_time = np.zeros((len(rbins_bm), len(be_s), timesteps))
        for idx, r in enumerate(rbins_bm):
            if f_gauss(r) != 0:
                prob_3d = prob_grain_gravity_only_time_evolved_3d(r, s_gs, timesteps)
                prob_densities_time[:, :, :] += f_gauss(r) * prob_3d
    else:
        prob_densities_time = np.zeros((len(rbins_bm), len(be_s), timesteps))
        for idx, r in enumerate(rbins_bm):
            if f_gauss(r) != 0:
                prob_3d = prob_grain_gravity_rp_time_evolved_3d(be_s[be_mask], r, s_gs, timesteps)
                prob_densities_time[:, be_mask, :] += f_gauss(r) * prob_3d
    
    OD_sr, OD_r, CS_s, n_sr, m_f = compute_time_evolved_disc_from_3d(
        be_s[be_mask],
        prob_densities_time,
        s_gs,
        m_im, q, timesteps
    )
    
    f_sd = interpolate.interp2d(s_gs, rbins_bm, CS_s, kind='linear')
    SED_total, flux_b, _, _, _, _ = DustyMM(s_min, m_f, q, rm, rw, rin, rout, f_sd)
    
    mass_loss = m_i_total - m_f
    mass_loss_pct = (1.0 - m_f / m_i_total) * 100.0
    
    return {
        'force_model': force_model,
        'label': force_labels[force_model],
        'color': force_colors[force_model],
        'OD_r': OD_r,
        'flux_b': flux_b,
        'm_f': m_f,
        'mass_loss': mass_loss,
        'mass_loss_pct': mass_loss_pct
    }

plt.clf()
fig, (ax1, ax2) = plt.subplots(nrows = 1, ncols = 2, figsize = (16,4.8))

fmass.write("\n### FORCE VARIATION (ALL FORCES, GRAVITY ONLY, GRAVITY+RP) ###\n")

force_models = ['All Forces', 'Gravity Only', 'Radiation Pressure']

if USE_PARALLEL:
    print("Force Loop: Running in parallel mode...")
    force_results = Parallel(n_jobs=-1, backend='loky')(
        delayed(compute_force_scenario)(force_model, be_s, be_mask, s_gs, m_im, q, timesteps, rbins_bm, wr, s_min, rm, rw, rin, rout, m_i_total, f_gauss)
        for force_model in force_models
    )
else:
    print("Force Loop: Running in sequential mode...")
    force_results = [compute_force_scenario(force_model, be_s, be_mask, s_gs, m_im, q, timesteps, rbins_bm, wr, s_min, rm, rw, rin, rout, m_i_total, f_gauss) for force_model in force_models]

for result in force_results:
    ax1.plot(rbins_bm, result['OD_r'], result['color'])
    ax2.plot(wr, result['flux_b']*1000, result['color'], label=result['force_model'], zorder=4)
    fmass.write(f"Force Model: {result['label']}  |  m_f: {result['m_f']:.6e} Earth masses  |  m_loss: {result['mass_loss']:.6e} ({result['mass_loss_pct']:.1f}%)\n")

ax2.plot(wr, flux_nu*1000, 'k', linewidth=1, label='Photosphere', zorder=3)

if ST == 'M':
    ax2.set_ylim([MS_low, ylim_adjusted])
else:
    ax2.set_ylim([1, ylim_adjusted])
ax2.set_xlim([0.3, 3000])
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.tick_params(axis='x', labelsize=12)
ax2.tick_params(axis='y', labelsize=12)
ax2.xaxis.set_major_formatter(formatter)
ax2.set_xlabel('Wavelength [\u03bcm]', fontsize=16)
ax2.set_ylabel('Flux Density [mJy]', fontsize=16)
ax2.legend()

ax1.set_xlabel('Radial Distance [au]', fontsize=16)
ax1.set_xlim([1, 300])
# Dynamically set y-axis limits: min one order below smallest peak, max one order above largest peak
peaks = np.array([np.nanmax(result['OD_r']) for result in force_results])
min_peak = np.nanmin(peaks)
od_ylim_min = 10 ** (np.floor(np.log10(min_peak)) - 1)
od_ylim_max = 10 ** np.ceil(np.log10(np.nanmax(peaks)))
ax1.set_ylim([od_ylim_min, od_ylim_max])
ax1.set_ylabel('Geometric Optical Depth [-]', fontsize=16)
ax1.set_yscale('log')
ax1.xaxis.set_major_formatter(formatter)
ax1.text(0.02, 0.98, ST+'-Star', transform=ax1.transAxes, fontsize=14, va='top', ha='left')

# plt.tight_layout()
plt.savefig(obj_dir+'/SED_radial_flux_forces_'+object+'.pdf')
plt.close()

#Slope of Optical Depth beyond ring
# Slope = OD_slope(rbins_bm, OD_r_f, r_min=r_mins, r_max=r_maxs, return_A=False)
# OD_Slopes.write("All forces ")
# OD_Slopes.write(f"Power Low Exponent: {Slope} \n")

#Plotting
# ax1.plot(rbins_bm, OD_r_f, 'g')
# ax2.plot(wr,SED_disc_af*1000, 'g', label = 'All forces')





# #

# Helper function for composition parallelization
def compute_composition_scenario(comp_idx, be_s, be_mask, s_gs, m_im, q, timesteps, rbins_bm, wr, s_min, rm, rw, rin, rout, m_i_total, f_gauss, Ls, Ms, Rs, Ts):
    """Compute single composition scenario - suitable for parallelization"""
    compositions_data = [
        {'name': 'AS', 'file': 'silicate_d03', 'desc': 'Astronomical Silicate', 'rho': 3.3, 'use_existing': True},
        {'name': 'Carbon', 'file': 'AS_Carbon_0.5', 'desc': 'Carbon 50%', 'rho': 0.5*3.3 + 0.5*1.8, 'use_existing': False},
        {'name': 'WIC', 'file': 'AS_WaterIce_0.5', 'desc': 'Water Ice Crystalline 50%', 'rho': 0.5*3.3 + 0.5*2.0, 'use_existing': False}
    ]
    
    comp_data = compositions_data[comp_idx]
    comp_name = comp_data['name']
    rho = comp_data['rho']
    composition = comp_data['file']
    
    if comp_idx == 0:
        sblowout_val = sblowA if 'sblowA' in globals() else 0.0
        be_s_comp = be_s
        be_mask_comp = be_mask
    else:
        try:
            nk = pd.read_csv(composition + '.lnk', header=None, delim_whitespace=True)
            nkw = nk.iloc[:, 0].to_numpy()
            n = nk.iloc[:, 1].to_numpy()
            k = nk.iloc[:, 2].to_numpy()
            fn = interpolate.interp1d(nkw, n, fill_value='extrapolate')
            fk = interpolate.interp1d(nkw, k, fill_value='extrapolate')
            Tg_sr, Qpr_s, Qabs_sw, Qsca_sw, sblowout_val, beta = radpressure(Ls, Ms, Rs, Ts, rho, composition)
            be_s_comp = 0.574 * Ls * Qpr_s(s_gs) / (Ms * rho * s_gs)
            be_mask_comp = be_s_comp > 0
        except:
            sblowout_val = 0.0
            be_s_comp = be_s
            be_mask_comp = be_mask
    
    prob_densities_time = np.zeros((len(rbins_bm), len(be_s_comp), timesteps))
    for idx, r in enumerate(rbins_bm):
        if f_gauss(r) != 0:
            prob_3d = prob_grain_rp_prc_time_evolved_3d(be_s_comp[be_mask_comp], r, s_gs, timesteps)
            prob_densities_time[:, be_mask_comp, :] += f_gauss(r) * prob_3d
    
    OD_sr, OD_r, CS_s, n_sr, m_f = compute_time_evolved_disc_from_3d(
        be_s_comp[be_mask_comp],
        prob_densities_time,
        s_gs,
        m_im, q, timesteps
    )
    
    f_sd = interpolate.interp2d(s_gs, rbins_bm, CS_s, kind='linear')
    SED_total, flux_b, _, _, _, _ = DustyMM(s_min, m_f, q, rm, rw, rin, rout, f_sd)
    
    mass_loss = m_i_total - m_f
    mass_loss_pct = (1.0 - m_f / m_i_total) * 100.0
    
    return {
        'comp_idx': comp_idx,
        'comp_name': comp_name,
        'comp_desc': comp_data['desc'],
        'OD_r': OD_r,
        'flux_b': flux_b,
        'm_f': m_f,
        'mass_loss': mass_loss,
        'mass_loss_pct': mass_loss_pct,
        'sblowout': sblowout_val
    }

##Change Grain composition
plt.clf()
fig, (ax1, ax2) = plt.subplots(nrows = 1, ncols = 2, figsize = (16,4.8))

fmass.write("\n### GRAIN COMPOSITION VARIATION (COMPOSITION LOOP) ###\n")

#reset parent planetesimal belt location
rm = 100
rw = 0.1*rm/2.3548
q = 3.5
gauss_mask = (rbins_bm >= rin) & (rbins_bm <= rout)
ddgauss = np.where(gauss_mask, np.exp(-0.5 * ((rbins_bm - rm) / rw) ** 2), 0)
ddgauss /= np.sum(ddgauss)
ddgauss = np.where(ddgauss < 1e-4 * np.max(ddgauss), 0, ddgauss)

f_gauss = interpolate.interp1d(rbins_bm, ddgauss)

sbrAS = sblowA
comp_range = [0, 1, 2]

if USE_PARALLEL:
    print("Composition Loop: Running in parallel mode...")
    comp_results = Parallel(n_jobs=-1, backend='loky')(
        delayed(compute_composition_scenario)(comp_idx, be_s, be_mask, s_gs, m_im, q, timesteps, rbins_bm, wr, s_min, rm, rw, rin, rout, m_i_total, f_gauss, Ls, Ms, Rs, Ts)
        for comp_idx in comp_range
    )
else:
    print("Composition Loop: Running in sequential mode...")
    comp_results = [compute_composition_scenario(comp_idx, be_s, be_mask, s_gs, m_im, q, timesteps, rbins_bm, wr, s_min, rm, rw, rin, rout, m_i_total, f_gauss, Ls, Ms, Rs, Ts) for comp_idx in comp_range]

sbrCarb = comp_results[1]['sblowout']
sbrWIC = comp_results[2]['sblowout']

for result in comp_results:
    ax1.plot(rbins_bm, result['OD_r'])
    ax2.plot(wr, result['flux_b']*1000, label=result['comp_name'], zorder=4)
    fmass.write(f"Composition: {result['comp_name']} ({result['comp_desc']})  |  m_f: {result['m_f']:.6e} Earth masses  |  m_loss: {result['mass_loss']:.6e} ({result['mass_loss_pct']:.1f}%)\n")

#Extra Plotting features

ax2.plot(wr,flux_nu*1000, 'k',linewidth = 1, label = 'Photosphere', zorder = 3)
ax2.set_xlim([0.3, 3000])
if ST == 'M':
    ax2.set_ylim([MS_low, ylim])
else:
    ax2.set_ylim([1, ylim])
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.tick_params(axis='x', labelsize = 12)
ax2.tick_params(axis='y', labelsize = 12)
ax2.xaxis.set_major_formatter(formatter)
#ax2.yaxis.set_major_formatter(formatter)
ax2.set_xlabel('Wavelength [$\mu$m]', fontsize = 16)
ax2.set_ylabel('Flux Density [mJy]', fontsize = 16)
#ax.set_title(object)
ax2.legend(loc = 'upper right')


ax1.set_xlabel('Radial Distance [au]', fontsize = 16)
ax1.set_xlim([1,300])
# Dynamically set y-axis limits: min one order below smallest peak, max one order above largest peak
peaks = np.array([np.nanmax(result['OD_r']) for result in comp_results])
min_peak = np.nanmin(peaks)
od_ylim_min = 10 ** (np.floor(np.log10(min_peak)) - 1)
od_ylim_max = 10 ** np.ceil(np.log10(np.nanmax(peaks)))
ax1.set_ylim([od_ylim_min, od_ylim_max])
#ax1.set_ylim([10**-8,10**-1])
#ax1.set_ylabel('Normalised number density [-]')
ax1.set_ylabel('Geometric Optical Depth [-]', fontsize = 16)
#ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.xaxis.set_major_formatter(formatter)
#ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.text(0.02, 0.98, ST+'-Star', transform=ax1.transAxes,fontsize=14, va='top', ha='left')
ax1.xaxis.set_major_formatter(formatter)


plt.savefig(obj_dir + '/SED_radial_comp_'+object+'.pdf')


f = open(obj_dir + '/Blowout_ranges_'+object+'.txt',"w+")
f.write(f"AS: {sbrAS} mu \n")
f.write(f"Carbon: {sbrCarb} mu \n")
f.write(f"WIC: {sbrWIC} mu \n")
f.close()

# Now close the mass loss file after all loops are complete
fmass.write(f"\n{'='*80}\n")
fmass.write(f"Analysis completed at: {pd.Timestamp.now()}\n")
fmass.write(f"{'='*80}\n")
fmass.close()

##Compare No additional forces to all forces
#plt.clf()
#fig, (ax1, ax2) = plt.subplots(nrows = 1, ncols = 2, figsize = (16,4.8))


# fmass.close()
