#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 20 17:26:49 2021

@author: lucas
"""

import numpy.linalg as la
import numpy as np
import scipy.sparse as spsp
import matplotlib.pyplot as plt
from scipy import stats
from mesh import detect_zone as dz
from mesh import edgestruct as es

def param(k,rk):
    if k  == 1:
         C = np.array([[1],[1]])
            
         d = np.array([1]) 
        
         bbeta = None
        
    if k == 2:
         C = np.zeros((3,2))
         C[0,0] = 3/2
         C[0,1] = -1/2
         C[1,0] = 1/2
         C[1,1] =  1/2
         C[2,0] = -1/2
         C[2,1] =  3/2
        
         d = np.array([2/3, 1/3])
         
         bbeta = None
    
    if k == 3:
         C = np.zeros((4,3))      
         C[0,0] = 11/6
         C[0,1] = -7/6
         C[0,2] = 1/3
         C[1,0] =  1/3
         C[1,1] = 5/6
         C[1,2] =  -1/6
         C[2,0] =-1/6 
         C[2,1] = 5/6 
         C[2,2] = 1/3 
         C[3,0] = 1/3 
         C[3,1] = -7/6 
         C[3,2] = 11/6 
         
         d = np.array([3/10, 3/5, 1/10])    
         
         bbeta = np.array([1, -4, 3, 1, 0, -1,  3 ,  -4 , 1])
         bbeta = bbeta.reshape((3,3))
        
    if rk  == 1:
        A = np.array([[0],[1]])
        
    if rk == 3:
        A = np.zeros((4,3))
        A[1,0] = 1
        A[2,:2] = 1/4
        A[3,:2], A[3,2] =  1/6,  4/6
        
        
    if rk == 4:
        A = np.zeros((5,4))
        A[1,0] = 1/2
        A[2,1] = 1/2
        A[3,2] =  1
        A[4,-1] = 1/6 
        A[4,0] = 1/6
        A[4,1:3] = 1/3 
        
    return C, d , bbeta , A

def interpol_WENO(phi,dt,N,k,rk,bnd):
    
        alpha = np.zeros(k)
        beta = np.zeros(k)
        
        C = param(k,rk)[0]        
        d = param(k,rk)[1]
        bbeta = param(k,rk)[2]   
                
        eps = 1e-6  
                
        phi_approx_p = np.zeros((N + 1,1))
        phi_approx_m = np.zeros((N + 1,1))    
                        
        Phi = np.zeros(N + 2*k)
        
        if bnd == 'dir':
            Phi[0 : k] = phi[0]                 ## Conditions de Ditrichlet au bord
            Phi[k : k + N] = phi[:]
            Phi[k + N :] = phi[-1]
                                      
                                                          
        for i in range(N + 2):
            w = []
            wprime = []
            ii = i + k - 1
            
            for r in range (k):  
                
                if k == 1:         
                    alpha[r] = 1    
                                    
                if k == 2:
                    beta[r] = (Phi[ii + 1 - r] - Phi[ii - r])**2
                    
                    alpha[r] = d[r] / (eps + beta[r])**2 
                    
                if k == 3:
                    beta[r] = (13/12) * (Phi[ii + 2 - r] - 2*Phi[ii + 1 - r] + Phi[ii - r])**2 
                    + (1/4) * (bbeta[r,0] * Phi[ii + 2 - r] + bbeta[r,1] * Phi[ii + 1 - r] + bbeta[r,2] * Phi[ii - r] )**2
                    
                    alpha[r] = d[r] / (eps + beta[r])**2
                    
                
                w.append(np.dot(C[r+1,:] , Phi[ii - r : ii - r + k].T))
                wprime.append(np.dot(C[r,:] , Phi[ii - r : ii - r + k].T))
                 
           
            s_alpha = np.sum(alpha)            
            
            if i == 0:
                phi_approx_m[i] = np.sum(alpha * w) / s_alpha
                    
            if i == N + 1:
                phi_approx_p[i-1] = np.sum(alpha * wprime) / s_alpha
                     
            else:
                phi_approx_m[i] = np.sum(alpha * w) / s_alpha
                phi_approx_p[i-1] = np.sum(alpha * wprime) / s_alpha
                                            
        return phi_approx_m, phi_approx_p
    
    
def L(phi,N,h,dt,c,k,rk,bnd):
        
    phi_approx_m, phi_approx_p = interpol_WENO(phi,dt,N,k,rk,bnd)
    b = np.zeros((N,1))
    b = -(((c + abs(c) )/ 2) * (phi_approx_m[1 : N + 1,0] - phi_approx_m[0 : N,0]) / h)
    b -= (((c - abs(c) )/ 2) * (phi_approx_p[1 : N + 1,0] - phi_approx_p[0 : N,0]) / h)
    b = b.reshape((N,1))
    return b
            
#Runge-Kuta 
    
def WENO_iter(phi,N,h,dt,c,k,rk,bnd):
        
    A = param(k,rk)[3]
          
    v = np.zeros((N,rk))
    Lt = np.zeros((N,rk))
    
    for i in range(0, rk):            
            v[:,i] = phi + dt * np.dot(Lt, A[i,:].T)
            Lt[:,i] = L(v[:,i], N, h, dt, c, k, rk, bnd)[:,0]
                    
    phi_new = phi + dt * np.dot(Lt, A[rk,:].T)   
    
    return phi_new


def WENO(M_cartesian,phi,dt,tps,Nt,rk,k,u,v,bnd):
    
    hx = M_cartesian.hx
    hy = M_cartesian.hy
    Nx = M_cartesian.nx
    Ny = M_cartesian.ny 
    
    M = M_cartesian.toMesh()
    
    phi_old = np.zeros(((Ny,Nx)))
    phi_new_x = np.zeros(((Ny,Nx)))
    phi_new = np.zeros(((Ny,Nx)))
    
    c_x = np.zeros((Ny,Nx))
    c_y = np.copy(c_x)

    for i in range(Ny):
        phi_old[i,:] = phi[M_cartesian.k[:,i]]
        c_x[i,:] = u[M_cartesian.k[:,i]]
        c_y[i,:] = v[M_cartesian.k[i,:]]
    
    plt.figure(1)    
    es.plotdiscrete(M,phi_old.reshape(Nx*Ny,))
    plt.pause(dt)
        
    for i in range(Ny):
        phi_new_x[i,:] = WENO_iter(phi_old[i,:],Nx,hx,dt/2,c_x[i,:],k,rk,bnd)
              
    for j in range(Nx):
        phi_new[:,j] = WENO_iter(phi_new_x[:,j],Ny, hy,dt/2,c_y[:,j],k,rk,bnd)
        
    phi_new = phi_new.reshape(Nx*Ny,)    
    plt.figure(1)
    plt.pause(dt)        
    
    return phi_new
        