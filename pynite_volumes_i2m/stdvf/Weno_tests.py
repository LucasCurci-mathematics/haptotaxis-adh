#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr 16 08:32:40 2021

@author: lucas
"""

import matplotlib.pyplot as plt
import numpy.linalg as la
import numpy as np
import scipy.sparse as spsp
from mesh import edgestruct as es
from stdvf import geometry as geo
from stdvf import VF4_basics as vf4
from stdvf import Weno_basics as weno
#import mixWENO_upwind as mix

plt.close('all')


def phi(choix,x):
    """fonction level_set à transporter""
        
    """
    if choix==1:
        return np.sin(np.pi * (x[:,0] + x[:,1]))
    
    if choix==2:
        return (x[:,0]-0.5)**2+(x[:,1]-0.5)**2-0.2**2 < 0
    
    if choix==3:
        return (x[:,0])**2+(x[:,1])**2-0.4**2<0  
    
    if choix==4:
        return x[:,1]*(x[:,0]-0.5)**2+(x[:,1]-0.5)**2-0.2**2<0
    
    if choix==5:
        return (np.tanh(0.1*(x[:,0]-0.2))>0)*(np.tanh(0.1*(x[:,0]-0.8))<0)*((x[:,1]-0.5)*(x[:,0]-0.5)**2+(x[:,1]-0.5)**2-0.2**2<0)
    
def vitesse(choix_v,x):
    """Composantes du champ de vitesse""
        
    """
    if choix_v == 1:
        return 1
    if choix_v == 2:
        return np.sin(2*np.pi*x[:,0]*x[:,1])
    if choix_v == 3:
        return x[:,0]
    if choix_v == 4:
        return np.cos(2*np.pi*x[:,0]*x[:,1])
    if choix_v == 5:
        return x[:,1]
    
    
##Choix des fonctions tests transport et vitesse

choix = 2
choix_u = 1
choix_v = 1

##Création d'un maillage test

maillage_rectangle = True

if maillage_rectangle:
    Nx = 30
    Ny = 30
    M_cartesian = es.Cartesian(Nx, Ny)
    M = M_cartesian.toMesh()
    
hx = M_cartesian.hx
hy = M_cartesian.hy

##Création des maillages shift tests
    
M_x = M_cartesian.toPoints([0,hx/2])
M_y = M_cartesian.toPoints([hy/2,0])

##Préparation des donnés initiales, les fonctions doivent avoir pour taille
##le nombre de mailles du maillage

phi_0 = phi(choix,M.centres)
u = vitesse(choix_u,M_x)
v = vitesse(choix_v,M_y)


if np.isscalar(u):
    u = u * np.ones(Nx*Ny)
if np.isscalar(v):
    v = v * np.ones(Nx*Ny)

##Création du pas de temps et du nombre d'itérations tests

Tmax = 1
dt = 0.01
tps = np.arange(0,Tmax,dt)
Nt = 50

##Paramètres Runge Kutta et WENO

k = 3
rk = 4     

##Test itérations WENO
n = 1

while(n < Nt):
    phi_new = weno.WENO(M_cartesian,phi_0,dt,tps,Nt,rk,k,u,v,'dir')
    n = n + 1
    phi_0 = np.copy(phi_new)    


##Test procédure mixte WENO_upwind    

#mix.WENO(M,M_bis,M_ter,M_cartesian,M_cartesian_shift_x,M_cartesian_shift_y,phi,dt,tps,Nt,rk,k,u,v,choix,choix_v,'dir')







