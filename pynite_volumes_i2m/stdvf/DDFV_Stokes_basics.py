#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec  6 17:16:26 2019

@author: florence
"""

import warnings as wng
from pynite_volumes_i2m.mesh import edgestruct as es
import scipy.sparse as spsp
import numpy as np
#import numpy.linalg as la
#import matplotlib.pyplot as plt
#import matplotlib.collections as coll
from pynite_volumes_i2m.stdvf import geometry as geo
#import DDFV_basics as ddfv
import DDFV_mesh as ddfvm
conc = np.concatenate



    
def DDFVStokes_mat_rhs(E,M_bnd, D_bnd,param):
    """DDFVStokes_mat_rhs(E,M_bnd,D_bnd)

    computes the matrix discretization of the Stokes operator via the DDFV
    finite volume scheme as well as the rhs corresponding to non homogeneous BC. 

    parameters : E a DDFVMesh object,
                 M_bnd information on boundary conditions
                 D_bnd ordering the unknowns
    returns : a triple (row, col, val) such that the coefficient of the matrix
        is non zero only if it and a tuple (row_rsh, val_rhs) for the contribution of BC
    
    """
    if not E.isadmissible():
        raise TypeError('E does not have the right structure for this scheme')
        
    
    
    #  initialization
    row = np.empty(0, dtype='int')
    col = np.empty(0, dtype='int')  
    val = np.empty(0, dtype='float')
    row_rhs = np.empty(0, dtype='int')
    val_rhs = np.empty(0, dtype='float')
    # numbering
    phiCu,phiVu,phiCv,phiVv,phipin,phipbnd=D_bnd
    Nunk=max([max(D_bnd[i]) for i in range(6)])+1
    #_____________________________________
    #Inner edges
    #_____________________________________    
    # indS0S1 list of inner edges such that S0, S1 both are unknowns 
    indS0S1_i=np.where((phiVu[E.inner[0]]>-1)*(phiVu[E.inner[1]]>-1))
    # indS0 list of inner edges such that S0 are unknowns but not S1
    indS0_i=np.where((phiVu[E.inner[0]]>-1)*(phiVu[E.inner[1]]<=-1))
    # indS1 list of inner edges such that S1 are unknowns but not S0
    indS1_i=np.where((phiVu[E.inner[0]]<=-1)*(phiVu[E.inner[1]]>-1))
    # ind list of inner edges such that neither S0 nor S1 are unknowns
    ind_i=np.where((phiVu[E.inner[0]]<=-1)*(phiVu[E.inner[1]]<=-1))
    #----------------------------------------
    # S0 et S1 unknowns
    if len(indS0S1_i[0])>0:
        Ku = phiCu[E.Kin[indS0S1_i]]
        Lu = phiCu[E.Lin[indS0S1_i]]
        S0u =  phiVu[E.inner[0][indS0S1_i]]
        S1u =  phiVu[E.inner[1][indS0S1_i]]
        Kv = phiCv[E.Kin[indS0S1_i]]
        Lv = phiCv[E.Lin[indS0S1_i]]
        S0v =  phiVv[E.inner[0][indS0S1_i]]
        S1v =  phiVv[E.inner[1][indS0S1_i]]
        pedge = phipin[indS0S1_i]
        
        TKLKL = geo.multscalar(E.NKL_i[indS0S1_i], E.NKL_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        TKL01 = geo.multscalar(E.NKL_i[indS0S1_i], E.N01_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        T0101 = geo.multscalar(E.N01_i[indS0S1_i], E.N01_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        NKLx  = geo.multscalar(E.NKL_i[indS0S1_i],0*E.NKL_i[indS0S1_i]+np.array([1,0]))
        NKLy  = geo.multscalar(E.NKL_i[indS0S1_i],0*E.NKL_i[indS0S1_i]+np.array([0,1]))
        N01x  = geo.multscalar(E.N01_i[indS0S1_i],0*E.N01_i[indS0S1_i]+np.array([1,0]))
        N01y  = geo.multscalar(E.N01_i[indS0S1_i],0*E.N01_i[indS0S1_i]+np.array([0,1]))
        NKLxp  = NKLx/2.0/E.mesD_i[indS0S1_i]
        NKLyp  = NKLy/2.0/E.mesD_i[indS0S1_i]
        N01xp  =  N01x/2.0/E.mesD_i[indS0S1_i]
        N01yp  =  N01y/2.0/E.mesD_i[indS0S1_i]
       
        # Equation for u : - Delta u + grad_x p
        # Equation for Ku
        row = np.concatenate((row, Ku, Ku, Ku, Ku, Ku))
        col = np.concatenate((col, Ku, Lu, S0u, S1u, pedge))
        val = np.concatenate((val,TKLKL, -TKLKL, TKL01,- TKL01, NKLx))
        # Equation for Lu
        row = np.concatenate((row, Lu, Lu, Lu, Lu, Lu))
        col = np.concatenate((col, Ku, Lu, S0u, S1u, pedge))
        val = np.concatenate((val,-TKLKL, TKLKL, -TKL01, TKL01, -NKLx))
        # Equation for S0u
        row = np.concatenate((row, S0u, S0u, S0u, S0u, S0u))
        col = np.concatenate((col, Ku, Lu, S0u, S1u, pedge))
        val = np.concatenate((val, TKL01, -TKL01, T0101, -T0101, N01x))
        #Equation for S1u
        row = np.concatenate((row, S1u, S1u, S1u, S1u, S1u))
        col = np.concatenate((col, Ku, Lu, S0u, S1u, pedge))
        val = np.concatenate((val, -TKL01, TKL01, -T0101, T0101, -N01x))
        # Equation for v : - Delta v + grad_y p
        # Equation for Kv
        row = np.concatenate((row, Kv, Kv, Kv, Kv, Kv))
        col = np.concatenate((col, Kv, Lv, S0v, S1v, pedge))
        val = np.concatenate((val,TKLKL, -TKLKL, TKL01,- TKL01, NKLy))
        # Equation for Lv
        row = np.concatenate((row, Lv, Lv, Lv, Lv, Lv))
        col = np.concatenate((col, Kv, Lv, S0v, S1v, pedge))
        val = np.concatenate((val,-TKLKL, TKLKL, -TKL01, TKL01, -NKLy))
        # Equation for S0v
        row = np.concatenate((row, S0v, S0v, S0v, S0v, S0v))
        col = np.concatenate((col, Kv, Lv, S0v, S1v, pedge))
        val = np.concatenate((val, TKL01, -TKL01, T0101, -T0101, N01y))
        #Equation for S1v
        row = np.concatenate((row, S1v, S1v, S1v, S1v, S1v))
        col = np.concatenate((col, Kv, Lv, S0v, S1v, pedge))
        val = np.concatenate((val, -TKL01, TKL01, -T0101, T0101, -N01y))
        
        # Equation associated to p - partie grad_x u  
        row = np.concatenate((row, pedge, pedge, pedge, pedge))
        col = np.concatenate((col, Ku, Lu, S0u, S1u))
        val = np.concatenate((val, -NKLxp, NKLxp, -N01xp, N01xp))
        
        # Equation associated to p - partie grad_y v  
        row = np.concatenate((row, pedge, pedge, pedge, pedge))
        col = np.concatenate((col, Kv, Lv, S0v, S1v))
        val = np.concatenate((val, -NKLyp, NKLyp, -N01yp, N01yp))
        
        
       
    #---------------------------------------------
    # S0  unknowns
    if len(indS0_i[0])>0:
     
        Ku = phiCu[E.Kin[indS0_i]]
        Lu = phiCu[E.Lin[indS0_i]]
        S0u =  phiVu[E.inner[0][indS0_i]]
        S1u =  E.inner[1][indS0_i]
        Kv = phiCv[E.Kin[indS0_i]]
        Lv = phiCv[E.Lin[indS0_i]]
        S0v =  phiVv[E.inner[0][indS0_i]]
        S1v =   E.inner[1][indS0_i]
        pedge = phipin[indS0_i]
      
        TKLKL = geo.multscalar(E.NKL_i[indS0_i], E.NKL_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        TKL01 = geo.multscalar(E.NKL_i[indS0_i], E.N01_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        T0101 = geo.multscalar(E.N01_i[indS0_i], E.N01_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        NKLx  = geo.multscalar(E.NKL_i[indS0_i],0*E.NKL_i[indS0_i]+np.array([1,0]))
        NKLy  = geo.multscalar(E.NKL_i[indS0_i],0*E.NKL_i[indS0_i]+np.array([0,1]))
        N01x  = geo.multscalar(E.N01_i[indS0_i],0*E.N01_i[indS0_i]+np.array([1,0]))
        N01y  = geo.multscalar(E.N01_i[indS0_i],0*E.N01_i[indS0_i]+np.array([0,1]))
        NKLxp  = NKLx/2.0/E.mesD_i[indS0_i]
        NKLyp  = NKLy/2.0/E.mesD_i[indS0_i]
        N01xp  = N01x/2.0/E.mesD_i[indS0_i]
        N01yp  =  N01y/2.0/E.mesD_i[indS0_i]
        
        # Equation for u : - Delta u + grad_x p
        # Equation for Ku
        row = np.concatenate((row, Ku, Ku,  Ku, Ku))
        col = np.concatenate((col, Ku, Lu, S0u, pedge))
        val = np.concatenate((val,TKLKL, -TKLKL,  TKL01, NKLx))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S1u,0]*TKL01
          row_rhs = np.concatenate((row_rhs,Ku))
          val_rhs = np.concatenate((val_rhs, v))
        # Equation for Lu
        row = np.concatenate((row, Lu, Lu, Lu,  Lu))
        col = np.concatenate((col, Ku, Lu, S0u, pedge))
        val = np.concatenate((val,-TKLKL, TKLKL, - TKL01, -NKLx))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S1u,0]*TKL01
          row_rhs = np.concatenate((row_rhs,Lu))
          val_rhs = np.concatenate((val_rhs, -v))
        # Equation for S0u
        row = np.concatenate((row, S0u, S0u, S0u,  S0u))
        col = np.concatenate((col, Ku, Lu, S0u,  pedge))
        val = np.concatenate((val, TKL01, -TKL01, T0101, N01x))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S1u,0]*T0101
          row_rhs = np.concatenate((row_rhs,S0u))
          val_rhs = np.concatenate((val_rhs, v))
        #Equation for S1u
        
        # Equation for v : - Delta v + grad_y p
        # Equation for Kv
        row = np.concatenate((row, Kv, Kv, Kv, Kv))
        col = np.concatenate((col, Kv, Lv, S0v,  pedge))
        val = np.concatenate((val,TKLKL, -TKLKL, TKL01, NKLy))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S1v,1]*TKL01
          row_rhs = np.concatenate((row_rhs,Kv))
          val_rhs = np.concatenate((val_rhs, v))
        # Equation for Lv
        row = np.concatenate((row, Lv, Lv, Lv,  Lv))
        col = np.concatenate((col, Kv, Lv, S0v, pedge))
        val = np.concatenate((val,-TKLKL, TKLKL, -TKL01,  -NKLy))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S1v,1]*TKL01
          row_rhs = np.concatenate((row_rhs,Lv))
          val_rhs = np.concatenate((val_rhs, -v))
        # Equation for S0v
        row = np.concatenate((row, S0v, S0v, S0v,  S0v))
        col = np.concatenate((col, Kv, Lv, S0v,  pedge))
        val = np.concatenate((val, TKL01, -TKL01, T0101,  N01y))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S1v,1]*T0101
          row_rhs = np.concatenate((row_rhs,S0v))
          val_rhs = np.concatenate((val_rhs, v))
        #Equation for S1v
       
        # Equation associated to p - partie grad_x u  
        row = np.concatenate((row, pedge, pedge, pedge))
        col = np.concatenate((col, Ku, Lu, S0u))
        val = np.concatenate((val, -NKLxp, NKLxp, -N01xp))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S1u,0]*N01xp
          row_rhs = np.concatenate((row_rhs,pedge))
          val_rhs = np.concatenate((val_rhs, -v))
        # Equation associated to p - partie grad_y v  
        row = np.concatenate((row, pedge, pedge, pedge))
        col = np.concatenate((col, Kv, Lv, S0v))
        val = np.concatenate((val, -NKLyp, NKLyp, -N01yp))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S1v,1]*N01yp
          row_rhs = np.concatenate((row_rhs,pedge))
          val_rhs = np.concatenate((val_rhs, -v))
        
        
        
     #-----------------------------------------------       
    # S1 unknowns
    if len(indS1_i[0])>0:
        Ku = phiCu[E.Kin[indS1_i]]
        Lu = phiCu[E.Lin[indS1_i]]
        S0u =  E.inner[0][indS1_i]
        S1u =  phiVu[E.inner[1][indS1_i]]
        Kv = phiCv[E.Kin[indS1_i]]
        Lv = phiCv[E.Lin[indS1_i]]
        S0v =  E.inner[0][indS1_i]
        S1v =  phiVv[E.inner[1][indS1_i]]
       
        
        pedge = phipin[indS1_i]
        
        TKLKL = geo.multscalar(E.NKL_i[indS1_i], E.NKL_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        TKL01 = geo.multscalar(E.NKL_i[indS1_i], E.N01_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        T0101 = geo.multscalar(E.N01_i[indS1_i], E.N01_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        NKLx  = geo.multscalar(E.NKL_i[indS1_i],0*E.NKL_i[indS1_i]+np.array([1,0]))
        NKLy  = geo.multscalar(E.NKL_i[indS1_i],0*E.NKL_i[indS1_i]+np.array([0,1]))
        N01x  = geo.multscalar(E.N01_i[indS1_i],0*E.N01_i[indS1_i]+np.array([1,0]))
        N01y  = geo.multscalar(E.N01_i[indS1_i],0*E.N01_i[indS1_i]+np.array([0,1]))
        NKLxp  = NKLx/2.0/E.mesD_i[indS1_i]
        NKLyp  = NKLy/2.0/E.mesD_i[indS1_i]
        N01xp  =  N01x/2.0/E.mesD_i[indS1_i]
        N01yp  =  N01y/2.0/E.mesD_i[indS1_i]
       
        # Equation for u : - Delta u + grad_x p
        # Equation for Ku
        row = np.concatenate((row, Ku, Ku, Ku,  Ku))
        col = np.concatenate((col, Ku, Lu,  S1u, pedge))
        val = np.concatenate((val,TKLKL, -TKLKL, - TKL01, NKLx))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S0u,0]*TKL01
          row_rhs = np.concatenate((row_rhs,Ku))
          val_rhs = np.concatenate((val_rhs, -v))
        # Equation for Lu
        row = np.concatenate((row, Lu, Lu, Lu,  Lu))
        col = np.concatenate((col, Ku, Lu,  S1u,pedge))
        val = np.concatenate((val,-TKLKL, TKLKL, TKL01, -NKLx))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S0u,0]*TKL01
          row_rhs = np.concatenate((row_rhs,Lu))
          val_rhs = np.concatenate((val_rhs, v))
        # Equation for S0u
        
        #Equation for S1u
        row = np.concatenate((row, S1u, S1u,  S1u, S1u))
        col = np.concatenate((col, Ku, Lu,  S1u, pedge))
        val = np.concatenate((val, -TKL01, TKL01,  T0101, -N01x))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S0u,0]*T0101
          row_rhs = np.concatenate((row_rhs,S1u))
          val_rhs = np.concatenate((val_rhs, v))
        # Equation for v : - Delta v + grad_y p
        # Equation for Kv
        row = np.concatenate((row, Kv, Kv,  Kv, Kv))
        col = np.concatenate((col, Kv, Lv,  S1v, pedge))
        val = np.concatenate((val,TKLKL, -TKLKL, - TKL01, NKLy))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S0v,1]*TKL01
          row_rhs = np.concatenate((row_rhs,Kv))
          val_rhs = np.concatenate((val_rhs, -v))
        # Equation for Lv
        row = np.concatenate((row, Lv, Lv,  Lv, Lv))
        col = np.concatenate((col, Kv, Lv,  S1v,pedge))
        val = np.concatenate((val,-TKLKL, TKLKL, TKL01, -NKLy))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S0v,1]*TKL01
          row_rhs = np.concatenate((row_rhs,Lv))
          val_rhs = np.concatenate((val_rhs, v))
        # Equation for S0v
       
        #Equation for S1v
        row = np.concatenate((row, S1v, S1v,  S1v, S1v))
        col = np.concatenate((col, Kv, Lv,  S1v, pedge))
        val = np.concatenate((val, -TKL01, TKL01,  T0101, -N01y))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S0v,1]*T0101
          row_rhs = np.concatenate((row_rhs,S1v))
          val_rhs = np.concatenate((val_rhs, v))
        # Equation associated to p - partie grad_x u  
        row = np.concatenate((row, pedge,  pedge, pedge))
        col = np.concatenate((col, Ku, Lu,  S1u))
        val = np.concatenate((val, -NKLxp, NKLxp,  N01xp))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S0u,0]*N01xp
          row_rhs = np.concatenate((row_rhs,pedge))
          val_rhs = np.concatenate((val_rhs, v))
        # Equation associated to p - partie grad_y v  
        row = np.concatenate((row, pedge, pedge,  pedge))
        col = np.concatenate((col, Kv, Lv,  S1v))
        val = np.concatenate((val, -NKLyp, NKLyp,  N01yp))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S0v,1]*N01yp
          row_rhs = np.concatenate((row_rhs,pedge))
          val_rhs = np.concatenate((val_rhs, v))
      
        
     # neither S0 nor S1 are  unknowns
    if len(ind_i[0])>0:
        
        Ku = phiCu[E.Kin[ind_i]]
        Lu = phiCu[E.Lin[ind_i]]
        S0u =  E.inner[0][ind_i]
        S1u =  E.inner[1][ind_i]
        Kv = phiCv[E.Kin[ind_i]]
        Lv = phiCv[E.Lin[ind_i]]
        S0v =  E.inner[0][ind_i]
        S1v =  phiVv[E.inner[1][ind_i]]
        pedge = phipin[ind_i]
        
        TKLKL = geo.multscalar(E.NKL_i[ind_i], E.NKL_i[ind_i])/2.0/E.mesD_i[ind_i]
        TKL01 = geo.multscalar(E.NKL_i[ind_i], E.N01_i[ind_i])/2.0/E.mesD_i[ind_i]
        T0101 = geo.multscalar(E.N01_i[ind_i], E.N01_i[ind_i])/2.0/E.mesD_i[ind_i]
        NKLx  = geo.multscalar(E.NKL_i[ind_i],0*E.NKL_i[ind_i]+np.array([1,0]))
        NKLy  = geo.multscalar(E.NKL_i[ind_i],0*E.NKL_i[ind_i]+np.array([0,1]))
        N01x  = geo.multscalar(E.N01_i[ind_i],0*E.N01_i[ind_i]+np.array([1,0]))
        N01y  = geo.multscalar(E.N01_i[ind_i],0*E.N01_i[ind_i]+np.array([0,1]))
        NKLxp  = NKLx/2.0/E.mesD_i[ind_i]
        NKLyp  = NKLy/2.0/E.mesD_i[ind_i]
        N01xp  =  N01x/2.0/E.mesD_i[ind_i]
        N01yp  =  N01y/2.0/E.mesD_i[ind_i]
       
        # Equation for u : - Delta u + grad_x p
        # Equation for Ku
        row = np.concatenate((row, Ku, Ku,  Ku))
        col = np.concatenate((col, Ku, Lu,  pedge))
        val = np.concatenate((val,TKLKL, -TKLKL, NKLx))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S0u,0]*TKL01
          row_rhs = np.concatenate((row_rhs,Ku))
          val_rhs = np.concatenate((val_rhs, -v))
          v = M_bnd['dirstr'][1][1][S1u,0]*TKL01
          row_rhs = np.concatenate((row_rhs,Ku))
          val_rhs = np.concatenate((val_rhs, v))
        # Equation for Lu
        row = np.concatenate((row, Lu, Lu, Lu, Lu, Lu))
        col = np.concatenate((col, Ku, Lu, S0u, S1u))
        val = np.concatenate((val,-TKLKL, TKLKL, -TKL01, TKL01, -NKLx))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S0u,0]*TKL01
          row_rhs = np.concatenate((row_rhs,Lu))
          val_rhs = np.concatenate((val_rhs, v))
          v = M_bnd['dirstr'][1][1][S1u,0]*TKL01
          row_rhs = np.concatenate((row_rhs,Lu))
          val_rhs = np.concatenate((val_rhs, -v))
        # Equation for S0u
         #Equation for S1u
         # Equation for v : - Delta v + grad_y p
        # Equation for Kv
        row = np.concatenate((row, Kv, Kv, Kv))
        col = np.concatenate((col, Kv, Lv, pedge))
        val = np.concatenate((val,TKLKL, -TKLKL, NKLy))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S0v,1]*TKL01
          row_rhs = np.concatenate((row_rhs,Kv))
          val_rhs = np.concatenate((val_rhs, -v))
          v = M_bnd['dirstr'][1][1][S1v,1]*TKL01
          row_rhs = np.concatenate((row_rhs,Kv))
          val_rhs = np.concatenate((val_rhs, v))
        # Equation for Lv
        row = np.concatenate((row, Lv, Lv, Lv))
        col = np.concatenate((col, Kv, Lv, pedge))
        val = np.concatenate((val,-TKLKL, TKLKL,  -NKLy))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S0v,1]*TKL01
          row_rhs = np.concatenate((row_rhs,Lv))
          val_rhs = np.concatenate((val_rhs, v))
          v = M_bnd['dirstr'][1][1][S1v,1]*TKL01
          row_rhs = np.concatenate((row_rhs,Lv))
          val_rhs = np.concatenate((val_rhs, -v))
        # Equation for S0v
         #Equation for S1v
         # Equation associated to p - partie grad_x u  
        row = np.concatenate((row, pedge, pedge, pedge, pedge))
        col = np.concatenate((col, Ku, Lu, S0u, S1u))
        val = np.concatenate((val, -NKLxp, NKLxp, -N01xp, N01xp))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S0u,0]*N01xp
          row_rhs = np.concatenate((row_rhs,pedge))
          val_rhs = np.concatenate((val_rhs, v))
          v = M_bnd['dirstr'][1][1][S1u,0][0]*N01xp
          row_rhs = np.concatenate((row_rhs,pedge))
          val_rhs = np.concatenate((val_rhs, -v))
        # Equation associated to p - partie grad_y v  
        row = np.concatenate((row, pedge, pedge))
        col = np.concatenate((col, Kv, Lv))
        val = np.concatenate((val, -NKLyp, NKLyp))
        if (len(M_bnd['dirstr'][1])>1):
          v = M_bnd['dirstr'][1][1][S0u,0][0]*N01yp
          row_rhs = np.concatenate((row_rhs,pedge))
          val_rhs = np.concatenate((val_rhs, v))
          v = M_bnd['dirstr'][1][1][S1u,0][0]*N01yp
          row_rhs = np.concatenate((row_rhs,pedge))
          val_rhs = np.concatenate((val_rhs, -v))
         
        
#________________________________________________________       
# Boundary edges
#___________________________________________________________
#-----------------------------------------------------------           
 #-------------Strong Dirichlet edges --------------------
 #-------------------------------------------------------------
    if 'dirstr' in M_bnd.keys():
        indS0S1_dirstr=np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiVu[E.bnd[0][e]]>-1)*(phiVu[E.bnd[1][e]]>-1)])
        indS0_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiVu[E.bnd[0][e]]>-1)*(phiVu[E.bnd[1][e]]<=-1)])
        indS1_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiVu[E.bnd[0][e]]<=-1)*(phiVu[E.bnd[1][e]]>-1)])
        ind_dirstr  =  np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiVu[E.bnd[0][e]]<=-1)*(phiVu[E.bnd[1][e]]<=-1)])
       
        if len(indS0S1_dirstr)>0 or len(indS1_dirstr)>0 or len(indS0_dirstr)>0 :
             wng.warn('This type of boundary condition is not yet coded')    
        
   
 
    if 'dirstr' in M_bnd.keys():
     
     # neither S0 or S1 are unknowns dirstr edge
        if len(ind_dirstr)>0:
            Ku  =  phiCu[E.Kbnd[ind_dirstr]]
            S0u =  E.bnd[0][ind_dirstr]
            S1u =  E.bnd[1][ind_dirstr]
            Lu  =  ind_dirstr
            Kv  =  phiCv[E.Kbnd[ind_dirstr]]
            S0v =  E.bnd[0][ind_dirstr]
            S1v =  E.bnd[1][ind_dirstr]
            Lv  =  ind_dirstr 
            pedge= phipbnd[ind_dirstr]
            
            if (len(M_bnd['dirstr'][0])>1):
                uL = M_bnd['dirstr'][0][1][Lu,0]
                vL = M_bnd['dirstr'][0][1][Lv,1]
            if (len(M_bnd['dirstr'][1])>1):
                uS0 = M_bnd['dirstr'][1][1][S0u,0]                
                uS1 = M_bnd['dirstr'][1][1][S1u,0]
                vS0 = M_bnd['dirstr'][1][1][S0u,1]                
                vS1 = M_bnd['dirstr'][1][1][S1u,1]
                
            TKs01 = geo.multscalar(E.NKs_b[ind_dirstr], E.N01_b[ind_dirstr])/2.0/E.mesD_b[ind_dirstr]
            T0101 = geo.multscalar(E.N01_b[ind_dirstr], E.N01_b[ind_dirstr])/2.0/E.mesD_b[ind_dirstr]
            TKsKs = geo.multscalar(E.NKs_b[ind_dirstr], E.NKs_b[ind_dirstr])/2.0/E.mesD_b[ind_dirstr]
            NKLx  = geo.multscalar(E.NKs_b[ind_dirstr],0*E.NKs_b[ind_dirstr]+np.array([1,0]))
            NKLy  = geo.multscalar(E.NKs_b[ind_dirstr],0*E.NKs_b[ind_dirstr]+np.array([0,1]))
            N01x  = geo.multscalar(E.N01_b[ind_dirstr],0*E.N01_b[ind_dirstr]+np.array([1,0]))
            N01y  = geo.multscalar(E.N01_b[ind_dirstr],0*E.N01_b[ind_dirstr]+np.array([0,1]))
            NKLxp  = NKLx/2.0/E.mesD_b[ind_dirstr]
            NKLyp  = NKLy/2.0/E.mesD_b[ind_dirstr]
            N01xp  = N01x/2.0/E.mesD_b[ind_dirstr]
            N01yp  = N01y/2.0/E.mesD_b[ind_dirstr]
            
                # contribution for the primal cell Ku
           
            row = np.concatenate((row,Ku, Ku))
            col = np.concatenate((col,Ku,pedge))
            val = np.concatenate((val,TKsKs,NKLx))
            if (len(M_bnd['dirstr'][0])>1):
                v = uL*TKsKs
                row_rhs = np.concatenate((row_rhs,Ku))
                val_rhs = np.concatenate((val_rhs, v))
            if (len(M_bnd['dirstr'][1])>1):
                v0 = uS0*TKs01
                v1 = uS1*TKs01
                row_rhs = np.concatenate((row_rhs,Ku,Ku))
                val_rhs = np.concatenate((val_rhs, -v0,v1))
                
           
            # contribution for the primal cell Kv
            row = np.concatenate((row,Kv,Kv))
            col = np.concatenate((col,Kv,pedge))
            val = np.concatenate((val,TKsKs,NKLy))
            
            if (len(M_bnd['dirstr'][0])>1):
                v = vL*TKsKs
                row_rhs = np.concatenate((row_rhs,Kv))
                val_rhs = np.concatenate((val_rhs, v))
            if (len(M_bnd['dirstr'][1])>1):
                v0 = vS0*TKs01
                v1 = vS1*TKs01
                row_rhs = np.concatenate((row_rhs,Kv,Kv))
                val_rhs = np.concatenate((val_rhs, -v0,v1))    
           # Equation associated to p - partie grad_x u  
            row = np.concatenate((row, pedge))
            col = np.concatenate((col, Ku))
            val = np.concatenate((val, -NKLxp))
            
            if (len(M_bnd['dirstr'][1])>1):
              v = uL*NKLxp
              row_rhs = np.concatenate((row_rhs,pedge))
              val_rhs = np.concatenate((val_rhs, -v))  
              v = uS0*N01xp
              row_rhs = np.concatenate((row_rhs,pedge))
              val_rhs = np.concatenate((val_rhs, v))
              v = uS1*N01xp
              row_rhs = np.concatenate((row_rhs,pedge))
              val_rhs = np.concatenate((val_rhs, -v))
            # Equation associated to p - partie grad_y v  
            row = np.concatenate((row, pedge))
            col = np.concatenate((col, Kv))
            val = np.concatenate((val, -NKLyp))
            
            if (len(M_bnd['dirstr'][1])>1):
              v = vL*NKLyp
              row_rhs = np.concatenate((row_rhs,pedge))
              val_rhs = np.concatenate((val_rhs, -v))  
              v = vS0*N01yp
              row_rhs = np.concatenate((row_rhs,pedge))
              val_rhs = np.concatenate((val_rhs, v))
              v = vS1*N01yp
              row_rhs = np.concatenate((row_rhs,pedge))
              val_rhs = np.concatenate((val_rhs, -v))
            
              
    # Stabilisation par la pression
    row = np.concatenate((row, phipin))
    col = np.concatenate((col,phipin))
    val = np.concatenate((val, param[0]*np.ones(E.nin) )) 
    row = np.concatenate((row, phipbnd))
    col = np.concatenate((col,phipbnd))
    val = np.concatenate((val, param[0]*np.ones(E.nbnd) ))
    # Stabilisation à la Brezzi-Pikaranta
    # diamants interieur
    v=param[1]/E.mesD_i
    row = np.concatenate((row, phipin))
    col = np.concatenate((col,phipin))
    val = np.concatenate((val, 4*v) )
    for j in range(4):
        D=phipin[E.diam_in_neighb[:,j]]
        ind=np.where(E.diam_in_neighb_typ[:,j])
        D[ind]=phipbnd[E.diam_in_neighb[ind,j]]
        row = np.concatenate((row, phipin))
        col = np.concatenate((col, D))
        val = np.concatenate((val, -v) )
    # diamants exterieur
    v=param[1]/E.mesD_b
    row = np.concatenate((row, phipbnd))
    col = np.concatenate((col,phipbnd))
    val = np.concatenate((val, 2*v) )
    for j in range(2):
        D=phipbnd*0
        ind=np.where(E.diam_bnd_neighb_typ[:,j])
        D[ind]=phipbnd[E.diam_bnd_neighb[ind,j]]
        ind=np.where(E.diam_bnd_neighb_typ[:,j]==0)
        D[ind]=phipin[E.diam_bnd_neighb[ind,j]]
        row = np.concatenate((row, phipbnd))
        col = np.concatenate((col, D))
        val = np.concatenate((val, -v) )    
    # moyenne de  p = meanpe 
    # aretes interieures
    row = np.concatenate((row, Nunk+np.zeros(E.nin)))
    col = np.concatenate((col, phipin))
    val = np.concatenate((val, E.mesD_i)) 
    # aretes exterieures
    row = np.concatenate((row, Nunk+np.zeros(E.nbnd)))
    col = np.concatenate((col, phipbnd))
    val = np.concatenate((val, E.mesD_b))  
        
#--------------------------------------------------------------------          
   
    return (row, col, val),(row_rhs,val_rhs)
#-----------------------------------------------------------
  
def DDFVStokes_source(E,f,fdiv,meanpe,D_bnd):
    """
    DDFVStokes_source(E,f,fdiv,D_bnd)
    
    Compute the contrinution in the rhs of the source terms
    """
    phiCu,phiVu,phiCv,phiVv,phipin,phipbnd=D_bnd

    # Contribution in the momentum equation
    row = phiCu
    val = f(E.centres)[:,0]*E.volp
    row = conc((row, phiCv))
    val = conc((val,f(E.centres)[:,1]*E.volp))
    
    indvert=np.where(phiVu>=0)

    row = conc((row, phiVu[indvert]))
    val = conc((val, f(E.vert[indvert])[:,0]*E.vold[indvert]))
    
    row = conc((row, phiVv[indvert]))
    val = conc((val, f(E.vert[indvert])[:,1]*E.vold[indvert]))
    
    # Contribution in the mass equation
    row = conc((row, phipin))
    val = conc((val, fdiv(E.xs_i)))
    
    row = conc((row, phipbnd))
    val = conc((val, fdiv(E.xs_b)))
    
    # comtribution of the mean pressure
    Nunk=max([max(D_bnd[i]) for i in range(6)])+1
    v=meanpe*(sum(E.mesD_i)+sum(E.mesD_b))
    row=conc((row,[Nunk]))
    val=conc((val,[v]))
    
    return row,val    

#---------------------------------------------------------------
