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


class StokesDDFVStruct(ddfvm.DDFVStruct):
    def __init__(self, c, v, ai, ae, Ki, Li, Kb, ddfvtype='classic',
                 geom=None):
        super().__init__(c, v, ai, ae, Ki, Li, Kb)
        if geom is None:
            self.create_geometry(ddfvtype)  
        else :
            # infos sur la taille du mailla
            self.size=geom['size']
            # infos sur les diamants voisins
            self.diam_in_neighb = geom['diam_in_neighb']
            self.diam_bnd_neighb = geom['diam_bnd_neighb']
            self.diam_in_neighb_typ = geom['diam_in_neighb_typ']
            self.diam_bnd_neighb_typ = geom['diam_bnd_neighb_typ']
            
            
    def create_geometry(self, ddfvtype):
        super().create_geometry(ddfvtype)
        #infos sur la taille du maillage 
        self.size=np.sqrt(max(max(self.mesD_i),max(self.mesD_b)))
        # definir les infos sur les diamants voisins
        temp = []
        for i in range(self.nin):
            temp.append([self.Kin[i],self.inner[0,i],i,0])
            temp.append([self.Lin[i],self.inner[0,i],i,0])
            temp.append([self.Kin[i],self.inner[1,i],i,0])
            temp.append([self.Lin[i],self.inner[1,i],i,0])
        for i in range(self.nbnd):
            temp.append([self.Kbnd[i],self.bnd[0,i],i,1])
            temp.append([self.Kbnd[i],self.bnd[1,i],i,1])
        temp=np.array(temp) 
        temp=temp[np.lexsort((temp[:,0], temp[:,1]))]
      
        ii=len(temp)//2
        kin=np.zeros(self.nin,int)
        kbnd=np.zeros(self.nbnd,int)
        self.diam_in_neighb=np.zeros((self.nin,4),int)
        self.diam_in_neighb_typ=np.zeros((self.nin,4),int)
        self.diam_bnd_neighb=np.zeros((self.nbnd,2),int)
        self.diam_bnd_neighb_typ=np.zeros((self.nbnd,2),int)
        for i in range(ii):
            j1=temp[2*i,2]
            j2=temp[2*i+1,2]
            typ1=temp[2*i,3]
            typ2=temp[2*i+1,3]
            
            if typ1==0:
                
                self.diam_in_neighb[j1,kin[j1]]=j2
                self.diam_in_neighb_typ[j1,kin[j1]]=typ2
                
                kin[j1]+=1
            else:   
              
                self.diam_bnd_neighb[j1,kbnd[j1]]=j2
                self.diam_bnd_neighb_typ[j1,kbnd[j1]]=typ2
                
                kbnd[j1]+=1
            if typ2==0:
                
                self.diam_in_neighb[j2,kin[j2]]=j1
                self.diam_in_neighb_typ[j2,kin[j2]]=typ1
                
                kin[j2]+=1
            else:  
                
                self.diam_bnd_neighb[j2,kbnd[j2]]=j1
                self.diam_bnd_neighb_typ[j2,kbnd[j2]]=typ1
                
                kbnd[j2]+=1
                
        
            
        
            
        
        
        
def StokesDDFV(M, ddfvtype='classic'):
    '''
    E = StokesDDFV(M, ddfvtype='classic')
    
    Return the full geometric DDFV structure associated to a Mesh object with
    constructing method ddfvtype + informations needed for the DDFV Stokes

    Parameters
    ----------
    M : Mesh
        The basic Mesh object
    ddfvtype : 'classic', 'barycenter', optional
        The way of constructing diamond centers. The default is 'classic'.

    Returns
    -------
    E : StokesDDFVStruct.

    '''
    M = ddfvm.DDFVStruct(M.centres, M.vert, M.inner, M.bnd, M.Kin, M.Lin, M.Kbnd,
                   ddfvtype)
    E = StokesDDFVStruct(M.centres, M.vert, M.inner, M.bnd, M.Kin, M.Lin, M.Kbnd,
                   ddfvtype)
    return E


def StokesDDFVnumbering(E, bndcnd):
    """
    StokesDDFVnumbering(E, bndcnd)

    Parameters
    ----------
    E : DDFVStruct object
    bndcnd : dictionnary describing the boundary conditions

    Returns
    -------
    phiCu, phiVu, phiCv, phiVb,phipin,phipbnd
    where 
    phiCu and phiCv of size E.nvol
    phiCu[k] is the number in the unknowns vector for the first component 
            of the velocity at primal volumes centers 
    phiCv[k] is the number in the unknowns vector for the 2nd component 
            of the velocity at primal volumes centers
    
    phiVu and phiVv of size E.nvert
    phiVu[k] is the number in the unknowns vector for the first component 
            of the velocity at dual volumes centers 
    phiVv[k] is the number in the unknowns vector for the 2nd component 
            of the velocity at dual volumes centers  
    phi*V[k] is equal to -1 if E.vert[v] is not an unknown due to a strong Dirichlet
    boundary condition and the position in the unknowns vector otherwise
    
    phipin is of size E.nin
    phipin[k] is the position of the pression unknown associated to edge k in the vector unknown
    phipbnd is of size E.nbnd
    phipbnd[k] is the position of the pression unknown associated to edge k in the vector unknown
    
    
    Order : phiCu,phiVu,phiCv,phiVv,phipin,phipbnd  
    """
    
    if 'dirstr' in bndcnd.keys():
        V = bndcnd['dirstr'][1]
        
        phiCu = np.arange(E.nvol)
        cnum = E.nvol
        
        phiVu = -np.ones(E.nvert, dtype='int')
        for s in range(E.nvert):
            if s not in V[0]:
                phiVu[s] = cnum
                cnum += 1
                
        phiCv = np.arange(cnum,cnum+E.nvol)        
        cnum += E.nvol
        
        phiVv = -np.ones(E.nvert, dtype='int')    
        for s in range(E.nvert):
            if s not in V[0]:
                phiVv[s] = cnum
                cnum += 1   
                
        phipin = np.arange(cnum,cnum+E.nin)
        cnum += E.nin  
        phipbnd = np.arange(cnum,cnum+E.nbnd)
        cnum += E.nbnd
        
        return phiCu, phiVu, phiCv,phiVv,phipin,phipbnd
    else:
        wng.warn('This type of boundary condition is not yet coded')



#---------------------------------------------------------------
def Stokes_reconstruct_velocity(E,u,M_bnd,D_bnd):
    """
    Stokes_reconstruct_velocity(E,u,M_bnd,D_bnd)
    
    from u vector solution of the stokes problem
    extract the velocity components and built
    a matrix of size (E.nvolp+E.nvert+E.nbnd,2)
    First primal unknowns, then dual unknowns, then primal boudary unknowns
    Informations in u are completed with the given boundary data
    available in M_bnd    
    """
    phiCu,phiVu,phiCv,phiVv,phipin,phipbnd=D_bnd
    
    p=np.array([u[phiCu],u[phiCv]]).T
    
    d=np.zeros((E.nvert,2))
    pb=np.zeros((E.nbnd,2))
    indvert=np.where(phiVu>=0)
    d[indvert,0]=u[phiVu[indvert]]
    d[indvert,1]=u[phiVv[indvert]]
    
    if 'dirstr' in M_bnd.keys():
        dspdata = M_bnd['dirstr'][0]
        if len(dspdata) > 1:
            pb[dspdata[0],:] = dspdata[1][dspdata[0],:]
        dsddata = M_bnd['dirstr'][1]
        if len(dsddata) > 1:
            d[dsddata[0]] = dsddata[1][dsddata[0],:]
    
    return np.concatenate((p,d,pb))
#---------------------------------------------------------------
def Stokes_reconstruct_pressure(E,u,M_bnd,D_bnd):
    """
    Stokes_reconstruct_pressure(E,u,M_bnd,D_bnd)
    
    from u vector solution of the stokes problem
    extract the pression components and built
    a matrix of size (E.nin+E.nbnd,1)
    First inner diamond cells, then boundary diamond cells
    Informations in u are completed with the given boundary data
    available in M_bnd    
    """
    phiCu,phiVu,phiCv,phiVv,phipin,phipbnd=D_bnd
    pin=u[phipin]
    pbnd=u[phipbnd]
    
    return np.concatenate((pin,pbnd))
#----------------------------------------------------------
def Stokes_projection(E,u,p,D_bnd):
     """
     Stokes_projection(M,u,p,D_bnd)
     
     from u,p discrete vector reconstruction a one dimensional 
     vector of same shape as the solved linear system. 
     Use to check the linear system
     """
     phiCu,phiVu,phiCv,phiVv,phipin,phipbnd=D_bnd
     Nunk=max([max(D_bnd[i]) for i in range(6)])+1
     UU=np.zeros(Nunk)
     UU[phiCu]=u[:E.nvol,0]
     UU[phiCv]=u[:E.nvol,1]
     indvert=np.where(phiVu>=0)
      
     UU[phiVu[indvert]]=u[indvert[0]+E.nvol,0]
     UU[phiVv[indvert]]=u[indvert[0]+E.nvol,1]
      
     UU[phipin]=p[:E.nin]
     UU[phipbnd]=p[E.nin:]
     return UU