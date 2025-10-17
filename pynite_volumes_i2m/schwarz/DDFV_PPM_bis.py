#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 14:46:06 2020

@author: fhubert
"""


from pynite_volumes_i2m.mesh import edgestruct as es
from pynite_volumes_i2m.stdvf import DDFV_basics as ddfv
from pynite_volumes_i2m.stdvf import DDFV_mesh as ddfvm
import scipy.sparse as spsp
import scipy.sparse.linalg as spla
import numpy as np
import matplotlib.pyplot as plt
import os


from ipywidgets import interact, interactive, fixed
from IPython.display import display
from matplotlib import animation

#from Examples_template import *
#import pynite_volumes_i2m.exact.lowd as ld
import pynite_volumes_i2m.exact.general as gen
import csv

plt.close('all')

DIR=os.getcwd()

typeDDFV='classic_bnd_barycenter'#'classic'

X = gen.linear([0.0, 1.0]).asCinf(2)
Y = gen.linear([0.0, 0.0, 1.0]).asCinf(2)
ue=0*X
Adiff=gen.CinfArray(np.array([[1.5+0.0*X,0.5+0*X],[0.5+0*X,1.5+0.0*X]]) )
#Adiff=gen.CinfArray(np.array([[1.0+0.0*X,0.*X],[0.*X,1.+0.0*X]]) )
mesh=1
# selection du maillage
if mesh==1:
    meshname='test4mesh_left_x=1.3_y=0.2'
    sommets_bord=[2]
    aretes_bord=[0,2]
    interface='x=0.5'
if mesh==2:
    meshname='test3mesh_left_x1.3_y0.2'
    sommets_bord=[2]
    aretes_bord=[0,2]
    interface='x=0.5'
if mesh==3:
    meshname='rect2_1'
    sommets_bord=[5]
    aretes_bord=[6,7]
    interface='x=1'

def test_ddfv_monotony_bord(nom_maillage,Adiff,aretes_bord,sommets_bord,vala,valv,interface,typeDDFV):

    
    M = es.load('../../mesh_files/pvm/'+nom_maillage+'.Mesh.pvm')
   
    print(nom_maillage)
    print(M.Kin)
    M=ddfvm.DDFV(M,typeDDFV)
    xmin=min(M.vert[:,0])
    xmax=max(M.vert[:,0])
    ymin=min(M.vert[:,1])
    ymax=max(M.vert[:,1])
   
    # Construction des conditions aux limites
    #---------Strong Dirichlet everywhere
    Ga=np.zeros(M.nbnd)
    Ga[aretes_bord]=vala
    Gv=np.zeros(M.nvert)
    Gv[sommets_bord]=valv
    
    M_bnd={'dirstr_full': ((np.arange(M.nbnd),Ga),(np.arange(M.nvert),Gv))} 
    
    
    # Numbering the unknowns
    phiC=np.arange(M.nvol)
    cnum=M.nvol
    phiV=np.arange(cnum,cnum+M.nvert)
    cnum+=M.nvert
    # phiV_bnd =-1 sommet interieur, phiV_bnd = 1 sommet exterieur
    phiV_bnd=np.ones(M.nvert)
    ind=np.where((M.vert[:,0]-xmin>0)*(xmax-M.vert[:,0]>0)*(M.vert[:,1]-ymin>0)*(ymax-M.vert[:,1]>0)) #liste des sommets interieur
   
    phiV_bnd[ind]=-1
    phiC_bnd=np.arange(cnum,cnum+M.nbnd)
    cnum+=M.nbnd
    
    
    D_bnd=phiC,phiV,phiC_bnd,phiV_bnd 
    
    
    Nunk=M.nvol+M.nvert+M.nbnd
    
    #Assemblage de la matrice
    U=ddfv.DDFVanisotropic_full_unknowns(M, M_bnd,D_bnd,Adiff)
    row,col,val=U[0]
    row_rhs,val_rhs=U[1]
    
    print('row',row)
    print('col',col)
    print('val',val)
    
    A= spsp.csr_matrix((val, (row, col)),shape=(Nunk,Nunk))
    
    Ainv=spla.inv(A)
    npinv=(Ainv<-1e-13).nnz
    monotony=npinv<=0
    
    b = spsp.csc_matrix((val_rhs, (row_rhs, np.zeros(row_rhs.shape, dtype='int'))),
                            shape=(Nunk, 1))
    # nombre de coef <0 qui allume le bord
    indint=np.array(phiC.tolist()+phiV[ind].tolist())
    indext=np.array(phiC_bnd[aretes_bord].tolist()+phiV[sommets_bord].tolist())
    print(indext)
    AAinv=Ainv[indint,:]
    AAAinv=AAinv[:,indext]
    npinvbord=(AAAinv<-1e-13).nnz
    
    
    #Resolution du systeme
    u = spla.spsolve(A, b)
    uf=np.zeros(M.nvol+M.nvert)
    uf[:M.nvol]=u[phiC]
        
    uf[M.nvol:]=u[phiV]
    
    
    return Nunk,monotony,npinv,npinvbord,A,Ainv,AAAinv,uf,b,M,row,col,val
#------------------------------------
    

Nunk,monotony,npinv,npinvbord,A,Ainv,AAAinv,uf,b,M,row,col,val=test_ddfv_monotony_bord(meshname,Adiff,aretes_bord,sommets_bord,0.,1.,interface,typeDDFV)  
print('monotony :',monotony)
print('nombre de coef negatifs dans Ainv :',npinv)
print('nombre de coef negatifs dans Ainv dans les colonnes associees a des inconnues du bord'+interface+' :',npinvbord) 
print('uf',uf)
plt.figure(1)
M.plotmesh_primal_dual_diamond()  
plt.figure(2)
ddfvm.plotdiscrete(M,uf,'primal',title='primal')
plt.figure(3)
ddfvm.plotdiscrete(M,uf,'dual',title='dual')
plt.figure(4)
ddfvm.plotdiscrete(M,uf,'utau',title='utau')

#w=interactive(test_monotony,
#              x=(1.01,1.49,0.01),
#              y=(0.01,0.99,0.01),
#              test=[1])
#display(w)