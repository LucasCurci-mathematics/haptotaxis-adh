#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 14:46:06 2020

@author: fhubert
"""

from pynite_volumes_i2m.mesh import edgestruct as es
import DDFV_basics as ddfv
import DDFV_mesh as ddfvm
import scipy.sparse as spsp
import scipy.sparse.linalg as spla
import numpy as np
import matplotlib.pyplot as plt
#from Examples_template import *
#import pynite_volumes_i2m.exact.lowd as ld
import pynite_volumes_i2m.exact.general as gen

plt.close('all')

Tmax=0.02
dt=0.01

T, X, Y = gen.nvars(3)

X2d = gen.linear([0.0,1.0]).asCinf(2)

#
Ue=(1+0*T)*(1+1*X)
#Ue=(gen.exp@[-np.pi**2*T])*(gen.sin@[np.pi*X])*(gen.sin@[np.pi*Y])
ue = Ue.curry()

# fonction identite
def id(u):
    return u

# fonction constante
Ct = 1+0 * X2d

def source(t):
    return ue.d([0])(t)-(gen.laplacian(ue(t)))

def affichesol(m,  ug1, ug2, figtitle,split=True, timelapse=6):
    """
    Plot a figure with several subfigures of functions on meshes.

    Parameters
    ----------
    m : mesh

    ug1 : function (defined on a mesh)
          function represented on left column of figure.
    ug2 : function (defined on a mesh)
          function represented on right column of figure.
    split : boolean, optional
        DESCRIPTION. If True, several figures are plotted
        on screen, each one above previous. If False, each figure is cleared
        before plotting next one. The default is True
    timelapse : float, optional
        DESCRIPTION. Number of seconds before clearing previous figure if
        'split' is True. The default is 6.

    Returns
    -------
    None.

    """
    nb_mesh = 3
    fig2, ax = plt.subplots(nb_mesh, 4,
                            gridspec_kw={'width_ratios': [4, 1, 4, 1]},
                            figsize=(10, 4*nb_mesh))
    # set titles
    fig2.suptitle(figtitle, fontsize=12,y=1)
    ax[0, 0].set_title('Erreur', fontsize=12)
    ax[0, 2].set_title('Sol exacte', fontsize=12)
    ax[0, 0].set_ylabel('primal', fontsize=12)
    ax[1, 0].set_ylabel('dual', fontsize=12)
    ax[2, 0].set_ylabel('utau', fontsize=12)

    # draw subfigures
    m.plotmesh_light( axes=ax[0, 0], figtype='primal')
    m.plotmesh_light( axes=ax[0, 2], figtype='primal')
    ddfvm.plotdiscrete(m, ug1, 'primal',
                       fig=fig2, axes=(ax[0, 0], ax[0, 1]))
    ddfvm.plotdiscrete(m, ug2, 'primal',
                       fig=fig2, axes=(ax[0, 2], ax[0, 3]))

    m.plotmesh_light( axes=ax[1, 0], figtype='dual')
    m.plotmesh_light( axes=ax[1, 2], figtype='dual')
    ddfvm.plotdiscrete(m, ug1, 'dual',
                       fig=fig2, axes=(ax[1, 0], ax[1, 1]))
    ddfvm.plotdiscrete(m, ug2, 'dual',
                       fig=fig2, axes=(ax[1, 2], ax[1, 3]))

    m.plotmesh_light( axes=ax[2, 0])
    m.plotmesh_light( axes=ax[2, 2])
    ddfvm.plotdiscrete(m, ug1, 'utau',
                       fig=fig2, axes=(ax[2, 0], ax[2, 1]))
    ddfvm.plotdiscrete(m, ug2, 'utau',
                       fig=fig2, axes=(ax[2, 2], ax[2, 3]))

    fig2.tight_layout()
    if split is False:
        plt.pause(timelapse)
        plt.close(fig2)



tps=np.arange(0,Tmax,dt)
Nt=2#len(tps)

    
        
#M = es.load('../../mesh_files/pvm/rect2dom.Mesh.pvm')
#M = es.load('../../mesh_files/pvm/rect2_7.Mesh.pvm')
M = es.load('../../mesh_files/pvm/mesh1_3.Mesh.pvm')
#M = es.load('../../mesh_files/pvm/mesh3_3.Mesh.pvm')
#transformationen DDFVMesh
#changement eventuel des centres

M = ddfvm.DDFV(M,'barycenter')
  

# Construction des conditions aux limites
def M_bnd(t,E):
    return {'dirstr': ((np.arange(E.nbnd),ue(t)(E.xs_b)),(E.bndvert,ue(t)(E.vert)))} 

   
# Numbering the unknowns
D_bnd = ddfvm.DDFVnumbering(M,M_bnd(0,M))

# visualisation du maillage
if M.nvol + M.nvert < 500:
    plt.figure(1)
    plt.clf()
    M.plotmesh_primal_dual_diamond()
else:
    M.plotmesh_light()
  

indvert = np.where(D_bnd[1]>-1) 
indcen_bnd = np.where(D_bnd[2]>-1)
indvert_bnd = np.where(D_bnd[3]>-1)
Nunk = M.nvol + len(indvert[0]) + len(indcen_bnd[0]) + len(indvert_bnd[0])

#Assemblage de la matrice
row,col,val = ddfv.DDFVlaplace_mat(M, M_bnd(0,M),D_bnd)

#row1, col1, val1=DDFVvolume(M,D_bnd,q,q_choice)
row1,col1,val1 = ddfv.DDFVvolume(M,D_bnd,Ct)

row=np.concatenate((row,row1))
col=np.concatenate((col,col1))
val=np.concatenate((dt*val,val1))

A= spsp.csr_matrix((val, (row, col)),shape=(Nunk,Nunk))
print('Number of unknowns',Nunk)

# Initialisation
uf = M.discretize(ue(0))
                   
for n in range(Nt-1): 
    #Assemblage du second membre   
    rowdir_rhs,valdir_rhs = ddfv.DDFVlaplace_rhs(M, M_bnd(tps[n+1],M),D_bnd)               
    rows_rhs,vals_rhs = ddfv.DDFVsource(M,source(tps[n]),D_bnd)
    rrhs,drhs = ddfv.DDFVvolume_term(M, id, uf, D_bnd)
    
    
    rrhs = np.concatenate((rrhs,rows_rhs))
    drhs = np.concatenate((drhs,dt*vals_rhs))
    
    rrhs = np.concatenate((rrhs,rowdir_rhs))
    drhs = np.concatenate((drhs,dt*valdir_rhs))

    b = spsp.csc_matrix((drhs, (rrhs, np.zeros(rrhs.shape, dtype='int'))),
                    shape=(Nunk, 1))
    #Resolution du systeme
    u = spla.spsolve(A, b)
    # extension de la solution a tous les vertex
    uf = ddfvm.reconstructsol(M,u,M_bnd(tps[n+1],M),D_bnd)
    #Solution exacte
    uexa = M.discretize(ue(tps[n+1]))
    

    e = np.abs(uf-uexa)
   
    print('Error',np.linalg.norm(uf-uexa,np.inf))
    figtitle='t=%0.2f'%tps[n+1]
    affichesol(M,e,uexa,figtitle,split=False)