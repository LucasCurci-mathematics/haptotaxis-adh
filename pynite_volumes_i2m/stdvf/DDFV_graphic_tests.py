#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec  9 13:24:33 2021

@author: julien
"""
import sys
sys.path.append("../../../pynite_volumes_i2m")
from pynite_volumes_i2m.mesh import edgestruct as es
import DDFV_mesh as ddfvm
import numpy as np
import matplotlib.pyplot as plt
#from Examples_template import *
#import pynite_volumes_i2m.exact.lowd as ld
import pynite_volumes_i2m.exact.general as gen
from matplotlib.animation import FuncAnimation

plt.close('all')

Tmax=0.5
dt=0.05

T, X, Y = gen.nvars(3)

X2d = gen.linear([0.0,1.0]).asCinf(2)

#
sig = 0.3
Ue = gen.exp@[-(X-T-0.5)*(X-T-0.5)*(1/sig**2)-(Y-T-0.5)*(Y-T-0.5)*(1/sig**2)]
ue = Ue.curry()

def affichesol(m,  ug1, U, V, figtitle, split=True, timelapse=1, mesh=True):
    """
    Plot a figure with several subfigures of functions on meshes.

    Parameters
    ----------
    m : mesh

    ug1 : function (defined on a mesh)
          function represented on left column of figure.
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
    fig2, ax = plt.subplots(nb_mesh, 2,
                            gridspec_kw={'width_ratios': [4, 1]},
                            figsize=(10, 4*nb_mesh),num=1,clear=True)
    # set titles
    fig2.suptitle(figtitle, fontsize=12,y=1)
    ax[0, 0].set_title('fonction', fontsize=12)
    ax[0, 0].set_ylabel('primal', fontsize=12)
    ax[1, 0].set_ylabel('dual', fontsize=12)
    ax[2, 0].set_ylabel('utau', fontsize=12)

    # draw subfigures
    if mesh:
        m.plotmesh_light( axes=ax[0, 0], figtype='primal')
    ddfvm.plotdiscrete(m, ug1, 'primal',
                       fig=fig2, axes=(ax[0, 0], ax[0, 1]))
    ddfvm.contourdiscrete(m, ug1, [0.5], ax=ax[0, 0])
    ddfvm.quiverdiscrete(m, U, V, ax=ax[0, 0])

    if mesh:
        m.plotmesh_light( axes=ax[1, 0], figtype='dual')
    ddfvm.plotdiscrete(m, ug1, 'dual',
                       fig=fig2, axes=(ax[1, 0], ax[1, 1]))
    ddfvm.contourdiscrete(m, ug1, [0.5], ax=ax[1, 0], figtype='dual')
    ddfvm.quiverdiscrete(m, U, V, ax=ax[1, 0], figtype='dual')
    
    if mesh:
        m.plotmesh_light( axes=ax[2, 0])
    ddfvm.plotdiscrete(m, ug1, 'utau',
                       fig=fig2, axes=(ax[2, 0], ax[2, 1]))
    ddfvm.contourdiscrete(m, ug1, [0.5], ax=ax[2, 0], figtype='utau')
    ddfvm.quiverdiscrete(m, U, V, ax=ax[2, 0], figtype='utau')

    #fig2.tight_layout()
    if split is False:
        
        plt.pause(timelapse)
        #plt.close(fig2)
    return fig2


tps = np.arange(0, Tmax, dt)
Nt = len(tps)
    
        
#M = es.load('../../mesh_files/pvm/rect2dom.Mesh.pvm')
#M = es.load('../../mesh_files/pvm/rect2_3.Mesh.pvm')

M = es.load('../../mesh_files/pvm/mesh1_1.Mesh.pvm')

#M = es.load('../../mesh_files/pvm/mesh3_3.Mesh.pvm')

#transformationen DDFVMesh
#changement eventuel des centres

M = ddfvm.DDFV(M, 'barycenter')

nb_mesh = 3
#fig2, ax = plt.subplots(nb_mesh, 2,
#                            gridspec_kw={'width_ratios': [4, 1]},
#                            figsize=(10, 4*nb_mesh))

for n in range(Nt-1):
    #Solution exacte
    uexa = M.discretize(ue(tps[n+1]))
    Uexa = M.discretize(gen.gradient(ue(tps[n+1]))[0])
    Vexa = M.discretize(gen.gradient(ue(tps[n+1]))[1])
    figtitle='t=%0.2f'%tps[n+1]
    affichesol(M, uexa, Uexa, Vexa, figtitle, split=False, timelapse=1, mesh=True)

def itere(n): 
    uexa = M.discretize(ue(tps[n]))
    Uexa = M.discretize(gen.gradient(ue(tps[n]))[0])
    Vexa = M.discretize(gen.gradient(ue(tps[n]))[1])
    figtitle='t=%0.2f'%tps[n]
    return uexa,Uexa,Vexa,figtitle

def affiche(ug1,U,V,figtitle,mesh):
#    fig2, ax = plt.subplots(nb_mesh, 2,
#                            gridspec_kw={'width_ratios': [4, 1]},
#                            figsize=(10, 4*nb_mesh),num=2,clear=True)
    ax[0,0].collections.clear()
    ax[1,0].collections.clear()
    ax[2,0].collections.clear()

    # set titles
    fig2.suptitle(figtitle, fontsize=12,y=1)
    ax[0, 0].set_title('fonction', fontsize=12)
    ax[0, 0].set_ylabel('primal', fontsize=12)
    ax[1, 0].set_ylabel('dual', fontsize=12)
    ax[2, 0].set_ylabel('utau', fontsize=12)

    # draw subfigures
    if mesh:
        m.plotmesh_light( axes=ax[0, 0], figtype='primal')
    ddfvm.plotdiscrete(m, ug1, 'primal',
                       fig=fig2, axes=(ax[0, 0], ax[0, 1]))
    ddfvm.contourdiscrete(m, ug1, [0.5], ax=ax[0, 0])
    ddfvm.quiverdiscrete(m, U, V, ax=ax[0, 0])

    if mesh:
        m.plotmesh_light( axes=ax[1, 0], figtype='dual')
    ddfvm.plotdiscrete(m, ug1, 'dual',
                       fig=fig2, axes=(ax[1, 0], ax[1, 1]))
    ddfvm.contourdiscrete(m, ug1, [0.5], ax=ax[1, 0], figtype='dual')
    ddfvm.quiverdiscrete(m, U, V, ax=ax[1, 0], figtype='dual')
    
    if mesh:
        m.plotmesh_light(axes=ax[2, 0])
    ddfvm.plotdiscrete(m, ug1, 'utau',
                       fig=fig2, axes=(ax[2, 0], ax[2, 1]))
    ddfvm.contourdiscrete(m, ug1, [0.5], ax=ax[2, 0], figtype='utau')
    ddfvm.quiverdiscrete(m, U, V, ax=ax[2, 0], figtype='utau')
    return fig2,ax


def init():
    
    pass
    
def update(n):
   
    uexa,Uexa,Vexa,figtitle = itere(n)
    fig2,ax = affiche(uexa,Uexa,Vexa,figtitle,mesh)
    return fig2,ax
    
nb_mesh = 3
mesh = False  
m = M  

fig2, ax = plt.subplots(nb_mesh, 2,
                            gridspec_kw={'width_ratios': [4, 1]},
                            figsize=(10, 4*nb_mesh),num=2,clear=True)

ani = FuncAnimation(fig2, update, interval = 100, frames=[n for n in range(Nt)],repeat=False)

saveanim = 'test_anim.mp4'


ani.save(saveanim, writer='ffmpeg')

#saveanim='test_anim.avi'
#
#ani.save(saveanim, writer='ffmpeg')