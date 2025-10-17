# !/usr/bin/env python3.
# -*- coding: utf-8 -*-
"""
Created on Tue Mar  2 08:48:18 2021

@author: florencehubert
"""

# Schwarz algorithms for ddfv-overlap-dirichlet transmission
from pynite_volumes_i2m.mesh import edgestruct as es
from pynite_volumes_i2m.stdvf import DDFV_basics as ddfv
from pynite_volumes_i2m.stdvf import DDFV_mesh as ddfvm

import scipy.sparse as spsp
import scipy.sparse.linalg as spla
import numpy as np
import matplotlib.pyplot as plt
import os

import pynite_volumes_i2m.exact.general as gen
from pynite_volumes_i2m.stdvf import geometry as geo
from pynite_volumes_i2m.schwarz import Schwarz_lib as Slib

# shortcuts
conc = np.concatenate
gms = geo.multscalar
gmmv = geo.multmatvect

# clean mpl figures
plt.close('all')
# ---------- Constants and parameters ------
DIR = os.getcwd()
castest = 3
defpb = 1
typeDDFV = 'classic'
choix_maillage = 5
init = 'zeros'
niter = 3
typ_visu = "dual"
# ------------------------
# meshes
# ----------------------
xmin1, xmax1 = 0, 1.5
xmin2, xmax2 = 1, 2.5
ymin, ymax = 0, 1
data_domain = xmin1, xmax1, xmin2, xmax2, ymin, ymax
# -----------------------------------------------
xshift2 = 0
xshift2b = 0

if choix_maillage == 1:
    conforme = True
    nom_maillage1 = 'rect2_dilaterect2_1'
    nom_maillage2 = 'dilaterect2_rect2_0_new'

if choix_maillage == 2:
    conforme = True
    nom_maillage1 = 'rect2_dilaterect2_1_new'
    nom_maillage2 = 'dilaterect2_rect2_1_new'

if choix_maillage == 3:
    conforme = False
    nom_maillage1 = 'rect2_dilaterect2_1'
    nom_maillage2 = 'dilaterect2_rect2_1_new'

if choix_maillage == 4:
    conforme = True
    nom_maillage1 = 'bench1_dilaterect2_0'
    nom_maillage2 = 'dilaterect2_rect2_1_new'

if choix_maillage == 5:
    conforme = False
    nom_maillage1 = 'bench1_dilatebench1_0'
    nom_maillage2 = 'dilaterect2_rect2_1_new'

if choix_maillage == 6:
    conforme = False
    nom_maillage1 = 'bench1_1_carre_2'
    nom_maillage2 = 'carre_bench1_2'
    xshift2 = 1.5
    xshift2b = 1.
if choix_maillage == 7:
    conforme = False
    i = 1  # 1 to 2
    nom_maillage1 = 'bench1_carre_'
    nom_maillage2 = 'maillage_recouvrement_bench1_rect4_'+str(i)
    xshift2 = 1.
    xshift2b = 0
if choix_maillage == 8:
    conforme = True
    i = 2  # 2 to 3
    nom_maillage1 = 'bench1_recouv_quad_'
    nom_maillage2 = 'quad_recouv_bench1_'+str(i)
    xshift2 = 1
    xshift2b = 0
if choix_maillage == 9:
    conforme = True
    i = 2  # 2 to 3
    nom_maillage1 = 'bench1_recouv_quad_'
    nom_maillage2 = 'tri_recouv_bench1_'+str(i)
    xshift2 = 1
    xshift2b = 0
if choix_maillage == 10:
    conforme = False
    i = 1  # 1 to 5
    nom_maillage1 = 'dmesh1_'+str(i)
    nom_maillage2 = 'maillage_recouvrement_bench1_rect4_'+str(i)
    xshift2 = 1.
    xshift2b = 0
X = gen.linear([0.0, 1.0]).asCinf(2)
Y = gen.linear([0.0, 0.0, 1.0]).asCinf(2)


# --------------------------------------------
# Tests
# ------------------------------------------------
if defpb == 1:
    eta = 0.0+0.0*X
    # Laplace
    Adiff = gen.CinfArray(np.array([[1+0.0*X, 0*X], [0.*X, 1.+0.0*X]]))
    nomtest = 'Laplace eta=0'
if defpb == 2:
    eta = 0.0+0.0*X
    # Anisotropie
    Adiff = gen.CinfArray(np.array([[1.5+0.0*X, 0.5+0*X],
                                    [0.5+0*X, 1.5+0.0*X]]))
    nomtest = 'Mild anisotropy eta=0'
# Solution exacte
if castest == 1:
    ue = 0.0*X

if castest == 2:
    ue = X*(2.5-X)*Y*(1-Y)

if castest == 3:
    ue = 1+0*X

if castest == 4:
    ue = Y*(X-1.5)

if castest == 5:
    ue = (gen.sin@(np.pi*X))*(gen.sin@(np.pi*Y))

if castest == 6:
    ue = 10*Y*(1-Y)

if castest == 7:
    ue = X*(2.5-X)

if castest == 8:
    ue = ((gen.sin@(np.pi*(X-1.25))) *
          (gen.sin@(np.pi*Y))*(gen.sin@(np.pi*(X+Y-1.25))))

if castest == 9:
    ue = (X)*(2.5-X)-Y*(1-Y)

# ----------------------------------------
#  affichage des solution


def affichesol(m1, m2, ug1, ug2, split=True, timelapse=6):
    """
    Plot a figure with several subfigures of functions on meshes.

    Parameters
    ----------
    m1 : mesh
         mesh represented on left column of figure.
    m2 : mesh
         mesh represented on right column of figure.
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
                            figsize=(14, 6*nb_mesh))
    # set titles
    fig2.suptitle('Le titre de la figure', fontsize=16)
    ax[0, 0].set_title('joooli primal', fontsize=12)
    ax[0, 2].set_title('magnifyque primal et dual!', fontsize=12)
    ax[1, 0].set_title('incroyable dual!', fontsize=12)

    # draw subfigures
    m1.plotmesh_light( axes=ax[0, 0], figtype='primal')
    m2.plotmesh_light( axes=ax[0, 2], figtype='primal')
    ddfvm.plotdiscrete(m1, ug1, 'primal',
                       fig=fig2, axes=(ax[0, 0], ax[0, 1]))
    ddfvm.plotdiscrete(m2, ug2, 'primal',
                       fig=fig2, axes=(ax[0, 2], ax[0, 3]))

    m1.plotmesh_light(axes=ax[1, 0], figtype='dual')
    m2.plotmesh_light(axes=ax[1, 2], figtype='dual')
    ddfvm.plotdiscrete(m1, ug1, 'dual',
                       fig=fig2, axes=(ax[1, 0], ax[1, 1]))
    ddfvm.plotdiscrete(m2, ug2, 'dual',
                       fig=fig2, axes=(ax[1, 2], ax[1, 3]))

    m1.plotmesh_light( axes=ax[2, 0])
    m2.plotmesh_light(axes=ax[2, 2])
    ddfvm.plotdiscrete(m1, ug1, 'utau',
                       fig=fig2, axes=(ax[2, 0], ax[2, 1]))
    ddfvm.plotdiscrete(m2, ug2, 'utau',
                       fig=fig2, axes=(ax[2, 2], ax[2, 3]))

    fig2.tight_layout()
    if split is False:
        plt.pause(timelapse)
        plt.close(fig2)


# ---------------------------------------
# Construction automatique de la source
# ---------------------------------------
source = -gen.div(Adiff.dot(gen.gradient(ue)))+eta*ue

data_pb = Adiff, eta, source
# ---------------------------------------------------------
# Chargement des maillages et construction des connexions
# ---------------------------------------------------------
# mesh for Omega_1
m1 = es.load('../../mesh_files/pvm/'+nom_maillage1+'.Mesh.pvm')
m1 = ddfvm.DDFV(m1, typeDDFV)

# --------------------
# mesh for Omega_2
m2 = es.load('../../mesh_files/pvm/'+nom_maillage2+'.Mesh.pvm')
# -- translation du maillage si necessaire
m2.centres[:, 0] = m2.centres[:, 0]+xshift2
m2.vert[:, 0] = m2.vert[:, 0]+xshift2
# -------
m2 = ddfvm.DDFV(m2, typeDDFV)

# m1.plotmesh_primal_dual_diamond()
# m2.plotmesh_primal_dual_diamond()
# Construction de la connexion entre les deux maillages
data_connect = Slib.connect_meshes(m1, m2, data_domain)
edge1, edge1D, vert1, vert1D = data_connect[:4]
edge2, edge2D, vert2, vert2D = data_connect[4:8]
connectedge12, connectedge21, connectvert12, connectvert21 = data_connect[8:12]
gamma12edge, gamma21edge = data_connect[12:]
# ---------------------------------------------------------------
# --------------------------------------------------------------
# Preparation des methodes
# Confrontation de la la methode bloc Jacobi et de la methode
# utilisee par stella
# --------------------------------------------------------------
# Methode Bloc Jacobi
# --------------------------------------------------------------
# Conditions aux limites
# ---------------------------------------------------------------
m1_bnd = {'dirstr': ((edge1D, ue(m1.xs_b)), (vert1D, ue(m1.vert)))}
m2_bnd = {'dirstr': ((edge2D, ue(m2.xs_b)), (vert2D, ue(m2.vert)))}
# Numerotation des inconnues
D1_bnd = ddfvm.DDFVnumbering(m1, m1_bnd)
Nunk1 = len(np.where(D1_bnd[0] > -1)[0])+len(np.where(D1_bnd[1] > -1)[0])
D2_bnd = ddfvm.DDFVnumbering(m2, m2_bnd)
Nunk2 = len(np.where(D2_bnd[0] > -1)[0])+len(np.where(D2_bnd[1] > -1)[0])
Nunk = Nunk1+Nunk2
data_meshes = m1, m1_bnd, D1_bnd, Nunk1, m2, m2_bnd, D2_bnd, Nunk2, Nunk
# Construction du systeme augmente
out = Slib.Bloc_jacobi(data_meshes, data_connect, data_pb, data_domain)
A, b, A11, A12, A21, A22, b1j, b2j = out
# Resolution du systeme - obtention de la solution limite attendue
ug = spla.spsolve(A, b)
# Projection sur les maillages
ug1 = ddfvm.reconstructsol(m1, ug[:Nunk1], m1_bnd, D1_bnd)
ug2 = ddfvm.reconstructsol(m2, ug[Nunk1:], m2_bnd, D2_bnd)

affichesol(m1, m2, ug1, ug2)

# plt.figure(3)
# plt.clf()
# ddfv.plotdiscrete(m1,ug1,'utau',title='Solution globale - Omega1')
# plt.figure(4)
# plt.clf()
# ddfv.plotdiscrete(m2,ug2,'utau',title='Solution globale - Omega2')

# -------------------------------------------------------------
# Methode 2 : programmation classique de la methode de Schwarz
# ---------------------------------------------------------------
# --------------------------------------------------------------
# Conditions aux limites
# ---------------------------------------------------------------
# numerotation des inconnues
# Numbering the unknowns - OMega1
phiC1s = np.arange(m1.nvol)
cnum1 = m1.nvol
phiV1s = np.arange(cnum1, cnum1+m1.nvert)
cnum1 += m1.nvert
# phiV_bnd =-1 sommet interieur, phiV_bnd = 1 sommet exterieur
phiV1s_bnd = np.ones(m1.nvert)
ind1 = (np.where((m1.vert[:, 0]-xmin1 > 0) *
                 (xmax1-m1.vert[:, 0] > 0)*(m1.vert[:, 1]-ymin > 0) *
                 (ymax-m1.vert[:, 1] > 0)))  # liste des sommets interieur
phiV1s_bnd[ind1] = -1
phiC1s_bnd = np.arange(cnum1, cnum1+m1.nbnd)
cnum1 += m1.nbnd
D1s_bnd = phiC1s, phiV1s, phiC1s_bnd, phiV1s_bnd
Nunk1s = m1.nvol+m1.nvert+m1.nbnd
# Numbering the unknowns - OMega2
phiC2s = np.arange(m2.nvol)
cnum2 = m2.nvol
phiV2s = np.arange(cnum2, cnum2+m2.nvert)
cnum2 += m2.nvert
# phiV_bnd =-1 sommet interieur, phiV_bnd = 1 sommet exterieur
phiV2s_bnd = np.ones(m2.nvert)
ind2 = (np.where((m2.vert[:, 0]-xmin2 > 0)*(xmax2-m2.vert[:, 0] > 0) *
                 (m2.vert[:, 1]-ymin > 0) *
                 (ymax-m2.vert[:, 1] > 0)))  # liste des sommets interieurs
phiV2s_bnd[ind2] = -1
phiC2s_bnd = np.arange(cnum2, cnum2+m2.nbnd)
cnum2 += m2.nbnd
D2s_bnd = phiC2s, phiV2s, phiC2s_bnd, phiV2s_bnd
Nunk2s = m2.nvol+m2.nvert+m2.nbnd

#
gamma1edge = data_connect[0]
gamma1s = data_connect[2]
gamma2edge = data_connect[4]
gamma2s = data_connect[6]
gamma12edge = data_connect[8]
gamma21edge = data_connect[9]
gamma12s = data_connect[10]
gamma21s = data_connect[11]

u1bnd_cen = ue(m1.xs_b)
u2bnd_cen = ue(m2.xs_b)
u1bnd_vert = ue(m1.vert)
u2bnd_vert = ue(m2.vert)

# initialisation de l'algorithme de Schwarz
# pour la methpde bloc-Jacobi ui et pour la methode classique usi
if init == 'rand':
    # domaine omega_1
    u1 = np.random.random((Nunk1, 1))
    us1 = np.random.random((Nunk1s, 1))
    # domaine omega_2
    u2 = np.random.random((Nunk2, 1))
    us2 = np.random.random((Nunk2s, 1))

if init == 'zeros':
    # domaine omega_1
    u1 = np.zeros(Nunk1)
    us1 = np.zeros(Nunk1s)
    # domaine omega_2
    u2 = np.zeros(Nunk2)
    us2 = np.zeros(Nunk2s)


if init == 'ones':
    # domaine omega_1
    u1 = np.ones(Nunk1)
    us1 = np.ones(Nunk1s)
    # domaine omega_2
    u2 = np.ones(Nunk2)
    us2 = np.ones(Nunk2s)

# construction des nouvelles données de transmissions
# domaine omega_1
print('dom1')
u1bnd_cen[gamma1edge] = Slib.reconstruct_uL_iter(2, us2, m2, gamma12edge,
                                                 phiV2s, phiC2s, 1, m1,
                                                 gamma1edge, phiV1s, phiC1s,
                                                 xmax1, xmin2, Adiff)
u1bnd_vert[gamma1s] = us2[np.array(gamma12s)+m2.nvol]

# domaine omega_2
print('dom2')
u2bnd_cen[gamma2edge] = Slib.reconstruct_uL_iter(1, us1, m1, gamma21edge,
                                                 phiV1s, phiC1s, 2, m2,
                                                 gamma2edge, phiV2s, phiC2s,
                                                 xmax1, xmin2, Adiff)
u2bnd_vert[gamma2s] = us1[np.array(gamma21s)+m1.nvol]

m1s_bnd = {'dirstr_full': ((np.arange(m1.nbnd), u1bnd_cen),
                           (np.arange(m1.nvert), u1bnd_vert))}
m2s_bnd = {'dirstr_full': ((np.arange(m2.nbnd), u2bnd_cen),
                           (np.arange(m2.nvert), u2bnd_vert))}

data_meshes_s = m1, m1s_bnd, D1s_bnd, Nunk1s, m2, m2s_bnd, D2s_bnd, Nunk2s

# Construction du systeme
out = Slib.Schwarz_dir_fullunknowns(data_meshes_s, data_connect,
                                    data_pb, data_domain)
A1s, rrhs1, drhs1, Nunk1s, A2s, rrhs2, drhs2, Nunk2s = out


for n in range(1, niter+1):
    # bloc jacobi method
    u1old = np.copy(u1).reshape((Nunk1, 1))
    u2old = np.copy(u2).reshape(Nunk2, 1)
    b1 = b1j-A12*u2old
    b2 = b2j-A21*u1old
    u1 = spla.spsolve(A11, b1)
    u2 = spla.spsolve(A22, b2)

    uf1 = ddfvm.reconstructsol(m1, u1, m1_bnd, D1_bnd)
    uf2 = ddfvm.reconstructsol(m2, u2, m2_bnd, D2_bnd)

    # #################
    # classical method
    # #################
    # construction des nouvelles données de transmissions
    # domaine omega_1
    print('dom1')
    u1bnd_cen[gamma1edge] = Slib.reconstruct_uL_iter(2, us2, m2,
                                                     gamma12edge, phiV2s,
                                                     phiC2s, 1, m1, gamma1edge,
                                                     phiV1s, phiC1s, xmax1,
                                                     xmin2, Adiff)
    u1bnd_vert[gamma1s] = us2[np.array(gamma12s)+m2.nvol]

# domaine omega_2
    print('dom2')
    u2bnd_cen[gamma2edge] = Slib.reconstruct_uL_iter(1, us1, m1,
                                                     gamma21edge, phiV1s,
                                                     phiC1s, 2, m2,
                                                     gamma2edge, phiV2s,
                                                     phiC2s, xmax1, xmin2,
                                                     Adiff)
    u2bnd_vert[gamma2s] = us1[np.array(gamma21s)+m1.nvol]

    m1s_bnd = {'dirstr_full': ((np.arange(m1.nbnd), u1bnd_cen),
                               (np.arange(m1.nvert), u1bnd_vert))}
    m2s_bnd = {'dirstr_full': ((np.arange(m2.nbnd), u2bnd_cen),
                               (np.arange(m2.nvert), u2bnd_vert))}
    # construction des second membres
    row_rhs1, val_rhs1 = ddfv.DDFVanisotropic_full_unknowns_rhs(m1, m1s_bnd,
                                                                D1s_bnd, Adiff)
    row_rhs1 = np.concatenate((rrhs1, row_rhs1))
    val_rhs1 = np.concatenate((drhs1, val_rhs1))
    b1s = spsp.csc_matrix((val_rhs1,
                           (row_rhs1, np.zeros(row_rhs1.shape, dtype='int'))),
                          shape=(Nunk1s, 1))

    row_rhs2, val_rhs2 = ddfv.DDFVanisotropic_full_unknowns_rhs(m2,
                                                                m2s_bnd,
                                                                D2s_bnd, Adiff)
    row_rhs2 = np.concatenate((rrhs2, row_rhs2))
    val_rhs2 = np.concatenate((drhs2, val_rhs2))
    b2s = spsp.csc_matrix((val_rhs2,
                           (row_rhs2, np.zeros(row_rhs2.shape, dtype='int'))),
                          shape=(Nunk2s, 1))
    # resolution des systemes
    us1 = spla.spsolve(A1s, b1s)
    us2 = spla.spsolve(A2s, b2s)
    us1 = us1.reshape(len(us1))
    us2 = us2.reshape(len(us2))

    # visualisation des solutions
    affichesol(m1, m2, uf1-us1, uf2-us2)
#