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
from pynite_volumes_i2m.exact import general2 as gen
import geometry as geo

plt.close('all')

choix_bndcnd = 7

print('coucou')
# X = gen.linear([0.0, 1.0]).asCinf(2)
# Y = gen.linear([0.0, 0.0, 1.0]).asCinf(2)
# ue = (gen.sin@(np.pi*X))*(gen.sin@(np.pi*Y))+1
# ue = 1.0+0.0*X
# ue = X+Y

ue_expr = gen.parse('X*(1.0-X)+Y*(1.0-Y)')


def ue(x):
    return eval(gen.ev(ue_expr, X='x[..., 0]', Y='x[..., 1]'))


def grad_ue(x):
    dx_ue_expr, dy_ue_expr = gen.gradient(ue_expr, 'X', 'Y')
    gx = eval(gen.ev(dx_ue_expr, X='x[..., 0]', Y='x[..., 1]'))
    gy = eval(gen.ev(dy_ue_expr, X='x[..., 0]', Y='x[..., 1]'))
    return np.stack((gx, gy), axis=-1)


eta_p = 0.0

# parametre Robin

p_v = 1.0
q_v = 1.0


def source(x):
    return eval(gen.ev(-gen.laplacian(ue_expr, 'X', 'Y') + eta_p * ue_expr,
                X = 'x[..., 0]' , Y ='x[..., 1]'))


def eta(x):
    return eta_p * np.ones(x.shape[0], dtype='float')


# parametre Robin
p_v = 1.0
q_v = 1.0


def source(x):
    return eval(gen.ev(-gen.laplacian(ue_expr, 'X', 'Y')+eta_p*ue_expr,
                X='x[..., 0]', Y='x[..., 1]'))


def eta(x):
    return eta_p*np.ones(x.shape[0], dtype='float')


def bndcnd_from_exact(E, ue, bndtype, where_vert=None,
                      where_edge=None, ninterface=None,
                      list_interface=None, dir_interface=None):
    if where_edge is None:
        where_edge = np.arange(E.nbnd)
    if where_vert is None:
        where_vert = E.bndvert
    if bndtype in {'dirwk'}:
        return (where_edge, ue(E.xs_b)),
    if bndtype in {'dirstr'}:
        return ((where_edge, ue(E.xs_b)), (where_vert, ue(E.vert)))
    if bndtype in {'neu'}:
        return (where_edge, geo.multscalar(E.NKs_b, grad_ue(E.xs_b))),
    if bndtype in {'robin'}:
        Ge = geo.multscalar(E.NKs_b, grad_ue(E.xs_b)) + p_v*E.mes_b*ue(E.xs_b)
        return ((where_edge,Ge), (where_vert, ue(E.vert), grad_ue(E.vert)),
                (p_v,))
    if bndtype in {'Ventcell'}:
        if dir_interface[0][0] == 0:
            def laptan_ue(x):
                return eval(gen.ev(gen.diff(ue_expr, 'Y', 2), 
                                   X='x[..., 0]', y='x[..., 1]'))
        else:
            def laptan_ue(x):
                return eval(gen.ev(gen.diff(ue_expr, 'X', 2), 
                                   X='x[..., 0]', y='x[..., 1]'))
        Ge = geo.multscalar(E.NKs_b, grad_ue(E.xs_b))+p_v*E.mes_b*ue(E.xs_b)-q_v*E.mes_b*laptan_ue(E.xs_b)
        Gs = 0.0*ue(E.vert)
        for i in range(E.nbnd):
            Gs[E.bnd[0,i]]+=0.5*geo.multscalar(E.NKs_b[i],grad_ue(E.vert[E.bnd[0,i]]))+0.5*p_v*E.mes_b[i]*ue(E.vert[E.bnd[0,i]])-0.5*q_v*E.mes_b[i]*laptan_ue(E.vert[E.bnd[0,i]])
            Gs[E.bnd[1,i]]+=0.5*geo.multscalar(E.NKs_b[i],grad_ue(E.vert[E.bnd[1,i]]))+0.5*p_v*E.mes_b[i]*ue(E.vert[E.bnd[1,i]])-0.5*q_v*E.mes_b[i]*laptan_ue(E.vert[E.bnd[1,i]])
        if ninterface is None:
            return ((where_edge,Ge),(where_vert,Gs),(p_v,q_v,0))
        if ninterface>0:
            return ((where_edge,Ge),(where_vert,Gs),(p_v,q_v,ninterface),list_interface)
            
    else:
        return NotImplementedError('No code predifined for boundary condition'
                                   + bndtype)
        
#M = es.load('../../mesh_files/pvm/rect2dom.Mesh.pvm')
#M = es.load('../../mesh_files/pvm/rect3_1.Mesh.pvm')
#M = es.load('../../mesh_files/pvm/mesh1_1.Mesh.pvm')
M = es.load('../../mesh_files/pvm/mesh3_4.Mesh.pvm')
#M = es.load('../../mesh_files/pvm/mesh1_3_disk.Mesh.pvm')
#transformationen DDFVMesh
#changement eventuel des centres

#M=es.rectangle(2,2)
#M.savemesh('../../mesh_files/pvm/rect2_1',True)

M = ddfvm.DDFV(M, 'barycenter')
# Construction des conditions aux limites
if choix_bndcnd == 1:
# --------- weak Dirichlet everywhere
    M_bnd = {'dirwk': bndcnd_from_exact(M, ue, 'dirwk')}
# ---------Strong Dirichlet everywhere
if choix_bndcnd == 2:
    M_bnd = {'dirstr': bndcnd_from_exact(M, ue, 'dirstr')}
# --------- Neumann everywhere 
if choix_bndcnd == 3:
    M_bnd = {'neu': bndcnd_from_exact(M, ue, 'neu')}
# --------- mixed weak and strng Dirichlet
if choix_bndcnd == 4:
    def loc_str(x):
        return x[..., 0]*x[..., 1]*(x[..., 1]-1)

    def loc_wk(x):
        return x[..., 0]-1
    edge_str = es.locate(M, loc_str)
    # vert_str=np.array(list(set(M.bnd[0][edge_str])|set(M.bnd[1][edge_str])))
    vert_str = es.connexcomp(M, edge_str, 'boundary')[0][0][0]

    edge_wk = es.locate(M, loc_wk)
    # np.array([e for e in np.arange(M.nbnd) if e not in edge_str])
    vert_wk = es.connexcomp(M, edge_wk, 'boundary')[0][0][0]

    # corner vertex in the vert_str list
    vert_wk = np.array([e for e in vert_wk if e not in vert_str])

    M_bnd={'dirstr': bndcnd_from_exact(M, ue, 'dirstr',vert_str,edge_str),
           'dirwk': bndcnd_from_exact(M, ue, 'dirwk',vert_wk,edge_wk)}
    
#--------- mixed neuman and strng Dirichlet

if choix_bndcnd==5:
    def loc_str(x):
        return x[..., 0]*x[..., 1]*(x[..., 1]-1)

    def loc_neu(x):
        return x[..., 0]-1
    edge_str = es.locate(M, loc_str)
    # vert_str=np.array(list(set(M.bnd[0][edge_str])|set(M.bnd[1][edge_str])))
    vert_str = es.connexcomp(M, edge_str, 'boundary')[0][0][0]
    # vert_str=np.array(list(set(M.bnd[0][edge_str])|set(M.bnd[1][edge_str])))
    edge_neu = es.locate(M, loc_neu)
    # np.array([e for e in np.arange(M.nbnd) if e not in edge_str])

    vert_neu=es.connexcomp(M,edge_neu, 'boundary')[0][0][0]
    # vert_wk=np.array(list(set(M.bnd[0][edge_wk])|set(M.bnd[1][edge_wk])))
    # corner vertex in the vert_str list
    vert_neu=np.array([e for e in vert_neu if e not in vert_str])

    M_bnd={'dirstr': bndcnd_from_exact(M, ue, 'dirstr',vert_str,edge_str),
           'neu': bndcnd_from_exact(M, ue, 'neu',vert_neu,edge_neu)}
#--------- mixed Robin and strng Dirichlet - one unknown per Robin edges uL
if choix_bndcnd==6:
    def loc_str(x):
        return x[..., 0]*x[..., 1]*(x[..., 1]-1)

    def loc_rob(x):
        return x[..., 0]-1

    edge_str = es.locate(M, loc_str)
    # vert_str=np.array(list(set(M.bnd[0][edge_str])|set(M.bnd[1][edge_str])))
    vert_str = es.connexcomp(M,edge_str, 'boundary')[0][0][0]
    # vert_str=np.array(list(set(M.bnd[0][edge_str])|set(M.bnd[1][edge_str])))
    edge_robin = es.locate(M, loc_rob)
    # np.array([e for e in np.arange(M.nbnd) if e not in edge_str])
    
    vert_robin=es.connexcomp(M,edge_robin, 'boundary')[0][0][0]
    #vert_wk=np.array(list(set(M.bnd[0][edge_wk])|set(M.bnd[1][edge_wk])))
    #corner vertex in the vert_str list
    vert_robin=np.array([e for e in vert_robin if e not in vert_str])
    
    M_bnd={'dirstr': bndcnd_from_exact(M, ue, 'dirstr',vert_str,edge_str),
           'robin': bndcnd_from_exact(M, ue, 'robin',vert_robin,edge_robin)}    
#--------- mixed Robin/Ventcell and strong Dirichlet - one unknown per Robin edge and vertex edge
if choix_bndcnd == 7:
    def loc_str(x):
        return x[..., 0]*x[..., 1]*(x[..., 1]-1)

    def loc_vent(x):
        return x[..., 0]-1
    edge_str=es.locate(M, loc_str)
    #vert_str=np.array(list(set(M.bnd[0][edge_str])|set(M.bnd[1][edge_str])))
    vert_str=es.connexcomp(M,edge_str,'boundary')[0][0][0]
    #vert_str=np.array(list(set(M.bnd[0][edge_str])|set(M.bnd[1][edge_str])))
    edge_ventcell=es.locate(M,loc_vent)#np.array([e for e in np.arange(M.nbnd) if e not in edge_str])
    
    vert_ventcell_ord=es.connexcomp(M,edge_ventcell,'boundary')[0][0][0]
    edge_ventcell_ord=es.connexcomp(M,edge_ventcell,'boundary')[0][0][1]
    #vert_wk=np.array(list(set(M.bnd[0][edge_wk])|set(M.bnd[1][edge_wk])))
    #corner vertex in the vert_str list
    vert_ventcell=np.array([e for e in vert_ventcell_ord if e not in vert_str])
    
    
    
    M_bnd = {'dirstr': bndcnd_from_exact(M, ue, 'dirstr',vert_str,edge_str),
           'Ventcell': bndcnd_from_exact(M, ue, 'Ventcell',vert_ventcell,edge_ventcell,1,((edge_ventcell_ord,vert_ventcell_ord),),([0,2],))}        
# Numbering the unknowns

D_bnd = ddfv.DDFVnumbering(M, M_bnd)
# visualisation du maillage

plt.figure(1)
plt.clf()
if M.nvol+M.nvert<500:  
    M.plotmesh()
else:
    M.plotmesh_primal_dual_diamond_light()
  

indvert=np.where(D_bnd[1]>-1) 
indcen_bnd=np.where(D_bnd[2]>-1)
indvert_bnd=np.where(D_bnd[3]>-1)
Nunk=M.nvol+len(indvert[0])+ len(indcen_bnd[0])+ len(indvert_bnd[0])

#Assemblage de la matrice
U = ddfv.DDFVlaplace(M, M_bnd,D_bnd)
row,col,val=U[0]
row_rhs,val_rhs=U[1]

# row1, col1, val1=DDFVvolume(M,D_bnd,q,q_choice)
row1, col1, val1 = ddfv.DDFVvolume(M,D_bnd,eta)

row = np.concatenate((row,row1))
col = np.concatenate((col,col1))
val = np.concatenate((val,val1))

A = spsp.csr_matrix((val, (row, col)), shape=(Nunk,Nunk))

# Assemblage du second membre
rrhs, drhs = ddfv.DDFVsource(M, source, D_bnd)
rrhs = np.concatenate((rrhs, row_rhs))
drhs = np.concatenate((drhs, val_rhs))

b = spsp.csc_matrix((drhs, (rrhs, np.zeros(rrhs.shape, dtype='int'))),
                    shape=(Nunk, 1))

# Resolution du systeme
u = spla.spsolve(A, b)
# extension de la solution a tous les vertex
uf = ddfv.reconstructsol(M, u, M_bnd, D_bnd)
# Solution exacte
uexa = M.discretize(ue, 'mesh')

# uexa=np.zeros(M.nvol+M.nvert)
# uexa[:M.nvol]=ue(M.centres,ue_choice)
# uexa[M.nvol:]=ue(M.vert,ue_choice)
# uexa[:M.nvol]=ue(M.centres)
# uexa[M.nvol:]=ue(M.vert)
# Visualisation

e = np.abs(uf-uexa)
print('Number of unknowns', Nunk)
print('Error norme infinie', M.norm(uf-uexa, r='inf'))
print('Error norme L2', M.norm(uf-uexa, 'mesh'))
print('Semi norme H1', M.h1norm(uf-uexa))

ddfvm.plotdiscrete(M, e, 'primal', title='primal')

ddfvm.plotdiscrete(M, e, 'dual', title='dual')

ddfvm.plotdiscrete(M, e, 'utau', title='utau')
