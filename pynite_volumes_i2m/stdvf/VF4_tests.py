#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 14:46:06 2020

@author: fhubert
"""

from pynite_volumes_i2m.mesh import edgestruct as es
import VF4_basics as vf4
import VF4_mesh as vf4m
import scipy.sparse as spsp
import scipy.sparse.linalg as spla
import numpy as np
import matplotlib.pyplot as plt
import pynite_volumes_i2m.exact.general as gen
import geometry as geo

plt.close('all')

# parametre Robin
p_v=1.0
q_v=1.0


def source(E, Pb):
    return (np.arange(E.nvol), E.vol*Pb(E.centres).reshape(np.shape(E.vol)))


def bndcnd_from_exact(E, ue, bndtype, where=None):
    if where is None:
        where = np.arange(E.nbnd)
        
    if bndtype in {'dirichlet', 'dir'}:
        return (where, ue(E.xs_b[where]))
    
    if bndtype in {'neumann', 'neu'}:
        return (where, geo.multscalar(gen.gradient(ue)(E.xs_b[where]),
                                      E.nKs_b[where]))
        
    if bndtype in {'robin'}:
        return geo.multscalar(gen.gradient(ue)(E.xs_b)[where], E.nKs_b[where])
        + p_v * E.mes_b[where] * ue(E.xs_b[where])
                    
       
    else:
        return NotImplementedError('No code predifined for boundary condition'
                                   + bndtype)


M = es.rectangle(32, 32, split=True)[0]
bot, top, lft, rgt = es.rectangle(32, 32, split=True)[1]

E = vf4m.VF4(M)

if E.nvol<100:
    plt.figure(0)
    E.plotmesh()

X = gen.linear([0.0, 1.0]).asCinf(2)
Y = gen.linear([0.0, 0.0, 1.0]).asCinf(2)

#ue = (gen.sin@(np.pi*X))*(gen.sin@(np.pi*Y)) + 1
#ue = 1 + 0*X
ue = X + Y

q = 0.0
#q = X

conv = gen.CinfArray(np.array([[1.0 + 0.0*X],[1.0 + 0.0*X]]))

conv_ok = True

X1d = gen.linear([0.0, 1.0]).asCinf(1)

#conv_diff_func= 0.5 * gen.abs       # upwind scheme
conv_diff_func = 0.0 * gen.abs         # center scheme
#conv_diff_func = -1 + 0.5*gen.Id *(gen.expf+1.0)/(gen.expf-1.0)        # Schaffeter gummel scheme


Pb = -gen.laplacian(ue)+q*ue

if conv_ok:

    Pb += gen.div(conv*ue)


bndcnd = {'dir': bndcnd_from_exact(E, ue, 'dir', top[1]),
           'neu': bndcnd_from_exact(E, ue, 'neu',
                                  np.concatenate((bot[1], lft[1], rgt[1])))}
#           
#bndcnd = {'dir': bndcnd_from_exact(E, ue, 'dir', top[1]),
#           'robin': bndcnd_from_exact(E, ue, 'robin',
#                                  np.concatenate((bot[1], lft[1], rgt[1])))}


#bndcnd = {'dir': bndcnd_from_exact(E, ue, 'dir')}

ri, ci, di = vf4.VF4laplace_in(E)

rv, cv, dv = vf4.VF4volume(E,q)

(rb, cb, db), (r_rhs_bnd, d_rhs_bnd) = vf4.VF4laplace_bnd(E, bndcnd)

r_rhs_bulk, d_rhs_bulk = source(E, Pb)

ra = np.concatenate((ri, rb, rv))
ca = np.concatenate((ci, cb, cv))
da = np.concatenate((di, db, dv))
rrhs = np.concatenate((r_rhs_bulk, r_rhs_bnd))
drhs = np.concatenate((d_rhs_bulk, d_rhs_bnd))

if conv_ok:
    
    rci, cci, dci = vf4.VF4conv_in(E,conv,conv_diff_func)
    (rcb, ccb, dcb), (rc_rhs_bnd, dc_rhs_bnd) = vf4.VF4conv_bnd(E, bndcnd,conv,conv_diff_func)
    ra = np.concatenate((ra,rci, rcb))
    ca = np.concatenate((ca,cci, ccb))
    da = np.concatenate((da,dci, dcb))
    rrhs = np.concatenate((rrhs, rc_rhs_bnd))
    drhs = np.concatenate((drhs, dc_rhs_bnd))
    
b = spsp.csc_matrix((drhs, (rrhs, np.zeros(rrhs.shape, dtype='int'))),
                    shape=(E.nvol, 1))

A = spsp.csc_matrix((da, (ra, ca)), shape=(E.nvol, E.nvol), dtype='float')

uapp = spla.spsolve(A, b)
ustar = ue(E.centres)
plt.figure(1)
es.plotdiscrete(E, uapp-ustar)
print('erreur=', max(np.abs(uapp-ustar)))


#plt.figure(2)
#es.plotdiscrete(E, uapp)
#
#plt.figure(3)
#es.plotdiscrete(E, ustar)
