#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec  6 17:16:26 2019

@author: julien 
"""

from pynite_volumes_i2m.mesh import edgestruct as es
from pynite_volumes_i2m.stdvf import geometry as geo
import numpy.linalg as la
import numpy as np
import scipy.sparse as spsp

def VF4numbering(E, bndcnd):
    phiC = np.arange(E.nvol)
    cnum = E.nvol
    phiB = -np.ones(E.nbnd, dtype='int')
    if 'Ventcell' in bndcnd.keys():
        e = bndcnd['Ventcell'][0]
        phiB[e] = np.arange(cnum, cnum+len(e))
        cnum + len(e)

    return phiC, phiB


def _VF4laplace_in(E, D):
    """_VF4laplace_in(E, D)

    computes the matrix discretization of the laplace operator via the VF4
    finite volume scheme. Computes only the discretization of the inner edges.

    parameters :
        E : a VF4Mesh object
        D : an array of the size E.nin
    returns : a triple row, col, val such that the coefficient of the matrix
        is non zero only if it
    """
    K = E.Kin
    L = E.Lin
    T = D*E.mes_i/E.dKL
    row = np.concatenate((K, K, L, L))
    col = np.concatenate((K, L, K, L))
    val = np.concatenate((T, -T, -T, T))
    return row, col, val


def _VF4diff_in(E, nu=1.0):
    """VF4laplace_in(E, nu=1.0)

    computes the matrix discretiation of the laplace operator via the VF4
    finite volume sccheme. Computes only the discretization of the inner edges.

    parameters :
        E : a VF4Mesh object
        nu : an object describing the type of diffusion coefficient.
            At the moment the type of object supported are the following:
                * scalar : constant diffusion
                * (D, 'disc') where D is an array of size E.nvol
                    Diffusion is constant in volume k and equals D[k]
                * (D, 'cont') where D is a function
                   Diffusion is a continuous function acting on arrays of
                   shape (E.nvol, 2)
                * (D, 'edges') where D is an array of size E.nin
    returns : the diffusion at edges
    """
    if np.isscalar(nu):
        D = nu
    else:
        if nu[1] == 'disc':
            edinv = E.dKs_i/E.dKL*1/nu[0][E.Kin]+E.dLs_i/E.dKL*1/nu[0][E.Lin]
            D = 1/edinv
        elif nu[1] == 'cont':
            D = nu[0](E.xs_i)
        elif nu[1] == 'edges':
            D = nu[0]
        else:
            raise ValueError('Unsupported diffusion coefficient data')
    return D


def _VF4diff_bnd(E, nu=1.0):
    """VF4laplace_in(E, nu=1.0)
    
    computes the matrix discretiation of the laplace operataor via the VF4
    finite volume sccheme. Computes only the discretization of the inner edges.

    parameters :
        E : a VF4Mesh object
        nu : an object describing the type of diffusion coefficient.
            At the moment the type of object supported are the following:
                * scalar : constant diffusion
                * (D, 'disc') where D is an array of size E.nvol
                    Diffusion is constant in volume k and equals D[k]
                * (D, 'cont') where D is a function 
                   Diffusion is a continuous function acting on arrays of
                   shape (E.nvol, 2)
                * (D, 'edges') where D is an array of size E.nin
    returns : the diffusion at edges
    """
    if np.isscalar(nu):
        D = nu*np.ones(E.nbnd)
    else:
        if nu[1] == 'disc':
            D = nu[0][E.Kbnd]
        elif nu[1] == 'cont':
            D = nu[0](E.xs_b)
        elif nu[1] == 'edges':
            D = nu[0]
        else:
            raise ValueError('Unsupported diffusion coefficient data')
    return D


def VF4laplace_in(E, nu=1.0):
    return _VF4laplace_in(E, _VF4diff_in(E, nu))


def _VF4laplace_bnd(E, bndcond, D):
    """_VF4laplace_bnd(E, bndcnd, D)

    """
    def prepare(t):
        data = bndcond[t]
        e = data[0]
        if len(data) > 1:
            v = bndcond[t][1]
            hom = False
        else:
            v = None
            hom = True
        return e, hom, v

    row_m = np.empty(0, dtype='int')
    row_r = np.empty(0, dtype='int')
    col = np.empty(0, dtype='int')
    val_m = np.empty(0, dtype='float')
    val_r = np.empty(0, dtype='float')
    if 'dir' in bndcond.keys():
        e, hom, v = prepare('dir')
        row_m = np.concatenate((row_m, E.Kbnd[e]))
        col = np.concatenate((col, E.Kbnd[e]))
        val_m = np.concatenate((val_m, D[e]*E.mes_b[e]/E.dKs_b[e]))
        if not hom:
            row_r = np.concatenate((row_r, E.Kbnd[e]))
            val_r = np.concatenate((val_r, D[e]*E.mes_b[e]/E.dKs_b[e]*v))

    if 'neu' in bndcond.keys():
        e, hom, v = prepare('neu')
        if not hom : 
            row_r = np.concatenate((row_r, E.Kbnd[e]))
            val_r = np.concatenate((val_r, D[e]*v))

    if 'flux' in bndcond.keys():
        e, hom, v = prepare('flux')
        if not hom:
            row_r = np.concatenate((row_r, E.Kbnd[e]))
            val_r = np.concatenate((val_r, v))
    return (row_m, col, val_m), (row_r, val_r)


def VF4laplace_bnd(E, bndcond, nu=1.0):
    return _VF4laplace_bnd(E, bndcond, _VF4diff_bnd(E, nu))



def VF4volume(E, q=1.0):
    """VF4volume(E,q)

    computes the matrix discretization of the volume operator via the VF4
    finite volume scheme.

    parameters : E a VF4Mesh object, q a constant or a function
    returns : a triple row, col, val such that the coefficient of the matrix
    is non zero only if it
    """
    if not E.isadmissible():
        raise TypeError('E does not have the right structure for this scheme')
    if callable(q):
        D = q(E.centres)
    else:
        D = q
   
    row = np.arange(E.nvol)
    col = np.arange(E.nvol)
    val = D * E.vol
   
    return row, col, val

def VF4conv_in(E, conv,conv_diff_func):
    """VF4conv_in(E, conv,conv_meth)

    computes the matrix discretization of the laplace operator via the VF4
    finite volume scheme. Computes only the discretization of the inner edges.

    parameters :
        E : a VF4Mesh object
        CONV : a function
    returns : a triple row, col, val such that the coefficient of the matrix
        is non zero only if it
    """
    K = E.Kin
    L = E.Lin
    T = geo.multscalar(conv(E.xs_i)[:,:,0],E.nKL_i)
    row = np.concatenate((K, K, L, L))
    col = np.concatenate((K, L, K, L))
    val = np.concatenate((0.5*T, 0.5*T, -0.5*T, -0.5*T))
    
    v = geo.multscalar(conv(E.xs_i)[:,:,0],E.nKL_i)*E.dKL/E.mes_i
    D = conv_diff_func(v)
    
    row_diff,col_diff,val_diff=_VF4laplace_in(E,D)
    
    row = np.concatenate((row,row_diff))
    col = np.concatenate((col,col_diff))
    val = np.concatenate((val,val_diff))
    return row, col, val

def VF4conv_bnd(E, bndcond, conv,conv_diff_func):
    """_VF4conv_bnd(E, bndcnd, conv,conv_meth)

    """
    def prepare(t):
        data = bndcond[t]
        e = data[0]
        if len(data) > 1:
            v = bndcond[t][1]
            hom = False
        else:
            v = None
            hom = True
        return e, hom, v

    row = np.empty(0, dtype='int')
    row_r = np.empty(0, dtype='int')
    col = np.empty(0, dtype='int')
    val = np.empty(0, dtype='float')
    val_r = np.empty(0, dtype='float')
    
    # center scheme contribution
    if 'dir' in bndcond.keys():
        e, hom, v = prepare('dir')
        bconv = geo.multscalar(conv(E.xs_b)[:,:,0],E.nKs_b)
        vc = bconv[e]
        row = np.concatenate((row, E.Kbnd[e]))
        col = np.concatenate((col, E.Kbnd[e]))
        val = np.concatenate((val, 0.5*vc))
       
        if not hom:
            row_r = np.concatenate((row_r, E.Kbnd[e]))
            val_r = np.concatenate((val_r, -0.5*vc*v))
            
        # conv-diff part
        D = conv_diff_func(vc)
        DD = np.zeros(E.nbnd)
        DD[e] = D
        (row_diff_conv,col_diff_conv,val_diff_conv),(row_r_diff_conv,val_r_diff_conv)=_VF4laplace_bnd(E,bndcond,DD)
        row = np.concatenate((row, row_diff_conv))
        col = np.concatenate((col, col_diff_conv))
        val = np.concatenate((val, val_diff_conv))
        row_r = np.concatenate((row_r, row_r_diff_conv))
        val_r = np.concatenate((val_r, val_r_diff_conv))
        
    if 'neu' in bndcond.keys():
        e, hom, v = prepare('neu')
        bconv = geo.multscalar(conv(E.xs_b)[:,:,0],E.nKs_b)
        vc = bconv[e] 
        row = np.concatenate((row, E.Kbnd[e]))
        col = np.concatenate((col, E.Kbnd[e]))
        val = np.concatenate((val, vc))
        
       
        if not hom:
            row_r = np.concatenate((row_r, E.Kbnd[e]))
            val_r = np.concatenate((val_r, 0.5*vc*v*E.dKs_b[e]/E.mes_b[e]))
       
        # conv-diff part
        
            D = conv_diff_func(vc*E.dKs_b[e]/E.mes_b[e])
            row_r = np.concatenate((row_r, E.Kbnd[e]))
            val_r = np.concatenate((val_r, -D*v))         
               
    
    
    return (row, col, val), (row_r, val_r)


def VF4transport_iter(E,dt,bndcond,u,rho,method,rk):
    row = np.empty(0, dtype='int')
    col = np.empty(0, dtype='int')
    val = np.empty(0, dtype='float')
    col0 = np.zeros(E.nin, dtype='int') 
    row = np.concatenate((row, np.arange(E.nvol)))
    col = np.concatenate((col, np.zeros(E.nvol, dtype='int')))
    val = np.concatenate((val, rho))

    
    #upwind scheme
    if method=='upwind':
        # Inner edges
        T = dt * geo.multscalar(u,E.nKL_i)
        valp = 0.5*(T+np.abs(T)) * rho[E.Kin]/E.vol[E.Kin]
        valm = 0.5*(-T+np.abs(T)) * rho[E.Lin]/E.vol[E.Lin]
        
        row = np.concatenate((row, K, K, L, L))
        col = np.concatenate((col, col0, col0, col0, col0))
        val = np.concatenate((val, -valp, -valm, valp, valm))
        # boundary edges a completer
        
        
    # weno scheme a completer      
    return spsp.csc_matrix((val,(row, col)),shape=(E.nvol, 1)).toarray().reshape(E.nvol,)