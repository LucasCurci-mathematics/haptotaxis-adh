#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 6 17:16:26 2019

@author: julien
"""

from pynite_volumes_i2m.mesh import edgestruct as es
import numpy as np
import numpy.linalg as la
import matplotlib.pyplot as plt
import matplotlib.collections as coll
from pynite_volumes_i2m.stdvf import geometry as geo
import warnings as wng

conc = np.concatenate
gms = geo.multscalar
gmmv = geo.multmatvect


def DDFVnumbering(E, bndcnd):
    """
    DDFVnumbering(E, bndcnd)

    Parameters
    ----------
    E : DDFVStruct object
    bndcnd : dictionnary describing the boundary conditions

    Returns
    -------
    phiC, phiS, phiB
    where

    phiC[k] is the number in the unknowns vector for primal volumes
    centers (actually phiC[k]=k for k between 0 and E.nvol-1)

    phiV[v] is -i-1 if E.vert[v] is not an unknown due to a strong Dirichlet
    boundary condition and i is the position of v in bndcnd['dirstr'][0]
    and a unique number between E.nvol and E.nvol+(E.nvert-nb of strong
    Dirichlet constraints) otherwise

    phiB[s] is -1 if E.nbnd[s] is not an unknown due to a Robin or Wentzell
    boundary condition at this edge and unique number between phiV[-1]+1 and
    phiV[-1]+nb of Robin or Ventzell boundary conditions otherwise
    """
    phiC = np.arange(E.nvol)
    cnum = E.nvol
    if 'dirstr' in bndcnd.keys():
        V = bndcnd['dirstr'][1]
        phiV = -np.ones(E.nvert, dtype='int')
        for i in range(len(V[0])):
            phiV[V[0][i]] = -i-1
        for s in range(E.nvert):
            if s not in V[0]:
                phiV[s] = cnum
                cnum += 1
    else:
        phiV = np.arange(E.nvol, E.nvol+E.nvert)
        cnum += E.nvert
    phiC_bnd = -np.ones(E.nbnd, dtype='int')
    if 'robin' in bndcnd.keys():
        e = bndcnd['robin'][0]
        phiC_bnd[e[0]] = np.arange(cnum, cnum+len(e[0]))
        cnum += len(e[0])   
    if 'Ventcell' in bndcnd.keys():
        e = bndcnd['Ventcell'][0]
        phiC_bnd[e[0]] = np.arange(cnum, cnum+len(e[0]))
        cnum += len(e[0])
    phiV_bnd = -np.ones(E.nvert)
    if 'Ventcell' in bndcnd.keys():
        V = bndcnd['Ventcell'][1]
        for s in range(E.nvert):
            if s in V[0]:
                phiV_bnd[s] = cnum
                cnum += 1
    return phiC, phiV, phiC_bnd, phiV_bnd


# def DDFVvolume_old(E, D_bnd, q, q_choice):
#     """DDFVvolume(E, D_bnd, q)

#     computes the matrix discretization of the volume operator via the VF4
#     finite volume scheme.

#     parameters : E a VF4Mesh object, q a constant or a function
#     returns : a triple row, col, val such that the coefficient of the matrix
#         is non zero only if it
#     """
#     if not E.isadmissible():
#         raise TypeError('E does not have the right structure for this scheme')
#     if callable(q):
#         try:
#             D = q(E.centres, q_choice)
#         except Exception as e:
#             print('Could not apply q to the centers.')
#             raise e
#     else:
#         D = q

#     # numbering
#     phiC, phiV, phiC_bnd, phiV_bnd = D_bnd

#     row = phiC.tolist()
#     col = phiC.tolist()
#     val = D*E.volp
#     if not E.isadmissible():
#         raise TypeError('E does not have the right structure for this scheme')
#     if callable(q):
#         try:
#             D = q(E.vert, q_choice)
#         except Exception as e:
#             print('Could not apply q to the centers.')
#             raise e
#     else:
#         D = q
#     # filter the real vertices unknowns
#     indvert = np.where(phiV > -1)
#     row1 = phiV[indvert].tolist()

#     row = conc((row, row1))
#     col = conc((col, row1))
#     val = conc((val, D[indvert]*E.vold[indvert]))

#     return row, col, val


def DDFVvolume(E, D_bnd, q):
    """DDFVvolume(E, D_bnd, q)

    computes the matrix discretization of the volume operator via the VF4
    finite volume scheme.

    parameters : E a VF4Mesh object, q a constant or a function
    returns : a triple row, col, val such that the coefficient of the matrix
        is non zero only if it
    """
    if not E.isadmissible():
        raise TypeError('E does not have the right structure for this scheme')
    if callable(q):
        try:
            D = q(E.centres)
        except Exception as e:
            print('Could not apply q to the centers.')
            raise e
    else:
        D = q

    # numbering
    phiC, phiV, phiC_bnd, phiV_bnd = D_bnd

    row = phiC.tolist()
    col = phiC.tolist()
    val = D*E.volp
    if not E.isadmissible():
        raise TypeError('E does not have the right structure for this scheme')
    if callable(q):
        try:
            D = q(E.vert)
        except Exception as e:
            print('Could not apply q to the centers.')
            raise e
    else:
        D = q
        
    # filter the real vertices unknowns
    indvert = np.where(phiV > -1)
    row1 = phiV[indvert].tolist()

    row = conc((row, row1))
    col = conc((col, row1))
    val = conc((val, D[indvert]*E.vold[indvert]))

    return row, col, val


def DDFVlaplace(E, M_bnd, D_bnd):
    """DDFVlaplace(E, nu)

    computes the matrix discretization of the laplace operator via the DDFV
    finite volume scheme.

    parameters : E a DDFVMesh object,
    returns : a triple row, col, val such that the coefficient of the matrix
        is non zero only if it
    """
    if not E.isadmissible():
        raise TypeError('E does not have the right structure for this scheme')

    # initialization
    row = np.empty(0, dtype='int')
    col = np.empty(0, dtype='int')
    val = np.empty(0, dtype='float')
    row_rhs = np.empty(0, dtype='int')
    val_rhs = np.empty(0, dtype='float')
    # numbering
    phiC, phiV, phiC_bnd, phiV_bnd = D_bnd
    # _____________________________________
    # Inner edges
    # _____________________________________
    # indS0S1 list of inner edges such that S0, S1 both are unknowns
    indS0S1_i = np.where((phiV[E.inner[0]] > -1)*(phiV[E.inner[1]] > -1))
    # indS0 list of inner edges such that S0 are unknowns but not S1
    indS0_i = np.where((phiV[E.inner[0]] > -1)*(phiV[E.inner[1]] <= -1))
    # indS1 list of inner edges such that S1 are unknowns but not S0
    indS1_i = np.where((phiV[E.inner[0]] <= -1)*(phiV[E.inner[1]] > -1))
    # ind list of inner edges such that neither S0 nor S1 are unknowns
    ind_i = np.where((phiV[E.inner[0]] <= -1)*(phiV[E.inner[1]] <= -1))
    # ----------------------------------------
    # S0 et S1 unknowns
    if len(indS0S1_i[0]) > 0:
        K = phiC[E.Kin[indS0S1_i]].tolist()
        L = phiC[E.Lin[indS0S1_i]].tolist()
        S0 = phiV[E.inner[0][indS0S1_i]].tolist()
        S1 = phiV[E.inner[1][indS0S1_i]].tolist()
        TKLKL = gms(E.NKL_i[indS0S1_i],
                    E.NKL_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        TKL01 = gms(E.NKL_i[indS0S1_i],
                    E.N01_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        T0101 = gms(E.N01_i[indS0S1_i],
                    E.N01_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        # Equation for K
        row = conc((row, K, K, K, K))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKLKL, -TKLKL, TKL01, -TKL01))
        # Equation for L
        row = conc((row, L, L, L, L))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKLKL, TKLKL, -TKL01, TKL01))
        # Equation for S0
        row = conc((row, S0, S0, S0, S0))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKL01, -TKL01, T0101, -T0101))
        # Equation for S1
        row = conc((row, S1, S1, S1, S1))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKL01, TKL01, -T0101, T0101))
    # ---------------------------------------------
    # S0 unknowns
    if len(indS0_i[0]) > 0:
        K = phiC[E.Kin[indS0_i]].tolist()
        L = phiC[E.Lin[indS0_i]].tolist()
        S0 = phiV[E.inner[0][indS0_i]].tolist()
        S1 = E.inner[1][indS0_i]

        TKLKL = gms(E.NKL_i[indS0_i],
                    E.NKL_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        TKL01 = gms(E.NKL_i[indS0_i],
                    E.N01_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        T0101 = gms(E.N01_i[indS0_i],
                    E.N01_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        # Equation for K
        row = conc((row, K, K, K))
        col = conc((col, K, L, S0))
        val = conc((val, TKLKL, -TKLKL, TKL01))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S1]*TKL01
            row_rhs = conc((row_rhs, K))
            val_rhs = conc((val_rhs, v))
        # Equation for L
        row = conc((row, L, L, L))
        col = conc((col, K, L, S0))
        val = conc((val, -TKLKL, TKLKL, -TKL01))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S1]*TKL01
            row_rhs = conc((row_rhs, L))
            val_rhs = conc((val_rhs, -v))
        # Equation for S0
        row = conc((row, S0, S0, S0))
        col = conc((col, K, L, S0))
        val = conc((val, TKL01, -TKL01, T0101))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S1]*T0101
            row_rhs = conc((row_rhs, S0))
            val_rhs = conc((val_rhs, v))
    # -----------------------------------------------
    # S1 unknowns
    if len(indS1_i[0]) > 0:
        K = phiC[E.Kin[indS1_i]].tolist()
        L = phiC[E.Lin[indS1_i]].tolist()
        S0 = E.inner[0][indS1_i]
        S1 = phiV[E.inner[1][indS1_i]].tolist()

        TKLKL = gms(E.NKL_i[indS1_i],
                    E.NKL_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        TKL01 = gms(E.NKL_i[indS1_i],
                    E.N01_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        T0101 = gms(E.N01_i[indS1_i],
                    E.N01_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        # Equation for K
        row = conc((row, K, K, K))
        col = conc((col, K, L, S1))
        val = conc((val, TKLKL, -TKLKL, -TKL01))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S0]*TKL01
            row_rhs = conc((row_rhs, K))
            val_rhs = conc((val_rhs, -v))
        # Equation for L
        row = conc((row, L, L, L))
        col = conc((col, K, L, S1))
        val = conc((val, -TKLKL, TKLKL, TKL01))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S0]*TKL01
            row_rhs = conc((row_rhs, L))
            val_rhs = conc((val_rhs, v))
        # Equation for S1
        row = conc((row, S1, S1, S1))
        col = conc((col, K, L, S1))
        val = conc((val, -TKL01, TKL01, T0101))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S0]*T0101
            row_rhs = conc((row_rhs, S1))
            val_rhs = conc((val_rhs, v))
    # neither S0 nor S1 are unknowns
    if len(ind_i[0]) > 0:
        K = phiC[E.Kin[ind_i]].tolist()
        L = phiC[E.Lin[ind_i]].tolist()
        S0 = E.inner[0][ind_i]
        S1 = E.inner[1][ind_i]

        TKLKL = gms(E.NKL_i[ind_i],
                    E.NKL_i[ind_i])/2.0/E.mesD_i[ind_i]
        TKL01 = gms(E.NKL_i[ind_i],
                    E.N01_i[ind_i])/2.0/E.mesD_i[ind_i]
        T0101 = gms(E.N01_i[ind_i],
                    E.N01_i[ind_i])/2.0/E.mesD_i[ind_i]
        # Equation for K
        row = conc((row, K, K))
        col = conc((col, K, L))
        val = conc((val, TKLKL, -TKLKL))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S0]*TKL01
            row_rhs = conc((row_rhs, K))
            val_rhs = conc((val_rhs, -v))
            v = M_bnd['dirstr'][1][1][S1]*TKL01
            row_rhs = conc((row_rhs, K))
            val_rhs = conc((val_rhs, v))
        # Equation for L
        row = conc((row, L, L))
        col = conc((col, K, L))
        val = conc((val, -TKLKL, TKLKL))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S0]*TKL01
            row_rhs = conc((row_rhs, L))
            val_rhs = conc((val_rhs, v))
            v = M_bnd['dirstr'][1][1][S1]*TKL01
            row_rhs = conc((row_rhs, L))
            val_rhs = conc((val_rhs, -v))

    # ___________________________________________________________
    # Boundary edges
    # ___________________________________________________________
    # indS0S1_ list of boundary edges such that S0, S1 both are unknowns
    # indS0_ list of boundary edges such that S0 are unknowns but not S1
    # indS1_ list of boundary edges such that S1 are unknowns but not S0
    # ind_ list of boundary edges such that neither S0 nor S1 are unknown
    # can only append in dirstr

    if 'dirstr' in M_bnd.keys():
        indS0S1_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])
        ind_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] <= -1)])

    if 'dirwk' in M_bnd.keys():
        indS0S1_dirwk = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirwk'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_dirwk = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirwk'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_dirwk = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirwk'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

    if 'neu' in M_bnd.keys():
        indS0S1_neu = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['neu'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_neu = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['neu'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_neu = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['neu'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

    if 'robin' in M_bnd.keys():
        indS0S1_robin = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['robin'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_robin = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['robin'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_robin = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['robin'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

    if 'Ventcell' in M_bnd.keys():
        indS0S1_ventcell = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['Ventcell'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_ventcell = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['Ventcell'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_ventcell = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['Ventcell'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

        ninterface = M_bnd['Ventcell'][2][2]

    # ----------------------------------------------
    # -------------Weak Dirichlet edges ------------
    # ----------------------------------------------
    if 'dirwk' in M_bnd.keys():
        # S0 and S1 are unknowns dirwk edge
        if len(indS0S1_dirwk) > 0:
            K = phiC[E.Kbnd[indS0S1_dirwk]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_dirwk]].tolist()
            S1 = phiV[E.bnd[1][indS0S1_dirwk]].tolist()
            L = indS0S1_dirwk.tolist()
            if len(M_bnd['dirwk'][0]) > 1:
                uL = M_bnd['dirwk'][0][1][L]

            TKs01 = gms(E.NKs_b[indS0S1_dirwk],
                        E.N01_b[indS0S1_dirwk])/2.0/E.mesD_b[indS0S1_dirwk]
            T0101 = gms(E.N01_b[indS0S1_dirwk],
                        E.N01_b[indS0S1_dirwk])/2.0/E.mesD_b[indS0S1_dirwk]
            TKsKs = gms(E.NKs_b[indS0S1_dirwk],
                        E.NKs_b[indS0S1_dirwk])/2.0/E.mesD_b[indS0S1_dirwk]
            # contribution for the primal cell K
            row = conc((row, K, K, K))
            col = conc((col, K, S0, S1))
            val = conc((val, TKsKs, TKs01, -TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0, dual edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, S0, S1))
            val = conc((val, TKs01, T0101, -T0101))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0, primal boundary edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, S0, S1))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))

            # contribution for the dual cell S1, dual edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, S0, S1))
            val = conc((val, -TKs01, -T0101, T0101))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            # contribution for the dual cell S1, primal boundary edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, S0, S1))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))

        # S0 is an unknown but not S1 - dirwk edges
        if len(indS0_dirwk) > 0:
            K = phiC[E.Kbnd[indS0_dirwk]].tolist()
            S0 = phiV[E.bnd[0][indS0_dirwk]].tolist()
            S1 = E.bnd[1][indS0_dirwk].tolist()
            L = indS0_dirwk.tolist()
            if len(M_bnd['dirwk'][0]) > 1:
                uL = M_bnd['dirwk'][0][1][L]
            if len(M_bnd['dirstr'][1]) > 1:
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(E.NKs_b[indS0_dirwk],
                        E.N01_b[indS0_dirwk])/2.0/E.mesD_b[indS0_dirwk]
            T0101 = gms(E.N01_b[indS0_dirwk],
                        E.N01_b[indS0_dirwk])/2.0/E.mesD_b[indS0_dirwk]
            TKsKs = gms(E.NKs_b[indS0_dirwk],
                        E.NKs_b[indS0_dirwk])/2.0/E.mesD_b[indS0_dirwk]
            # contribution for the primal cell K
            row = conc((row, K, K))
            col = conc((col, K, S0))
            val = conc((val, TKsKs, TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0, dual edges
            row = conc((row, S0, S0))
            col = conc((col, K, S0))
            val = conc((val, TKs01, T0101))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*T0101
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0, primal boundary edges
            row = conc((row, S0, S0))
            col = conc((col, K, S0))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
        # contribution for the dual cell S1, dual edges
        # contribution for the dual cell S1, primal boundary edges
        # S1 in unknowns but not S0 - dirwk edges
        if len(indS1_dirwk) > 0:
            K = phiC[E.Kbnd[indS1_dirwk]].tolist()
            S0 = E.bnd[0][indS1_dirwk].tolist()
            S1 = phiV[E.bnd[1][indS1_dirwk]].tolist()
            L = indS1_dirwk.tolist()
            if len(M_bnd['dirwk'][0]) > 1:
                uL = M_bnd['dirwk'][0][1][L]
            if len(M_bnd['dirstr'][1]) > 1:
                uS0 = M_bnd['dirstr'][1][1][S0]

            TKs01 = gms(E.NKs_b[indS1_dirwk],
                        E.N01_b[indS1_dirwk])/2.0/E.mesD_b[indS1_dirwk]
            T0101 = gms(E.N01_b[indS1_dirwk],
                        E.N01_b[indS1_dirwk])/2.0/E.mesD_b[indS1_dirwk]
            TKsKs = gms(E.NKs_b[indS1_dirwk],
                        E.NKs_b[indS1_dirwk])/2.0/E.mesD_b[indS1_dirwk]
            # contribution for the primal cell K
            row = conc((row, K, K))
            col = conc((col, K, S1))
            val = conc((val, TKsKs, -TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, -v))
            # contribution for the dual cell S0, dual edges

            # contribution for the dual cell S0, primal boundary edges

            # contribution for the dual cell S1, dual edges
            row = conc((row, S1, S1))
            col = conc((col, K, S1))
            val = conc((val, -TKs01, T0101))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*T0101
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S1, primal boundary edges
            row = conc((row, S1, S1))
            col = conc((col, K, S1))
            val = conc((val, 0.5*TKsKs, -0.5*TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -0.5*v))
    # --------------------------------------------------------
    # -------------Strong Dirichlet edges --------------------
    # --------------------------------------------------------
    if 'dirstr' in M_bnd.keys():
        # S0 and S1 are unknowns dirstr edge
        if len(indS0S1_dirstr) > 0:
            K = phiC[E.Kbnd[indS0S1_dirstr]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_dirstr]].tolist()
            S1 = phiV[E.bnd[1][indS0S1_dirstr]].tolist()
            L = indS0S1_dirstr.tolist()
            if len(M_bnd['dirstr'][0]) > 1:
                uL = M_bnd['dirstr'][0][1][L]

            TKs01 = gms(E.NKs_b[indS0S1_dirstr],
                        E.N01_b[indS0S1_dirstr])/2.0/E.mesD_b[indS0S1_dirstr]
            T0101 = gms(E.N01_b[indS0S1_dirstr],
                        E.N01_b[indS0S1_dirstr])/2.0/E.mesD_b[indS0S1_dirstr]
            TKsKs = gms(E.NKs_b[indS0S1_dirstr],
                        E.NKs_b[indS0S1_dirstr])/2.0/E.mesD_b[indS0S1_dirstr]
            # contribution for the primal cell
            row = conc((row, K, K, K))
            col = conc((col, K, S0, S1))
            val = conc((val, TKsKs, TKs01, -TKs01))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, S0, S1))
            val = conc((val, TKs01, T0101, -T0101))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0 , primal boundary edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, S0, S1))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, S0, S1))
            val = conc((val, -TKs01, -T0101, T0101))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            # contribution for the dual cell S1, primal boundary edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, S0, S1))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))
        # S0 unknowns but not S1 dirstr edge

        if len(indS0_dirstr) > 0:
            K = phiC[E.Kbnd[indS0_dirstr]].tolist()
            S0 = phiV[E.bnd[0][indS0_dirstr]].tolist()
            S1 = E.bnd[1][indS0_dirstr].tolist()
            L = indS0_dirstr.tolist()
            if len(M_bnd['dirstr'][0]) > 1:
                uL = M_bnd['dirstr'][0][1][L]
            if len(M_bnd['dirstr'][1]) > 1:
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(E.NKs_b[indS0_dirstr],
                        E.N01_b[indS0_dirstr])/2.0/E.mesD_b[indS0_dirstr]
            T0101 = gms(E.N01_b[indS0_dirstr],
                        E.N01_b[indS0_dirstr])/2.0/E.mesD_b[indS0_dirstr]
            TKsKs = gms(E.NKs_b[indS0_dirstr],
                        E.NKs_b[indS0_dirstr])/2.0/E.mesD_b[indS0_dirstr]
            # contribution for the primal cell
            row = conc((row, K, K))
            col = conc((col, K, S0))
            val = conc((val, TKsKs, TKs01))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0))
            col = conc((col, K, S0))
            val = conc((val, TKs01, T0101))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*T0101
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0 , primal boundary edges
            row = conc((row, S0, S0))
            col = conc((col, K, S0))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            # contribution for the dual cell S1 , dual edges

            # contribution for the dual cell S1, primal boundary edges

        # S1 unknowns but not S0 - dirstr edge
        if len(indS1_dirstr) > 0:
            K = phiC[E.Kbnd[indS1_dirstr]].tolist()
            S0 = E.bnd[0][indS1_dirstr].tolist()
            S1 = phiV[E.bnd[1][indS1_dirstr]].tolist()
            L = indS1_dirstr.tolist()
            if len(M_bnd['dirstr'][0]) > 1:
                uL = M_bnd['dirstr'][0][1][L]
            if len(M_bnd['dirstr'][1]) > 1:
                uS0 = M_bnd['dirstr'][1][1][S0]

            TKs01 = gms(E.NKs_b[indS1_dirstr],
                        E.N01_b[indS1_dirstr])/2.0/E.mesD_b[indS1_dirstr]
            T0101 = gms(E.N01_b[indS1_dirstr],
                        E.N01_b[indS1_dirstr])/2.0/E.mesD_b[indS1_dirstr]
            TKsKs = gms(E.NKs_b[indS1_dirstr],
                        E.NKs_b[indS1_dirstr])/2.0/E.mesD_b[indS1_dirstr]
            # contribution for the primal cell
            row = conc((row, K, K))
            col = conc((col, K, S1))
            val = conc((val, TKsKs, -TKs01))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, -v))
            # contribution for the dual cell S0 , dual edges

            # contribution for the dual cell S0 , primal boundary edges

            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1))
            col = conc((col, K, S1))
            val = conc((val, -TKs01, T0101))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*T0101
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S1, primal boundary edges
            row = conc((row, S1, S1))
            col = conc((col, K, S1))
            val = conc((val, 0.5*TKsKs, -0.5*TKs01))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -0.5*v))
        # neither S0 or S1 are unknowns dirstr edge
        if len(ind_dirstr) > 0:
            K = phiC[E.Kbnd[ind_dirstr]].tolist()
            S0 = E.bnd[0][ind_dirstr].tolist()
            S1 = E.bnd[1][ind_dirstr].tolist()
            L = ind_dirstr.tolist()
            if len(M_bnd['dirstr'][0]) > 1:
                uL = M_bnd['dirstr'][0][1][L]
            if len(M_bnd['dirstr'][1]) > 1:
                uS0 = M_bnd['dirstr'][1][1][S0]
            if len(M_bnd['dirstr'][1]) > 1:
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(E.NKs_b[ind_dirstr],
                        E.N01_b[ind_dirstr])/2.0/E.mesD_b[ind_dirstr]
            T0101 = gms(E.N01_b[ind_dirstr],
                        E.N01_b[ind_dirstr])/2.0/E.mesD_b[ind_dirstr]
            TKsKs = gms(E.NKs_b[ind_dirstr],
                        E.NKs_b[ind_dirstr])/2.0/E.mesD_b[ind_dirstr]
            # contribution for the primal cell
            row = conc((row, K))
            col = conc((col, K))
            val = conc((val, TKsKs))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v0 = uS0*TKs01
                v1 = uS1*TKs01
                row_rhs = conc((row_rhs, K, K))
                val_rhs = conc((val_rhs, -v0, v1))
            # contribution for the dual cell S0 , dual edges

            # contribution for the dual cell S0 , primal boundary edges

            # contribution for the dual cell S1 , dual edges

            # contribution for the dual cell S1, primal boundary edges

# --------------------------------------------------------------
# -------------------------Neumann edges -----------------------
# --------------------------------------------------------------
    if 'neu' in M_bnd.keys():
        # S0 and S1 are unknowns neu edge
        if len(indS0S1_neu) > 0:
            K = phiC[E.Kbnd[indS0S1_neu]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_neu]].tolist()
            S1 = phiV[E. bnd[1][indS0S1_neu]].tolist()
            L = indS0S1_neu.tolist()
            if len(M_bnd['neu'][0]) > 1:
                gL = M_bnd['neu'][0][1][L]

            TKs01 = gms(E.NKs_b[indS0S1_neu],
                        E.N01_b[indS0S1_neu])/2.0/E.mesD_b[indS0S1_neu]
            T0101 = gms(E.N01_b[indS0S1_neu],
                        E.N01_b[indS0S1_neu])/2.0/E.mesD_b[indS0S1_neu]
            TKsKs = gms(E.NKs_b[indS0S1_neu],
                        E.NKs_b[indS0S1_neu])/2.0/E.mesD_b[indS0S1_neu]
            # contribution for the primal cell

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            v = T0101-TKs01**2/TKsKs
            row = conc((row, S0, S0))
            col = conc((col, S0, S1))
            val = conc((val, v, -v))
            if len(M_bnd['neu'][0]) > 1:
                v = gL*TKs01/TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0 , primal boundary edges

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            # contribution for the dual cell S1 , dual edges
            v = T0101-TKs01**2/TKsKs
            row = conc((row, S1, S1))
            col = conc((col, S0, S1))
            val = conc((val, -v, v))
            if len(M_bnd['neu'][0]) > 1:
                v = gL*TKs01/TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            # contribution for the dual cell S1, primal boundary edges
            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))
    # S0 unknowns but not neu edge
        if len(indS0_neu) > 0:
            K = phiC[E.Kbnd[indS0_neu]].tolist()
            S0 = phiV[E.bnd[0][indS0_neu]].tolist()
            S1 = E. bnd[1][indS0_neu].tolist()
            L = indS0_neu.tolist()
            if len(M_bnd['neu'][0]) > 1:
                gL = M_bnd['neu'][0][1][L]
            if len(M_bnd['dirstr'][1]) > 1:
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(E.NKs_b[indS0_neu],
                        E.N01_b[indS0_neu])/2.0/E.mesD_b[indS0_neu]
            T0101 = gms(E.N01_b[indS0_neu],
                        E.N01_b[indS0_neu])/2.0/E.mesD_b[indS0_neu]
            TKsKs = gms(E.NKs_b[indS0_neu],
                        E.NKs_b[indS0_neu])/2.0/E.mesD_b[indS0_neu]
            # contribution for the primal cell

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            v = T0101-TKs01**2/TKsKs
            row = conc((row, S0))
            col = conc((col, S0))
            val = conc((val, v))
            if len(M_bnd['neu'][0]) > 1:
                v = gL*TKs01/TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*(T0101-TKs01**2/TKsKs)
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0 , primal boundary edges

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            # contribution for the dual cell S1 , dual edges

            # contribution for the dual cell S1, primal boundary edges

    # S1 are unknowns but not S0 neu edge
        if len(indS1_neu) > 0:
            K = phiC[E.Kbnd[indS1_neu]].tolist()
            S0 = E.bnd[0][indS1_neu].tolist()
            S1 = phiV[E. bnd[1][indS1_neu]].tolist()
            L = indS1_neu.tolist()
            if len(M_bnd['neu'][0]) > 1:
                gL = M_bnd['neu'][0][1][L]
            if len(M_bnd['dirstr'][1]) > 1:
                uS0 = M_bnd['dirstr'][1][1][S0]

            TKs01 = gms(E.NKs_b[indS1_neu],
                        E.N01_b[indS1_neu])/2.0/E.mesD_b[indS1_neu]
            T0101 = gms(E.N01_b[indS1_neu],
                        E.N01_b[indS1_neu])/2.0/E.mesD_b[indS1_neu]
            TKsKs = gms(E.NKs_b[indS1_neu],
                        E.NKs_b[indS1_neu])/2.0/E.mesD_b[indS1_neu]
            # contribution for the primal cell

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges

            # contribution for the dual cell S0 , primal boundary edges

            # contribution for the dual cell S1 , dual edges
            v = T0101-TKs01**2/TKsKs
            row = conc((row, S1))
            col = conc((col, S1))
            val = conc((val, v))
            if len(M_bnd['neu'][0]) > 1:
                v = gL*TKs01/TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*(T0101-TKs01**2/TKsKs)
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S1, primal boundary edges

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))

# -------------------------------------------------------------
# -------------------------Robin edges ------------------------
# -------------------------------------------------------------
    if 'robin' in M_bnd.keys():
        p = M_bnd['robin'][2][0]
    # S0 and S1 are unknowns robin edge
        if len(indS0S1_robin) > 0:
            K = phiC[E.Kbnd[indS0S1_robin]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_robin]].tolist()
            S1 = phiV[E. bnd[1][indS0S1_robin]].tolist()
            L = phiC_bnd[indS0S1_robin].tolist()
            if len(M_bnd['robin'][0]) > 1:
                gL = M_bnd['robin'][0][1][indS0S1_robin]

            TKs01 = gms(E.NKs_b[indS0S1_robin],
                        E.N01_b[indS0S1_robin])/2.0/E.mesD_b[indS0S1_robin]
            T0101 = gms(E.N01_b[indS0S1_robin],
                        E.N01_b[indS0S1_robin])/2.0/E.mesD_b[indS0S1_robin]
            TKsKs = gms(E.NKs_b[indS0S1_robin],
                        E.NKs_b[indS0S1_robin])/2.0/E.mesD_b[indS0S1_robin]
            # contribution for the primal cell K
            row = conc((row, K, K, K, K))
            col = conc((col, K, L, S0, S1))
            val = conc((val, TKsKs, -TKsKs, TKs01, -TKs01))

            # contribution for the primal cell L - gradu.N+pu=g
            row = conc((row, L, L, L, L, L))
            col = conc((col, K, L, L, S0, S1))
            val = conc((val, -TKsKs, TKsKs, p*E.mes_b[indS0S1_robin],
                        -TKs01, TKs01))

            if len(M_bnd['robin'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0, S0, S0))
            col = conc((col, K, L, S0, S1))
            val = conc((val, TKs01, -TKs01, T0101, -T0101))

            # contribution for the dual cell S0 , primal boundary edges
            row = conc((row, S0, S0, S0, S0))
            col = conc((col, K, L, S0, S1))
            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))

            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1, S1, S1))
            col = conc((col, K, L, S0, S1))
            val = conc((val, -TKs01, TKs01, -T0101, T0101))

            # contribution for the dual cell S1 , primal boundary edges
            row = conc((row, S1, S1, S1, S1))
            col = conc((col, K, L, S0, S1))
            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))

        # S0 unknowns but not robin edge
        if len(indS0_robin) > 0:
            K = phiC[E.Kbnd[indS0_robin]].tolist()
            S0 = phiV[E.bnd[0][indS0_robin]].tolist()
            S1 = E. bnd[1][indS0_robin].tolist()
            L = phiC_bnd[indS0_robin].tolist()
            if len(M_bnd['robin'][0]) > 1:
                gL = M_bnd['robin'][0][1][indS0_robin]
            if len(M_bnd['dirstr'][1]) > 1:
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(E.NKs_b[indS0_robin],
                        E.N01_b[indS0_robin])/2.0/E.mesD_b[indS0_robin]
            T0101 = gms(E.N01_b[indS0_robin],
                        E.N01_b[indS0_robin])/2.0/E.mesD_b[indS0_robin]
            TKsKs = gms(E.NKs_b[indS0_robin],
                        E.NKs_b[indS0_robin])/2.0/E.mesD_b[indS0_robin]
            # contribution for the primal cell K
            row = conc((row, K, K, K))
            col = conc((col, K, L, S0))
            val = conc((val, TKsKs, -TKsKs, TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the primal cell L - gradu.N+pu=g
            row = conc((row, L, L, L, L))
            col = conc((col, K, L, L, S0))
            val = conc((val, -TKsKs, TKsKs, p*E.mes_b[indS0_robin], -TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, -v))

            if len(M_bnd['robin'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, L, S0))
            val = conc((val, TKs01, -TKs01, T0101))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*T0101
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , primal boundary edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, L, S0))
            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, 0.5*TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
        # contribution for the dual cell S1 , dual edges
        # contribution for the dual cell S1 , primal boundary edges
        # S1 are unknowns but not S0 neu edge
        if len(indS1_robin) > 0:
            K = phiC[E.Kbnd[indS1_robin]].tolist()
            S0 = E.bnd[0][indS1_robin].tolist()
            S1 = phiV[E. bnd[1][indS1_robin]].tolist()
            L = phiC_bnd[indS1_robin].tolist()
            if len(M_bnd['robin'][0]) > 1:
                gL = M_bnd['robin'][0][1][indS1_robin]
            if len(M_bnd['dirstr'][1]) > 1:
                uS0 = M_bnd['dirstr'][1][1][S0]

            TKs01 = gms(E.NKs_b[indS1_robin],
                        E.N01_b[indS1_robin])/2.0/E.mesD_b[indS1_robin]
            T0101 = gms(E.N01_b[indS1_robin],
                        E.N01_b[indS1_robin])/2.0/E.mesD_b[indS1_robin]
            TKsKs = gms(E.NKs_b[indS1_robin],
                        E.NKs_b[indS1_robin])/2.0/E.mesD_b[indS1_robin]
            # contribution for the primal cell K
            row = conc((row, K, K, K))
            col = conc((col, K, L, S1))
            val = conc((val, TKsKs, -TKsKs, -TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, -v))

            # contribution for the primal cell L - gradu.N+pu=g
            row = conc((row, L, L, L, L))
            col = conc((col, K, L, L, S1))
            val = conc((val, -TKsKs, TKsKs, p*E.mes_b[indS1_robin], TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            if len(M_bnd['robin'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            # contribution for the dual cell S0 , primal boundary edges
            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, L, S1))
            val = conc((val, -TKs01, TKs01, T0101))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*T0101
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S1 , primal boundary edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, L, S1))
            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, -0.5*TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -0.5*v))

# --------------------------------------------------------------
# -------------------------Ventcell edges ----------------------
# --------------------------------------------------------------
    if 'Ventcell' in M_bnd.keys():
        p = M_bnd['Ventcell'][2][0]
        q = M_bnd['Ventcell'][2][1]
    # S0 and S1 are unknowns ventcell edge
        if len(indS0S1_ventcell) > 0:
            K = phiC[E.Kbnd[indS0S1_ventcell]].tolist()
            L = phiC_bnd[indS0S1_ventcell].tolist()
            S0 = phiV[E.bnd[0][indS0S1_ventcell]].tolist()
            S1 = phiV[E. bnd[1][indS0S1_ventcell]].tolist()

            phiS0 = phiV_bnd[E.bnd[0][indS0S1_ventcell]].tolist()
            phiS1 = phiV_bnd[E.bnd[1][indS0S1_ventcell]].tolist()

            if len(M_bnd['Ventcell'][0]) > 1:
                gL = M_bnd['Ventcell'][0][1][indS0S1_ventcell]
            if len(M_bnd['Ventcell'][1]) > 1:
                gS0 = M_bnd['Ventcell'][1][1][E.bnd[0][indS0S1_ventcell]]
                gS1 = M_bnd['Ventcell'][1][1][E.bnd[1][indS0S1_ventcell]]

            TKs01 = gms(E.NKs_b[indS0S1_ventcell],
                        E.N01_b[indS0S1_ventcell])/2.0/E.mesD_b[indS0S1_ventcell]
            T0101 = gms(E.N01_b[indS0S1_ventcell],
                        E.N01_b[indS0S1_ventcell])/2.0/E.mesD_b[indS0S1_ventcell]
            TKsKs = gms(E.NKs_b[indS0S1_ventcell],
                        E.NKs_b[indS0S1_ventcell])/2.0/E.mesD_b[indS0S1_ventcell]
            # contribution for the primal cell K
            row = conc((row, K, K, K, K))
            col = conc((col, K, L, S0, S1))
            val = conc((val, TKsKs, -TKsKs, TKs01, -TKs01))

            # contribution for the primal cell L - gradu.N
            row = conc((row, L, L, L, L))
            col = conc((col, K, L, S0, S1))
            val = conc((val, -TKsKs, TKsKs, -TKs01, TKs01))
            # contribution for the primal cell Lambda u
            row = conc((row, L))
            col = conc((col, L))
            val = conc((val, p*E.mes_b[indS0S1_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0, S0, S0))
            col = conc((col, K, L, S0, S1))
            val = conc((val, TKs01, -TKs01, T0101, -T0101))

            # contribution for the dual cell S0 , primal boundary edges
            v = 0.5+0.0*indS0S1_ventcell
            row = conc((row, S0))
            col = conc((col, phiS0))
            val = conc((val, -v))

            # contribution for the flux phiS0
            row = conc((row, phiS0, phiS0))
            col = conc((col, phiS0, S0))
            val = conc((val, v, 0.5*p*E.mes_b[indS0S1_ventcell]))
            if len(M_bnd['Ventcell'][1]) > 1:
                v = gS0
                row_rhs = conc((row_rhs, phiS0))
                val_rhs = conc((val_rhs, 0.5*v))

            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1, S1, S1))
            col = conc((col, K, L, S0, S1))
            val = conc((val, -TKs01, TKs01, -T0101, T0101))

            # contribution for the dual cell S1 , primal boundary edges
            v = 0.5+0.0*indS0S1_ventcell
            row = conc((row, S1))
            col = conc((col, phiS1))
            val = conc((val, -v))

            # contribution for the flux phiS1
            row = conc((row, phiS1, phiS1))
            col = conc((col, phiS1, S1))
            val = conc((val, v, 0.5*p*E.mes_b[indS0S1_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gS1
                row_rhs = conc((row_rhs, phiS1))
                val_rhs = conc((val_rhs, 0.5*v))

        # S0 are unknowns but not S1 ventcell edge
        if len(indS0_ventcell) > 0:
            K = phiC[E.Kbnd[indS0_ventcell]].tolist()
            L = phiC_bnd[indS0_ventcell].tolist()
            S0 = phiV[E.bnd[0][indS0_ventcell]].tolist()
            S1 = E. bnd[1][indS0_ventcell].tolist()

            phiS0 = phiV_bnd[E.bnd[0][indS0_ventcell]].tolist()

            if len(M_bnd['Ventcell'][0]) > 1:
                gL = M_bnd['Ventcell'][0][1][indS0_ventcell]
            if len(M_bnd['Ventcell'][1]) > 1:
                gS0 = M_bnd['Ventcell'][1][1][E.bnd[0][indS0_ventcell]]
            if len(M_bnd['dirstr'][1]) > 1:
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(E.NKs_b[indS0_ventcell],
                        E.N01_b[indS0_ventcell])/2.0/E.mesD_b[indS0_ventcell]
            T0101 = gms(E.N01_b[indS0_ventcell],
                        E.N01_b[indS0_ventcell])/2.0/E.mesD_b[indS0_ventcell]
            TKsKs = gms(E.NKs_b[indS0_ventcell],
                        E.NKs_b[indS0_ventcell])/2.0/E.mesD_b[indS0_ventcell]
            # contribution for the primal cell K
            row = conc((row, K, K, K))
            col = conc((col, K, L, S0))
            val = conc((val, TKsKs, -TKsKs, TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = M_bnd['dirstr'][1][1][S1]*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the primal cell L - gradu.N
            row = conc((row, L, L, L))
            col = conc((col, K, L, S0))
            val = conc((val, -TKsKs, TKsKs, -TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, -v))

            # contribution for the primal cell Lambda u
            row = conc((row, L))
            col = conc((col, L))
            val = conc((val, p*E.mes_b[indS0_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, L, S0))
            val = conc((val, TKs01, -TKs01, T0101))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*T0101
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , primal boundary edges
            v = 0.5+0.0*indS0_ventcell
            row = conc((row, S0))
            col = conc((col, phiS0))
            val = conc((val, -v))

            # contribution for the flux phiS0
            row = conc((row, phiS0, phiS0))
            col = conc((col, phiS0, S0))
            val = conc((val, v, 0.5*p*E.mes_b[indS0_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gS0
                row_rhs = conc((row_rhs, phiS0))
                val_rhs = conc((val_rhs, 0.5*v))
        # contribution for the dual cell S1 , dual edges
        # contribution for the flux phiS1
        # contribution for the dual cell S1 , primal boundary edges
        # S1 are unknowns but not ventcell edge
        if len(indS1_ventcell) > 0:
            K = phiC[E.Kbnd[indS1_ventcell]].tolist()
            L = phiC_bnd[indS1_ventcell].tolist()
            S0 = E.bnd[0][indS1_ventcell].tolist()
            S1 = phiV[E.bnd[1][indS1_ventcell]].tolist()

            phiS1 = phiV_bnd[E.bnd[1][indS1_ventcell]].tolist()

            if len(M_bnd['Ventcell'][0]) > 1:
                gL = M_bnd['Ventcell'][0][1][indS1_ventcell]
            if len(M_bnd['Ventcell'][1]) > 1:
                gS1 = M_bnd['Ventcell'][1][1][E.bnd[1][indS1_ventcell]]
            if len(M_bnd['dirstr'][1]) > 1:
                uS0 = M_bnd['dirstr'][1][1][S0]

            TKs01 = gms(E.NKs_b[indS1_ventcell],
                        E.N01_b[indS1_ventcell])/2.0/E.mesD_b[indS1_ventcell]
            T0101 = gms(E.N01_b[indS1_ventcell],
                        E.N01_b[indS1_ventcell])/2.0/E.mesD_b[indS1_ventcell]
            TKsKs = gms(E.NKs_b[indS1_ventcell],
                        E.NKs_b[indS1_ventcell])/2.0/E.mesD_b[indS1_ventcell]
            # contribution for the primal cell K
            row = conc((row, K, K, K))
            col = conc((col, K, L, S1))
            val = conc((val, TKsKs, -TKsKs, -TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, -v))
            # contribution for the primal cell L - gradu.N
            row = conc((row, L, L, L))
            col = conc((col, K, L, S1))
            val = conc((val, -TKsKs, TKsKs, TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))
            # contribution for the primal cell Lambda u
            row = conc((row, L))
            col = conc((col, L))
            val = conc((val, p*E.mes_b[indS1_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0 , dual edges
            # contribution for the dual cell S0 , primal boundary edges
            # contribution for the flux phiS0
            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, L, S1))
            val = conc((val, -TKs01, TKs01, T0101))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*T0101
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S1 , primal boundary edges
            v = 0.5+0.0*indS1_ventcell
            row = conc((row, S1))
            col = conc((col, phiS1))
            val = conc((val, -v))
            # contribution for the flux phiS1
            row = conc((row, phiS1, phiS1))
            col = conc((col, phiS1, S1))
            val = conc((val, v, 0.5*p*E.mes_b[indS1_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gS1
                row_rhs = conc((row_rhs, phiS1))
                val_rhs = conc((val_rhs, 0.5*v))

        # diffusive part of the Ventcell condition
        if ninterface > 0:
            for i in range(ninterface):
                ind_edge = M_bnd['Ventcell'][3][i][0]
                ind_vert = M_bnd['Ventcell'][3][i][1]
                # contribution on the primal boudary edge interfaces internes
                ne = len(ind_edge)
                L = phiC_bnd[ind_edge].tolist()
                v = 2.0*q/(E.mes_b[ind_edge[:ne-1]]+E.mes_b[ind_edge[1:]])
                row = conc((row, L[:ne-1], L[:ne-1], L[1:], L[1:]))
                col = conc((col, L[:ne-1], L[1:], L[:ne-1], L[1:]))
                val = conc((val, v, -v, -v, v))
                # contribution on the primal boudary edge interfaces externes
                ind = [0, ne-1]
                L = phiC_bnd[ind_edge[ind]].tolist()
                v = 2.0*q/(E.mes_b[ind_edge[ind]])
                row = conc((row, L))
                col = conc((col, L))
                val = conc((val, v))

                S0 = ind_vert[0]
                Send = ind_vert[-1]
                Lb = []
                vb = []
                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[S0] < 0):
                    Lb.append(L[0])
                    vb.append(M_bnd['dirstr'][1][1][S0]*2*q
                              / (E.mes_b[ind_edge[0]]))
                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[Send] < 0):
                    Lb.append(L[1])
                    vb.append(M_bnd['dirstr'][1][1][Send]*2*q
                              / (E.mes_b[ind_edge[-1]]))

                row_rhs = conc((row_rhs, Lb))
                val_rhs = conc((val_rhs, vb))

                # contribution on the dual boundary edge
                # assumption first and last vertex are not ventcell vertex
                phiS = phiV_bnd[ind_vert[1:-1]].tolist()
                S = phiV[ind_vert[1:-1]].tolist()
                v = q/E.mes_b[ind_edge]
                row = conc((row, phiS[:], phiS[:-1], phiS[1:], phiS[:]))
                col = conc((col, S[:], S[1:], S[:-1], S[:]))
                val = conc((val, v[1:], -v[1:-1], -v[1:-1], v[:-1]))

                phib = []
                vb = []
                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[S0] < 0):
                    phib.append(phiS[0])
                    vb.append(M_bnd['dirstr'][1][1][S0]*q
                              / (E.mes_b[ind_edge[0]]))
                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[Send] < 0):
                    phib.append(phiS[-1])
                    vb.append(M_bnd['dirstr'][1][1][Send]*q
                              / (E.mes_b[ind_edge[-1]]))

                row_rhs = conc((row_rhs, phib))
                val_rhs = conc((val_rhs, vb))

    return (row, col, val), (row_rhs, val_rhs)
#=============================================================================
def DDFVlaplace_rhs(E, M_bnd, D_bnd):
    """DDFVlaplace(E, nu)

    computes the matrix discretization of the laplace operator via the DDFV
    finite volume scheme.

    parameters : E a DDFVMesh object,
    returns : a triple row, col, val such that the coefficient of the matrix
        is non zero only if it
    """
    if not E.isadmissible():
        raise TypeError('E does not have the right structure for this scheme')

    # initialization
#    row = np.empty(0, dtype='int')
#    col = np.empty(0, dtype='int')
#    val = np.empty(0, dtype='float')
    row_rhs = np.empty(0, dtype='int')
    val_rhs = np.empty(0, dtype='float')
    # numbering
    phiC, phiV, phiC_bnd, phiV_bnd = D_bnd
    # _____________________________________
    # Inner edges
    # _____________________________________
    # indS0S1 list of inner edges such that S0, S1 both are unknowns
    indS0S1_i = np.where((phiV[E.inner[0]] > -1)*(phiV[E.inner[1]] > -1))
    # indS0 list of inner edges such that S0 are unknowns but not S1
    indS0_i = np.where((phiV[E.inner[0]] > -1)*(phiV[E.inner[1]] <= -1))
    # indS1 list of inner edges such that S1 are unknowns but not S0
    indS1_i = np.where((phiV[E.inner[0]] <= -1)*(phiV[E.inner[1]] > -1))
    # ind list of inner edges such that neither S0 nor S1 are unknowns
    ind_i = np.where((phiV[E.inner[0]] <= -1)*(phiV[E.inner[1]] <= -1))
    # ----------------------------------------
    # S0 et S1 unknowns
#    if len(indS0S1_i[0]) > 0:
#        K = phiC[E.Kin[indS0S1_i]].tolist()
#        L = phiC[E.Lin[indS0S1_i]].tolist()
#        S0 = phiV[E.inner[0][indS0S1_i]].tolist()
#        S1 = phiV[E.inner[1][indS0S1_i]].tolist()
#        TKLKL = gms(E.NKL_i[indS0S1_i],
#                    E.NKL_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
#        TKL01 = gms(E.NKL_i[indS0S1_i],
#                    E.N01_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
#        T0101 = gms(E.N01_i[indS0S1_i],
#                    E.N01_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
#        # Equation for K
#        row = conc((row, K, K, K, K))
#        col = conc((col, K, L, S0, S1))
#        val = conc((val, TKLKL, -TKLKL, TKL01, -TKL01))
#        # Equation for L
#        row = conc((row, L, L, L, L))
#        col = conc((col, K, L, S0, S1))
#        val = conc((val, -TKLKL, TKLKL, -TKL01, TKL01))
#        # Equation for S0
#        row = conc((row, S0, S0, S0, S0))
#        col = conc((col, K, L, S0, S1))
#        val = conc((val, TKL01, -TKL01, T0101, -T0101))
#        # Equation for S1
#        row = conc((row, S1, S1, S1, S1))
#        col = conc((col, K, L, S0, S1))
#        val = conc((val, -TKL01, TKL01, -T0101, T0101))
    # ---------------------------------------------
    # S0 unknowns
    if len(indS0_i[0]) > 0:
        K = phiC[E.Kin[indS0_i]].tolist()
        L = phiC[E.Lin[indS0_i]].tolist()
        S0 = phiV[E.inner[0][indS0_i]].tolist()
        S1 = E.inner[1][indS0_i]

        TKLKL = gms(E.NKL_i[indS0_i],
                    E.NKL_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        TKL01 = gms(E.NKL_i[indS0_i],
                    E.N01_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        T0101 = gms(E.N01_i[indS0_i],
                    E.N01_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        # Equation for K
#        row = conc((row, K, K, K))
#        col = conc((col, K, L, S0))
#        val = conc((val, TKLKL, -TKLKL, TKL01))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S1]*TKL01
            row_rhs = conc((row_rhs, K))
            val_rhs = conc((val_rhs, v))
#        # Equation for L
#        row = conc((row, L, L, L))
#        col = conc((col, K, L, S0))
#        val = conc((val, -TKLKL, TKLKL, -TKL01))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S1]*TKL01
            row_rhs = conc((row_rhs, L))
            val_rhs = conc((val_rhs, -v))
        # Equation for S0
#        row = conc((row, S0, S0, S0))
#        col = conc((col, K, L, S0))
#        val = conc((val, TKL01, -TKL01, T0101))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S1]*T0101
            row_rhs = conc((row_rhs, S0))
            val_rhs = conc((val_rhs, v))
    # -----------------------------------------------
    # S1 unknowns
    if len(indS1_i[0]) > 0:
        K = phiC[E.Kin[indS1_i]].tolist()
        L = phiC[E.Lin[indS1_i]].tolist()
        S0 = E.inner[0][indS1_i]
        S1 = phiV[E.inner[1][indS1_i]].tolist()

        TKLKL = gms(E.NKL_i[indS1_i],
                    E.NKL_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        TKL01 = gms(E.NKL_i[indS1_i],
                    E.N01_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        T0101 = gms(E.N01_i[indS1_i],
                    E.N01_i[indS1_i])/2.0/E.mesD_i[indS1_i]
#        # Equation for K
#        row = conc((row, K, K, K))
#        col = conc((col, K, L, S1))
#        val = conc((val, TKLKL, -TKLKL, -TKL01))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S0]*TKL01
            row_rhs = conc((row_rhs, K))
            val_rhs = conc((val_rhs, -v))
        # Equation for L
#        row = conc((row, L, L, L))
#        col = conc((col, K, L, S1))
#        val = conc((val, -TKLKL, TKLKL, TKL01))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S0]*TKL01
            row_rhs = conc((row_rhs, L))
            val_rhs = conc((val_rhs, v))
        # Equation for S1
#        row = conc((row, S1, S1, S1))
#        col = conc((col, K, L, S1))
#        val = conc((val, -TKL01, TKL01, T0101))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S0]*T0101
            row_rhs = conc((row_rhs, S1))
            val_rhs = conc((val_rhs, v))
    # neither S0 nor S1 are unknowns
    if len(ind_i[0]) > 0:
        K = phiC[E.Kin[ind_i]].tolist()
        L = phiC[E.Lin[ind_i]].tolist()
        S0 = E.inner[0][ind_i]
        S1 = E.inner[1][ind_i]

        TKLKL = gms(E.NKL_i[ind_i],
                    E.NKL_i[ind_i])/2.0/E.mesD_i[ind_i]
        TKL01 = gms(E.NKL_i[ind_i],
                    E.N01_i[ind_i])/2.0/E.mesD_i[ind_i]
        T0101 = gms(E.N01_i[ind_i],
                    E.N01_i[ind_i])/2.0/E.mesD_i[ind_i]
        # Equation for K
#        row = conc((row, K, K))
#        col = conc((col, K, L))
#        val = conc((val, TKLKL, -TKLKL))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S0]*TKL01
            row_rhs = conc((row_rhs, K))
            val_rhs = conc((val_rhs, -v))
            v = M_bnd['dirstr'][1][1][S1]*TKL01
            row_rhs = conc((row_rhs, K))
            val_rhs = conc((val_rhs, v))
        # Equation for L
#        row = conc((row, L, L))
#        col = conc((col, K, L))
#        val = conc((val, -TKLKL, TKLKL))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S0]*TKL01
            row_rhs = conc((row_rhs, L))
            val_rhs = conc((val_rhs, v))
            v = M_bnd['dirstr'][1][1][S1]*TKL01
            row_rhs = conc((row_rhs, L))
            val_rhs = conc((val_rhs, -v))

    # ___________________________________________________________
    # Boundary edges
    # ___________________________________________________________
    # indS0S1_ list of boundary edges such that S0, S1 both are unknowns
    # indS0_ list of boundary edges such that S0 are unknowns but not S1
    # indS1_ list of boundary edges such that S1 are unknowns but not S0
    # ind_ list of boundary edges such that neither S0 nor S1 are unknown
    # can only append in dirstr

    if 'dirstr' in M_bnd.keys():
        indS0S1_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])
        ind_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] <= -1)])

    if 'dirwk' in M_bnd.keys():
        indS0S1_dirwk = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirwk'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_dirwk = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirwk'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_dirwk = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirwk'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

    if 'neu' in M_bnd.keys():
        indS0S1_neu = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['neu'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_neu = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['neu'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_neu = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['neu'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

    if 'robin' in M_bnd.keys():
        indS0S1_robin = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['robin'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_robin = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['robin'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_robin = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['robin'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

    if 'Ventcell' in M_bnd.keys():
        indS0S1_ventcell = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['Ventcell'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_ventcell = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['Ventcell'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_ventcell = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['Ventcell'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

        ninterface = M_bnd['Ventcell'][2][2]

    # ----------------------------------------------
    # -------------Weak Dirichlet edges ------------
    # ----------------------------------------------
    if 'dirwk' in M_bnd.keys():
        # S0 and S1 are unknowns dirwk edge
        if len(indS0S1_dirwk) > 0:
            K = phiC[E.Kbnd[indS0S1_dirwk]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_dirwk]].tolist()
            S1 = phiV[E.bnd[1][indS0S1_dirwk]].tolist()
            L = indS0S1_dirwk.tolist()
            if len(M_bnd['dirwk'][0]) > 1:
                uL = M_bnd['dirwk'][0][1][L]

            TKs01 = gms(E.NKs_b[indS0S1_dirwk],
                        E.N01_b[indS0S1_dirwk])/2.0/E.mesD_b[indS0S1_dirwk]
            T0101 = gms(E.N01_b[indS0S1_dirwk],
                        E.N01_b[indS0S1_dirwk])/2.0/E.mesD_b[indS0S1_dirwk]
            TKsKs = gms(E.NKs_b[indS0S1_dirwk],
                        E.NKs_b[indS0S1_dirwk])/2.0/E.mesD_b[indS0S1_dirwk]
            # contribution for the primal cell K
#            row = conc((row, K, K, K))
#            col = conc((col, K, S0, S1))
#            val = conc((val, TKsKs, TKs01, -TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0, dual edges
#            row = conc((row, S0, S0, S0))
#            col = conc((col, K, S0, S1))
#            val = conc((val, TKs01, T0101, -T0101))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0, primal boundary edges
#            row = conc((row, S0, S0, S0))
#            col = conc((col, K, S0, S1))
#            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))

            # contribution for the dual cell S1, dual edges
#            row = conc((row, S1, S1, S1))
#            col = conc((col, K, S0, S1))
#            val = conc((val, -TKs01, -T0101, T0101))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            # contribution for the dual cell S1, primal boundary edges
#            row = conc((row, S1, S1, S1))
#            col = conc((col, K, S0, S1))
#            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))

        # S0 is an unknown but not S1 - dirwk edges
        if len(indS0_dirwk) > 0:
            K = phiC[E.Kbnd[indS0_dirwk]].tolist()
            S0 = phiV[E.bnd[0][indS0_dirwk]].tolist()
            S1 = E.bnd[1][indS0_dirwk].tolist()
            L = indS0_dirwk.tolist()
            if len(M_bnd['dirwk'][0]) > 1:
                uL = M_bnd['dirwk'][0][1][L]
            if len(M_bnd['dirstr'][1]) > 1:
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(E.NKs_b[indS0_dirwk],
                        E.N01_b[indS0_dirwk])/2.0/E.mesD_b[indS0_dirwk]
            T0101 = gms(E.N01_b[indS0_dirwk],
                        E.N01_b[indS0_dirwk])/2.0/E.mesD_b[indS0_dirwk]
            TKsKs = gms(E.NKs_b[indS0_dirwk],
                        E.NKs_b[indS0_dirwk])/2.0/E.mesD_b[indS0_dirwk]
            # contribution for the primal cell K
#            row = conc((row, K, K))
#            col = conc((col, K, S0))
#            val = conc((val, TKsKs, TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0, dual edges
#            row = conc((row, S0, S0))
#            col = conc((col, K, S0))
#            val = conc((val, TKs01, T0101))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*T0101
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0, primal boundary edges
#            row = conc((row, S0, S0))
#            col = conc((col, K, S0))
#            val = conc((val, 0.5*TKsKs, 0.5*TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
        # contribution for the dual cell S1, dual edges
        # contribution for the dual cell S1, primal boundary edges
        # S1 in unknowns but not S0 - dirwk edges
        if len(indS1_dirwk) > 0:
            K = phiC[E.Kbnd[indS1_dirwk]].tolist()
            S0 = E.bnd[0][indS1_dirwk].tolist()
            S1 = phiV[E.bnd[1][indS1_dirwk]].tolist()
            L = indS1_dirwk.tolist()
            if len(M_bnd['dirwk'][0]) > 1:
                uL = M_bnd['dirwk'][0][1][L]
            if len(M_bnd['dirstr'][1]) > 1:
                uS0 = M_bnd['dirstr'][1][1][S0]

            TKs01 = gms(E.NKs_b[indS1_dirwk],
                        E.N01_b[indS1_dirwk])/2.0/E.mesD_b[indS1_dirwk]
            T0101 = gms(E.N01_b[indS1_dirwk],
                        E.N01_b[indS1_dirwk])/2.0/E.mesD_b[indS1_dirwk]
            TKsKs = gms(E.NKs_b[indS1_dirwk],
                        E.NKs_b[indS1_dirwk])/2.0/E.mesD_b[indS1_dirwk]
            # contribution for the primal cell K
#            row = conc((row, K, K))
#            col = conc((col, K, S1))
#            val = conc((val, TKsKs, -TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, -v))
            # contribution for the dual cell S0, dual edges

            # contribution for the dual cell S0, primal boundary edges

            # contribution for the dual cell S1, dual edges
#            row = conc((row, S1, S1))
#            col = conc((col, K, S1))
#            val = conc((val, -TKs01, T0101))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*T0101
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S1, primal boundary edges
#            row = conc((row, S1, S1))
#            col = conc((col, K, S1))
#            val = conc((val, 0.5*TKsKs, -0.5*TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -0.5*v))
    # --------------------------------------------------------
    # -------------Strong Dirichlet edges --------------------
    # --------------------------------------------------------
    if 'dirstr' in M_bnd.keys():
        # S0 and S1 are unknowns dirstr edge
        if len(indS0S1_dirstr) > 0:
            K = phiC[E.Kbnd[indS0S1_dirstr]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_dirstr]].tolist()
            S1 = phiV[E.bnd[1][indS0S1_dirstr]].tolist()
            L = indS0S1_dirstr.tolist()
            if len(M_bnd['dirstr'][0]) > 1:
                uL = M_bnd['dirstr'][0][1][L]

            TKs01 = gms(E.NKs_b[indS0S1_dirstr],
                        E.N01_b[indS0S1_dirstr])/2.0/E.mesD_b[indS0S1_dirstr]
            T0101 = gms(E.N01_b[indS0S1_dirstr],
                        E.N01_b[indS0S1_dirstr])/2.0/E.mesD_b[indS0S1_dirstr]
            TKsKs = gms(E.NKs_b[indS0S1_dirstr],
                        E.NKs_b[indS0S1_dirstr])/2.0/E.mesD_b[indS0S1_dirstr]
            # contribution for the primal cell
#            row = conc((row, K, K, K))
#            col = conc((col, K, S0, S1))
#            val = conc((val, TKsKs, TKs01, -TKs01))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
#            row = conc((row, S0, S0, S0))
#            col = conc((col, K, S0, S1))
#            val = conc((val, TKs01, T0101, -T0101))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0 , primal boundary edges
#            row = conc((row, S0, S0, S0))
#            col = conc((col, K, S0, S1))
#            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            # contribution for the dual cell S1 , dual edges
#            row = conc((row, S1, S1, S1))
#            col = conc((col, K, S0, S1))
#            val = conc((val, -TKs01, -T0101, T0101))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            # contribution for the dual cell S1, primal boundary edges
#            row = conc((row, S1, S1, S1))
#            col = conc((col, K, S0, S1))
#            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))
        # S0 unknowns but not S1 dirstr edge

        if len(indS0_dirstr) > 0:
            K = phiC[E.Kbnd[indS0_dirstr]].tolist()
            S0 = phiV[E.bnd[0][indS0_dirstr]].tolist()
            S1 = E.bnd[1][indS0_dirstr].tolist()
            L = indS0_dirstr.tolist()
            if len(M_bnd['dirstr'][0]) > 1:
                uL = M_bnd['dirstr'][0][1][L]
            if len(M_bnd['dirstr'][1]) > 1:
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(E.NKs_b[indS0_dirstr],
                        E.N01_b[indS0_dirstr])/2.0/E.mesD_b[indS0_dirstr]
            T0101 = gms(E.N01_b[indS0_dirstr],
                        E.N01_b[indS0_dirstr])/2.0/E.mesD_b[indS0_dirstr]
            TKsKs = gms(E.NKs_b[indS0_dirstr],
                        E.NKs_b[indS0_dirstr])/2.0/E.mesD_b[indS0_dirstr]
            # contribution for the primal cell
#            row = conc((row, K, K))
#            col = conc((col, K, S0))
#            val = conc((val, TKsKs, TKs01))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
#            row = conc((row, S0, S0))
#            col = conc((col, K, S0))
#            val = conc((val, TKs01, T0101))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*T0101
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0 , primal boundary edges
#            row = conc((row, S0, S0))
#            col = conc((col, K, S0))
#            val = conc((val, 0.5*TKsKs, 0.5*TKs01))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            # contribution for the dual cell S1 , dual edges

            # contribution for the dual cell S1, primal boundary edges

        # S1 unknowns but not S0 - dirstr edge
        if len(indS1_dirstr) > 0:
            K = phiC[E.Kbnd[indS1_dirstr]].tolist()
            S0 = E.bnd[0][indS1_dirstr].tolist()
            S1 = phiV[E.bnd[1][indS1_dirstr]].tolist()
            L = indS1_dirstr.tolist()
            if len(M_bnd['dirstr'][0]) > 1:
                uL = M_bnd['dirstr'][0][1][L]
            if len(M_bnd['dirstr'][1]) > 1:
                uS0 = M_bnd['dirstr'][1][1][S0]

            TKs01 = gms(E.NKs_b[indS1_dirstr],
                        E.N01_b[indS1_dirstr])/2.0/E.mesD_b[indS1_dirstr]
            T0101 = gms(E.N01_b[indS1_dirstr],
                        E.N01_b[indS1_dirstr])/2.0/E.mesD_b[indS1_dirstr]
            TKsKs = gms(E.NKs_b[indS1_dirstr],
                        E.NKs_b[indS1_dirstr])/2.0/E.mesD_b[indS1_dirstr]
            # contribution for the primal cell
#            row = conc((row, K, K))
#            col = conc((col, K, S1))
#            val = conc((val, TKsKs, -TKs01))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, -v))
            # contribution for the dual cell S0 , dual edges

            # contribution for the dual cell S0 , primal boundary edges

            # contribution for the dual cell S1 , dual edges
#            row = conc((row, S1, S1))
#            col = conc((col, K, S1))
#            val = conc((val, -TKs01, T0101))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*T0101
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S1, primal boundary edges
#            row = conc((row, S1, S1))
#            col = conc((col, K, S1))
#            val = conc((val, 0.5*TKsKs, -0.5*TKs01))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -0.5*v))
        # neither S0 or S1 are unknowns dirstr edge
        if len(ind_dirstr) > 0:
            K = phiC[E.Kbnd[ind_dirstr]].tolist()
            S0 = E.bnd[0][ind_dirstr].tolist()
            S1 = E.bnd[1][ind_dirstr].tolist()
            L = ind_dirstr.tolist()
            if len(M_bnd['dirstr'][0]) > 1:
                uL = M_bnd['dirstr'][0][1][L]
            if len(M_bnd['dirstr'][1]) > 1:
                uS0 = M_bnd['dirstr'][1][1][S0]
            if len(M_bnd['dirstr'][1]) > 1:
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(E.NKs_b[ind_dirstr],
                        E.N01_b[ind_dirstr])/2.0/E.mesD_b[ind_dirstr]
            T0101 = gms(E.N01_b[ind_dirstr],
                        E.N01_b[ind_dirstr])/2.0/E.mesD_b[ind_dirstr]
            TKsKs = gms(E.NKs_b[ind_dirstr],
                        E.NKs_b[ind_dirstr])/2.0/E.mesD_b[ind_dirstr]
            # contribution for the primal cell
#            row = conc((row, K))
#            col = conc((col, K))
#            val = conc((val, TKsKs))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v0 = uS0*TKs01
                v1 = uS1*TKs01
                row_rhs = conc((row_rhs, K, K))
                val_rhs = conc((val_rhs, -v0, v1))
            # contribution for the dual cell S0 , dual edges

            # contribution for the dual cell S0 , primal boundary edges

            # contribution for the dual cell S1 , dual edges

            # contribution for the dual cell S1, primal boundary edges

# --------------------------------------------------------------
# -------------------------Neumann edges -----------------------
# --------------------------------------------------------------
    if 'neu' in M_bnd.keys():
        # S0 and S1 are unknowns neu edge
        if len(indS0S1_neu) > 0:
            K = phiC[E.Kbnd[indS0S1_neu]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_neu]].tolist()
            S1 = phiV[E. bnd[1][indS0S1_neu]].tolist()
            L = indS0S1_neu.tolist()
            if len(M_bnd['neu'][0]) > 1:
                gL = M_bnd['neu'][0][1][L]

            TKs01 = gms(E.NKs_b[indS0S1_neu],
                        E.N01_b[indS0S1_neu])/2.0/E.mesD_b[indS0S1_neu]
            T0101 = gms(E.N01_b[indS0S1_neu],
                        E.N01_b[indS0S1_neu])/2.0/E.mesD_b[indS0S1_neu]
            TKsKs = gms(E.NKs_b[indS0S1_neu],
                        E.NKs_b[indS0S1_neu])/2.0/E.mesD_b[indS0S1_neu]
            # contribution for the primal cell

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
#            v = T0101-TKs01**2/TKsKs
#            row = conc((row, S0, S0))
#            col = conc((col, S0, S1))
#            val = conc((val, v, -v))
            if len(M_bnd['neu'][0]) > 1:
                v = gL*TKs01/TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0 , primal boundary edges

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            # contribution for the dual cell S1 , dual edges
#            v = T0101-TKs01**2/TKsKs
#            row = conc((row, S1, S1))
#            col = conc((col, S0, S1))
#            val = conc((val, -v, v))
            if len(M_bnd['neu'][0]) > 1:
                v = gL*TKs01/TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            # contribution for the dual cell S1, primal boundary edges
            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))
    # S0 unknowns but not neu edge
        if len(indS0_neu) > 0:
            K = phiC[E.Kbnd[indS0_neu]].tolist()
            S0 = phiV[E.bnd[0][indS0_neu]].tolist()
            S1 = E. bnd[1][indS0_neu].tolist()
            L = indS0_neu.tolist()
            if len(M_bnd['neu'][0]) > 1:
                gL = M_bnd['neu'][0][1][L]
            if len(M_bnd['dirstr'][1]) > 1:
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(E.NKs_b[indS0_neu],
                        E.N01_b[indS0_neu])/2.0/E.mesD_b[indS0_neu]
            T0101 = gms(E.N01_b[indS0_neu],
                        E.N01_b[indS0_neu])/2.0/E.mesD_b[indS0_neu]
            TKsKs = gms(E.NKs_b[indS0_neu],
                        E.NKs_b[indS0_neu])/2.0/E.mesD_b[indS0_neu]
            # contribution for the primal cell

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
#            v = T0101-TKs01**2/TKsKs
#            row = conc((row, S0))
#            col = conc((col, S0))
#            val = conc((val, v))
            if len(M_bnd['neu'][0]) > 1:
                v = gL*TKs01/TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*(T0101-TKs01**2/TKsKs)
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0 , primal boundary edges

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            # contribution for the dual cell S1 , dual edges

            # contribution for the dual cell S1, primal boundary edges

    # S1 are unknowns but not S0 neu edge
        if len(indS1_neu) > 0:
            K = phiC[E.Kbnd[indS1_neu]].tolist()
            S0 = E.bnd[0][indS1_neu].tolist()
            S1 = phiV[E. bnd[1][indS1_neu]].tolist()
            L = indS1_neu.tolist()
            if len(M_bnd['neu'][0]) > 1:
                gL = M_bnd['neu'][0][1][L]
            if len(M_bnd['dirstr'][1]) > 1:
                uS0 = M_bnd['dirstr'][1][1][S0]

            TKs01 = gms(E.NKs_b[indS1_neu],
                        E.N01_b[indS1_neu])/2.0/E.mesD_b[indS1_neu]
            T0101 = gms(E.N01_b[indS1_neu],
                        E.N01_b[indS1_neu])/2.0/E.mesD_b[indS1_neu]
            TKsKs = gms(E.NKs_b[indS1_neu],
                        E.NKs_b[indS1_neu])/2.0/E.mesD_b[indS1_neu]
            # contribution for the primal cell

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges

            # contribution for the dual cell S0 , primal boundary edges

            # contribution for the dual cell S1 , dual edges
#            v = T0101-TKs01**2/TKsKs
#            row = conc((row, S1))
#            col = conc((col, S1))
#            val = conc((val, v))
            if len(M_bnd['neu'][0]) > 1:
                v = gL*TKs01/TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*(T0101-TKs01**2/TKsKs)
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S1, primal boundary edges

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))

# -------------------------------------------------------------
# -------------------------Robin edges ------------------------
# -------------------------------------------------------------
    if 'robin' in M_bnd.keys():
        p = M_bnd['robin'][2][0]
    # S0 and S1 are unknowns robin edge
        if len(indS0S1_robin) > 0:
            K = phiC[E.Kbnd[indS0S1_robin]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_robin]].tolist()
            S1 = phiV[E. bnd[1][indS0S1_robin]].tolist()
            L = phiC_bnd[indS0S1_robin].tolist()
            if len(M_bnd['robin'][0]) > 1:
                gL = M_bnd['robin'][0][1][indS0S1_robin]

            TKs01 = gms(E.NKs_b[indS0S1_robin],
                        E.N01_b[indS0S1_robin])/2.0/E.mesD_b[indS0S1_robin]
            T0101 = gms(E.N01_b[indS0S1_robin],
                        E.N01_b[indS0S1_robin])/2.0/E.mesD_b[indS0S1_robin]
            TKsKs = gms(E.NKs_b[indS0S1_robin],
                        E.NKs_b[indS0S1_robin])/2.0/E.mesD_b[indS0S1_robin]
            # contribution for the primal cell K
#            row = conc((row, K, K, K, K))
#            col = conc((col, K, L, S0, S1))
#            val = conc((val, TKsKs, -TKsKs, TKs01, -TKs01))

            # contribution for the primal cell L - gradu.N+pu=g
#            row = conc((row, L, L, L, L, L))
#            col = conc((col, K, L, L, S0, S1))
#            val = conc((val, -TKsKs, TKsKs, p*E.mes_b[indS0S1_robin],
#                        -TKs01, TKs01))

            if len(M_bnd['robin'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
#            row = conc((row, S0, S0, S0, S0))
#            col = conc((col, K, L, S0, S1))
#            val = conc((val, TKs01, -TKs01, T0101, -T0101))
#
#            # contribution for the dual cell S0 , primal boundary edges
#            row = conc((row, S0, S0, S0, S0))
#            col = conc((col, K, L, S0, S1))
#            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
#
#            # contribution for the dual cell S1 , dual edges
#            row = conc((row, S1, S1, S1, S1))
#            col = conc((col, K, L, S0, S1))
#            val = conc((val, -TKs01, TKs01, -T0101, T0101))
#
#            # contribution for the dual cell S1 , primal boundary edges
#            row = conc((row, S1, S1, S1, S1))
#            col = conc((col, K, L, S0, S1))
#            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))

        # S0 unknowns but not robin edge
        if len(indS0_robin) > 0:
            K = phiC[E.Kbnd[indS0_robin]].tolist()
            S0 = phiV[E.bnd[0][indS0_robin]].tolist()
            S1 = E. bnd[1][indS0_robin].tolist()
            L = phiC_bnd[indS0_robin].tolist()
            if len(M_bnd['robin'][0]) > 1:
                gL = M_bnd['robin'][0][1][indS0_robin]
            if len(M_bnd['dirstr'][1]) > 1:
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(E.NKs_b[indS0_robin],
                        E.N01_b[indS0_robin])/2.0/E.mesD_b[indS0_robin]
            T0101 = gms(E.N01_b[indS0_robin],
                        E.N01_b[indS0_robin])/2.0/E.mesD_b[indS0_robin]
            TKsKs = gms(E.NKs_b[indS0_robin],
                        E.NKs_b[indS0_robin])/2.0/E.mesD_b[indS0_robin]
            # contribution for the primal cell K
#            row = conc((row, K, K, K))
#            col = conc((col, K, L, S0))
#            val = conc((val, TKsKs, -TKsKs, TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the primal cell L - gradu.N+pu=g
#            row = conc((row, L, L, L, L))
#            col = conc((col, K, L, L, S0))
#            val = conc((val, -TKsKs, TKsKs, p*E.mes_b[indS0_robin], -TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, -v))

            if len(M_bnd['robin'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
#            row = conc((row, S0, S0, S0))
#            col = conc((col, K, L, S0))
#            val = conc((val, TKs01, -TKs01, T0101))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*T0101
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , primal boundary edges
#            row = conc((row, S0, S0, S0))
#            col = conc((col, K, L, S0))
#            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, 0.5*TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
        # contribution for the dual cell S1 , dual edges
        # contribution for the dual cell S1 , primal boundary edges
        # S1 are unknowns but not S0 neu edge
        if len(indS1_robin) > 0:
            K = phiC[E.Kbnd[indS1_robin]].tolist()
            S0 = E.bnd[0][indS1_robin].tolist()
            S1 = phiV[E. bnd[1][indS1_robin]].tolist()
            L = phiC_bnd[indS1_robin].tolist()
            if len(M_bnd['robin'][0]) > 1:
                gL = M_bnd['robin'][0][1][indS1_robin]
            if len(M_bnd['dirstr'][1]) > 1:
                uS0 = M_bnd['dirstr'][1][1][S0]

            TKs01 = gms(E.NKs_b[indS1_robin],
                        E.N01_b[indS1_robin])/2.0/E.mesD_b[indS1_robin]
            T0101 = gms(E.N01_b[indS1_robin],
                        E.N01_b[indS1_robin])/2.0/E.mesD_b[indS1_robin]
            TKsKs = gms(E.NKs_b[indS1_robin],
                        E.NKs_b[indS1_robin])/2.0/E.mesD_b[indS1_robin]
            # contribution for the primal cell K
#            row = conc((row, K, K, K))
#            col = conc((col, K, L, S1))
#            val = conc((val, TKsKs, -TKsKs, -TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, -v))

            # contribution for the primal cell L - gradu.N+pu=g
#            row = conc((row, L, L, L, L))
#            col = conc((col, K, L, L, S1))
#            val = conc((val, -TKsKs, TKsKs, p*E.mes_b[indS1_robin], TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            if len(M_bnd['robin'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            # contribution for the dual cell S0 , primal boundary edges
            # contribution for the dual cell S1 , dual edges
#            row = conc((row, S1, S1, S1))
#            col = conc((col, K, L, S1))
#            val = conc((val, -TKs01, TKs01, T0101))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*T0101
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S1 , primal boundary edges
#            row = conc((row, S1, S1, S1))
#            col = conc((col, K, L, S1))
#            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, -0.5*TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -0.5*v))

# --------------------------------------------------------------
# -------------------------Ventcell edges ----------------------
# --------------------------------------------------------------
    if 'Ventcell' in M_bnd.keys():
        p = M_bnd['Ventcell'][2][0]
        q = M_bnd['Ventcell'][2][1]
    # S0 and S1 are unknowns ventcell edge
        if len(indS0S1_ventcell) > 0:
            K = phiC[E.Kbnd[indS0S1_ventcell]].tolist()
            L = phiC_bnd[indS0S1_ventcell].tolist()
            S0 = phiV[E.bnd[0][indS0S1_ventcell]].tolist()
            S1 = phiV[E. bnd[1][indS0S1_ventcell]].tolist()

            phiS0 = phiV_bnd[E.bnd[0][indS0S1_ventcell]].tolist()
            phiS1 = phiV_bnd[E.bnd[1][indS0S1_ventcell]].tolist()

            if len(M_bnd['Ventcell'][0]) > 1:
                gL = M_bnd['Ventcell'][0][1][indS0S1_ventcell]
            if len(M_bnd['Ventcell'][1]) > 1:
                gS0 = M_bnd['Ventcell'][1][1][E.bnd[0][indS0S1_ventcell]]
                gS1 = M_bnd['Ventcell'][1][1][E.bnd[1][indS0S1_ventcell]]

            TKs01 = gms(E.NKs_b[indS0S1_ventcell],
                        E.N01_b[indS0S1_ventcell])/2.0/E.mesD_b[indS0S1_ventcell]
            T0101 = gms(E.N01_b[indS0S1_ventcell],
                        E.N01_b[indS0S1_ventcell])/2.0/E.mesD_b[indS0S1_ventcell]
            TKsKs = gms(E.NKs_b[indS0S1_ventcell],
                        E.NKs_b[indS0S1_ventcell])/2.0/E.mesD_b[indS0S1_ventcell]
            # contribution for the primal cell K
#            row = conc((row, K, K, K, K))
#            col = conc((col, K, L, S0, S1))
#            val = conc((val, TKsKs, -TKsKs, TKs01, -TKs01))
#
#            # contribution for the primal cell L - gradu.N
#            row = conc((row, L, L, L, L))
#            col = conc((col, K, L, S0, S1))
#            val = conc((val, -TKsKs, TKsKs, -TKs01, TKs01))
#            # contribution for the primal cell Lambda u
#            row = conc((row, L))
#            col = conc((col, L))
#            val = conc((val, p*E.mes_b[indS0S1_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
#            row = conc((row, S0, S0, S0, S0))
#            col = conc((col, K, L, S0, S1))
#            val = conc((val, TKs01, -TKs01, T0101, -T0101))
#
#            # contribution for the dual cell S0 , primal boundary edges
#            v = 0.5+0.0*indS0S1_ventcell
#            row = conc((row, S0))
#            col = conc((col, phiS0))
#            val = conc((val, -v))
#
#            # contribution for the flux phiS0
#            row = conc((row, phiS0, phiS0))
#            col = conc((col, phiS0, S0))
#            val = conc((val, v, 0.5*p*E.mes_b[indS0S1_ventcell]))
            if len(M_bnd['Ventcell'][1]) > 1:
                v = gS0
                row_rhs = conc((row_rhs, phiS0))
                val_rhs = conc((val_rhs, 0.5*v))

            # contribution for the dual cell S1 , dual edges
#            row = conc((row, S1, S1, S1, S1))
#            col = conc((col, K, L, S0, S1))
#            val = conc((val, -TKs01, TKs01, -T0101, T0101))
#
#            # contribution for the dual cell S1 , primal boundary edges
#            v = 0.5+0.0*indS0S1_ventcell
#            row = conc((row, S1))
#            col = conc((col, phiS1))
#            val = conc((val, -v))
#
#            # contribution for the flux phiS1
#            row = conc((row, phiS1, phiS1))
#            col = conc((col, phiS1, S1))
#            val = conc((val, v, 0.5*p*E.mes_b[indS0S1_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gS1
                row_rhs = conc((row_rhs, phiS1))
                val_rhs = conc((val_rhs, 0.5*v))

        # S0 are unknowns but not S1 ventcell edge
        if len(indS0_ventcell) > 0:
            K = phiC[E.Kbnd[indS0_ventcell]].tolist()
            L = phiC_bnd[indS0_ventcell].tolist()
            S0 = phiV[E.bnd[0][indS0_ventcell]].tolist()
            S1 = E. bnd[1][indS0_ventcell].tolist()

            phiS0 = phiV_bnd[E.bnd[0][indS0_ventcell]].tolist()

            if len(M_bnd['Ventcell'][0]) > 1:
                gL = M_bnd['Ventcell'][0][1][indS0_ventcell]
            if len(M_bnd['Ventcell'][1]) > 1:
                gS0 = M_bnd['Ventcell'][1][1][E.bnd[0][indS0_ventcell]]
            if len(M_bnd['dirstr'][1]) > 1:
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(E.NKs_b[indS0_ventcell],
                        E.N01_b[indS0_ventcell])/2.0/E.mesD_b[indS0_ventcell]
            T0101 = gms(E.N01_b[indS0_ventcell],
                        E.N01_b[indS0_ventcell])/2.0/E.mesD_b[indS0_ventcell]
            TKsKs = gms(E.NKs_b[indS0_ventcell],
                        E.NKs_b[indS0_ventcell])/2.0/E.mesD_b[indS0_ventcell]
            # contribution for the primal cell K
#            row = conc((row, K, K, K))
#            col = conc((col, K, L, S0))
#            val = conc((val, TKsKs, -TKsKs, TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = M_bnd['dirstr'][1][1][S1]*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the primal cell L - gradu.N
#            row = conc((row, L, L, L))
#            col = conc((col, K, L, S0))
#            val = conc((val, -TKsKs, TKsKs, -TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, -v))

            # contribution for the primal cell Lambda u
#            row = conc((row, L))
#            col = conc((col, L))
#            val = conc((val, p*E.mes_b[indS0_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
#            row = conc((row, S0, S0, S0))
#            col = conc((col, K, L, S0))
#            val = conc((val, TKs01, -TKs01, T0101))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*T0101
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , primal boundary edges
#            v = 0.5+0.0*indS0_ventcell
#            row = conc((row, S0))
#            col = conc((col, phiS0))
#            val = conc((val, -v))

            # contribution for the flux phiS0
#            row = conc((row, phiS0, phiS0))
#            col = conc((col, phiS0, S0))
#            val = conc((val, v, 0.5*p*E.mes_b[indS0_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gS0
                row_rhs = conc((row_rhs, phiS0))
                val_rhs = conc((val_rhs, 0.5*v))
        # contribution for the dual cell S1 , dual edges
        # contribution for the flux phiS1
        # contribution for the dual cell S1 , primal boundary edges
        # S1 are unknowns but not ventcell edge
        if len(indS1_ventcell) > 0:
            K = phiC[E.Kbnd[indS1_ventcell]].tolist()
            L = phiC_bnd[indS1_ventcell].tolist()
            S0 = E.bnd[0][indS1_ventcell].tolist()
            S1 = phiV[E.bnd[1][indS1_ventcell]].tolist()

            phiS1 = phiV_bnd[E.bnd[1][indS1_ventcell]].tolist()

            if len(M_bnd['Ventcell'][0]) > 1:
                gL = M_bnd['Ventcell'][0][1][indS1_ventcell]
            if len(M_bnd['Ventcell'][1]) > 1:
                gS1 = M_bnd['Ventcell'][1][1][E.bnd[1][indS1_ventcell]]
            if len(M_bnd['dirstr'][1]) > 1:
                uS0 = M_bnd['dirstr'][1][1][S0]

            TKs01 = gms(E.NKs_b[indS1_ventcell],
                        E.N01_b[indS1_ventcell])/2.0/E.mesD_b[indS1_ventcell]
            T0101 = gms(E.N01_b[indS1_ventcell],
                        E.N01_b[indS1_ventcell])/2.0/E.mesD_b[indS1_ventcell]
            TKsKs = gms(E.NKs_b[indS1_ventcell],
                        E.NKs_b[indS1_ventcell])/2.0/E.mesD_b[indS1_ventcell]
            # contribution for the primal cell K
#            row = conc((row, K, K, K))
#            col = conc((col, K, L, S1))
#            val = conc((val, TKsKs, -TKsKs, -TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, -v))
#            # contribution for the primal cell L - gradu.N
#            row = conc((row, L, L, L))
#            col = conc((col, K, L, S1))
#            val = conc((val, -TKsKs, TKsKs, TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))
#            # contribution for the primal cell Lambda u
#            row = conc((row, L))
#            col = conc((col, L))
#            val = conc((val, p*E.mes_b[indS1_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0 , dual edges
            # contribution for the dual cell S0 , primal boundary edges
            # contribution for the flux phiS0
            # contribution for the dual cell S1 , dual edges
#            row = conc((row, S1, S1, S1))
#            col = conc((col, K, L, S1))
#            val = conc((val, -TKs01, TKs01, T0101))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*T0101
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S1 , primal boundary edges
#            v = 0.5+0.0*indS1_ventcell
#            row = conc((row, S1))
#            col = conc((col, phiS1))
#            val = conc((val, -v))
            # contribution for the flux phiS1
#            row = conc((row, phiS1, phiS1))
#            col = conc((col, phiS1, S1))
#            val = conc((val, v, 0.5*p*E.mes_b[indS1_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gS1
                row_rhs = conc((row_rhs, phiS1))
                val_rhs = conc((val_rhs, 0.5*v))

        # diffusive part of the Ventcell condition
        if ninterface > 0:
            for i in range(ninterface):
                ind_edge = M_bnd['Ventcell'][3][i][0]
                ind_vert = M_bnd['Ventcell'][3][i][1]
                # contribution on the primal boudary edge interfaces internes
#                ne = len(ind_edge)
#                L = phiC_bnd[ind_edge].tolist()
#                v = 2.0*q/(E.mes_b[ind_edge[:ne-1]]+E.mes_b[ind_edge[1:]])
#                row = conc((row, L[:ne-1], L[:ne-1], L[1:], L[1:]))
#                col = conc((col, L[:ne-1], L[1:], L[:ne-1], L[1:]))
#                val = conc((val, v, -v, -v, v))
#                # contribution on the primal boudary edge interfaces externes
#                ind = [0, ne-1]
#                L = phiC_bnd[ind_edge[ind]].tolist()
#                v = 2.0*q/(E.mes_b[ind_edge[ind]])
#                row = conc((row, L))
#                col = conc((col, L))
#                val = conc((val, v))

                S0 = ind_vert[0]
                Send = ind_vert[-1]
                Lb = []
                vb = []
                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[S0] < 0):
                    Lb.append(L[0])
                    vb.append(M_bnd['dirstr'][1][1][S0]*2*q
                              / (E.mes_b[ind_edge[0]]))
                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[Send] < 0):
                    Lb.append(L[1])
                    vb.append(M_bnd['dirstr'][1][1][Send]*2*q
                              / (E.mes_b[ind_edge[-1]]))

                row_rhs = conc((row_rhs, Lb))
                val_rhs = conc((val_rhs, vb))

                # contribution on the dual boundary edge
                # assumption first and last vertex are not ventcell vertex
                phiS = phiV_bnd[ind_vert[1:-1]].tolist()
                # S = phiV[ind_vert[1:-1]].tolist()
                # v = q/E.mes_b[ind_edge]
                # row = conc((row, phiS[:], phiS[:-1], phiS[1:], phiS[:]))
                # col = conc((col, S[:], S[1:], S[:-1], S[:]))
                # val = conc((val, v[1:], -v[1:-1], -v[1:-1], v[:-1]))

                phib = []
                vb = []
                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[S0] < 0):
                    phib.append(phiS[0])
                    vb.append(M_bnd['dirstr'][1][1][S0]*q
                              / (E.mes_b[ind_edge[0]]))
                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[Send] < 0):
                    phib.append(phiS[-1])
                    vb.append(M_bnd['dirstr'][1][1][Send]*q
                              / (E.mes_b[ind_edge[-1]]))

                row_rhs = conc((row_rhs, phib))
                val_rhs = conc((val_rhs, vb))

    return (row_rhs, val_rhs)
#=============================================================================
def DDFVlaplace_mat(E, M_bnd, D_bnd):
    """DDFVlaplace(E, nu)

    computes the matrix discretization of the laplace operator via the DDFV
    finite volume scheme.

    parameters : E a DDFVMesh object,
    returns : a triple row, col, val such that the coefficient of the matrix
        is non zero only if it
    """
    if not E.isadmissible():
        raise TypeError('E does not have the right structure for this scheme')

    # initialization
    row = np.empty(0, dtype='int')
    col = np.empty(0, dtype='int')
    val = np.empty(0, dtype='float')
  
    # numbering
    phiC, phiV, phiC_bnd, phiV_bnd = D_bnd
    # _____________________________________
    # Inner edges
    # _____________________________________
    # indS0S1 list of inner edges such that S0, S1 both are unknowns
    indS0S1_i = np.where((phiV[E.inner[0]] > -1)*(phiV[E.inner[1]] > -1))
    # indS0 list of inner edges such that S0 are unknowns but not S1
    indS0_i = np.where((phiV[E.inner[0]] > -1)*(phiV[E.inner[1]] <= -1))
    # indS1 list of inner edges such that S1 are unknowns but not S0
    indS1_i = np.where((phiV[E.inner[0]] <= -1)*(phiV[E.inner[1]] > -1))
    # ind list of inner edges such that neither S0 nor S1 are unknowns
    ind_i = np.where((phiV[E.inner[0]] <= -1)*(phiV[E.inner[1]] <= -1))
    # ----------------------------------------
    # S0 et S1 unknowns
    if len(indS0S1_i[0]) > 0:
        K = phiC[E.Kin[indS0S1_i]].tolist()
        L = phiC[E.Lin[indS0S1_i]].tolist()
        S0 = phiV[E.inner[0][indS0S1_i]].tolist()
        S1 = phiV[E.inner[1][indS0S1_i]].tolist()
        TKLKL = gms(E.NKL_i[indS0S1_i],
                    E.NKL_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        TKL01 = gms(E.NKL_i[indS0S1_i],
                    E.N01_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        T0101 = gms(E.N01_i[indS0S1_i],
                    E.N01_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        # Equation for K
        row = conc((row, K, K, K, K))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKLKL, -TKLKL, TKL01, -TKL01))
        # Equation for L
        row = conc((row, L, L, L, L))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKLKL, TKLKL, -TKL01, TKL01))
        # Equation for S0
        row = conc((row, S0, S0, S0, S0))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKL01, -TKL01, T0101, -T0101))
        # Equation for S1
        row = conc((row, S1, S1, S1, S1))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKL01, TKL01, -T0101, T0101))
    # ---------------------------------------------
    # S0 unknowns
    if len(indS0_i[0]) > 0:
        K = phiC[E.Kin[indS0_i]].tolist()
        L = phiC[E.Lin[indS0_i]].tolist()
        S0 = phiV[E.inner[0][indS0_i]].tolist()
        S1 = E.inner[1][indS0_i]

        TKLKL = gms(E.NKL_i[indS0_i],
                    E.NKL_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        TKL01 = gms(E.NKL_i[indS0_i],
                    E.N01_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        T0101 = gms(E.N01_i[indS0_i],
                    E.N01_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        # Equation for K
        row = conc((row, K, K, K))
        col = conc((col, K, L, S0))
        val = conc((val, TKLKL, -TKLKL, TKL01))

#        if len(M_bnd['dirstr'][1]) > 1:
#            v = M_bnd['dirstr'][1][1][S1]*TKL01
#            row_rhs = conc((row_rhs, K))
#            val_rhs = conc((val_rhs, v))
        # Equation for L
        row = conc((row, L, L, L))
        col = conc((col, K, L, S0))
        val = conc((val, -TKLKL, TKLKL, -TKL01))

#        if len(M_bnd['dirstr'][1]) > 1:
#            v = M_bnd['dirstr'][1][1][S1]*TKL01
#            row_rhs = conc((row_rhs, L))
#            val_rhs = conc((val_rhs, -v))
        # Equation for S0
        row = conc((row, S0, S0, S0))
        col = conc((col, K, L, S0))
        val = conc((val, TKL01, -TKL01, T0101))

        
    # -----------------------------------------------
    # S1 unknowns
    if len(indS1_i[0]) > 0:
        K = phiC[E.Kin[indS1_i]].tolist()
        L = phiC[E.Lin[indS1_i]].tolist()
        S0 = E.inner[0][indS1_i]
        S1 = phiV[E.inner[1][indS1_i]].tolist()

        TKLKL = gms(E.NKL_i[indS1_i],
                    E.NKL_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        TKL01 = gms(E.NKL_i[indS1_i],
                    E.N01_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        T0101 = gms(E.N01_i[indS1_i],
                    E.N01_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        # Equation for K
        row = conc((row, K, K, K))
        col = conc((col, K, L, S1))
        val = conc((val, TKLKL, -TKLKL, -TKL01))

#        if len(M_bnd['dirstr'][1]) > 1:
#            v = M_bnd['dirstr'][1][1][S0]*TKL01
#            row_rhs = conc((row_rhs, K))
#            val_rhs = conc((val_rhs, -v))
        # Equation for L
        row = conc((row, L, L, L))
        col = conc((col, K, L, S1))
        val = conc((val, -TKLKL, TKLKL, TKL01))

        
        # Equation for S1
        row = conc((row, S1, S1, S1))
        col = conc((col, K, L, S1))
        val = conc((val, -TKL01, TKL01, T0101))

       
    # neither S0 nor S1 are unknowns
    if len(ind_i[0]) > 0:
        K = phiC[E.Kin[ind_i]].tolist()
        L = phiC[E.Lin[ind_i]].tolist()
        S0 = E.inner[0][ind_i]
        S1 = E.inner[1][ind_i]

        TKLKL = gms(E.NKL_i[ind_i],
                    E.NKL_i[ind_i])/2.0/E.mesD_i[ind_i]
        TKL01 = gms(E.NKL_i[ind_i],
                    E.N01_i[ind_i])/2.0/E.mesD_i[ind_i]
        T0101 = gms(E.N01_i[ind_i],
                    E.N01_i[ind_i])/2.0/E.mesD_i[ind_i]
        # Equation for K
        row = conc((row, K, K))
        col = conc((col, K, L))
        val = conc((val, TKLKL, -TKLKL))

       
        # Equation for L
        row = conc((row, L, L))
        col = conc((col, K, L))
        val = conc((val, -TKLKL, TKLKL))

        

    # ___________________________________________________________
    # Boundary edges
    # ___________________________________________________________
    # indS0S1_ list of boundary edges such that S0, S1 both are unknowns
    # indS0_ list of boundary edges such that S0 are unknowns but not S1
    # indS1_ list of boundary edges such that S1 are unknowns but not S0
    # ind_ list of boundary edges such that neither S0 nor S1 are unknown
    # can only append in dirstr

    if 'dirstr' in M_bnd.keys():
        indS0S1_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])
        ind_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] <= -1)])

    if 'dirwk' in M_bnd.keys():
        indS0S1_dirwk = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirwk'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_dirwk = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirwk'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_dirwk = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirwk'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

    if 'neu' in M_bnd.keys():
        indS0S1_neu = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['neu'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_neu = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['neu'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_neu = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['neu'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

    if 'robin' in M_bnd.keys():
        indS0S1_robin = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['robin'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_robin = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['robin'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_robin = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['robin'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

    if 'Ventcell' in M_bnd.keys():
        indS0S1_ventcell = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['Ventcell'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_ventcell = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['Ventcell'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_ventcell = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['Ventcell'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

        ninterface = M_bnd['Ventcell'][2][2]

    # ----------------------------------------------
    # -------------Weak Dirichlet edges ------------
    # ----------------------------------------------
    if 'dirwk' in M_bnd.keys():
        # S0 and S1 are unknowns dirwk edge
        if len(indS0S1_dirwk) > 0:
            K = phiC[E.Kbnd[indS0S1_dirwk]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_dirwk]].tolist()
            S1 = phiV[E.bnd[1][indS0S1_dirwk]].tolist()
            L = indS0S1_dirwk.tolist()
            

            TKs01 = gms(E.NKs_b[indS0S1_dirwk],
                        E.N01_b[indS0S1_dirwk])/2.0/E.mesD_b[indS0S1_dirwk]
            T0101 = gms(E.N01_b[indS0S1_dirwk],
                        E.N01_b[indS0S1_dirwk])/2.0/E.mesD_b[indS0S1_dirwk]
            TKsKs = gms(E.NKs_b[indS0S1_dirwk],
                        E.NKs_b[indS0S1_dirwk])/2.0/E.mesD_b[indS0S1_dirwk]
            # contribution for the primal cell K
            row = conc((row, K, K, K))
            col = conc((col, K, S0, S1))
            val = conc((val, TKsKs, TKs01, -TKs01))
            

            # contribution for the dual cell S0, dual edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, S0, S1))
            val = conc((val, TKs01, T0101, -T0101))
            
            # contribution for the dual cell S0, primal boundary edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, S0, S1))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
            

            # contribution for the dual cell S1, dual edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, S0, S1))
            val = conc((val, -TKs01, -T0101, T0101))
            
            # contribution for the dual cell S1, primal boundary edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, S0, S1))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
           

        # S0 is an unknown but not S1 - dirwk edges
        if len(indS0_dirwk) > 0:
            K = phiC[E.Kbnd[indS0_dirwk]].tolist()
            S0 = phiV[E.bnd[0][indS0_dirwk]].tolist()
            S1 = E.bnd[1][indS0_dirwk].tolist()
            L = indS0_dirwk.tolist()
           

            TKs01 = gms(E.NKs_b[indS0_dirwk],
                        E.N01_b[indS0_dirwk])/2.0/E.mesD_b[indS0_dirwk]
            T0101 = gms(E.N01_b[indS0_dirwk],
                        E.N01_b[indS0_dirwk])/2.0/E.mesD_b[indS0_dirwk]
            TKsKs = gms(E.NKs_b[indS0_dirwk],
                        E.NKs_b[indS0_dirwk])/2.0/E.mesD_b[indS0_dirwk]
            # contribution for the primal cell K
            row = conc((row, K, K))
            col = conc((col, K, S0))
            val = conc((val, TKsKs, TKs01))
            
            # contribution for the dual cell S0, dual edges
            row = conc((row, S0, S0))
            col = conc((col, K, S0))
            val = conc((val, TKs01, T0101))
            
            # contribution for the dual cell S0, primal boundary edges
            row = conc((row, S0, S0))
            col = conc((col, K, S0))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01))
            
        # contribution for the dual cell S1, dual edges
        # contribution for the dual cell S1, primal boundary edges
        # S1 in unknowns but not S0 - dirwk edges
        if len(indS1_dirwk) > 0:
            K = phiC[E.Kbnd[indS1_dirwk]].tolist()
            S0 = E.bnd[0][indS1_dirwk].tolist()
            S1 = phiV[E.bnd[1][indS1_dirwk]].tolist()
            L = indS1_dirwk.tolist()
           

            TKs01 = gms(E.NKs_b[indS1_dirwk],
                        E.N01_b[indS1_dirwk])/2.0/E.mesD_b[indS1_dirwk]
            T0101 = gms(E.N01_b[indS1_dirwk],
                        E.N01_b[indS1_dirwk])/2.0/E.mesD_b[indS1_dirwk]
            TKsKs = gms(E.NKs_b[indS1_dirwk],
                        E.NKs_b[indS1_dirwk])/2.0/E.mesD_b[indS1_dirwk]
            # contribution for the primal cell K
            row = conc((row, K, K))
            col = conc((col, K, S1))
            val = conc((val, TKsKs, -TKs01))
           
            # contribution for the dual cell S0, dual edges

            # contribution for the dual cell S0, primal boundary edges

            # contribution for the dual cell S1, dual edges
            row = conc((row, S1, S1))
            col = conc((col, K, S1))
            val = conc((val, -TKs01, T0101))
            
            # contribution for the dual cell S1, primal boundary edges
            row = conc((row, S1, S1))
            col = conc((col, K, S1))
            val = conc((val, 0.5*TKsKs, -0.5*TKs01))
            
    # --------------------------------------------------------
    # -------------Strong Dirichlet edges --------------------
    # --------------------------------------------------------
    if 'dirstr' in M_bnd.keys():
        # S0 and S1 are unknowns dirstr edge
        if len(indS0S1_dirstr) > 0:
            K = phiC[E.Kbnd[indS0S1_dirstr]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_dirstr]].tolist()
            S1 = phiV[E.bnd[1][indS0S1_dirstr]].tolist()
            L = indS0S1_dirstr.tolist()
            

            TKs01 = gms(E.NKs_b[indS0S1_dirstr],
                        E.N01_b[indS0S1_dirstr])/2.0/E.mesD_b[indS0S1_dirstr]
            T0101 = gms(E.N01_b[indS0S1_dirstr],
                        E.N01_b[indS0S1_dirstr])/2.0/E.mesD_b[indS0S1_dirstr]
            TKsKs = gms(E.NKs_b[indS0S1_dirstr],
                        E.NKs_b[indS0S1_dirstr])/2.0/E.mesD_b[indS0S1_dirstr]
            # contribution for the primal cell
            row = conc((row, K, K, K))
            col = conc((col, K, S0, S1))
            val = conc((val, TKsKs, TKs01, -TKs01))
            

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, S0, S1))
            val = conc((val, TKs01, T0101, -T0101))
            
            # contribution for the dual cell S0 , primal boundary edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, S0, S1))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
           
            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, S0, S1))
            val = conc((val, -TKs01, -T0101, T0101))
            
            # contribution for the dual cell S1, primal boundary edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, S0, S1))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
            
        # S0 unknowns but not S1 dirstr edge

        if len(indS0_dirstr) > 0:
            K = phiC[E.Kbnd[indS0_dirstr]].tolist()
            S0 = phiV[E.bnd[0][indS0_dirstr]].tolist()
            S1 = E.bnd[1][indS0_dirstr].tolist()
            L = indS0_dirstr.tolist()
            

            TKs01 = gms(E.NKs_b[indS0_dirstr],
                        E.N01_b[indS0_dirstr])/2.0/E.mesD_b[indS0_dirstr]
            T0101 = gms(E.N01_b[indS0_dirstr],
                        E.N01_b[indS0_dirstr])/2.0/E.mesD_b[indS0_dirstr]
            TKsKs = gms(E.NKs_b[indS0_dirstr],
                        E.NKs_b[indS0_dirstr])/2.0/E.mesD_b[indS0_dirstr]
            # contribution for the primal cell
            row = conc((row, K, K))
            col = conc((col, K, S0))
            val = conc((val, TKsKs, TKs01))
            

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0))
            col = conc((col, K, S0))
            val = conc((val, TKs01, T0101))
           
            # contribution for the dual cell S0 , primal boundary edges
            row = conc((row, S0, S0))
            col = conc((col, K, S0))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01))
            
            # contribution for the dual cell S1 , dual edges

            # contribution for the dual cell S1, primal boundary edges

        # S1 unknowns but not S0 - dirstr edge
        if len(indS1_dirstr) > 0:
            K = phiC[E.Kbnd[indS1_dirstr]].tolist()
            S0 = E.bnd[0][indS1_dirstr].tolist()
            S1 = phiV[E.bnd[1][indS1_dirstr]].tolist()
            L = indS1_dirstr.tolist()
           

            TKs01 = gms(E.NKs_b[indS1_dirstr],
                        E.N01_b[indS1_dirstr])/2.0/E.mesD_b[indS1_dirstr]
            T0101 = gms(E.N01_b[indS1_dirstr],
                        E.N01_b[indS1_dirstr])/2.0/E.mesD_b[indS1_dirstr]
            TKsKs = gms(E.NKs_b[indS1_dirstr],
                        E.NKs_b[indS1_dirstr])/2.0/E.mesD_b[indS1_dirstr]
            # contribution for the primal cell
            row = conc((row, K, K))
            col = conc((col, K, S1))
            val = conc((val, TKsKs, -TKs01))
           
            # contribution for the dual cell S0 , dual edges

            # contribution for the dual cell S0 , primal boundary edges

            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1))
            col = conc((col, K, S1))
            val = conc((val, -TKs01, T0101))
           
            # contribution for the dual cell S1, primal boundary edges
            row = conc((row, S1, S1))
            col = conc((col, K, S1))
            val = conc((val, 0.5*TKsKs, -0.5*TKs01))
            
        # neither S0 or S1 are unknowns dirstr edge
        if len(ind_dirstr) > 0:
            K = phiC[E.Kbnd[ind_dirstr]].tolist()
            S0 = E.bnd[0][ind_dirstr].tolist()
            S1 = E.bnd[1][ind_dirstr].tolist()
            L = ind_dirstr.tolist()
            

            TKs01 = gms(E.NKs_b[ind_dirstr],
                        E.N01_b[ind_dirstr])/2.0/E.mesD_b[ind_dirstr]
            T0101 = gms(E.N01_b[ind_dirstr],
                        E.N01_b[ind_dirstr])/2.0/E.mesD_b[ind_dirstr]
            TKsKs = gms(E.NKs_b[ind_dirstr],
                        E.NKs_b[ind_dirstr])/2.0/E.mesD_b[ind_dirstr]
            # contribution for the primal cell
            row = conc((row, K))
            col = conc((col, K))
            val = conc((val, TKsKs))
            
            # contribution for the dual cell S0 , dual edges

            # contribution for the dual cell S0 , primal boundary edges

            # contribution for the dual cell S1 , dual edges

            # contribution for the dual cell S1, primal boundary edges

# --------------------------------------------------------------
# -------------------------Neumann edges -----------------------
# --------------------------------------------------------------
    if 'neu' in M_bnd.keys():
        # S0 and S1 are unknowns neu edge
        if len(indS0S1_neu) > 0:
            K = phiC[E.Kbnd[indS0S1_neu]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_neu]].tolist()
            S1 = phiV[E. bnd[1][indS0S1_neu]].tolist()
            L = indS0S1_neu.tolist()
            

            TKs01 = gms(E.NKs_b[indS0S1_neu],
                        E.N01_b[indS0S1_neu])/2.0/E.mesD_b[indS0S1_neu]
            T0101 = gms(E.N01_b[indS0S1_neu],
                        E.N01_b[indS0S1_neu])/2.0/E.mesD_b[indS0S1_neu]
            TKsKs = gms(E.NKs_b[indS0S1_neu],
                        E.NKs_b[indS0S1_neu])/2.0/E.mesD_b[indS0S1_neu]
            # contribution for the primal cell

           

            # contribution for the dual cell S0 , dual edges
            v = T0101-TKs01**2/TKsKs
            row = conc((row, S0, S0))
            col = conc((col, S0, S1))
            val = conc((val, v, -v))
           
            # contribution for the dual cell S0 , primal boundary edges

            
            # contribution for the dual cell S1 , dual edges
            v = T0101-TKs01**2/TKsKs
            row = conc((row, S1, S1))
            col = conc((col, S0, S1))
            val = conc((val, -v, v))
            
            # contribution for the dual cell S1, primal boundary edges
           
    # S0 unknowns but not neu edge
        if len(indS0_neu) > 0:
            K = phiC[E.Kbnd[indS0_neu]].tolist()
            S0 = phiV[E.bnd[0][indS0_neu]].tolist()
            S1 = E. bnd[1][indS0_neu].tolist()
            L = indS0_neu.tolist()
           

            TKs01 = gms(E.NKs_b[indS0_neu],
                        E.N01_b[indS0_neu])/2.0/E.mesD_b[indS0_neu]
            T0101 = gms(E.N01_b[indS0_neu],
                        E.N01_b[indS0_neu])/2.0/E.mesD_b[indS0_neu]
            TKsKs = gms(E.NKs_b[indS0_neu],
                        E.NKs_b[indS0_neu])/2.0/E.mesD_b[indS0_neu]
            # contribution for the primal cell

           

            # contribution for the dual cell S0 , dual edges
            v = T0101-TKs01**2/TKsKs
            row = conc((row, S0))
            col = conc((col, S0))
            val = conc((val, v))
           
            # contribution for the dual cell S0 , primal boundary edges

           
            # contribution for the dual cell S1 , dual edges

            # contribution for the dual cell S1, primal boundary edges

    # S1 are unknowns but not S0 neu edge
        if len(indS1_neu) > 0:
            K = phiC[E.Kbnd[indS1_neu]].tolist()
            S0 = E.bnd[0][indS1_neu].tolist()
            S1 = phiV[E. bnd[1][indS1_neu]].tolist()
            L = indS1_neu.tolist()
           

            TKs01 = gms(E.NKs_b[indS1_neu],
                        E.N01_b[indS1_neu])/2.0/E.mesD_b[indS1_neu]
            T0101 = gms(E.N01_b[indS1_neu],
                        E.N01_b[indS1_neu])/2.0/E.mesD_b[indS1_neu]
            TKsKs = gms(E.NKs_b[indS1_neu],
                        E.NKs_b[indS1_neu])/2.0/E.mesD_b[indS1_neu]
            # contribution for the primal cell

           

            # contribution for the dual cell S0 , dual edges

            # contribution for the dual cell S0 , primal boundary edges

            # contribution for the dual cell S1 , dual edges
            v = T0101-TKs01**2/TKsKs
            row = conc((row, S1))
            col = conc((col, S1))
            val = conc((val, v))
           
            # contribution for the dual cell S1, primal boundary edges

            

# -------------------------------------------------------------
# -------------------------Robin edges ------------------------
# -------------------------------------------------------------
    if 'robin' in M_bnd.keys():
        p = M_bnd['robin'][2][0]
    # S0 and S1 are unknowns robin edge
        if len(indS0S1_robin) > 0:
            K = phiC[E.Kbnd[indS0S1_robin]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_robin]].tolist()
            S1 = phiV[E. bnd[1][indS0S1_robin]].tolist()
            L = phiC_bnd[indS0S1_robin].tolist()
            

            TKs01 = gms(E.NKs_b[indS0S1_robin],
                        E.N01_b[indS0S1_robin])/2.0/E.mesD_b[indS0S1_robin]
            T0101 = gms(E.N01_b[indS0S1_robin],
                        E.N01_b[indS0S1_robin])/2.0/E.mesD_b[indS0S1_robin]
            TKsKs = gms(E.NKs_b[indS0S1_robin],
                        E.NKs_b[indS0S1_robin])/2.0/E.mesD_b[indS0S1_robin]
            # contribution for the primal cell K
            row = conc((row, K, K, K, K))
            col = conc((col, K, L, S0, S1))
            val = conc((val, TKsKs, -TKsKs, TKs01, -TKs01))

            # contribution for the primal cell L - gradu.N+pu=g
            row = conc((row, L, L, L, L, L))
            col = conc((col, K, L, L, S0, S1))
            val = conc((val, -TKsKs, TKsKs, p*E.mes_b[indS0S1_robin],
                        -TKs01, TKs01))

           

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0, S0, S0))
            col = conc((col, K, L, S0, S1))
            val = conc((val, TKs01, -TKs01, T0101, -T0101))

            # contribution for the dual cell S0 , primal boundary edges
            row = conc((row, S0, S0, S0, S0))
            col = conc((col, K, L, S0, S1))
            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))

            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1, S1, S1))
            col = conc((col, K, L, S0, S1))
            val = conc((val, -TKs01, TKs01, -T0101, T0101))

            # contribution for the dual cell S1 , primal boundary edges
            row = conc((row, S1, S1, S1, S1))
            col = conc((col, K, L, S0, S1))
            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))

        # S0 unknowns but not robin edge
        if len(indS0_robin) > 0:
            K = phiC[E.Kbnd[indS0_robin]].tolist()
            S0 = phiV[E.bnd[0][indS0_robin]].tolist()
            S1 = E. bnd[1][indS0_robin].tolist()
            L = phiC_bnd[indS0_robin].tolist()
            

            TKs01 = gms(E.NKs_b[indS0_robin],
                        E.N01_b[indS0_robin])/2.0/E.mesD_b[indS0_robin]
            T0101 = gms(E.N01_b[indS0_robin],
                        E.N01_b[indS0_robin])/2.0/E.mesD_b[indS0_robin]
            TKsKs = gms(E.NKs_b[indS0_robin],
                        E.NKs_b[indS0_robin])/2.0/E.mesD_b[indS0_robin]
            # contribution for the primal cell K
            row = conc((row, K, K, K))
            col = conc((col, K, L, S0))
            val = conc((val, TKsKs, -TKsKs, TKs01))
           

            # contribution for the primal cell L - gradu.N+pu=g
            row = conc((row, L, L, L, L))
            col = conc((col, K, L, L, S0))
            val = conc((val, -TKsKs, TKsKs, p*E.mes_b[indS0_robin], -TKs01))
           

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, L, S0))
            val = conc((val, TKs01, -TKs01, T0101))
            

            # contribution for the dual cell S0 , primal boundary edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, L, S0))
            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, 0.5*TKs01))
            
        # contribution for the dual cell S1 , dual edges
        # contribution for the dual cell S1 , primal boundary edges
        # S1 are unknowns but not S0 neu edge
        if len(indS1_robin) > 0:
            K = phiC[E.Kbnd[indS1_robin]].tolist()
            S0 = E.bnd[0][indS1_robin].tolist()
            S1 = phiV[E. bnd[1][indS1_robin]].tolist()
            L = phiC_bnd[indS1_robin].tolist()
           

            TKs01 = gms(E.NKs_b[indS1_robin],
                        E.N01_b[indS1_robin])/2.0/E.mesD_b[indS1_robin]
            T0101 = gms(E.N01_b[indS1_robin],
                        E.N01_b[indS1_robin])/2.0/E.mesD_b[indS1_robin]
            TKsKs = gms(E.NKs_b[indS1_robin],
                        E.NKs_b[indS1_robin])/2.0/E.mesD_b[indS1_robin]
            # contribution for the primal cell K
            row = conc((row, K, K, K))
            col = conc((col, K, L, S1))
            val = conc((val, TKsKs, -TKsKs, -TKs01))
            

            # contribution for the primal cell L - gradu.N+pu=g
            row = conc((row, L, L, L, L))
            col = conc((col, K, L, L, S1))
            val = conc((val, -TKsKs, TKsKs, p*E.mes_b[indS1_robin], TKs01))
            

            # contribution for the dual cell S0 , dual edges
            # contribution for the dual cell S0 , primal boundary edges
            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, L, S1))
            val = conc((val, -TKs01, TKs01, T0101))
           

            # contribution for the dual cell S1 , primal boundary edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, L, S1))
            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, -0.5*TKs01))
            

# --------------------------------------------------------------
# -------------------------Ventcell edges ----------------------
# --------------------------------------------------------------
    if 'Ventcell' in M_bnd.keys():
        p = M_bnd['Ventcell'][2][0]
        q = M_bnd['Ventcell'][2][1]
    # S0 and S1 are unknowns ventcell edge
        if len(indS0S1_ventcell) > 0:
            K = phiC[E.Kbnd[indS0S1_ventcell]].tolist()
            L = phiC_bnd[indS0S1_ventcell].tolist()
            S0 = phiV[E.bnd[0][indS0S1_ventcell]].tolist()
            S1 = phiV[E. bnd[1][indS0S1_ventcell]].tolist()

            phiS0 = phiV_bnd[E.bnd[0][indS0S1_ventcell]].tolist()
            phiS1 = phiV_bnd[E.bnd[1][indS0S1_ventcell]].tolist()

            

            TKs01 = gms(E.NKs_b[indS0S1_ventcell],
                        E.N01_b[indS0S1_ventcell])/2.0/E.mesD_b[indS0S1_ventcell]
            T0101 = gms(E.N01_b[indS0S1_ventcell],
                        E.N01_b[indS0S1_ventcell])/2.0/E.mesD_b[indS0S1_ventcell]
            TKsKs = gms(E.NKs_b[indS0S1_ventcell],
                        E.NKs_b[indS0S1_ventcell])/2.0/E.mesD_b[indS0S1_ventcell]
            # contribution for the primal cell K
            row = conc((row, K, K, K, K))
            col = conc((col, K, L, S0, S1))
            val = conc((val, TKsKs, -TKsKs, TKs01, -TKs01))

            # contribution for the primal cell L - gradu.N
            row = conc((row, L, L, L, L))
            col = conc((col, K, L, S0, S1))
            val = conc((val, -TKsKs, TKsKs, -TKs01, TKs01))
            # contribution for the primal cell Lambda u
            row = conc((row, L))
            col = conc((col, L))
            val = conc((val, p*E.mes_b[indS0S1_ventcell]))
            

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0, S0, S0))
            col = conc((col, K, L, S0, S1))
            val = conc((val, TKs01, -TKs01, T0101, -T0101))

            # contribution for the dual cell S0 , primal boundary edges
            v = 0.5+0.0*indS0S1_ventcell
            row = conc((row, S0))
            col = conc((col, phiS0))
            val = conc((val, -v))

            # contribution for the flux phiS0
            row = conc((row, phiS0, phiS0))
            col = conc((col, phiS0, S0))
            val = conc((val, v, 0.5*p*E.mes_b[indS0S1_ventcell]))
            
            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1, S1, S1))
            col = conc((col, K, L, S0, S1))
            val = conc((val, -TKs01, TKs01, -T0101, T0101))

            # contribution for the dual cell S1 , primal boundary edges
            v = 0.5+0.0*indS0S1_ventcell
            row = conc((row, S1))
            col = conc((col, phiS1))
            val = conc((val, -v))

            # contribution for the flux phiS1
            row = conc((row, phiS1, phiS1))
            col = conc((col, phiS1, S1))
            val = conc((val, v, 0.5*p*E.mes_b[indS0S1_ventcell]))
            
        # S0 are unknowns but not S1 ventcell edge
        if len(indS0_ventcell) > 0:
            K = phiC[E.Kbnd[indS0_ventcell]].tolist()
            L = phiC_bnd[indS0_ventcell].tolist()
            S0 = phiV[E.bnd[0][indS0_ventcell]].tolist()
            S1 = E. bnd[1][indS0_ventcell].tolist()

            phiS0 = phiV_bnd[E.bnd[0][indS0_ventcell]].tolist()

            
            TKs01 = gms(E.NKs_b[indS0_ventcell],
                        E.N01_b[indS0_ventcell])/2.0/E.mesD_b[indS0_ventcell]
            T0101 = gms(E.N01_b[indS0_ventcell],
                        E.N01_b[indS0_ventcell])/2.0/E.mesD_b[indS0_ventcell]
            TKsKs = gms(E.NKs_b[indS0_ventcell],
                        E.NKs_b[indS0_ventcell])/2.0/E.mesD_b[indS0_ventcell]
            # contribution for the primal cell K
            row = conc((row, K, K, K))
            col = conc((col, K, L, S0))
            val = conc((val, TKsKs, -TKsKs, TKs01))
            
            # contribution for the primal cell L - gradu.N
            row = conc((row, L, L, L))
            col = conc((col, K, L, S0))
            val = conc((val, -TKsKs, TKsKs, -TKs01))
            

            # contribution for the primal cell Lambda u
            row = conc((row, L))
            col = conc((col, L))
            val = conc((val, p*E.mes_b[indS0_ventcell]))
           
            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, L, S0))
            val = conc((val, TKs01, -TKs01, T0101))
            
            # contribution for the dual cell S0 , primal boundary edges
            v = 0.5+0.0*indS0_ventcell
            row = conc((row, S0))
            col = conc((col, phiS0))
            val = conc((val, -v))

            # contribution for the flux phiS0
            row = conc((row, phiS0, phiS0))
            col = conc((col, phiS0, S0))
            val = conc((val, v, 0.5*p*E.mes_b[indS0_ventcell]))
           
        # contribution for the dual cell S1 , dual edges
        # contribution for the flux phiS1
        # contribution for the dual cell S1 , primal boundary edges
        # S1 are unknowns but not ventcell edge
        if len(indS1_ventcell) > 0:
            K = phiC[E.Kbnd[indS1_ventcell]].tolist()
            L = phiC_bnd[indS1_ventcell].tolist()
            S0 = E.bnd[0][indS1_ventcell].tolist()
            S1 = phiV[E.bnd[1][indS1_ventcell]].tolist()

            phiS1 = phiV_bnd[E.bnd[1][indS1_ventcell]].tolist()

            

            TKs01 = gms(E.NKs_b[indS1_ventcell],
                        E.N01_b[indS1_ventcell])/2.0/E.mesD_b[indS1_ventcell]
            T0101 = gms(E.N01_b[indS1_ventcell],
                        E.N01_b[indS1_ventcell])/2.0/E.mesD_b[indS1_ventcell]
            TKsKs = gms(E.NKs_b[indS1_ventcell],
                        E.NKs_b[indS1_ventcell])/2.0/E.mesD_b[indS1_ventcell]
            # contribution for the primal cell K
            row = conc((row, K, K, K))
            col = conc((col, K, L, S1))
            val = conc((val, TKsKs, -TKsKs, -TKs01))
           
            # contribution for the primal cell L - gradu.N
            row = conc((row, L, L, L))
            col = conc((col, K, L, S1))
            val = conc((val, -TKsKs, TKsKs, TKs01))
            
            # contribution for the primal cell Lambda u
            row = conc((row, L))
            col = conc((col, L))
            val = conc((val, p*E.mes_b[indS1_ventcell]))
            
            # contribution for the dual cell S0 , dual edges
            # contribution for the dual cell S0 , primal boundary edges
            # contribution for the flux phiS0
            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, L, S1))
            val = conc((val, -TKs01, TKs01, T0101))
            
            # contribution for the dual cell S1 , primal boundary edges
            v = 0.5+0.0*indS1_ventcell
            row = conc((row, S1))
            col = conc((col, phiS1))
            val = conc((val, -v))
            # contribution for the flux phiS1
            row = conc((row, phiS1, phiS1))
            col = conc((col, phiS1, S1))
            val = conc((val, v, 0.5*p*E.mes_b[indS1_ventcell]))
           

        # diffusive part of the Ventcell condition
        if ninterface > 0:
            for i in range(ninterface):
                ind_edge = M_bnd['Ventcell'][3][i][0]
                ind_vert = M_bnd['Ventcell'][3][i][1]
                # contribution on the primal boudary edge interfaces internes
                ne = len(ind_edge)
                L = phiC_bnd[ind_edge].tolist()
                v = 2.0*q/(E.mes_b[ind_edge[:ne-1]]+E.mes_b[ind_edge[1:]])
                row = conc((row, L[:ne-1], L[:ne-1], L[1:], L[1:]))
                col = conc((col, L[:ne-1], L[1:], L[:ne-1], L[1:]))
                val = conc((val, v, -v, -v, v))
                # contribution on the primal boudary edge interfaces externes
                ind = [0, ne-1]
                L = phiC_bnd[ind_edge[ind]].tolist()
                v = 2.0*q/(E.mes_b[ind_edge[ind]])
                row = conc((row, L))
                col = conc((col, L))
                val = conc((val, v))

#                S0 = ind_vert[0]
#                Send = ind_vert[-1]
#                Lb = []
#                vb = []
#                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[S0] < 0):
#                    Lb.append(L[0])
#                    vb.append(M_bnd['dirstr'][1][1][S0]*2*q
#                              / (E.mes_b[ind_edge[0]]))
#                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[Send] < 0):
#                    Lb.append(L[1])
#                    vb.append(M_bnd['dirstr'][1][1][Send]*2*q
#                              / (E.mes_b[ind_edge[-1]]))
#
#                row_rhs = conc((row_rhs, Lb))
#                val_rhs = conc((val_rhs, vb))

                # contribution on the dual boundary edge
                # assumption first and last vertex are not ventcell vertex
                phiS = phiV_bnd[ind_vert[1:-1]].tolist()
                S = phiV[ind_vert[1:-1]].tolist()
                v = q/E.mes_b[ind_edge]
                row = conc((row, phiS[:], phiS[:-1], phiS[1:], phiS[:]))
                col = conc((col, S[:], S[1:], S[:-1], S[:]))
                val = conc((val, v[1:], -v[1:-1], -v[1:-1], v[:-1]))

#                phib = []
#                vb = []
#                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[S0] < 0):
#                    phib.append(phiS[0])
#                    vb.append(M_bnd['dirstr'][1][1][S0]*q
#                              / (E.mes_b[ind_edge[0]]))
#                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[Send] < 0):
#                    phib.append(phiS[-1])
#                    vb.append(M_bnd['dirstr'][1][1][Send]*q
#                              / (E.mes_b[ind_edge[-1]]))
#
#                row_rhs = conc((row_rhs, phib))
#                val_rhs = conc((val_rhs, vb))

    return (row, col, val)

#==============================================================================

def DDFVanisotropic(E, M_bnd, D_bnd, Adiff):
    """DDFVanisotropic(E, nu)

    computes the matrix discretization of the operator -div(A grad) via the
    DDFV finite volume scheme.

    parameters : E a DDFVMesh object, nu a constant
    returns : a triple row, col, val such that the coefficient of the matrix
        is non zero only if it
    """
    if not E.isadmissible():
        raise TypeError('E does not have the right structure for this scheme')

    # initialization
    row = np.empty(0, dtype='int')
    col = np.empty(0, dtype='int')
    val = np.empty(0, dtype='float')
    row_rhs = np.empty(0, dtype='int')
    val_rhs = np.empty(0, dtype='float')
    # numbering
    phiC, phiV, phiC_bnd, phiV_bnd = D_bnd
    # _____________________________________
    # Inner edges
    # _____________________________________
    # indS0S1 list of inner edges such that S0, S1 both are unknowns
    indS0S1_i = np.where((phiV[E.inner[0]] > -1)*(phiV[E.inner[1]] > -1))
    # indS0 list of inner edges such that S0 are unknowns but not S1
    indS0_i = np.where((phiV[E.inner[0]] > -1)*(phiV[E.inner[1]] <= -1))
    # indS1 list of inner edges such that S1 are unknowns but not S0
    indS1_i = np.where((phiV[E.inner[0]] <= -1)*(phiV[E.inner[1]] > -1))
    # ind list of inner edges such that neither S0 nor S1 are unknowns
    ind_i = np.where((phiV[E.inner[0]] <= -1)*(phiV[E.inner[1]] <= -1))
    # ----------------------------------------
    # S0 et S1 unknowns
    if len(indS0S1_i[0]) > 0:
        K = phiC[E.Kin[indS0S1_i]].tolist()
        L = phiC[E.Lin[indS0S1_i]].tolist()
        S0 = phiV[E.inner[0][indS0S1_i]].tolist()
        S1 = phiV[E.inner[1][indS0S1_i]].tolist()
        TKLKL = gms(gmmv(Adiff(E.xs_i[indS0S1_i]), E.NKL_i[indS0S1_i]),
                    E.NKL_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        TKL01 = gms(gmmv(Adiff(E.xs_i[indS0S1_i]), E.NKL_i[indS0S1_i]),
                    E.N01_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        T0101 = gms(gmmv(Adiff(E.xs_i[indS0S1_i]), E.N01_i[indS0S1_i]),
                    E.N01_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        # Equation for K
        row = conc((row, K, K, K, K))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKLKL, -TKLKL, TKL01, - TKL01))
        # Equation for L
        row = conc((row, L, L, L, L))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKLKL, TKLKL, -TKL01, TKL01))
        # Equation for S0
        row = conc((row, S0, S0, S0, S0))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKL01, -TKL01, T0101, -T0101))
        # Equation for S1
        row = conc((row, S1, S1, S1, S1))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKL01, TKL01, -T0101, T0101))
    # ---------------------------------------------
    # S0 unknowns
    if len(indS0_i[0]) > 0:
        K = phiC[E.Kin[indS0_i]].tolist()
        L = phiC[E.Lin[indS0_i]].tolist()
        S0 = phiV[E.inner[0][indS0_i]].tolist()
        S1 = E.inner[1][indS0_i]

        TKLKL = gms(gmmv(Adiff(E.xs_i[indS0_i]), E.NKL_i[indS0_i]),
                    E.NKL_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        TKL01 = gms(gmmv(Adiff(E.xs_i[indS0_i]), E.NKL_i[indS0_i]),
                    E.N01_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        T0101 = gms(gmmv(Adiff(E.xs_i[indS0_i]), E.N01_i[indS0_i]),
                    E.N01_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        # Equation for K
        row = conc((row, K, K, K))
        col = conc((col, K, L, S0))
        val = conc((val, TKLKL, -TKLKL, TKL01))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S1]*TKL01
            row_rhs = conc((row_rhs, K))
            val_rhs = conc((val_rhs, v))
        # Equation for L
        row = conc((row, L, L, L))
        col = conc((col, K, L, S0))
        val = conc((val, -TKLKL, TKLKL, -TKL01))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S1]*TKL01
            row_rhs = conc((row_rhs, L))
            val_rhs = conc((val_rhs, -v))
        # Equation for S0
        row = conc((row, S0, S0, S0))
        col = conc((col, K, L, S0))
        val = conc((val, TKL01, -TKL01, T0101))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S1]*T0101
            row_rhs = conc((row_rhs, S0))
            val_rhs = conc((val_rhs, v))
    # -----------------------------------------------
    # S1 unknowns
    if len(indS1_i[0]) > 0:
        K = phiC[E.Kin[indS1_i]].tolist()
        L = phiC[E.Lin[indS1_i]].tolist()
        S0 = E.inner[0][indS1_i]
        S1 = phiV[E.inner[1][indS1_i]].tolist()

        TKLKL = gms(gmmv(Adiff(E.xs_i[indS1_i]), E.NKL_i[indS1_i]),
                    E.NKL_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        TKL01 = gms(gmmv(Adiff(E.xs_i[indS1_i]), E.NKL_i[indS1_i]),
                    E.N01_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        T0101 = gms(gmmv(Adiff(E.xs_i[indS1_i]), E.N01_i[indS1_i]),
                    E.N01_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        # Equation for K
        row = conc((row, K, K, K))
        col = conc((col, K, L, S1))
        val = conc((val, TKLKL, -TKLKL, -TKL01))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S0]*TKL01
            row_rhs = conc((row_rhs, K))
            val_rhs = conc((val_rhs, -v))
        # Equation for L
        row = conc((row, L, L, L))
        col = conc((col, K, L, S1))
        val = conc((val, -TKLKL, TKLKL, TKL01))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S0]*TKL01
            row_rhs = conc((row_rhs, L))
            val_rhs = conc((val_rhs, v))
        # Equation for S1
        row = conc((row, S1, S1, S1))
        col = conc((col, K, L, S1))
        val = conc((val, -TKL01, TKL01, T0101))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S0]*T0101
            row_rhs = conc((row_rhs, S1))
            val_rhs = conc((val_rhs, v))
    # S0 and S1 not unknowns
    if len(ind_i[0]) > 0:
        K = phiC[E.Kin[ind_i]].tolist()
        L = phiC[E.Lin[ind_i]].tolist()
        S0 = E.inner[0][ind_i]
        S1 = E.inner[1][ind_i]

        TKLKL = gms(gmmv(Adiff(E.xs_i[ind_i]), E.NKL_i[ind_i]),
                    E.NKL_i[ind_i])/2.0/E.mesD_i[ind_i]
        TKL01 = gms(gmmv(Adiff(E.xs_i[ind_i]), E.NKL_i[ind_i]),
                    E.N01_i[ind_i])/2.0/E.mesD_i[ind_i]
        T0101 = gms(gmmv(Adiff(E.xs_i[ind_i]), E.N01_i[ind_i]),
                    E.N01_i[ind_i])/2.0/E.mesD_i[ind_i]
        # Equation for K
        row = conc((row, K, K))
        col = conc((col, K, L))
        val = conc((val, TKLKL, -TKLKL))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S0]*TKL01
            row_rhs = conc((row_rhs, K))
            val_rhs = conc((val_rhs, -v))
            v = M_bnd['dirstr'][1][1][S1]*TKL01
            row_rhs = conc((row_rhs, K))
            val_rhs = conc((val_rhs, v))
        # Equation for L
        row = conc((row, L, L))
        col = conc((col, K, L))
        val = conc((val, -TKLKL, TKLKL))

        if len(M_bnd['dirstr'][1]) > 1:
            v = M_bnd['dirstr'][1][1][S0]*TKL01
            row_rhs = conc((row_rhs, L))
            val_rhs = conc((val_rhs, v))
            v = M_bnd['dirstr'][1][1][S1]*TKL01
            row_rhs = conc((row_rhs, L))
            val_rhs = conc((val_rhs, -v))

    # ________________________________________________________
    # Boundary edges
    # ___________________________________________________________
    # indS0S1_ list of boundary edges such that S0, S1 both are unknowns
    # indS0_ list of boundary edges such that S0 are unknowns but not S1
    # indS1_ list of boundary edges such that S1 are unknowns but not S0
    # ind_ list of boundary edges such that neither S0 nor S1 are unknown
    # can only append in dirstr

    if 'dirstr' in M_bnd.keys():
        indS0S1_dirstr=np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])
        ind_dirstr = np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirstr'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] <= -1)])
        print('indS0S1_dirstr', indS0S1_dirstr)
        print('indS0_dirstr', indS0_dirstr)
        print('indS1_dirstr', indS1_dirstr)
        print('ind_dirstr', ind_dirstr)
    if 'dirwk' in M_bnd.keys():
        indS0S1_dirwk=np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirwk'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_dirwk=np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirwk'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_dirwk=np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['dirwk'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

    if 'neu' in M_bnd.keys():
        indS0S1_neu=np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['neu'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_neu=np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['neu'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_neu=np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['neu'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

    if 'robin' in M_bnd.keys():
        indS0S1_robin=np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['robin'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_robin=np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['robin'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_robin=np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['robin'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

    if 'Ventcell' in M_bnd.keys():
        indS0S1_ventcell=np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['Ventcell'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] > -1)])
        indS0_ventcell=np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['Ventcell'][0][0])*(phiV[E.bnd[0][e]] > -1)*(phiV[E.bnd[1][e]] <= -1)])
        indS1_ventcell=np.array([e for e in np.arange(E.nbnd) if (e in M_bnd['Ventcell'][0][0])*(phiV[E.bnd[0][e]] <= -1)*(phiV[E.bnd[1][e]] > -1)])

        ninterface = M_bnd['Ventcell'][2][2]

    # -------------------------------------------
    # -------------Weak Dirichlet edges ---------
    # -------------------------------------------
    if 'dirwk' in M_bnd.keys():
        # S0 and S1 are unknowns dirwk edge

        if len(indS0S1_dirwk) > 0:
            K = phiC[E.Kbnd[indS0S1_dirwk]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_dirwk]].tolist()
            S1 = phiV[E.bnd[1][indS0S1_dirwk]].tolist()
            L = indS0S1_dirwk.tolist()
            if len(M_bnd['dirwk'][0]) > 1:
                uL = M_bnd['dirwk'][0][1][L]

            TKs01 = gms(gmmv(Adiff(E.xs_b[indS0S1_dirwk]),
                             E.NKs_b[indS0S1_dirwk]),
                        E.N01_b[indS0S1_dirwk])/2.0/E.mesD_b[indS0S1_dirwk]
            T0101 = gms(gmmv(Adiff(E.xs_b[indS0S1_dirwk]),
                             E.N01_b[indS0S1_dirwk]),
                        E.N01_b[indS0S1_dirwk])/2.0/E.mesD_b[indS0S1_dirwk]
            TKsKs = gms(gmmv(Adiff(E.xs_b[indS0S1_dirwk]),
                             E.NKs_b[indS0S1_dirwk]),
                        E.NKs_b[indS0S1_dirwk])/2.0/E.mesD_b[indS0S1_dirwk]
            # contribution for the primal cell K
            row = conc((row, K, K, K))
            col = conc((col, K, S0, S1))
            val = conc((val, TKsKs, TKs01, -TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0, dual edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, S0, S1))
            val = conc((val, TKs01, T0101, -T0101))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0, primal boundary edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, S0, S1))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))

            # contribution for the dual cell S1, dual edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, S0, S1))
            val = conc((val, -TKs01, -T0101, T0101))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            # contribution for the dual cell S1, primal boundary edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, S0, S1))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))

        # S0 is an unknown but not S1 - dirwk edges
        if len(indS0_dirwk) > 0:
            K = phiC[E.Kbnd[indS0_dirwk]].tolist()
            S0 = phiV[E.bnd[0][indS0_dirwk]].tolist()
            S1 = E.bnd[1][indS0_dirwk].tolist()
            L = indS0_dirwk.tolist()
            if len(M_bnd['dirwk'][0]) > 1:
                uL = M_bnd['dirwk'][0][1][L]
            if len(M_bnd['dirstr'][1]) > 1:
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(gmmv(Adiff(E.xs_b[indS0_dirwk]), E.NKs_b[indS0_dirwk]),
                        E.N01_b[indS0_dirwk])/2.0/E.mesD_b[indS0_dirwk]
            T0101 = gms(gmmv(Adiff(E.xs_b[indS0_dirwk]), E.N01_b[indS0_dirwk]),
                        E.N01_b[indS0_dirwk])/2.0/E.mesD_b[indS0_dirwk]
            TKsKs = gms(gmmv(Adiff(E.xs_b[indS0_dirwk]), E.NKs_b[indS0_dirwk]),
                        E.NKs_b[indS0_dirwk])/2.0/E.mesD_b[indS0_dirwk]
            # contribution for the primal cell K
            row = conc((row, K, K))
            col = conc((col, K, S0))
            val = conc((val, TKsKs, TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0, dual edges
            row = conc((row, S0, S0))
            col = conc((col, K, S0))
            val = conc((val, TKs01, T0101))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*T0101
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0, primal boundary edges
            row = conc((row, S0, S0))
            col = conc((col, K, S0))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01))
            if (len(M_bnd['dirwk'][0]) > 1):
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            if (len(M_bnd['dirstr'][1]) > 1):
                v = uS1*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            # contribution for the dual cell S1, dual edges

            # contribution for the dual cell S1, primal boundary edges
        # S1 in nknowns but not S0 - dirwk edges
        if len(indS1_dirwk) > 0:
            K = phiC[E.Kbnd[indS1_dirwk]].tolist()
            S0 = E.bnd[0][indS1_dirwk].tolist()
            S1 = phiV[E.bnd[1][indS1_dirwk]].tolist()
            L = indS1_dirwk.tolist()
            if (len(M_bnd['dirwk'][0]) > 1):
                uL = M_bnd['dirwk'][0][1][L]
            if (len(M_bnd['dirstr'][1]) > 1):
                uS0 = M_bnd['dirstr'][1][1][S0]

            TKs01 = gms(gmmv(Adiff(E.xs_b[indS1_dirwk]), E.NKs_b[indS1_dirwk]),
                        E.N01_b[indS1_dirwk])/2.0/E.mesD_b[indS1_dirwk]
            T0101 = gms(gmmv(Adiff(E.xs_b[indS1_dirwk]), E.N01_b[indS1_dirwk]),
                        E.N01_b[indS1_dirwk])/2.0/E.mesD_b[indS1_dirwk]
            TKsKs = gms(gmmv(Adiff(E.xs_b[indS1_dirwk]), E.NKs_b[indS1_dirwk]),
                        E.NKs_b[indS1_dirwk])/2.0/E.mesD_b[indS1_dirwk]
            # contribution for the primal cell K
            row = conc((row, K, K))
            col = conc((col, K, S1))
            val = conc((val, TKsKs, -TKs01))
            if len(M_bnd['dirwk'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            if (len(M_bnd['dirstr'][1]) > 1):
                v = uS0*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, -v))
            # contribution for the dual cell S0, dual edges

            # contribution for the dual cell S0, primal boundary edges

            # contribution for the dual cell S1, dual edges
            row = conc((row, S1, S1))
            col = conc((col, K, S1))
            val = conc((val, -TKs01, T0101))
            if (len(M_bnd['dirwk'][0]) > 1):
                v = uL*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            if (len(M_bnd['dirstr'][1]) > 1):
                v = uS0*T0101
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S1, primal boundary edges
            row = conc((row, S1, S1))
            col = conc((col, K, S1))
            val = conc((val, 0.5*TKsKs, -0.5*TKs01))
            if (len(M_bnd['dirwk'][0]) > 1):
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))
            if (len(M_bnd['dirstr'][1]) > 1):
                v = uS0*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -0.5*v))
    # --------------------------------------------------------
    # -------------Strong Dirichlet edges --------------------
    # --------------------------------------------------------
    if 'dirstr' in M_bnd.keys():
        # S0 and S1 are unknowns dirstr edge
        if len(indS0S1_dirstr) > 0:
            K = phiC[E.Kbnd[indS0S1_dirstr]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_dirstr]].tolist()
            S1 = phiV[E.bnd[1][indS0S1_dirstr]].tolist()
            L = indS0S1_dirstr.tolist()
            if (len(M_bnd['dirwk'][0]) > 1):
                uL = M_bnd['dirstr'][0][1][L]

            TKs01 = gms(gmmv(Adiff(E.xs_b[indS0S1_dirstr]),
                             E.NKs_b[indS0S1_dirstr]),
                        E.N01_b[indS0S1_dirstr])/2.0/E.mesD_b[indS0S1_dirstr]
            T0101 = gms(gmmv(Adiff(E.xs_b[indS0S1_dirstr]),
                             E.N01_b[indS0S1_dirstr]),
                        E.N01_b[indS0S1_dirstr])/2.0/E.mesD_b[indS0S1_dirstr]
            TKsKs = gms(gmmv(Adiff(E.xs_b[indS0S1_dirstr]),
                             E.NKs_b[indS0S1_dirstr]),
                        E.NKs_b[indS0S1_dirstr])/2.0/E.mesD_b[indS0S1_dirstr]
            # contribution for the primal cell
            row = conc((row, K, K, K))
            col = conc((col, K, S0, S1))
            val = conc((val, TKsKs, TKs01, -TKs01))
            if (len(M_bnd['dirstr'][0]) > 1):
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, S0, S1))
            val = conc((val, TKs01, T0101, -T0101))
            if (len(M_bnd['dirstr'][0]) > 1):
                v = uL*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0 , primal boundary edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, S0, S1))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
            if (len(M_bnd['dirstr'][0]) > 1):
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, S0, S1))
            val = conc((val, -TKs01, -T0101, T0101))
            if (len(M_bnd['dirstr'][0]) > 1):
                v = uL*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            # contribution for the dual cell S1, primal boundary edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, S0, S1))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))
            if (len(M_bnd['dirstr'][0]) > 1):
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))
        # S0 unknowns but not S1 dirstr edge
        if len(indS0_dirstr) > 0:
            K = phiC[E.Kbnd[indS0_dirstr]].tolist()
            S0 = phiV[E.bnd[0][indS0_dirstr]].tolist()
            S1 = E.bnd[1][indS0_dirstr].tolist()
            L = indS0_dirstr.tolist()
            if (len(M_bnd['dirstr'][0]) > 1):
                uL = M_bnd['dirstr'][0][1][L]
            if (len(M_bnd['dirstr'][1]) > 1):
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(gmmv(Adiff(E.xs_b[indS0_dirstr]),
                             E.NKs_b[indS0_dirstr]),
                        E.N01_b[indS0_dirstr])/2.0/E.mesD_b[indS0_dirstr]
            T0101 = gms(gmmv(Adiff(E.xs_b[indS0_dirstr]),
                             E.N01_b[indS0_dirstr]),
                        E.N01_b[indS0_dirstr])/2.0/E.mesD_b[indS0_dirstr]
            TKsKs = gms(gmmv(Adiff(E.xs_b[indS0_dirstr]),
                             E.NKs_b[indS0_dirstr]),
                        E.NKs_b[indS0_dirstr])/2.0/E.mesD_b[indS0_dirstr]
            # contribution for the primal cell
            row = conc((row, K, K))
            col = conc((col, K, S0))
            val = conc((val, TKsKs, TKs01))
            if (len(M_bnd['dirstr'][0]) > 1):
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            if (len(M_bnd['dirstr'][1]) > 1):
                v = uS1*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0))
            col = conc((col, K, S0))
            val = conc((val, TKs01, T0101))
            if (len(M_bnd['dirstr'][0]) > 1):
                v = uL*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            if (len(M_bnd['dirstr'][1]) > 1):
                v = uS1*T0101
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0 , primal boundary edges
            row = conc((row, S0, S0))
            col = conc((col, K, S0))
            val = conc((val, 0.5*TKsKs, 0.5*TKs01))
            if (len(M_bnd['dirstr'][0]) > 1):
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            if (len(M_bnd['dirstr'][1]) > 1):
                v = uS1*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            # contribution for the dual cell S1 , dual edges

            # contribution for the dual cell S1, primal boundary edges

        # S1 unknowns but not S0 - dirstr edge
        if len(indS1_dirstr) > 0:
            K = phiC[E.Kbnd[indS1_dirstr]].tolist()
            S0 = E.bnd[0][indS1_dirstr].tolist()
            S1 = phiV[E.bnd[1][indS1_dirstr]].tolist()
            L = indS1_dirstr.tolist()
            if (len(M_bnd['dirstr'][0]) > 1):
                uL = M_bnd['dirstr'][0][1][L]
            if (len(M_bnd['dirstr'][1]) > 1):
                uS0 = M_bnd['dirstr'][1][1][S0]

            TKs01 = gms(gmmv(Adiff(E.xs_b[indS1_dirstr]),
                             E.NKs_b[indS1_dirstr]),
                        E.N01_b[indS1_dirstr])/2.0/E.mesD_b[indS1_dirstr]
            T0101 = gms(gmmv(Adiff(E.xs_b[indS1_dirstr]),
                             E.N01_b[indS1_dirstr]),
                        E.N01_b[indS1_dirstr])/2.0/E.mesD_b[indS1_dirstr]
            TKsKs = gms(gmmv(Adiff(E.xs_b[indS1_dirstr]),
                             E.NKs_b[indS1_dirstr]),
                        E.NKs_b[indS1_dirstr])/2.0/E.mesD_b[indS1_dirstr]
            # contribution for the primal cell
            row = conc((row, K, K))
            col = conc((col, K, S1))
            val = conc((val, TKsKs, -TKs01))
            if (len(M_bnd['dirstr'][0]) > 1):
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            if (len(M_bnd['dirstr'][1]) > 1):
                v = uS0*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, -v))
            # contribution for the dual cell S0 , dual edges

            # contribution for the dual cell S0 , primal boundary edges

            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1))
            col = conc((col, K, S1))
            val = conc((val, -TKs01, T0101))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*T0101
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S1, primal boundary edges
            row = conc((row, S1, S1))
            col = conc((col, K, S1))
            val = conc((val, 0.5*TKsKs, -0.5*TKs01))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -0.5*v))
        # neither S0 or S1 are unknowns dirstr edge
        if len(ind_dirstr) > 0:
            K = phiC[E.Kbnd[ind_dirstr]].tolist()
            S0 = E.bnd[0][ind_dirstr].tolist()
            S1 = E.bnd[1][ind_dirstr].tolist()
            L = ind_dirstr.tolist()
            if (len(M_bnd['dirstr'][0]) > 1):
                uL = M_bnd['dirstr'][0][1][L]
            if (len(M_bnd['dirstr'][1]) > 1):
                uS0 = M_bnd['dirstr'][1][1][S0]
            if (len(M_bnd['dirstr'][1]) > 1):
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(gmmv(Adiff(E.xs_b[ind_dirstr]), E.NKs_b[ind_dirstr]),
                        E.N01_b[ind_dirstr])/2.0/E.mesD_b[ind_dirstr]
            T0101 = gms(gmmv(Adiff(E.xs_b[ind_dirstr]), E.N01_b[ind_dirstr]),
                        E.N01_b[ind_dirstr])/2.0/E.mesD_b[ind_dirstr]
            TKsKs = gms(gmmv(Adiff(E.xs_b[ind_dirstr]), E.NKs_b[ind_dirstr]),
                        E.NKs_b[ind_dirstr])/2.0/E.mesD_b[ind_dirstr]
            # contribution for the primal cell
            row = conc((row, K))
            col = conc((col, K))
            val = conc((val, TKsKs))
            if len(M_bnd['dirstr'][0]) > 1:
                v = uL*TKsKs
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v0 = uS0*TKs01
                v1 = uS1*TKs01
                row_rhs = conc((row_rhs, K, K))
                val_rhs = conc((val_rhs, -v0, v1))
            # contribution for the dual cell S0 , dual edges

            # contribution for the dual cell S0 , primal boundary edges

            # contribution for the dual cell S1 , dual edges

            # contribution for the dual cell S1, primal boundary edges

# --------------------------------------------------------------
# -------------------------Neumann edges -----------------------
# --------------------------------------------------------------
    if 'neu' in M_bnd.keys():
        # S0 and S1 are unknowns neu edge
        if len(indS0S1_neu) > 0:
            K = phiC[E.Kbnd[indS0S1_neu]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_neu]].tolist()
            S1 = phiV[E. bnd[1][indS0S1_neu]].tolist()
            L = indS0S1_neu.tolist()
            if (len(M_bnd['neu'][0]) > 1):
                gL = M_bnd['neu'][0][1][L]

            TKs01 = gms(gmmv(Adiff(E.xs_b[indS0S1_neu]), E.NKs_b[indS0S1_neu]),
                        E.N01_b[indS0S1_neu])/2.0/E.mesD_b[indS0S1_neu]
            T0101 = gms(gmmv(Adiff(E.xs_b[indS0S1_neu]), E.N01_b[indS0S1_neu]),
                        E.N01_b[indS0S1_neu])/2.0/E.mesD_b[indS0S1_neu]
            TKsKs = gms(gmmv(Adiff(E.xs_b[indS0S1_neu]), E.NKs_b[indS0S1_neu]),
                        E.NKs_b[indS0S1_neu])/2.0/E.mesD_b[indS0S1_neu]
            # contribution for the primal cell

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            v = T0101-TKs01**2/TKsKs
            row = conc((row, S0, S0))
            col = conc((col, S0, S1))
            val = conc((val, v, -v))
            if len(M_bnd['neu'][0]) > 1:
                v = gL*TKs01/TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0 , primal boundary edges

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            # contribution for the dual cell S1 , dual edges
            v = T0101-TKs01**2/TKsKs
            row = conc((row, S1, S1))
            col = conc((col, S0, S1))
            val = conc((val, -v, v))
            if len(M_bnd['neu'][0]) > 1:
                v = gL*TKs01/TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            # contribution for the dual cell S1, primal boundary edges
            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))
    # S0 unknowns but not neu edge
        if len(indS0_neu) > 0:
            K = phiC[E.Kbnd[indS0_neu]].tolist()
            S0 = phiV[E.bnd[0][indS0_neu]].tolist()
            S1 = E. bnd[1][indS0_neu].tolist()
            L = indS0_neu.tolist()
            if (len(M_bnd['neu'][0]) > 1):
                gL = M_bnd['neu'][0][1][L]
            if (len(M_bnd['dirstr'][1]) > 1):
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(gmmv(Adiff(E.xs_b[indS0_neu]), E.NKs_b[indS0_neu]),
                        E.N01_b[indS0_neu])/2.0/E.mesD_b[indS0_neu]
            T0101 = gms(gmmv(Adiff(E.xs_b[indS0_neu]), E.N01_b[indS0_neu]),
                        E.N01_b[indS0_neu])/2.0/E.mesD_b[indS0_neu]
            TKsKs = gms(gmmv(Adiff(E.xs_b[indS0_neu]), E.NKs_b[indS0_neu]),
                        E.NKs_b[indS0_neu])/2.0/E.mesD_b[indS0_neu]
            # contribution for the primal cell

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            v = T0101-TKs01**2/TKsKs
            row = conc((row, S0))
            col = conc((col, S0))
            val = conc((val, v))
            if len(M_bnd['neu'][0]) > 1:
                v = gL*TKs01/TKsKs
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*(T0101-TKs01**2/TKsKs)
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S0 , primal boundary edges

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            # contribution for the dual cell S1 , dual edges

            # contribution for the dual cell S1, primal boundary edges

        # S1 are unknowns but not S0 neu edge
        if len(indS1_neu) > 0:
            K = phiC[E.Kbnd[indS1_neu]].tolist()
            S0 = E.bnd[0][indS1_neu].tolist()
            S1 = phiV[E. bnd[1][indS1_neu]].tolist()
            L = indS1_neu.tolist()
            if (len(M_bnd['neu'][0]) > 1):
                gL = M_bnd['neu'][0][1][L]
            if (len(M_bnd['dirstr'][1]) > 1):
                uS0 = M_bnd['dirstr'][1][1][S0]

            TKs01 = gms(gmmv(Adiff(E.xs_b[indS1_neu]), E.NKs_b[indS1_neu]),
                        E.N01_b[indS1_neu])/2.0/E.mesD_b[indS1_neu]
            T0101 = gms(gmmv(Adiff(E.xs_b[indS1_neu]), E.N01_b[indS1_neu]),
                        E.N01_b[indS1_neu])/2.0/E.mesD_b[indS1_neu]
            TKsKs = gms(gmmv(Adiff(E.xs_b[indS1_neu]), E.NKs_b[indS1_neu]),
                        E.NKs_b[indS1_neu])/2.0/E.mesD_b[indS1_neu]
            # contribution for the primal cell

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges

            # contribution for the dual cell S0 , primal boundary edges

            # contribution for the dual cell S1 , dual edges
            v = T0101-TKs01**2/TKsKs
            row = conc((row, S1))
            col = conc((col, S1))
            val = conc((val, v))
            if len(M_bnd['neu'][0]) > 1:
                v = gL*TKs01/TKsKs
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -v))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*(T0101-TKs01**2/TKsKs)
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, v))
            # contribution for the dual cell S1, primal boundary edges

            if len(M_bnd['neu'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, 0.5*v))

# ---------------------------------------------------------------
# -------------------------Robin edges ------------------------
# --------------------------------------------------------------
    if 'robin' in M_bnd.keys():
        p = M_bnd['robin'][2][0]
        # S0 and S1 are unknowns robin edge
        if len(indS0S1_robin) > 0:
            K = phiC[E.Kbnd[indS0S1_robin]].tolist()
            S0 = phiV[E.bnd[0][indS0S1_robin]].tolist()
            S1 = phiV[E. bnd[1][indS0S1_robin]].tolist()
            L = phiC_bnd[indS0S1_robin].tolist()
            if len(M_bnd['robin'][0]) > 1:
                gL = M_bnd['robin'][0][1][indS0S1_robin]

            TKs01 = gms(gmmv(Adiff(E.xs_b[indS0S1_robin]),
                             E.NKs_b[indS0S1_robin]),
                        E.N01_b[indS0S1_robin])/2.0/E.mesD_b[indS0S1_robin]
            T0101 = gms(gmmv(Adiff(E.xs_b[indS0S1_robin]),
                             E.N01_b[indS0S1_robin]),
                        E.N01_b[indS0S1_robin])/2.0/E.mesD_b[indS0S1_robin]
            TKsKs = gms(gmmv(Adiff(E.xs_b[indS0S1_robin]),
                             E.NKs_b[indS0S1_robin]),
                        E.NKs_b[indS0S1_robin])/2.0/E.mesD_b[indS0S1_robin]
            # contribution for the primal cell K
            row = conc((row, K, K, K, K))
            col = conc((col, K, L, S0, S1))
            val = conc((val, TKsKs, -TKsKs, TKs01, -TKs01))

            # contribution for the primal cell L - gradu.N+pu=g
            row = conc((row, L, L, L, L, L))
            col = conc((col, K, L, L, S0, S1))
            val = conc((val, -TKsKs, TKsKs, p*E.mes_b[indS0S1_robin], -TKs01,
                        TKs01))

            if len(M_bnd['robin'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0, S0, S0))
            col = conc((col, K, L, S0, S1))
            val = conc((val, TKs01, -TKs01, T0101, -T0101))

            # contribution for the dual cell S0 , primal boundary edges
            row = conc((row, S0, S0, S0, S0))
            col = conc((col, K, L, S0, S1))
            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))

            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1, S1, S1))
            col = conc((col, K, L, S0, S1))
            val = conc((val, -TKs01, TKs01, -T0101, T0101))

            # contribution for the dual cell S1 , primal boundary edges
            row = conc((row, S1, S1, S1, S1))
            col = conc((col, K, L, S0, S1))
            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, 0.5*TKs01, -0.5*TKs01))

        # S0 unknowns but not robin edge
        if len(indS0_robin) > 0:
            K = phiC[E.Kbnd[indS0_robin]].tolist()
            S0 = phiV[E.bnd[0][indS0_robin]].tolist()
            S1 = E. bnd[1][indS0_robin].tolist()
            L = phiC_bnd[indS0_robin].tolist()
            if len(M_bnd['robin'][0]) > 1:
                gL = M_bnd['robin'][0][1][indS0_robin]
            if len(M_bnd['dirstr'][1]) > 1:
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(gmmv(Adiff(E.xs_b[indS0_robin]), E.NKs_b[indS0_robin]),
                        E.N01_b[indS0_robin])/2.0/E.mesD_b[indS0_robin]
            T0101 = gms(gmmv(Adiff(E.xs_b[indS0_robin]), E.N01_b[indS0_robin]),
                        E.N01_b[indS0_robin])/2.0/E.mesD_b[indS0_robin]
            TKsKs = gms(gmmv(Adiff(E.xs_b[indS0_robin]), E.NKs_b[indS0_robin]),
                        E.NKs_b[indS0_robin])/2.0/E.mesD_b[indS0_robin]
            # contribution for the primal cell K
            row = conc((row, K, K, K))
            col = conc((col, K, L, S0))
            val = conc((val, TKsKs, -TKsKs, TKs01))
            if (len(M_bnd['dirstr'][1]) > 1):
                v = uS1*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the primal cell L - gradu.N+pu=g
            row = conc((row, L, L, L, L))
            col = conc((col, K, L, L, S0))
            val = conc((val, -TKsKs, TKsKs, p*E.mes_b[indS0_robin], -TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, -v))

            if len(M_bnd['robin'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, L, S0))
            val = conc((val, TKs01, -TKs01, T0101))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*T0101
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , primal boundary edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, L, S0))
            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, 0.5*TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, 0.5*v))
            # contribution for the dual cell S1 , dual edges

            # contribution for the dual cell S1 , primal boundary edges

        # S1 are unknowns but not S0 neu edge
        if len(indS1_robin) > 0:
            K = phiC[E.Kbnd[indS1_robin]].tolist()
            S0 = E.bnd[0][indS1_robin].tolist()
            S1 = phiV[E. bnd[1][indS1_robin]].tolist()
            L = phiC_bnd[indS1_robin].tolist()
            if len(M_bnd['robin'][0]) > 1:
                gL = M_bnd['robin'][0][1][indS1_robin]
            if len(M_bnd['dirstr'][1]) > 1:
                uS0 = M_bnd['dirstr'][1][1][S0]

            TKs01 = gms(gmmv(Adiff(E.xs_b[indS1_robin]), E.NKs_b[indS1_robin]),
                        E.N01_b[indS1_robin])/2.0/E.mesD_b[indS1_robin]
            T0101 = gms(gmmv(Adiff(E.xs_b[indS1_robin]), E.N01_b[indS1_robin]),
                        E.N01_b[indS1_robin])/2.0/E.mesD_b[indS1_robin]
            TKsKs = gms(gmmv(Adiff(E.xs_b[indS1_robin]), E.NKs_b[indS1_robin]),
                        E.NKs_b[indS1_robin])/2.0/E.mesD_b[indS1_robin]
            # contribution for the primal cell K
            row = conc((row, K, K, K))
            col = conc((col, K, L, S1))
            val = conc((val, TKsKs, -TKsKs, -TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, -v))

            # contribution for the primal cell L - gradu.N+pu=g
            row = conc((row, L, L, L, L))
            col = conc((col, K, L, L, S1))
            val = conc((val, -TKsKs, TKsKs, p*E.mes_b[indS1_robin], TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            if len(M_bnd['robin'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges

            # contribution for the dual cell S0 , primal boundary edges

            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, L, S1))
            val = conc((val, -TKs01, TKs01, T0101))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*T0101
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S1 , primal boundary edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, L, S1))
            val = conc((val, 0.5*TKsKs, -0.5*TKsKs, -0.5*TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, -0.5*v))

# --------------------------------------------------------------
# -------------------------Ventcell edges ----------------------
# --------------------------------------------------------------
    if 'Ventcell' in M_bnd.keys():
        p = M_bnd['Ventcell'][2][0]
        q = M_bnd['Ventcell'][2][1]
        # S0 and S1 are unknowns ventcell edge
        if len(indS0S1_ventcell) > 0:
            K = phiC[E.Kbnd[indS0S1_ventcell]].tolist()
            L = phiC_bnd[indS0S1_ventcell].tolist()
            S0 = phiV[E.bnd[0][indS0S1_ventcell]].tolist()
            S1 = phiV[E. bnd[1][indS0S1_ventcell]].tolist()

            phiS0 = phiV_bnd[E.bnd[0][indS0S1_ventcell]].tolist()
            phiS1 = phiV_bnd[E.bnd[1][indS0S1_ventcell]].tolist()

            if len(M_bnd['Ventcell'][0]) > 1:
                gL = M_bnd['Ventcell'][0][1][indS0S1_ventcell]
            if len(M_bnd['Ventcell'][1]) > 1:
                gS0 = M_bnd['Ventcell'][1][1][E.bnd[0][indS0S1_ventcell]]
                gS1 = M_bnd['Ventcell'][1][1][E.bnd[1][indS0S1_ventcell]]

            TKs01 = gms(gmmv(Adiff(E.xs_b[indS0S1_ventcell]),
                             E.NKs_b[indS0S1_ventcell]),
                        E.N01_b[indS0S1_ventcell])/2.0/E.mesD_b[indS0S1_ventcell]
            T0101 = gms(gmmv(Adiff(E.xs_b[indS0S1_ventcell]),
                             E.N01_b[indS0S1_ventcell]),
                        E.N01_b[indS0S1_ventcell])/2.0/E.mesD_b[indS0S1_ventcell]
            TKsKs = gms(gmmv(Adiff(E.xs_b[indS0S1_ventcell]),
                             E.NKs_b[indS0S1_ventcell]),
                        E.NKs_b[indS0S1_ventcell])/2.0/E.mesD_b[indS0S1_ventcell]
            # contribution for the primal cell K
            row = conc((row, K, K, K, K))
            col = conc((col, K, L, S0, S1))
            val = conc((val, TKsKs, -TKsKs, TKs01, -TKs01))

            # contribution for the primal cell L - gradu.N
            row = conc((row, L, L, L, L))
            col = conc((col, K, L, S0, S1))
            val = conc((val, -TKsKs, TKsKs, -TKs01, TKs01))
            # contribution for the primal cell Lambda u
            row = conc((row, L))
            col = conc((col, L))
            val = conc((val, p*E.mes_b[indS0S1_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0, S0, S0))
            col = conc((col, K, L, S0, S1))
            val = conc((val, TKs01, -TKs01, T0101, -T0101))

            # contribution for the dual cell S0 , primal boundary edges
            v = 0.5+0.0*indS0S1_ventcell
            row = conc((row, S0))
            col = conc((col, phiS0))
            val = conc((val, -v))

            # contribution for the flux phiS0
            row = conc((row, phiS0, phiS0))
            col = conc((col, phiS0, S0))
            val = conc((val, v, 0.5*p*E.mes_b[indS0S1_ventcell]))
            if len(M_bnd['Ventcell'][1]) > 1:
                v = gS0
                row_rhs = conc((row_rhs, phiS0))
                val_rhs = conc((val_rhs, 0.5*v))

            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1, S1, S1))
            col = conc((col, K, L, S0, S1))
            val = conc((val, -TKs01, TKs01, -T0101, T0101))

            # contribution for the dual cell S1 , primal boundary edges
            v = 0.5+0.0*indS0S1_ventcell
            row = conc((row, S1))
            col = conc((col, phiS1))
            val = conc((val, -v))

            # contribution for the flux phiS1
            row = conc((row, phiS1, phiS1))
            col = conc((col, phiS1, S1))
            val = conc((val, v, 0.5*p*E.mes_b[indS0S1_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gS1
                row_rhs = conc((row_rhs, phiS1))
                val_rhs = conc((val_rhs, 0.5*v))

        # S0 are unknowns but not S1 ventcell edge
        if len(indS0_ventcell) > 0:
            K = phiC[E.Kbnd[indS0_ventcell]].tolist()
            L = phiC_bnd[indS0_ventcell].tolist()
            S0 = phiV[E.bnd[0][indS0_ventcell]].tolist()
            S1 = E. bnd[1][indS0_ventcell].tolist()

            phiS0 = phiV_bnd[E.bnd[0][indS0_ventcell]].tolist()

            if len(M_bnd['Ventcell'][0]) > 1:
                gL = M_bnd['Ventcell'][0][1][indS0_ventcell]
            if len(M_bnd['Ventcell'][1]) > 1:
                gS0 = M_bnd['Ventcell'][1][1][E.bnd[0][indS0_ventcell]]
            if len(M_bnd['dirstr'][1]) > 1:
                uS1 = M_bnd['dirstr'][1][1][S1]

            TKs01 = gms(gmmv(Adiff(E.xs_b[indS0_ventcell]),
                             E.NKs_b[indS0_ventcell]),
                        E.N01_b[indS0_ventcell])/2.0/E.mesD_b[indS0_ventcell]
            T0101 = gms(gmmv(Adiff(E.xs_b[indS0_ventcell]),
                             E.N01_b[indS0_ventcell]),
                        E.N01_b[indS0_ventcell])/2.0/E.mesD_b[indS0_ventcell]
            TKsKs = gms(gmmv(Adiff(E.xs_b[indS0_ventcell]),
                             E.NKs_b[indS0_ventcell]),
                        E.NKs_b[indS0_ventcell])/2.0/E.mesD_b[indS0_ventcell]
            # contribution for the primal cell K
            row = conc((row, K, K, K))
            col = conc((col, K, L, S0))
            val = conc((val, TKsKs, -TKsKs, TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = M_bnd['dirstr'][1][1][S1]*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, v))

            # contribution for the primal cell L - gradu.N
            row = conc((row, L, L, L))
            col = conc((col, K, L, S0))
            val = conc((val, -TKsKs, TKsKs, -TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*TKs01
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, -v))

            # contribution for the primal cell Lambda u
            row = conc((row, L))
            col = conc((col, L))
            val = conc((val, p*E.mes_b[indS0_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges
            row = conc((row, S0, S0, S0))
            col = conc((col, K, L, S0))
            val = conc((val, TKs01, -TKs01, T0101))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS1*T0101
                row_rhs = conc((row_rhs, S0))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , primal boundary edges
            v = 0.5+0.0*indS0_ventcell
            row = conc((row, S0))
            col = conc((col, phiS0))
            val = conc((val, -v))

            # contribution for the flux phiS0
            row = conc((row, phiS0, phiS0))
            col = conc((col, phiS0, S0))
            val = conc((val, v, 0.5*p*E.mes_b[indS0_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gS0
                row_rhs = conc((row_rhs, phiS0))
                val_rhs = conc((val_rhs, 0.5*v))

            # contribution for the dual cell S1 , dual edges
            # contribution for the flux phiS1

            # contribution for the dual cell S1 , primal boundary edges
        # S1 are unknowns but not ventcell edge
        if len(indS1_ventcell) > 0:
            K = phiC[E.Kbnd[indS1_ventcell]].tolist()
            L = phiC_bnd[indS1_ventcell].tolist()
            S0 = E.bnd[0][indS1_ventcell].tolist()
            S1 = phiV[E. bnd[1][indS1_ventcell]].tolist()

            phiS1 = phiV_bnd[E.bnd[1][indS1_ventcell]].tolist()

            if len(M_bnd['Ventcell'][0]) > 1:
                gL = M_bnd['Ventcell'][0][1][indS1_ventcell]
            if len(M_bnd['Ventcell'][1]) > 1:
                gS1 = M_bnd['Ventcell'][1][1][E.bnd[1][indS1_ventcell]]
            if len(M_bnd['dirstr'][1]) > 1:
                uS0 = M_bnd['dirstr'][1][1][S0]

            TKs01 = gms(gmmv(Adiff(E.xs_b[indS1_ventcell]),
                             E.NKs_b[indS1_ventcell]),
                        E.N01_b[indS1_ventcell])/2.0/E.mesD_b[indS1_ventcell]
            T0101 = gms(gmmv(Adiff(E.xs_b[indS1_ventcell]),
                             E.N01_b[indS1_ventcell]),
                        E.N01_b[indS1_ventcell])/2.0/E.mesD_b[indS1_ventcell]
            TKsKs = gms(gmmv(Adiff(E.xs_b[indS1_ventcell]),
                             E.NKs_b[indS1_ventcell]),
                        E.NKs_b[indS1_ventcell])/2.0/E.mesD_b[indS1_ventcell]
            # contribution for the primal cell K
            row = conc((row, K, K, K))
            col = conc((col, K, L, S1))
            val = conc((val, TKsKs, -TKsKs, -TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, K))
                val_rhs = conc((val_rhs, -v))
            # contribution for the primal cell L - gradu.N
            row = conc((row, L, L, L))
            col = conc((col, K, L, S1))
            val = conc((val, -TKsKs, TKsKs, TKs01))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*TKs01
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))
            # contribution for the primal cell Lambda u
            row = conc((row, L))
            col = conc((col, L))
            val = conc((val, p*E.mes_b[indS1_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:
                v = gL
                row_rhs = conc((row_rhs, L))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S0 , dual edges

            # contribution for the dual cell S0 , primal boundary edges

            # contribution for the flux phiS0

            # contribution for the dual cell S1 , dual edges
            row = conc((row, S1, S1, S1))
            col = conc((col, K, L, S1))
            val = conc((val, -TKs01, TKs01, T0101))
            if len(M_bnd['dirstr'][1]) > 1:
                v = uS0*T0101
                row_rhs = conc((row_rhs, S1))
                val_rhs = conc((val_rhs, v))

            # contribution for the dual cell S1 , primal boundary edges
            v = 0.5+0.0*indS1_ventcell
            row = conc((row, S1))
            col = conc((col, phiS1))
            val = conc((val, -v))

            # contribution for the flux phiS1
            row = conc((row, phiS1, phiS1))
            col = conc((col, phiS1, S1))
            val = conc((val, v, 0.5*p*E.mes_b[indS1_ventcell]))
            if len(M_bnd['Ventcell'][0]) > 1:

                v = gS1
                row_rhs = conc((row_rhs, phiS1))
                val_rhs = conc((val_rhs, 0.5*v))

        # diffusive part of the Ventcell condition
        if ninterface > 0:
            for i in range(ninterface):
                ind_edge = M_bnd['Ventcell'][3][i][0]
                ind_vert = M_bnd['Ventcell'][3][i][1]
                # contribution on the primal boudary edge interfaces internes
                ne = len(ind_edge)
                L = phiC_bnd[ind_edge].tolist()
                v = 2.0*q/(E.mes_b[ind_edge[:ne-1]]+E.mes_b[ind_edge[1:]])
                row = conc((row, L[:ne-1], L[:ne-1], L[1:], L[1:]))
                col = conc((col, L[:ne-1], L[1:], L[:ne-1], L[1:]))
                val = conc((val, v, -v, -v, v))
                # contribution on the primal boudary edge interfaces externes
                ind = [0, ne-1]
                L = phiC_bnd[ind_edge[ind]].tolist()
                v = 2.0*q/(E.mes_b[ind_edge[ind]])
                row = conc((row, L))
                col = conc((col, L))
                val = conc((val, v))

                S0 = ind_vert[0]
                Send = ind_vert[-1]
                Lb = []
                vb = []
                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[S0] < 0):
                    Lb.append(L[0])
                    vb.append(M_bnd['dirstr'][1][1][S0]*2*q
                              / (E.mes_b[ind_edge[0]]))
                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[Send] < 0):
                    Lb.append(L[1])
                    vb.append(M_bnd['dirstr'][1][1][Send]*2*q
                              / (E.mes_b[ind_edge[-1]]))
                row_rhs = conc((row_rhs, Lb))
                val_rhs = conc((val_rhs, vb))

                # contribution on the dual boundary edge
                # assumption first and last vertex are not ventcell vertex
                phiS = phiV_bnd[ind_vert[1:-1]].tolist()
                S = phiV[ind_vert[1:-1]].tolist()
                v = q/E.mes_b[ind_edge]
                row = conc((row, phiS[:], phiS[:-1], phiS[1:], phiS[:]))
                col = conc((col, S[:], S[1:], S[:-1], S[:]))
                val = conc((val, v[1:], -v[1:-1], -v[1:-1], v[:-1]))

                phib = []
                vb = []
                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[S0] < 0):
                    phib.append(phiS[0])
                    vb.append(M_bnd['dirstr'][1][1][S0]*q
                              / (E.mes_b[ind_edge[0]]))
                if (len(M_bnd['dirstr'][1]) > 1) and (phiV[Send] < 0):
                    phib.append(phiS[-1])
                    vb.append(M_bnd['dirstr'][1][1][Send]*q
                              / (E.mes_b[ind_edge[-1]]))

                row_rhs = conc((row_rhs, phib))
                val_rhs = conc((val_rhs, vb))
# --------------------------------------------------------

    return (row, col, val), (row_rhs, val_rhs)


def DDFVsource(E, f, D_bnd):
    # numbering
    phiC, phiV, phiC_bnd, phiV_bnd = D_bnd

    indvert = np.where(phiV > -1)
    row = np.arange(E.nvol)
    val = f(E.centres)*E.volp

    row = conc((row, phiV[indvert]))
    val = conc((val, f(E.vert[indvert])*E.vold[indvert]))
    return row, val


def DDFVsource_full_unknowns(E, f, D_bnd):
    # numbering
    phiC, phiV, phiC_bnd, phiV_bnd = D_bnd

    indvert = np.where(phiV_bnd == -1)

    # Nunk=E.nvol+len(indvert[0])
    row = np.arange(E.nvol)
    val = f(E.centres)*E.volp

    row = conc((row, phiV[indvert]))
  
    val = conc((val, f(E.vert[indvert])*E.vold[indvert]))
    return row, val
# ----------------------------------


def DDFVvolume_term(E, f, u, D_bnd):
    # numbering
    phiC, phiV, phiC_bnd, phiV_bnd = D_bnd

    indvert = np.where(phiV > -1)[0]
    row = np.arange(E.nvol)    
    
    val = f(u[...,:E.nvol])*E.volp
    row = conc((row, phiV[indvert]))
    val = conc((val, f(u[...,E.nvol:])*E.vold[indvert]))
    
    return row, val

    
def DDFVvolume_term_parameter(E, f, u, D_bnd, parameter, parameter2 = None, parameter3 = None):
    # numbering
    phiC, phiV, phiC_bnd, phiV_bnd = D_bnd
    indvert = np.where(phiV > -1)[0]
    row = np.arange(E.nvol)
    
    if type(parameter) == np.ndarray and type(parameter2) == np.ndarray and type(parameter3) == type(None):
        val = f(u[...,:E.nvol],parameter[...,:E.nvol],parameter2[...,:E.nvol])*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter[...,E.nvol:], parameter2[...,E.nvol:])*E.vold[indvert]))
        
    elif type(parameter) == np.ndarray and type(parameter2) in {float,np.float64} and type(parameter3) == type(None):
        val = f(u[...,:E.nvol],parameter[...,:E.nvol],parameter2)*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter[...,E.nvol:],parameter2)*E.vold[indvert]))        
    
    elif type(parameter) == np.ndarray and type(parameter2) == type(None) and type(parameter3) == type(None):
        val = f(u[...,:E.nvol],parameter[...,:E.nvol])*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter[...,E.nvol:])*E.vold[indvert]))
        
    elif type(parameter) in {float,np.float64} and type(parameter2) == np.ndarray and type(parameter3) == type(None):
        val = f(u[...,:E.nvol],parameter,parameter2[...,:E.nvol])*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter,parameter2[...,E.nvol:])*E.vold[indvert]))         
        
    elif type(parameter) in {float,np.float64} and type(parameter2) in {float,np.float64} and type(parameter3) == type(None):
        val = f(u[...,:E.nvol],parameter,parameter2)*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter,parameter2)*E.vold[indvert]))               
    
    elif type(parameter) in {float,np.float64} and type(parameter2) == type(None) and type(parameter3) == type(None):
        val = f(u[...,:E.nvol],parameter)*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter)*E.vold[indvert]))    
              
    elif type(parameter) == np.ndarray and type(parameter2) == np.ndarray and type(parameter3) == np.ndarray:
        val = f(u[...,:E.nvol],parameter[...,:E.nvol],parameter2[...,:E.nvol],parameter3[...,:E.nvol])*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter[...,E.nvol:], parameter2[...,E.nvol:],parameter3[...,E.nvol:])*E.vold[indvert]))        
        
    elif type(parameter) in {float,np.float64} and type(parameter2) == np.ndarray and type(parameter3) == np.ndarray:
        val = f(u[...,:E.nvol],parameter,parameter2[...,:E.nvol],parameter3[...,:E.nvol])*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter, parameter2[...,E.nvol:],parameter3[...,E.nvol:])*E.vold[indvert]))        
        
    elif type(parameter) == np.ndarray and type(parameter2) in {float,np.float64} and type(parameter3) == np.ndarray:
        val = f(u[...,:E.nvol],parameter[...,:E.nvol],parameter2,parameter3[...,:E.nvol])*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter[...,E.nvol:], parameter2,parameter3[...,E.nvol:])*E.vold[indvert]))      

    elif type(parameter) in {float,np.float64} and type(parameter2) in {float,np.float64} and type(parameter3) == np.ndarray:
        val = f(u[...,:E.nvol] , parameter,parameter2, parameter3[...,:E.nvol])*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter, parameter2,parameter3[...,E.nvol:])*E.vold[indvert]))  

    elif type(parameter) == np.ndarray and type(parameter2) == type(None) and type(parameter3) == np.ndarray:
        val = f(u[...,:E.nvol],parameter[...,:E.nvol] , parameter3[...,:E.nvol])*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter[...,E.nvol:] ,parameter3[...,E.nvol:])*E.vold[indvert]))                  
    
    elif type(parameter) in {float,np.float64} and type(parameter2) == type(None) and type(parameter3) == np.ndarray:
        val = f(u[...,:E.nvol],parameter , parameter3[...,:E.nvol])*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter ,parameter3[...,E.nvol:])*E.vold[indvert]))        
    
    elif type(parameter) == np.ndarray and type(parameter2) == np.ndarray and type(parameter3) in {float,np.float64}:
        val = f(u[...,:E.nvol],parameter[...,:E.nvol],parameter2[...,:E.nvol],parameter3)*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter[...,E.nvol:], parameter2[...,E.nvol:],parameter3)*E.vold[indvert]))        
        
    elif type(parameter) in {float,np.float64} and type(parameter2) == np.ndarray and type(parameter3) in {float,np.float64}:
        val = f(u[...,:E.nvol],parameter,parameter2[...,:E.nvol],parameter3)*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter, parameter2[...,E.nvol:],parameter3)*E.vold[indvert]))        
        
    elif type(parameter) == np.ndarray and type(parameter2) in {float,np.float64} and type(parameter3) in {float,np.float64}:
        val = f(u[...,:E.nvol],parameter[...,:E.nvol],parameter2,parameter3)*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter[...,E.nvol:], parameter2, parameter3)*E.vold[indvert]))      

    elif type(parameter) in {float,np.float64} and type(parameter2) in {float,np.float64} and type(parameter3) in {float,np.float64}:
        val = f(u[...,:E.nvol],parameter , parameter2 , parameter3)*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter, parameter2,parameter3)*E.vold[indvert]))         

    elif type(parameter) == np.ndarray and type(parameter2) == type(None) and type(parameter3) in {float,np.float64}:
        val = f(u[...,:E.nvol],parameter[...,:E.nvol], parameter3)*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter[...,E.nvol:], parameter3)*E.vold[indvert]))   

    elif type(parameter) in {float,np.float64} and type(parameter2) == type(None) and type(parameter3) in {float,np.float64}:
        print('coucou')
        val = f(u[...,:E.nvol],parameter , parameter3)*E.volp
        row = conc((row, phiV[indvert]))
        val = conc((val, f(u[...,E.nvol:],parameter,parameter3)*E.vold[indvert]))              
            
    return row, val


def reconstructsol(M, u, M_bnd, D_bnd):
    """ reconstructsol(M, u, M_bnd, D_bnd)
    reconstruction of a M.nvol+M.nvert+M.nbnd vector from a vector u and
    boundary condition prescribed in M_bnd
    """
    phiC, phiV, phiC_bnd, phiV_bnd = D_bnd
    uf = np.zeros(M.nvol + M.nvert + M.nbnd)
    indvert = np.where(phiV > -1)[0]
    indvert = indvert + M.nvol

    uf[:M.nvol] = u[:M.nvol]

    uf[indvert] = u[M.nvol:M.nvol + len(indvert)]
    dec = M.nvol + M.nvert
    if 'dirstr' in M_bnd.keys():
        dspdata = M_bnd['dirstr'][0]
        if len(dspdata) > 1:
            uf[dspdata[0] + dec] = dspdata[1][dspdata[0]]
        dsddata = M_bnd['dirstr'][1]
        if len(dsddata) > 1:
            uf[dsddata[0] + M.nvol] = dsddata[1][dsddata[0]]
    if 'dirwk' in M_bnd.keys():
        dwpdata = M_bnd['dirwk'][0]
        if len(dwpdata) > 1:
            uf[dwpdata[0] + dec] = dwpdata[1][dwpdata[0]]
    if 'robin' in M_bnd.keys():
        indrob = M_bnd['robin'][0]
        uf[indrob + dec] = u[phiC_bnd[indrob]]
    if 'Ventcell' in M_bnd.keys():
        indvent = M_bnd['Ventcell'][0]     
        uf[indvent+dec] = u[phiC_bnd[indvent]]
    if 'neu' in M_bnd.keys():
        neudata = M_bnd['neu'][0]
        indneu = neudata[0]
        if len(neudata) == 1:
            dn = np.zeros(len(indneu), dtype=float)
        else:
            dn = neudata[1]
        K = M.Kbnd[indneu]
        S0 = M.bnd[0, indneu]
        S1 = M.bnd[1, indneu]
        mesb = M.mes_b[indneu]
        uf[indneu + dec] = u[phiC[K]]
        uf[indneu + dec] += M.mesD_b[indneu]*dn/mesb
        uf[indneu + dec] -= ((u[phiV[S1]]-u[phiV[S0]])
                             * gms(M.NKs_b[indneu], M.N01_b[indneu])/mesb)
    return uf
# ------------------------------------------------


def DDFVanisotropic_full_unknowns(E, M_bnd, D_bnd, Adiff):
    """DDFVanisotropic_full_unknowns(E, M_bnd, D_bnd, Adiff)

    computes the matrix discretization of the operator -div(A grad) via the
    DDFV finite volume scheme.

    parameters : E a DDFVMesh object, nu a constant
    returns : a triple row, col, val such that the coefficient of the matrix
        is non zero and row_rhs, val_rhs contribution to the rhs
    """
    if not E.isadmissible():
        raise TypeError('E does not have the right structure for this scheme')

    # initialization
    row = np.empty(0, dtype='int')
    col = np.empty(0, dtype='int')
    val = np.empty(0, dtype='float')
    row_rhs = np.empty(0, dtype='int')
    val_rhs = np.empty(0, dtype='float')
    # numbering
    phiC, phiV, phiC_bnd, phiV_bnd = D_bnd
    # unknowns are composed of all interior primal unknowns, all dual unknowns,
    # all boundary unknowns
    # phiC number of the interior primal unknowns in the global unknown vector
    # phiV number of the dual unknowns in the global unknown vector
    # phiC_bnd number of the exterior primal unknowns in the global unknown
    # vector
    # phiV_bnd detection of the boundary dual cell -1 si interieur, 1 si
    # exterieur
    # _____________________________________
    # Inner edges
    # _____________________________________
    # indS0S1 list of inner edges such that S0, S1 both are unknowns
    indS0S1_i = np.where((phiV_bnd[E.inner[0]] == -1)
                         * (phiV_bnd[E.inner[1]] == -1))
    # indS0 list of inner edges such that S0 are unknowns but not S1
    indS0_i = np.where((phiV_bnd[E.inner[0]] == -1)
                       * (phiV_bnd[E.inner[1]] == 1))
    # indS1 list of inner edges such that S1 are unknowns but not S0
    indS1_i = np.where((phiV_bnd[E.inner[0]] == 1)
                       * (phiV_bnd[E.inner[1]] == -1))
    # indS1 list of inner edges such that neither S0, S1 are unknowns
    ind_i = np.where((phiV_bnd[E.inner[0]] == 1)
                     * (phiV_bnd[E.inner[1]] == 1))
# print("phiV_bnd", phiV_bnd)
# print("indeS0S1", indS0S1_i)
# print("indeS0", indS0_i)
# print("indeS1", indS1_i)
# print("inde", ind_i)
    # ----------------------------------------
    # S0 et S1 unknowns
    if len(indS0S1_i[0]) > 0:
        K = phiC[E.Kin[indS0S1_i]].tolist()
        L = phiC[E.Lin[indS0S1_i]].tolist()
        S0 = phiV[E.inner[0][indS0S1_i]].tolist()
        S1 = phiV[E.inner[1][indS0S1_i]].tolist()
        TKLKL = gms(gmmv(Adiff(E.xs_i[indS0S1_i]), E.NKL_i[indS0S1_i]),
                    E.NKL_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        TKL01 = gms(gmmv(Adiff(E.xs_i[indS0S1_i]), E.NKL_i[indS0S1_i]),
                    E.N01_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        T0101 = gms(gmmv(Adiff(E.xs_i[indS0S1_i]), E.N01_i[indS0S1_i]),
                    E.N01_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        # Equation for K
        row = conc((row, K, K, K, K))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKLKL, -TKLKL, TKL01, - TKL01))
        # Equation for L
        row = conc((row, L, L, L, L))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKLKL, TKLKL, -TKL01, TKL01))
        # Equation for S0
        row = conc((row, S0, S0, S0, S0))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKL01, -TKL01, T0101, -T0101))
        # Equation for S1
        row = conc((row, S1, S1, S1, S1))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKL01, TKL01, -T0101, T0101))
    # ---------------------------------------------
    # S0 unknowns
    if len(indS0_i[0]) > 0:
        K = phiC[E.Kin[indS0_i]].tolist()
        L = phiC[E.Lin[indS0_i]].tolist()
        S0 = phiV[E.inner[0][indS0_i]].tolist()
        S1 = phiV[E.inner[1][indS0_i]].tolist()

        TKLKL = gms(gmmv(Adiff(E.xs_i[indS0_i]), E.NKL_i[indS0_i]),
                    E.NKL_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        TKL01 = gms(gmmv(Adiff(E.xs_i[indS0_i]), E.NKL_i[indS0_i]),
                    E.N01_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        T0101 = gms(gmmv(Adiff(E.xs_i[indS0_i]), E.N01_i[indS0_i]),
                    E.N01_i[indS0_i])/2.0/E.mesD_i[indS0_i]
# print(indS0_i)
# print(gmmv(Adiff(E.xs_i[indS0_i]), E.NKL_i[indS0_i]))
# print(E.N01_i[indS0_i])
# print(E.NKL_i[indS0_i])
# print(TKL01)
        # Equation for K
        row = conc((row, K, K, K, K))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKLKL, -TKLKL, TKL01, - TKL01))
        # Equation for L
        row = conc((row, L, L, L, L))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKLKL, TKLKL, -TKL01, TKL01))
        # Equation for S0
        row = conc((row, S0, S0, S0, S0))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKL01, -TKL01, T0101, -T0101))

    # -----------------------------------------------
    # S1 unknowns
    if len(indS1_i[0]) > 0:
        K = phiC[E.Kin[indS1_i]].tolist()
        L = phiC[E.Lin[indS1_i]].tolist()
        S0 = phiV[E.inner[0][indS1_i]].tolist()
        S1 = phiV[E.inner[1][indS1_i]].tolist()

        TKLKL = gms(gmmv(Adiff(E.xs_i[indS1_i]), E.NKL_i[indS1_i]),
                    E.NKL_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        TKL01 = gms(gmmv(Adiff(E.xs_i[indS1_i]), E.NKL_i[indS1_i]),
                    E.N01_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        T0101 = gms(gmmv(Adiff(E.xs_i[indS1_i]), E.N01_i[indS1_i]),
                    E.N01_i[indS1_i])/2.0/E.mesD_i[indS1_i]
# print(indS1_i)
# print(gmmv(Adiff(E.xs_i[indS1_i]), E.NKL_i[indS1_i]))
# print(E.N01_i[indS1_i])
# print(E.NKL_i[indS1_i])
# print(Adiff(E.xs_i[indS1_i]))
# print(TKL01)
        # Equation for K
        row = conc((row, K, K, K, K))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKLKL, -TKLKL, TKL01, - TKL01))
        # Equation for L
        row = conc((row, L, L, L, L))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKLKL, TKLKL, -TKL01, TKL01))
        # Equation for S1
        row = conc((row, S1, S1, S1, S1))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKL01, TKL01, -T0101, T0101))
    # neither S0 nor S1 unknowns
    if len(ind_i[0]) > 0:
        K = phiC[E.Kin[ind_i]].tolist()
        L = phiC[E.Lin[ind_i]].tolist()
        S0 = phiV[E.inner[0][ind_i]].tolist()
        S1 = phiV[E.inner[1][ind_i]].tolist()

        TKLKL = gms(gmmv(Adiff(E.xs_i[ind_i]), E.NKL_i[ind_i]),
                    E.NKL_i[ind_i])/2.0/E.mesD_i[ind_i]
        TKL01 = gms(gmmv(Adiff(E.xs_i[ind_i]), E.NKL_i[ind_i]),
                    E.N01_i[ind_i])/2.0/E.mesD_i[ind_i]
        T0101 = gms(gmmv(Adiff(E.xs_i[ind_i]), E.N01_i[ind_i]),
                    E.N01_i[ind_i])/2.0/E.mesD_i[ind_i]
# print(ind_i)
# print(TKL01)
        # Equation for K
        row = conc((row, K, K, K, K))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKLKL, -TKLKL, TKL01, - TKL01))
        # Equation for L
        row = conc((row, L, L, L, L))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKLKL, TKLKL, -TKL01, TKL01))

    # ________________________________________________________
    # Boundary edges
    # ___________________________________________________________
    K = phiC[E.Kbnd].tolist()
    S0 = phiV[E.bnd[0]].tolist()
    S1 = phiV[E.bnd[1]].tolist()
    L = phiC_bnd.tolist()

    TKs01 = gms(gmmv(Adiff(E.xs_b), E.NKs_b), E.N01_b)/2.0/E.mesD_b
    T0101 = gms(gmmv(Adiff(E.xs_b), E.N01_b), E.N01_b)/2.0/E.mesD_b
    TKsKs = gms(gmmv(Adiff(E.xs_b), E.NKs_b), E.NKs_b)/2.0/E.mesD_b
    # contribution for the primal cell
    row = conc((row, K, K, K, K))
    col = conc((col, K, L, S0, S1))
    val = conc((val, TKsKs, -TKsKs, TKs01, -TKs01))

    # __________________________________________________________
    # Boundary unknowns
    # __________________________________________________________
    # contribution for exterior primal cells
    valL = [1.0]*len(L)
    uL = M_bnd['dirstr_full'][0][1]

    row = conc((row, L))
    col = conc((col, L))
    val = conc((val, valL))

    row_rhs = conc((row_rhs, L))
    val_rhs = conc((val_rhs, uL))

    # contribution of boundary dual cells
    indSbnd = np.where((phiV_bnd == 1))
    S = phiV[indSbnd].tolist()

    valS = [1.]*len(S)
    uS = M_bnd['dirstr_full'][1][1][indSbnd]

    row = conc((row, S))
    col = conc((col, S))
    val = conc((val, valS))

    row_rhs = conc((row_rhs, S))
    val_rhs = conc((val_rhs, uS))
# --------------------------------------------------------

    return (row, col, val), (row_rhs, val_rhs)
# =============================================================


def DDFVanisotropic_full_unknowns_mat(E, M_bnd, D_bnd, Adiff):
    """DDFVanisotropic_full_unknowns_mat(E, M_bnd, D_bnd, Adiff)

    computes the matrix discretization of the operator -div(A grad) via the
    DDFV finite volume scheme.

    parameters : E a DDFVMesh object, nu a constant
    returns : a triple row, col, val such that the coefficient of the matrix
        is non zero and row_rhs, val_rhs contribution to the rhs
    """
    if not E.isadmissible():
        raise TypeError('E does not have the right structure for this scheme')

    # initialization
    row = np.empty(0, dtype='int')
    col = np.empty(0, dtype='int')
    val = np.empty(0, dtype='float')
    # numbering
    phiC, phiV, phiC_bnd, phiV_bnd = D_bnd
    # unknowns are composed of all interior primal unknowns, all dual unknowns,
    # all boundary unknowns
    # phiC number of the interior primal unknowns in the global unknown vector
    # phiV number of the dual unknowns in the global unknown vector
    # phiC_bnd number of the exterior primal unknowns in the global unknown
    # vector
    # phiV_bnd detection of the boundary dual cell -1 si interieur, 1 si
    # exterieur
    # _____________________________________
    # Inner edges
    # _____________________________________
    # indS0S1 list of inner edges such that S0, S1 both are unknowns
    indS0S1_i = np.where((phiV_bnd[E.inner[0]] == -1)
                         * (phiV_bnd[E.inner[1]] == -1))
    # indS0 list of inner edges such that S0 are unknowns but not S1
    indS0_i = np.where((phiV_bnd[E.inner[0]] == -1)
                       * (phiV_bnd[E.inner[1]] == 1))
    # indS1 list of inner edges such that S1 are unknowns but not S0
    indS1_i = np.where((phiV_bnd[E.inner[0]] == 1)
                       * (phiV_bnd[E.inner[1]] == -1))
    # indS1 list of inner edges such that neither S0, S1 are unknowns
    ind_i = np.where((phiV_bnd[E.inner[0]] == 1)
                     * (phiV_bnd[E.inner[1]] == 1))
# print("phiV_bnd", phiV_bnd)
# print("indeS0S1", indS0S1_i)
# print("indeS0", indS0_i)
# print("indeS1", indS1_i)
# print("inde", ind_i)
    # ----------------------------------------
    # S0 et S1 unknowns
    if len(indS0S1_i[0]) > 0:
        K = phiC[E.Kin[indS0S1_i]].tolist()
        L = phiC[E.Lin[indS0S1_i]].tolist()
        S0 = phiV[E.inner[0][indS0S1_i]].tolist()
        S1 = phiV[E.inner[1][indS0S1_i]].tolist()
        TKLKL = gms(gmmv(Adiff(E.xs_i[indS0S1_i]), E.NKL_i[indS0S1_i]),
                    E.NKL_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        TKL01 = gms(gmmv(Adiff(E.xs_i[indS0S1_i]), E.NKL_i[indS0S1_i]),
                    E.N01_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        T0101 = gms(gmmv(Adiff(E.xs_i[indS0S1_i]), E.N01_i[indS0S1_i]),
                    E.N01_i[indS0S1_i])/2.0/E.mesD_i[indS0S1_i]
        # Equation for K
        row = conc((row, K, K, K, K))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKLKL, -TKLKL, TKL01, - TKL01))
        # Equation for L
        row = conc((row, L, L, L, L))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKLKL, TKLKL, -TKL01, TKL01))
        # Equation for S0
        row = conc((row, S0, S0, S0, S0))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKL01, -TKL01, T0101, -T0101))
        # Equation for S1
        row = conc((row, S1, S1, S1, S1))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKL01, TKL01, -T0101, T0101))
    # ---------------------------------------------
    # S0 unknowns
    if len(indS0_i[0]) > 0:
        K = phiC[E.Kin[indS0_i]].tolist()
        L = phiC[E.Lin[indS0_i]].tolist()
        S0 = phiV[E.inner[0][indS0_i]].tolist()
        S1 = phiV[E.inner[1][indS0_i]].tolist()

        TKLKL = gms(gmmv(Adiff(E.xs_i[indS0_i]), E.NKL_i[indS0_i]),
                    E.NKL_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        TKL01 = gms(gmmv(Adiff(E.xs_i[indS0_i]), E.NKL_i[indS0_i]),
                    E.N01_i[indS0_i])/2.0/E.mesD_i[indS0_i]
        T0101 = gms(gmmv(Adiff(E.xs_i[indS0_i]), E.N01_i[indS0_i]),
                    E.N01_i[indS0_i])/2.0/E.mesD_i[indS0_i]
# print(indS0_i)
# print(gmmv(Adiff(E.xs_i[indS0_i]), E.NKL_i[indS0_i]))
# print(E.N01_i[indS0_i])
# print(E.NKL_i[indS0_i])
# print(TKL01)
        # Equation for K
        row = conc((row, K, K, K, K))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKLKL, -TKLKL, TKL01, - TKL01))
        # Equation for L
        row = conc((row, L, L, L, L))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKLKL, TKLKL, -TKL01, TKL01))
        # Equation for S0
        row = conc((row, S0, S0, S0, S0))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKL01, -TKL01, T0101, -T0101))

    # -----------------------------------------------
    # S1 unknowns
    if len(indS1_i[0]) > 0:
        K = phiC[E.Kin[indS1_i]].tolist()
        L = phiC[E.Lin[indS1_i]].tolist()
        S0 = phiV[E.inner[0][indS1_i]].tolist()
        S1 = phiV[E.inner[1][indS1_i]].tolist()

        TKLKL = gms(gmmv(Adiff(E.xs_i[indS1_i]), E.NKL_i[indS1_i]),
                    E.NKL_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        TKL01 = gms(gmmv(Adiff(E.xs_i[indS1_i]), E.NKL_i[indS1_i]),
                    E.N01_i[indS1_i])/2.0/E.mesD_i[indS1_i]
        T0101 = gms(gmmv(Adiff(E.xs_i[indS1_i]), E.N01_i[indS1_i]),
                    E.N01_i[indS1_i])/2.0/E.mesD_i[indS1_i]
# print(indS1_i)
# print(gmmv(Adiff(E.xs_i[indS1_i]), E.NKL_i[indS1_i]))
# print(E.N01_i[indS1_i])
# print(E.NKL_i[indS1_i])
# print(Adiff(E.xs_i[indS1_i]))
# print(TKL01)
        # Equation for K
        row = conc((row, K, K, K, K))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKLKL, -TKLKL, TKL01, - TKL01))
        # Equation for L
        row = conc((row, L, L, L, L))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKLKL, TKLKL, -TKL01, TKL01))
        # Equation for S1
        row = conc((row, S1, S1, S1, S1))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKL01, TKL01, -T0101, T0101))
    # neither S0 nor S1 unknowns
    if len(ind_i[0]) > 0:
        K = phiC[E.Kin[ind_i]].tolist()
        L = phiC[E.Lin[ind_i]].tolist()
        S0 = phiV[E.inner[0][ind_i]].tolist()
        S1 = phiV[E.inner[1][ind_i]].tolist()

        TKLKL = gms(gmmv(Adiff(E.xs_i[ind_i]), E.NKL_i[ind_i]),
                    E.NKL_i[ind_i])/2.0/E.mesD_i[ind_i]
        TKL01 = gms(gmmv(Adiff(E.xs_i[ind_i]), E.NKL_i[ind_i]),
                    E.N01_i[ind_i])/2.0/E.mesD_i[ind_i]
        T0101 = gms(gmmv(Adiff(E.xs_i[ind_i]), E.N01_i[ind_i]),
                    E.N01_i[ind_i])/2.0/E.mesD_i[ind_i]
# print(ind_i)
# print(TKL01)
        # Equation for K
        row = conc((row, K, K, K, K))
        col = conc((col, K, L, S0, S1))
        val = conc((val, TKLKL, -TKLKL, TKL01, - TKL01))
        # Equation for L
        row = conc((row, L, L, L, L))
        col = conc((col, K, L, S0, S1))
        val = conc((val, -TKLKL, TKLKL, -TKL01, TKL01))

    # ________________________________________________________
    # Boundary edges
    # ___________________________________________________________
    K = phiC[E.Kbnd].tolist()
    S0 = phiV[E.bnd[0]].tolist()
    S1 = phiV[E.bnd[1]].tolist()
    L = phiC_bnd.tolist()

    TKs01 = gms(gmmv(Adiff(E.xs_b), E.NKs_b), E.N01_b)/2.0/E.mesD_b
    T0101 = gms(gmmv(Adiff(E.xs_b), E.N01_b), E.N01_b)/2.0/E.mesD_b
    TKsKs = gms(gmmv(Adiff(E.xs_b), E.NKs_b), E.NKs_b)/2.0/E.mesD_b
    # contribution for the primal cell
    row = conc((row, K, K, K, K))
    col = conc((col, K, L, S0, S1))
    val = conc((val, TKsKs, -TKsKs, TKs01, -TKs01))

    # __________________________________________________________
    # Boundary unknowns
    # __________________________________________________________
    # contribution for exterior primal cells
    valL = [1.0]*len(L)

    row = conc((row, L))
    col = conc((col, L))
    val = conc((val, valL))

    # contribution of boundary dual cells
    indSbnd = np.where((phiV_bnd == 1))
    S = phiV[indSbnd].tolist()

    valS = [1.]*len(S)

    row = conc((row, S))
    col = conc((col, S))
    val = conc((val, valS))


# --------------------------------------------------------

    return row, col, val
# =============================================================


def DDFVanisotropic_full_unknowns_rhs(E, M_bnd, D_bnd, Adiff):
    """DDFVanisotropic_full_unknowns_rhs(E, M_bnd, D_bnd, Adiff)

    computes the matrix discretization of the operator -div(A grad) via the
    DDFV finite volume scheme.

    parameters : E a DDFVMesh object, nu a constant
    returns : a triple row, col, val such that the coefficient of the matrix
        is non zero and row_rhs, val_rhs contribution to the rhs
    """
    # initialisation
    row_rhs = np.empty(0, dtype='int')
    val_rhs = np.empty(0, dtype='float')
    # numbering
    phiC, phiV, phiC_bnd, phiV_bnd = D_bnd
    # unknowns are composed of all interior primal unknowns, all dual unknowns,
    # all boundary unknowns
    # phiC number of the interior primal unknowns in the global unknown vector
    # phiV number of the dual unknowns in the global unknown vector
    # phiC_bnd number of the exterior primal unknowns in the global unknown
    # vector
    # phiV_bnd detection of the boundary dual cell -1 si interieur, 1 si
    # exterieur
    # ________________________________________________________
    # Boundary edges
    # ___________________________________________________________
    L = phiC_bnd.tolist()
    # __________________________________________________________
    # Boundary unknowns
    # __________________________________________________________
    # contribution for exterior primal cells
    uL = M_bnd['dirstr_full'][0][1]

    row_rhs = conc((row_rhs, L))
    val_rhs = conc((val_rhs, uL))

    # contribution of boundary dual cells
    indSbnd = np.where((phiV_bnd == 1))
    S = phiV[indSbnd].tolist()

    uS = M_bnd['dirstr_full'][1][1][indSbnd]

    row_rhs = conc((row_rhs, S))
    val_rhs = conc((val_rhs, uS))
# --------------------------------------------------------

    return row_rhs, val_rhs