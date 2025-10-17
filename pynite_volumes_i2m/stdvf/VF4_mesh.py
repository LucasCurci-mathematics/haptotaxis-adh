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

class VF4Struct(es.Mesh):

    def __init__(self, c, v, ai, ae, Ki, Li, Kb, geom=None):
        super().__init__(c, v, ai, ae, Ki, Li, Kb)
        self.pointvars.update({'xs_i', 'xs_b'})
        self.vectorvars.update({'nKL_i', 'nKs_b'})

        if not checkadmissibility((c, v, ai, Ki, Li)):
            raise ValueError('Given data does not satisfy admissibility'
                             + 'condition')
        if geom is None:
            self.compute_vol()
            self.create_geometry()
        else:
            self.vol = geom['vol']

            self.xs_i = geom['xs_i']
            self.xs_b = geom['xs_b']
            self.mes_i = geom['mes_i']
            self.mes_b = geom['mes_b']

            self.dKL = geom['dKL']
            self.dKs_i = geom['dKs_i']
            self.dLs_i = geom['dLs_i']
            self.dKs_b = geom['dKs_b']

            self.nKL_i = geom['nKL_i']
            self.nKs_b = geom['nKs_b']
        

    def create_geometry(self):
        """ Create all the geometric information related to the mesh.
            This method will set geometric attributes for the edges.
        """
        s_i = self.vert[self.inner]
        s_b = self.vert[self.bnd]
        k_i = self.centres[self.Kin]
        l_i = self.centres[self.Lin]
        k_b = self.centres[self.Kbnd]

        xs_b = s_b[0]-(np.tile(geo.multscalar(s_b[1]-s_b[0], s_b[0]-k_b)
                       / la.norm(s_b[1]-s_b[0], axis=1)**2, (2, 1)).T
                       * (s_b[1]-s_b[0]))
        xs_i = k_i+(np.tile(geo.wedge(s_i[1]-s_i[0], s_i[1]-k_i)
                    / geo.wedge(s_i[1]-s_i[0], l_i-k_i), (2, 1)).T
                    * (l_i-k_i))
        self.xs_i = xs_i
        self.xs_b = xs_b

        self.mes_i = la.norm(s_i[1]-s_i[0], axis=1)
        self.mes_b = la.norm(s_b[1]-s_b[0], axis=1)

        self.dKL = la.norm(l_i-k_i, axis=1)
        self.dLs_i = la.norm(xs_i-l_i, axis=1)
        self.dKs_i = la.norm(xs_i-k_i, axis=1)
        self.dKs_b = la.norm(xs_b-k_b, axis=1)

        sgn_i = np.sign(geo.wedge(l_i-k_i, s_i[1]-s_i[0]))
        if not sgn_i.all():
            raise ValueError('Some centers where on the edge suppose to bound'
                             + 'them')
        self.nKL_i = np.tile(sgn_i, (2, 1)).T*geo.turn(s_i[0]-s_i[1])
        nb = geo.turn(s_b[1]-s_b[0])
        sgn_b = np.sign(geo.multscalar(s_b-k_b, nb))
        sgn_b = np.where(np.abs(sgn_b[0]) > 0.1, sgn_b[0], sgn_b[1])
        if not sgn_b.all():
            raise ValueError('Problem when computing outer normals')
        self.nKs_b = np.tile(sgn_b, (2, 1)).T*geo.turn(s_b[1]-s_b[0])
        self.getbox()

    def compute_vol(self):
        """Compute the volumes of all the elements in the mesh"""
        self.vol = np.zeros(self.nvol)
        k_i = self.centres[self.Kin]
        l_i = self.centres[self.Lin]
        k_bnd = self.centres[self.Kbnd]
        s_i = self.vert[self.inner]
        s_bnd = self.vert[self.bnd]
        mKs_i = geo.triarea(k_i, s_i[0], s_i[1])
        mLs_i = geo.triarea(l_i, s_i[0], s_i[1])
        mKs_b = geo.triarea(k_bnd, s_bnd[0], s_bnd[1])
        for i in range(self.nvol):
            Iin = np.where(self.Kin == i)
            Jin = np.where(self.Lin == i)
            Ibnd = np.where(self.Kbnd == i)
            self.vol[i] = (np.sum(mKs_i[Iin]) + np.sum(mLs_i[Jin])
                           + np.sum(mKs_b[Ibnd]))

    def toDDFV(self):
        pass


def checkadmissibility(M):
    if isinstance(M, es.Mesh):
        c = M.centres
        v = M.vert
        ai = M.inner
        Ki = M.Kin
        Li = M.Lin
    else:
        c, v, ai, Ki, Li = M
    s_i = v[ai]
    k_i = c[Ki]
    l_i = c[Li]
    t = geo.multscalar(s_i[1]-s_i[0], k_i-l_i)
    return (np.abs(t) <= es._FLOAT_TEST).all()
    


def norm(E, u, which='L2'):
    if which == 'L2':
        return np.sqrt(np.sum(E.vol*u**2))
    if which == 'H1':
        return np.sqrt(np.sum(E.mes_i*E.dKL*((u[E.Kin]-u[E.Lin])/E.dKL)**2))


def VF4(M):
    '''
    VF4(M)

    If M is admissible for the VF4 structure, return a VF4Struct based on M.
    Raises ValueError() otherwise.

    Parameters
    ----------
    M : Mesh
        The basic Mesh object to which we give a structure.

    Returns
    -------
    E : V4Struct
        The complete geometric VF4 structure associated to M.

    '''
    if checkadmissibility(M):
        E = VF4Struct(M.centres, M.vert, M.inner, M.bnd, M.Kin, M.Lin, M.Kbnd)
        return E
    else:
        raise ValueError('Mesh does not satisfy the admissibility condition'
                         + 'necessary to write VF4 schemes')


