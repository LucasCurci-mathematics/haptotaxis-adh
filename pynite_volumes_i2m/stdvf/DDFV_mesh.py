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
from matplotlib.colors import Normalize
from pynite_volumes_i2m.stdvf import geometry as geo
import warnings as wng

conc = np.concatenate
gms = geo.multscalar
gmmv = geo.multmatvect


class PolyCollectionWithData(coll.PolyCollection):
    def __init__(self, verts, data, sizes=None, closed=True, **kwargs):
        
        self.data = data
        super().__init__(verts, sizes, closed, **kwargs)


def vnorm(u):
    if u.ndim == 1:
        return np.abs(u)
    else:
        return np.linalg.norm(u, 2, 1)


class DDFVStruct(es.Mesh):
    def __init__(self, c, v, ai, ae, Ki, Li, Kb, ddfvtype='classic',
                 geom=None):
        super().__init__(c, v, ai, ae, Ki, Li, Kb)
        self.pointvars.update({'xs_i', 'xs_b', })
        self.vectorvars.update({'NKs_i', 'N01_i', 'NKs_b', 'N01_b'})
        self.bndvert = np.unique(ae)
        # self.vert[self.bndvert] should be the vertices on the bounday
        if geom is None:
            self.create_geometry(ddfvtype)
            self.compute_vol()
        else:
            self.volp = geom['volp']
            self.vold = geom['vold']

            self.xs_i = geom['xs_i']
            self.xs_b = geom['xs_b']

            self.dKL = geom['dKL']
            self.dKs_i = geom['dKs_i']
            self.dLs_i = geom['dLs_i']
            self.dKs_b = geom['dKs_b']

            self.m1Ks_i = geom['m1Ks_i']
            self.m0Ks_i = geom['m0Ks_i']
            self.m1Ls_i = geom['m1Ls_i']
            self.m0Ls_i = geom['m0Ls_i']
            self.mesD_i = geom['mesD_i']

            self.m1Ks_b = geom['m1Ks_b']
            self.m0Ks_b = geom['m0Ks_b']
            self.mesD_b = geom['mesD_b']

            self.NKL_i = geom['NKs_i']
            self.N01_i = geom['N01_i']
            self.N01K_i = geom['N01K_i']
            self.N01L_i = geom['N01L_i']
            self.NKs_b = geom['NKs_b']
            self.N01_b = geom['N01_b']

    def create_geometry(self, ddfvtype):

        s_i = self.vert[self.inner]
        s_b = self.vert[self.bnd]
        k_i = self.centres[self.Kin]
        l_i = self.centres[self.Lin]
        k_b = self.centres[self.Kbnd]
        

        if ddfvtype == 'classic':
            xs_b = s_b[0]-(np.tile(gms(s_b[1]-s_b[0], s_b[0]-k_b)
                           / la.norm(s_b[1]-s_b[0], axis=1)**2, (2, 1)).T
                           * (s_b[1]-s_b[0]))
            xs_i = k_i+(np.tile(geo.wedge(s_i[1]-s_i[0], s_i[1]-k_i)
                        / geo.wedge(s_i[1]-s_i[0], l_i-k_i), (2, 1)).T
                        * (l_i-k_i))
        if ddfvtype == 'classic_bnd_barycenter':
            xs_b = 0.5*(s_b[0]+s_b[1])
            xs_i = k_i+(np.tile(geo.wedge(s_i[1]-s_i[0], s_i[1]-k_i)
                        / geo.wedge(s_i[1]-s_i[0], l_i-k_i), (2, 1)).T
                        * (l_i-k_i))
        if ddfvtype == 'barycenter':
            xs_i = 0.5*(s_i[0]+s_i[1])
            xs_b = 0.5*(s_b[0]+s_b[1])

        self.xs_i = xs_i
        self.xs_b = xs_b
        self.mes_i = la.norm(s_i[1]-s_i[0], axis=1)
        self.mes_b = la.norm(s_b[1]-s_b[0], axis=1)
        self.dKL = la.norm(k_i-l_i, axis=1)
        self.dKs_i = la.norm(xs_i-k_i, axis=1)
        self.dLs_i = la.norm(xs_i-l_i, axis=1)
        self.dKs_b = la.norm(xs_b-k_b, axis=1)
        self.m1Ls_i = geo.triarea(s_i[1], l_i, xs_i)
        self.m0Ls_i = geo.triarea(s_i[0], l_i, xs_i)
        self.m1Ks_i = geo.triarea(s_i[1], k_i, xs_i)
        self.m0Ks_i = geo.triarea(s_i[0], k_i, xs_i)
        self.mesD_i = self.m0Ks_i+self.m1Ks_i+self.m0Ls_i+self.m1Ls_i
        self.m1Ks_b = geo.triarea(s_b[1], k_b, xs_b)
        self.m0Ks_b = geo.triarea(s_b[0], k_b, xs_b)
        self.mesD_b = self.m0Ks_b+self.m1Ks_b
        
        self.size = np.sqrt(max(max(self.mesD_i),max(self.mesD_b)))

        sgn_i = np.sign(geo.wedge(l_i-k_i, s_i[1]-s_i[0]))
        if not sgn_i.all():
            print(sgn_i)
            raise ValueError('Some centers where on the edge suppose to bound'
                             + 'them')
        self.NKL_i = np.tile(sgn_i, (2, 1)).T*geo.turn(s_i[0]-s_i[1])
        self.N01_i = np.tile(sgn_i, (2, 1)).T*geo.turn(l_i-k_i)
        self.N01K_i = np.tile(sgn_i, (2, 1)).T*geo.turn(xs_i-k_i)
        self.N01L_i = np.tile(sgn_i, (2, 1)).T*geo.turn(l_i-xs_i)

        sgn_b = np.sign(geo.wedge(xs_b-k_b, s_b[1]-s_b[0]))

        if not sgn_b.all():
            raise ValueError('Problem when computing outer normals')
        self.NKs_b = np.tile(sgn_b, (2, 1)).T*geo.turn(s_b[0]-s_b[1])
        self.N01_b = np.tile(sgn_b, (2, 1)).T*geo.turn(xs_b-k_b)

        self.getbox()

    def compute_vol(self):
        """Compute the volumes of all the elements in the mesh"""
        self.volp = np.zeros(self.nvol)
        self.vold = np.zeros(self.nvert)
        # Primal mesh

        for i in range(self.nvol):
            Iin = np.where(self.Kin == i)
            Jin = np.where(self.Lin == i)
            Ibnd = np.where(self.Kbnd == i)
            self.volp[i] = (np.sum(self.m1Ks_i[Iin])
                            + np.sum(self.m0Ks_i[Iin])
                            + np.sum(self.m1Ls_i[Jin])
                            + np.sum(self.m0Ls_i[Jin])
                            + np.sum(self.m1Ks_b[Ibnd])
                            + np.sum(self.m0Ks_b[Ibnd]))

        # Dual mesh

        for i in range(self.nvert):
            Iin = np.where(self.inner[0] == i)
            Jin = np.where(self.inner[1] == i)
            Ibnd = np.where(self.bnd[0] == i)
            Jbnd = np.where(self.bnd[1] == i)
            self.vold[i] = (np.sum(self.m0Ks_i[Iin])
                            + np.sum(self.m0Ls_i[Iin])
                            + np.sum(self.m1Ls_i[Jin])
                            + np.sum(self.m1Ks_i[Jin])
                            + np.sum(self.m0Ks_b[Ibnd])
                            + np.sum(self.m1Ks_b[Jbnd]))

    def plotmesh_primal_dual_diamond(self, primal=True, primal_number=False, 
        dual=False,dual_number=False, ind_vert_bnd=None, diamond_int=False, diamond_int_number=False, 
        diamond_ext=False, diamond_ext_number=False, normal=False, **how):
        """ Draw a plot of the mesh and dual mesh.
        Primal mesh in blue lines. BDual mesh in magenta dashed. Centers as
        circles. Vertices as squares. x_sigma as x. nKs as arrows.
        """
        mx, Mx, my, My = self.box
        hx = 0.015*(Mx-mx)
        hy = 0.015*(My-my)
        ax = plt.gca()
        ax.set_xlim((1.1*mx-0.1*Mx, -0.1*mx+1.1*Mx))
        ax.set_ylim((1.1*my-0.1*My, -0.1*my+1.1*My))
        ax.set_aspect('equal')

        s_i = self.vert[self.inner]
        s_b = self.vert[self.bnd]
        k_i = self.centres[self.Kin]
        l_i = self.centres[self.Lin]
        x_i = self.xs_i
        k_b = self.centres[self.Kbnd]
        x_b = self.xs_b
        # maillage primal
        
        if primal:
            X_i = np.stack((s_i[0, :, 0], s_i[1, :, 0]))
            Y_i = np.stack((s_i[0, :, 1], s_i[1, :, 1]))
            X_b = np.stack((s_b[0, :, 0], s_b[1, :, 0]))
            Y_b = np.stack((s_b[0, :, 1], s_b[1, :, 1]))
            plt.plot(X_i, Y_i, '-k')
            plt.plot(X_b, Y_b, '-k')
            plt.plot(self.centres[:, 0], self.centres[:, 1], 'ko', **how)
            plt.plot(x_b[:, 0], x_b[:, 1], 'o', markeredgecolor='k',
                 markerfacecolor='white', **how)
            

        # maillage dual
        if dual:
             X_i = np.stack((k_i[:, 0], x_i[:, 0], l_i[:, 0]))
             Y_i = np.stack((k_i[:, 1], x_i[:, 1], l_i[:, 1]))
             X_b = np.stack((k_b[:, 0], x_b[:, 0]))
             Y_b = np.stack((k_b[:, 1], x_b[:, 1]))
             plt.plot(X_i, Y_i, '-.m')
             plt.plot(X_b, Y_b, '-.m')
             if ind_vert_bnd is None:
                 plt.plot(self.vert[:, 0], self.vert[:, 1], 'sm', **how)
             else:
                 ind_vert_int=[]
                 for i in range(self.nvert):
                     if i not in ind_vert_bnd:
                         ind_vert_int.append(i)
                 print(ind_vert_int)
                 plt.plot(self.vert[ind_vert_bnd, 0], self.vert[ind_vert_bnd, 1],
                          's', markeredgecolor='m',markerfacecolor='white', **how)
                 plt.plot(self.vert[ind_vert_int, 0], self.vert[ind_vert_int, 1], 'sm', **how)

        # Maillage diamand
         
        if diamond_int:
             X_i = np.stack((k_i[:, 0], s_i[0, :, 0], l_i[:, 0],
                        s_i[1, :, 0], k_i[:, 0]))
             Y_i = np.stack((k_i[:, 1], s_i[0, :, 1], l_i[:, 1],
                        s_i[1, :, 1], k_i[:, 1]))
             plt.plot(X_i, Y_i, ':c')
        if diamond_ext:  
             X_b = np.stack((k_b[:, 0], s_b[0, :, 0], s_b[1, :, 0], k_b[:, 0]))
             Y_b = np.stack((k_b[:, 1], s_b[0, :, 1], s_b[1, :, 1], k_b[:, 1]))
             plt.plot(X_b, Y_b, '--b')
        # numero des mailles
        if primal_number:
            for k in range(self.nvol):
                plt.text(self.centres[k, 0]+hx,
                         self.centres[k, 1]+hy,
                         str(k), fontdict={'color': 'k'})
        if dual_number:        
            for k in range(self.nvert):
                plt.text(self.vert[k, 0]+hx,
                         self.vert[k, 1]+hy,
                         str(k), fontdict={'color': 'm'})
        
        if diamond_int_number:
            xs_i=1/2*(self.vert[self.inner[0, :]]+self.vert[self.inner[1, :]])
            for k in range(self.nin):
                plt.text(x_i[k, 0]+hx,
                         x_i[k, 1]+hy,
                         str(k), fontdict={'color': 'c'})
                plt.plot(x_i[k, 0], x_i[k, 1], 'cx', **how)
        if diamond_ext_number:   
            xs_b=1/2*(self.vert[self.bnd[0, :]]+self.vert[self.bnd[1, :]])
           
    
            for k in range(self.nbnd):
                plt.text(x_b[k, 0]+hx,
                         x_b[k, 1]+hy,
                         str(k), fontdict={'color': 'b'})
                plt.plot(x_b[k, 0], x_b[k, 1], 'bx', **how)

       
        # plot des normales
        if normal:
            plt.quiver(x_i[:, 0], x_i[:, 1], self.NKL_i[:, 0], self.NKL_i[:, 1],
                       color='k', width=0.002, headwidth=3., headlength=3.)
            plt.quiver(x_i[:, 0], x_i[:, 1], self.N01_i[:, 0], self.N01_i[:, 1],
                       color='m', width=0.002, headwidth=3., headlength=3.)
            plt.quiver(x_b[:, 0], x_b[:, 1], self.NKs_b[:, 0], self.NKs_b[:, 1],
                       color='k', width=0.002, headwidth=3., headlength=3.)
            plt.quiver(x_b[:, 0], x_b[:, 1], self.N01_b[:, 0], self.N01_b[:, 1],
                       color='m', width=0.002, headwidth=3., headlength=3.)

    def plotmesh_primal_dual_diamond_light(self, **how):
        """ Draw a plot of the mesh and dual mesh.
        Primal mesh in blue lines. BDual mesh in magenta dashed. Centers as
        circles. Vertices as squares. x_sigma as x. nKs as arrows.
        """
        mx, Mx, my, My = self.box
        if 'axes' in how.keys():
            ax = how['axes']
        else:
            ax = plt.gca()
            ax.set_xlim((1.1*mx-0.1*Mx, -0.1*mx+1.1*Mx))
            ax.set_ylim((1.1*my-0.1*My, -0.1*my+1.1*My))
            ax.set_aspect('equal')

        s_i = self.vert[self.inner]
        s_b = self.vert[self.bnd]
        k_i = self.centres[self.Kin]
        l_i = self.centres[self.Lin]
        x_i = self.xs_i
        k_b = self.centres[self.Kbnd]
        x_b = self.xs_b
        # maillage primal
        X_i = np.stack((s_i[0, :, 0], s_i[1, :, 0]))
        Y_i = np.stack((s_i[0, :, 1], s_i[1, :, 1]))
        X_b = np.stack((s_b[0, :, 0], s_b[1, :, 0]))
        Y_b = np.stack((s_b[0, :, 1], s_b[1, :, 1]))
        ax.plot(X_i, Y_i, '-b')
        ax.plot(X_b, Y_b, '-b')

        # maillage dual
        X_i = np.stack((k_i[:, 0], x_i[:, 0], l_i[:, 0]))
        Y_i = np.stack((k_i[:, 1], x_i[:, 1], l_i[:, 1]))
        X_b = np.stack((k_b[:, 0], x_b[:, 0]))
        Y_b = np.stack((k_b[:, 1], x_b[:, 1]))

        ax.plot(X_i, Y_i, '-.m')
        ax.plot(X_b, Y_b, '-.m')
        # changer le style des marker des sommets du bord
        ax.plot(self.vert[:, 0], self.vert[:, 1], 'sm', **how)
        ax.plot(self.centres[:, 0], self.centres[:, 1], 'bo', **how)
        ax.plot(x_b[:, 0], x_b[:, 1], 'o', markeredgecolor='b',
                markerfacecolor='white', **how)

        # Maillage diamand
        X_i = np.stack((k_i[:, 0], s_i[0, :, 0], l_i[:, 0],
                        s_i[1, :, 0], k_i[:, 0]))
        Y_i = np.stack((k_i[:, 1], s_i[0, :, 1], l_i[:, 1],
                        s_i[1, :, 1], k_i[:, 1]))
        X_b = np.stack((k_b[:, 0], s_b[0, :, 0], s_b[1, :, 0], k_b[:, 0]))
        Y_b = np.stack((k_b[:, 1], s_b[0, :, 1], s_b[1, :, 1], k_b[:, 1]))

        ax.plot(X_i, Y_i, ':g')
        ax.plot(X_b, Y_b, ':g')
        return ax
    
    def plotmesh(self, primal=True, primal_center=False, primal_number=False, 
        dual=False,dual_center=False, dual_number=False, ind_vert_bnd=None, diamond_int=False, diamond_int_number=False, 
        diamond_ext=False, diamond_ext_number=False, normal=False, **how):
        """ Draw a plot of the mesh and dual mesh.
        Primal mesh in blue lines. BDual mesh in magenta dashed. Centers as
        circles. Vertices as squares. x_sigma as x. nKs as arrows.
        """
        mx, Mx, my, My = self.box
        hx = 0.015*(Mx-mx)
        hy = 0.015*(My-my)
        if 'axes' in how.keys():
            ax = how['axes']
        else:
            ax = plt.gca()
       
        ax.set_xlim((1.1*mx-0.1*Mx, -0.1*mx+1.1*Mx))
        ax.set_ylim((1.1*my-0.1*My, -0.1*my+1.1*My))
        ax.set_aspect('equal')

        s_i = self.vert[self.inner]
        s_b = self.vert[self.bnd]
        k_i = self.centres[self.Kin]
        l_i = self.centres[self.Lin]
        x_i = self.xs_i
        k_b = self.centres[self.Kbnd]
        x_b = self.xs_b
        # maillage primal
        
        if primal:
            X_i = np.stack((s_i[0, :, 0], s_i[1, :, 0]))
            Y_i = np.stack((s_i[0, :, 1], s_i[1, :, 1]))
            X_b = np.stack((s_b[0, :, 0], s_b[1, :, 0]))
            Y_b = np.stack((s_b[0, :, 1], s_b[1, :, 1]))
            ax.plot(X_i, Y_i, '-k')
            ax.plot(X_b, Y_b, '-k')
        if primal_center:     
            ax.plot(self.centres[:, 0], self.centres[:, 1], 'ko', **how)
            ax.plot(x_b[:, 0], x_b[:, 1], 'o', markeredgecolor='k',
                 markerfacecolor='white', **how)
            

        # maillage dual
        if dual:
             X_i = np.stack((k_i[:, 0], x_i[:, 0], l_i[:, 0]))
             Y_i = np.stack((k_i[:, 1], x_i[:, 1], l_i[:, 1]))
             X_b = np.stack((k_b[:, 0], x_b[:, 0]))
             Y_b = np.stack((k_b[:, 1], x_b[:, 1]))
             ax.plot(X_i, Y_i, '-.m')
             ax.plot(X_b, Y_b, '-.m')
        if dual_center:      
             if ind_vert_bnd is None:
                 ax.plot(self.vert[:, 0], self.vert[:, 1], 'sm', **how)
             else:
                 ind_vert_int=[]
                 for i in range(self.nvert):
                     if i not in ind_vert_bnd:
                         ind_vert_int.append(i)
                 print(ind_vert_int)
                 ax.plot(self.vert[ind_vert_bnd, 0], self.vert[ind_vert_bnd, 1],
                          's', markeredgecolor='m',markerfacecolor='white', **how)
                 ax.plot(self.vert[ind_vert_int, 0], self.vert[ind_vert_int, 1], 'sm', **how)

        # Maillage diamand
         
        if diamond_int:
             X_i = np.stack((k_i[:, 0], s_i[0, :, 0], l_i[:, 0],
                        s_i[1, :, 0], k_i[:, 0]))
             Y_i = np.stack((k_i[:, 1], s_i[0, :, 1], l_i[:, 1],
                        s_i[1, :, 1], k_i[:, 1]))
             ax.plot(X_i, Y_i, ':c')
        if diamond_ext:  
             X_b = np.stack((k_b[:, 0], s_b[0, :, 0], s_b[1, :, 0], k_b[:, 0]))
             Y_b = np.stack((k_b[:, 1], s_b[0, :, 1], s_b[1, :, 1], k_b[:, 1]))
             ax.plot(X_b, Y_b, '--b')
        # numero des mailles
        if primal_number:
            for k in range(self.nvol):
                ax.text(self.centres[k, 0]+hx,
                         self.centres[k, 1]+hy,
                         str(k), fontdict={'color': 'k'})
        if dual_number:        
            for k in range(self.nvert):
                ax.text(self.vert[k, 0]+hx,
                         self.vert[k, 1]+hy,
                         str(k), fontdict={'color': 'm'})
        
        if diamond_int_number:
            xs_i=1/2*(self.vert[self.inner[0, :]]+self.vert[self.inner[1, :]])
            for k in range(self.nin):
                ax.text(x_i[k, 0]+hx,
                         x_i[k, 1]+hy,
                         str(k), fontdict={'color': 'c'})
                ax.plot(x_i[k, 0], x_i[k, 1], 'cx', **how)
        if diamond_ext_number:   
            xs_b=1/2*(self.vert[self.bnd[0, :]]+self.vert[self.bnd[1, :]])
           
    
            for k in range(self.nbnd):
                ax.text(x_b[k, 0]+hx,
                         x_b[k, 1]+hy,
                         str(k), fontdict={'color': 'b'})
                ax.plot(x_b[k, 0], x_b[k, 1], 'bx', **how)

       
        # plot des normales
        if normal:
            ax.quiver(x_i[:, 0], x_i[:, 1], self.NKL_i[:, 0], self.NKL_i[:, 1],
                       color='k', width=0.002, headwidth=3., headlength=3.)
            ax.quiver(x_i[:, 0], x_i[:, 1], self.N01_i[:, 0], self.N01_i[:, 1],
                       color='m', width=0.002, headwidth=3., headlength=3.)
            ax.quiver(x_b[:, 0], x_b[:, 1], self.NKs_b[:, 0], self.NKs_b[:, 1],
                       color='k', width=0.002, headwidth=3., headlength=3.)
            ax.quiver(x_b[:, 0], x_b[:, 1], self.N01_b[:, 0], self.N01_b[:, 1],
                       color='m', width=0.002, headwidth=3., headlength=3.)

        return ax

    def discretize(self, f, where='mesh'):
        if where in {'mesh', 'm'}:
            if callable(f):
                p = f(self.centres)
                d = f(self.vert)
                pb = f(self.xs_b)
                return conc((p, d, pb))
            else:
                return f 
        elif where in {'diam', 'd'}:
            if callable(f):
                diam_i = f(self.xs_i)
                diam_b = f(self.xs_b)
                return conc((diam_i, diam_b))
            else:
                return f
        else:
            raise ValueError('Discretize solution only on: mesh or diam')

    def grad(self, f):
        fd = self.discretize(f, 'mesh')
        os = fd.shape[1:]  # arrival space of f
        p = fd[:self.nvol]
        d = fd[self.nvol:self.nvol+self.nvert]
        pb = fd[self.nvol+self.nvert:]
        g_i = np.empty((self.nin, 2) + os, dtype=fd.dtype)
        g_b = np.empty((self.nbnd, 2) + os, dtype=fd.dtype)
        g_i[:, 0] = (0.5/self.mesD_i
                     * ((p[self.Lin]-p[self.Kin]).T*self.NKL_i[:, 0]
                        + (d[self.inner[1]]-d[self.inner[0]]).T*self.N01_i[:, 0])).T
        g_i[:, 1] = (0.5/self.mesD_i
                     * ((p[self.Lin]-p[self.Kin]).T*self.NKL_i[:, 1]
                        + (d[self.inner[1]]-d[self.inner[0]]).T*self.N01_i[:, 1])).T
        g_b[:, 0] = (0.5/self.mesD_b
                     * ((pb-p[self.Kbnd]).T*self.NKs_b[:, 0]
                        + (d[self.bnd[1]]-d[self.bnd[0]]).T*self.N01_b[:, 0])).T
        g_b[:, 1] = (0.5/self.mesD_b
                     * ((pb-p[self.Kbnd]).T*self.NKs_b[:, 1]
                        + (d[self.bnd[1]]-d[self.bnd[0]]).T*self.N01_b[:, 1])).T
        return conc((g_i, g_b))
    
    
    def ecart_primal_dual(self, f):
        fd = self.discretize(f, 'diam')
        os = fd.shape[1:]  # arrival space of f
        p = fd[:self.nvol]
        d = fd[self.nvol:self.nvol+self.nvert]
        g_i = np.empty((self.nin, 2) + os, dtype=fd.dtype)
        g_b = np.empty((self.nbnd, 2) + os, dtype=fd.dtype)
        g_i[:, 0] =  (((p[self.Kin]-d[self.inner[0]])**2) 
                           + ((p[self.Lin]-d[self.inner[0]])**2)
                           + ((p[self.Kin]-d[self.inner[1]])**2)  
                           + ((p[self.Lin]-d[self.inner[1]])**2))
        g_b[:, 0] = 0
        g_b[:, 1] = 0
        return conc((g_i, g_b))
    
    
    
    def grad_tau_primal(self,f):
        fd = self.grad(f)
        fd_in = fd[:self.nin]  #discrete gradient on inner diams
        fd_bnd = fd[self.nin:]  #discrete gradient on boundary diams
        grad_t = np.zeros((self.nvol,2))      
        
        for i in range(self.nin):
            grad_t[self.Kin[i]] += fd_in[i] * (self.m0Ks_i[i] + self.m1Ks_i[i])  
            grad_t[self.Lin[i]] += fd_in[i] * (self.m0Ls_i[i] + self.m1Ls_i[i])  
            
        for i in range(self.nbnd):
            grad_t[self.Kbnd[i]] += fd_bnd[i]*(self.m0Ks_b[i] + self.m1Ks_b[i])
            
        for k in range(self.nvol):
            grad_t[k] = (1/self.volp[k]) * grad_t[k]
            
        return grad_t
        
    def grad_tau_star(self,f):
        fd = self.grad(f)
        fd_in = fd[:self.nin] #discrete gradient on inner diams
        fd_bnd = fd[self.nin:] #discrete gradient on boundary diams
        
        grad_t_star = np.zeros((self.nvert,2))    
        
        for i in range(self.nin):
            S0 = self.inner[0,i]
            S1 = self.inner[1,i]
            grad_t_star[S0] += fd_in[i] * (self.m0Ks_i[i] + self.m0Ls_i[i])  
            grad_t_star[S1] += fd_in[i] * (self.m1Ks_i[i] + self.m1Ls_i[i])  
            
        for i in range(self.nbnd):
            S0 = self.bnd[0,i]
            S1 = self.bnd[1,i]
            grad_t_star[S0] += fd_bnd[i] * (self.m0Ks_b[i])
            grad_t_star[S1] += fd_bnd[i] * (self.m1Ks_b[i])
            
        for k in range(self.nvert):
            grad_t_star[k] = (1/self.vold[k]) * grad_t_star[k]
            
        return grad_t_star
    
    def grad_tau(self,f, D_bnd):
        phiC, phiV, phiC_bnd, phiV_bnd = D_bnd 
        ind = np.where(phiV > -1)[0]
        grad_t = np.zeros((len(phiC) + len(phiV[ind]) , 2))
        grad_t[phiC, :] = self.grad_tau_primal(f)
        grad_t[phiV[ind], :] = self.grad_tau_star(f)[ind]
        return grad_t  
            

    def norm(self, f, which="primal", r=2):
        if which in {'primal', 'dual', 'mesh',
                     'all', 'p', 'd', 'star', 'both'}:
            t = self.discretize(f, 'mesh')
        else:
            t = self.discretize(f, 'diam')
        if r == 'inf':
            return np.max(vnorm(t))
        else:
            if which in {'diam_in'}:
                return (self.mesD_i.dot(vnorm(t[:self.nin])**r))**(1/r)
            elif which in {'diam_bnd'}:
                return (self.mesD_b.dot(vnorm(t[self.nin:])**r))**(1/r)
            elif which in {'diam', 'diam_all'}:
                return (self.mesD_i.dot(vnorm(t[:self.nin])**r)
                        + self.mesD_b.dot(vnorm(t[self.nin:])**r))**(1/r)
            elif which in {'primal', 'p'}:
                return (self.volp.dot(vnorm(t[:self.nvol])**r)
                        + self.mesD_b.dot(vnorm(t[self.nvol+self.nvert:])**r))**(1/r)
            elif which in {'dual', 'd', 'star'}:
                return np.sum(self.vold*vnorm(t[self.nvol:self.nvol+self.nvert])**r)**(1/r)
            elif which in {'mesh', 'all', 'both'}:
                return (0.5*self.volp.dot(vnorm(t[:self.nvol])**r)
                        + 0.5*self.vold.dot(vnorm(t[self.nvol:self.nvol+self.nvert])**r))**(1/r)
            else:
                raise ValueError('Norm type can only be:\n'
                                 + 'primal, dual, mesh,\n'
                                 + 'diam_in, diam_bnd or diam')

    def h1norm(self, f, which='semi'):
        fd = self.discretize(f)
        g = self.grad(fd)
        if which in {'semi'}:
            return self.norm(g, 'diam')
        else:
            return np.sqrt(0.5*self.volp*vnorm(fd[:self.nvol])**2
                           + 0.5*self.vold*vnorm(fd[self.nvol:self.nvol+self.nvert])**2
                           + self.mesD_i*vnorm(g[:self.nin])**2
                           + self.mesD_b*vnorm(g[self.nin:])**2)
            

    def plotmesh_light(self, figtype='both', **how):
        wng.warn("Don't use plotmesh_light(E, figtype, **kwargs)"
             + " use E.plotmesh(**kwargs)",
             DeprecationWarning)
        return self.plotmesh()


def plotmesh_light2(E, figtype='both', **how):
    wng.warn("Don't use plotmesh_light2(E, figtype, **kwargs)"
             + " use E.plotmesh(**kwargs)",
             DeprecationWarning)
    return E.plotmesh()

def plotdiscrete_new(E, f, figtype='primal', **data):
    """
    Plot a discrete function f on the mesh with edge structure E.

    The function will draw on the current figure. It will automatically add a
    colorbar at its right.

    Additional arguments can be passed to plot with a keyword framework.
    Current supported keywords are:
    scale : set the scale for the colormap. If scale is absent or the chain
        'free', then the colormap will be streched over the minimum and maximum
        values of f. Otherwise, scale must equal a couple (min, max) and the
        colormap will be stretched over theses values. Note that in this case,
        values of f lower thant min or larger than max will be saturated to the
        corresponding value in the scale.
    pos : for subplot output only,
          position of different axes in a subplot (each plotdiscrete breeds
          2 subplots : one for the plot itself, the other for the "colored
          leg")
    """
    # height = 0.775

    if 'fig' in data.keys():
        fig = data['fig']
    else:
        fig = plt.figure()
    if 'axes' in data.keys():
        mplot = data['axes']
    else:
        # mplot = fig.add_axes([0.125, 0.1, 0.8, height])
        # leg = fig.add_axes([0.8, 0.1, 0.1, height])
        mplot = fig.gca()
    if 'title' in data.keys():
        fig.suptitle(data['title'])
    if 'cmap' in data.keys():
        paint = plt.cm.get_cmap(data['cmap'])
    else:
        paint = plt.cm.get_cmap()
    if figtype == 'diam':
        val = E.discretize(f, 'diam')
    else:
        val = E.discretize(f)
    if 'scale' in data.keys():
        vinf, vsup = data['scale']
    else:
        vinf, vsup = None, None

    # def normalize(values, m, M):
    #     vals = np.copy(values)
    #     if (m == M) and (M != 0):
    #         nvals = vals/M
    #     elif (m == M):
    #         nvals = vals
    #     else:
    #         nvals = (vals-m)/(M-m)
    #     return nvals

    # def minmax(*values):
    #     res = []
    #     m = np.nan
    #     M = np.nan
    #     while values:
    #         tab, *values = values
    #         mtab = np.min(tab)
    #         Mtab = np.max(tab)
    #         m = min(mtab, m)
    #         M = max(Mtab, M)
    #         res.append(tab)
    #     return res, m, M

    if figtype == 'primal':
        val = val[:E.nvol]
        indiamK = [np.array([E.centres[E.Kin[i]],
                             E.vert[E.inner[0, i]],
                             E.vert[E.inner[1, i]]]) for i in range(E.nin)]
        indiamL = [np.array([E.centres[E.Lin[i]],
                             E.vert[E.inner[0, i]],
                             E.vert[E.inner[1, i]]]) for i in range(E.nin)]
        bnddiam = [np.array([E.centres[E.Kbnd[i]],
                             E.vert[E.bnd[0, i]],
                             E.vert[E.bnd[1, i]]]) for i in range(E.nbnd)]
        # val, m, M = minmax(val)
        # nval = normalize(val[0], m, M)
        dat = ([val[E.Kin[i]] for i in range(E.nin)]
                + [val[E.Lin[i]] for i in range(E.nin)]
                + [val[E.Kbnd[i]] for i in range(E.nbnd)])
        # colK = [paint(nval[E.Kin[i]]) for i in range(E.nin)]
        # colL = [paint(nval[E.Lin[i]]) for i in range(E.nin)]
        # colbnd = [paint(nval[E.Kbnd[i]]) for i in range(E.nbnd)]
        # P = PolyCollectionWithData(indiamK+indiamL+bnddiam, dat,
        #                            color=colK+colL+colbnd,
        #                            picker=True, pickradius=0)
        P = coll.PolyCollection(indiamK+indiamL+bnddiam,
                           norm=Normalize(vinf, vsup),
                           cmap=paint,
                           picker=True, pickradius=0)
    elif figtype == 'dual':
        val = val[E.nvol:E.nvol+E.nvert]
        indiam0 = [np.array([E.vert[E.inner[0, i]],
                             E.centres[E.Kin[i]],
                             E.centres[E.Lin[i]]]) for i in range(E.nin)]
        indiam1 = [np.array([E.vert[E.inner[1, i]],
                             E.centres[E.Kin[i]],
                             E.centres[E.Lin[i]]]) for i in range(E.nin)]
        bnddiam0 = [np.array([E.centres[E.Kbnd[i]],
                             E.vert[E.bnd[0, i]],
                             E.xs_b[i]]) for i in range(E.nbnd)]
        bnddiam1 = [np.array([E.centres[E.Kbnd[i]],
                             E.vert[E.bnd[1, i]],
                             E.xs_b[i]]) for i in range(E.nbnd)]
        # val, m, M = minmax(val)
        # nval = normalize(val[0], m, M)
        dat = ([val[E.inner[0, i]] for i in range(E.nin)]
               + [val[E.inner[1, i]] for i in range(E.nin)]
               + [val[E.bnd[0, i]] for i in range(E.nbnd)]
               + [val[E.bnd[1, i]] for i in range(E.nbnd)])
        # col0 = [paint(nval[E.inner[0, i]]) for i in range(E.nin)]
        # col1 = [paint(nval[E.inner[1, i]]) for i in range(E.nin)]
        # colbnd0 = [paint(nval[E.bnd[0, i]]) for i in range(E.nbnd)]
        # colbnd1 = [paint(nval[E.bnd[1, i]]) for i in range(E.nbnd)]
        P = coll.PolyCollection(indiam0+indiam1+bnddiam0+bnddiam1,
                                norm=Normalize(vinf, vsup),
                                cmap=paint,
                                picker=True, pickradius=0)
    elif figtype in {'utau', 'utau_full'}:
        indiam0K = [np.array([E.centres[E.Kin[i]],
                              E.vert[E.inner[0, i]],
                              E.xs_i[i]]) for i in range(E.nin)]
        indiam0L = [np.array([E.centres[E.Lin[i]],
                              E.vert[E.inner[0, i]],
                              E.xs_i[i]]) for i in range(E.nin)]
        indiam1K = [np.array([E.centres[E.Kin[i]],
                              E.xs_i[i],
                              E.vert[E.inner[1, i]]]) for i in range(E.nin)]
        indiam1L = [np.array([E.centres[E.Lin[i]],
                              E.xs_i[i],
                              E.vert[E.inner[1, i]]]) for i in range(E.nin)]
        bndiam0K = [np.array([E.centres[E.Kbnd[i]],
                              E.vert[E.bnd[0, i]],
                              E.xs_b[i]]) for i in range(E.nbnd)]
        bndiam1K = [np.array([E.centres[E.Kbnd[i]],
                              E.vert[E.bnd[1, i]],
                              E.xs_b[i]]) for i in range(E.nbnd)]
        valc = val[:E.nvol]
        valv = val[E.nvol:E.nvol+E.nvert]
        val0K = 0.5*valc[E.Kin]+0.5*valv[E.inner[0]]
        val0L = 0.5*valc[E.Lin]+0.5*valv[E.inner[0]]
        val1K = 0.5*valc[E.Kin]+0.5*valv[E.inner[1]]
        val1L = 0.5*valc[E.Lin]+0.5*valv[E.inner[1]]
        if figtype == 'utau':
            valb0K = 0.5*valc[E.Kbnd]+0.5*valv[E.bnd[0]]
            valb1K = 0.5*valc[E.Kbnd]+0.5*valv[E.bnd[1]]
        elif figtype == 'utau_full':
            valb = val[E.nvol+E.nvert:]
            valb0K = (valc[E.Kbnd]+valv[E.bnd[0]]+valb)/3
            valb1K = (valc[E.Kbnd]+valv[E.bnd[1]]+valb)/3
        # vals, m, M = minmax(val0K, val0L, val1K, val1L, valb0K, valb1K)
        # nval0K = normalize(vals[0], m, M)
        # nval0L = normalize(vals[1], m, M)
        # nval1K = normalize(vals[2], m, M)
        # nval1L = normalize(vals[3], m, M)
        # nvalb0K = normalize(vals[4], m, M)
        # nvalb1K = normalize(vals[5], m, M)
        dat = ([val0K[i] for i in range(E.nin)]
               + [val0L[i] for i in range(E.nin)]
               + [val1K[i] for i in range(E.nin)]
               + [val1L[i] for i in range(E.nin)]
               + [valb0K[i] for i in range(E.nbnd)]
               + [valb1K[i] for i in range(E.nbnd)])
        # col0K = [paint(nval0K[i]) for i in range(E.nin)]
        # col0L = [paint(nval0L[i]) for i in range(E.nin)]
        # col1K = [paint(nval1K[i]) for i in range(E.nin)]
        # col1L = [paint(nval1L[i]) for i in range(E.nin)]
        # colb0K = [paint(nvalb0K[i]) for i in range(E.nbnd)]
        # colb1K = [paint(nvalb1K[i]) for i in range(E.nbnd)]
        P = coll.PolyCollection(indiam0K+indiam0L+indiam1K+indiam1L
                                +bndiam0K+bndiam1K,
                                norm=Normalize(vinf, vsup),
                                cmap=paint,
                                picker=True, pickradius=0)
    elif figtype == 'diam':
        dat = val
        indiam = [np.array([E.centres[E.Kin[i]],
                            E.vert[E.inner[0, i]],
                            E.centres[E.Lin[i]],
                            E.vert[E.inner[1, i]]]) for i in range(E.nin)]
        bndiam = [np.array([E.centres[E.Kbnd[i]],
                            E.vert[E.bnd[0, i]],
                            E.vert[E.bnd[1, i]]]) for i in range(E.nbnd)]
        P = coll.PolyCollection(indiam+bndiam,
                                norm=Normalize(vinf, vsup),
                                cmap=paint,
                                picker=True, pickradius=0)
    else:
        raise ValueError('Argument figtype can only be: primal, dual, '
                         + 'utau, utau_full or diam')
    P.set_edgecolor('face')
    P.set_array(dat)
    mplot.add_collection(P)
    mplot._sci(P)
    mx, Mx, my, My = E.box
    mplot.set_xlim((1.1*mx-0.1*Mx, -0.1*mx+1.1*Mx))
    mplot.set_ylim((1.1*my-0.1*My, -0.1*my+1.1*My))
    mplot.set_aspect('equal')
    mplot.set_anchor('W')
    # leg = plt.colorbar(P, ax=mplot)
    # leg.set(ylim=(0, 1), xlim=(0, 1))
    # leg.set_axis_off()
    # leg.set_aspect('4')
    # leg.set_anchor('E')
    # for i in range(100):
    #     leg.fill([0, 0.25, 0.25, 0], [i/100, i/100, (i+1)/100, (i+1)/100],
    #              color=paint(i/100))
    # if 'legd' in data.keys():
    #     legd = data['legd']
    # else:
    #     legd = 10
    # textheight = 1/(legd - 1)
    # wl = 0.45
    # leg.texts.clear()
    # for i in range(legd):
    #     leg.text(wl, (i-0.25)*textheight, "{0:.2e}".format(m+i*(M-m)/(legd-1)),
    #              fontsize=100*textheight)

    # if 'mesh' in data.keys():
    #     s_i = E.vert[E.inner]
    #     s_b = E.vert[E.bnd]
    #     X_i = np.stack((s_i[0, :, 0], s_i[1, :, 0]))
    #     Y_i = np.stack((s_i[0, :, 1], s_i[1, :, 1]))
    #     X_b = np.stack((s_b[0, :, 0], s_b[1, :, 0]))
    #     Y_b = np.stack((s_b[0, :, 1], s_b[1, :, 1]))
    #     mplot.plot(X_i, Y_i, '-k')
    #     mplot.plot(X_b, Y_b, '-k')
    # if 'centers' in data.keys():
    #     for k in range(E.nvol):
    #         mplot.text(E.centres[k, 0],
    #                    E.centres[k, 1],
    #                    str(k), fontdict={'color': 'black'})
    # if 'vertices' in data.keys():
    #     for k in range(E.nvert):
    #         mplot.text(E.vert[k, 0],
    #                    E.vert[k, 1],
    #                    str(k), fontdict={'color': 'black'})
    if 'explore' in data.keys():
        mplot.text(0, -0.3, 'Selected value:')
        printval = mplot.text(0, -0.4, '')

        def onpick(ev):
            printval.set_text('{0:.5e}'.format(ev.artist.get_array()[ev.ind[0]]))
            plt.draw()
        fig.canvas.mpl_connect('pick_event', onpick)
    return fig, mplot


def plotdiscrete(E, f, figtype='primal', **data):
    """
    Plot a discrete function f on the mesh with edge structure E.

    The function will draw on the current figure. It will automatically add a
    colorbar at its right.

    Additional arguments can be passed to plot with a keyword framework.
    Current supported keywords are:
    scale : set the scale for the colormap. If scale is absent or the chain
        'free', then the colormap will be streched over the minimum and maximum
        values of f. Otherwise, scale must equal a couple (min, max) and the
        colormap will be stretched over theses values. Note that in this case,
        values of f lower thant min or larger than max will be saturated to the
        corresponding value in the scale.
    pos : for subplot output only,
          position of different axes in a subplot (each plotdiscrete breeds
          2 subplots : one for the plot itself, the other for the "colored
          leg")
    """
    height = 0.775

    if 'fig' in data.keys():
        fig = data['fig']
    else:
        fig = plt.figure()
    if 'axes' in data.keys():
        mplot, leg = data['axes']
    else:
        mplot = fig.add_axes([0.125, 0.1, 0.8, height])
        leg = fig.add_axes([0.8, 0.1, 0.1, height])
    if 'title' in data.keys():
        fig.suptitle(data['title'])
    if 'cmap' in data.keys():
        paint = plt.cm.get_cmap(data['cmap'])
    else:
        paint = plt.cm.get_cmap()
    if figtype == 'diam':
        val = E.discretize(f, 'diam')
    else:
        val = E.discretize(f)
    if 'scale' in data.keys():
        vinf, vsup = data['scale']
        val[val < vinf] = vinf
        val[val > vsup] = vsup
    if 'alpha' in data:
        alpha = data['alpha']
    else:
        alpha = 1.0
    def normalize(values, m, M):
        vals = np.copy(values)
        if (m == M) and (M != 0):
            nvals = vals/M
        elif (m == M):
            nvals = vals
        else:
            nvals = (vals-m)/(M-m)
        return nvals

    def minmax(*values):
        res = []
        m = np.nan
        M = np.nan
        while values:
            tab, *values = values
            mtab = np.min(tab)
            Mtab = np.max(tab)
            m = min(mtab, m)
            M = max(Mtab, M)
            res.append(tab)
        return res, m, M

    if figtype == 'primal':
        val = val[:E.nvol]
        indiamK = [np.array([E.centres[E.Kin[i]],
                             E.vert[E.inner[0, i]],
                             E.vert[E.inner[1, i]]]) for i in range(E.nin)]
        indiamL = [np.array([E.centres[E.Lin[i]],
                             E.vert[E.inner[0, i]],
                             E.vert[E.inner[1, i]]]) for i in range(E.nin)]
        bnddiam = [np.array([E.centres[E.Kbnd[i]],
                             E.vert[E.bnd[0, i]],
                             E.vert[E.bnd[1, i]]]) for i in range(E.nbnd)]
        val, m, M = minmax(val)
        nval = normalize(val[0], m, M)
        dat = ([val[0][E.Kin[i]] for i in range(E.nin)]
               + [val[0][E.Lin[i]] for i in range(E.nin)]
               + [val[0][E.Kbnd[i]] for i in range(E.nbnd)])
        colK = [paint(nval[E.Kin[i]]) for i in range(E.nin)]
        colL = [paint(nval[E.Lin[i]]) for i in range(E.nin)]
        colbnd = [paint(nval[E.Kbnd[i]]) for i in range(E.nbnd)]
        P = PolyCollectionWithData(indiamK+indiamL+bnddiam, dat,
                                   color=colK+colL+colbnd,
                                   picker=True, pickradius=0)

    elif figtype == 'dual':
        val = val[E.nvol:E.nvol+E.nvert]
        indiam0 = [np.array([E.vert[E.inner[0, i]],
                             E.centres[E.Kin[i]],
                             E.centres[E.Lin[i]]]) for i in range(E.nin)]
        indiam1 = [np.array([E.vert[E.inner[1, i]],
                             E.centres[E.Kin[i]],
                             E.centres[E.Lin[i]]]) for i in range(E.nin)]
        bnddiam0 = [np.array([E.centres[E.Kbnd[i]],
                             E.vert[E.bnd[0, i]],
                             E.xs_b[i]]) for i in range(E.nbnd)]
        bnddiam1 = [np.array([E.centres[E.Kbnd[i]],
                             E.vert[E.bnd[1, i]],
                             E.xs_b[i]]) for i in range(E.nbnd)]
        val, m, M = minmax(val)
        nval = normalize(val[0], m, M)
        dat = ([val[0][E.inner[0, i]] for i in range(E.nin)]
               + [val[0][E.inner[1, i]] for i in range(E.nin)]
               + [val[0][E.bnd[0, i]] for i in range(E.nbnd)]
               + [val[0][E.bnd[1, i]] for i in range(E.nbnd)])
        col0 = [paint(nval[E.inner[0, i]]) for i in range(E.nin)]
        col1 = [paint(nval[E.inner[1, i]]) for i in range(E.nin)]
        colbnd0 = [paint(nval[E.bnd[0, i]]) for i in range(E.nbnd)]
        colbnd1 = [paint(nval[E.bnd[1, i]]) for i in range(E.nbnd)]
        P = PolyCollectionWithData(indiam0+indiam1+bnddiam0+bnddiam1, dat,
                                   color=col0+col1+colbnd0+colbnd1,
                                   picker=True, pickradius=0)
    elif figtype in {'utau', 'utau_full'}:
        indiam0K = [np.array([E.centres[E.Kin[i]],
                              E.vert[E.inner[0, i]],
                              E.xs_i[i]]) for i in range(E.nin)]
        indiam0L = [np.array([E.centres[E.Lin[i]],
                              E.vert[E.inner[0, i]],
                              E.xs_i[i]]) for i in range(E.nin)]
        indiam1K = [np.array([E.centres[E.Kin[i]],
                              E.xs_i[i],
                              E.vert[E.inner[1, i]]]) for i in range(E.nin)]
        indiam1L = [np.array([E.centres[E.Lin[i]],
                              E.xs_i[i],
                              E.vert[E.inner[1, i]]]) for i in range(E.nin)]
        bndiam0K = [np.array([E.centres[E.Kbnd[i]],
                              E.vert[E.bnd[0, i]],
                              E.xs_b[i]]) for i in range(E.nbnd)]
        bndiam1K = [np.array([E.centres[E.Kbnd[i]],
                              E.vert[E.bnd[1, i]],
                              E.xs_b[i]]) for i in range(E.nbnd)]
        valc = val[:E.nvol]
        valv = val[E.nvol:E.nvol+E.nvert]
        val0K = 0.5*valc[E.Kin]+0.5*valv[E.inner[0]]
        val0L = 0.5*valc[E.Lin]+0.5*valv[E.inner[0]]
        val1K = 0.5*valc[E.Kin]+0.5*valv[E.inner[1]]
        val1L = 0.5*valc[E.Lin]+0.5*valv[E.inner[1]]
        if figtype == 'utau':
            valb0K = 0.5*valc[E.Kbnd]+0.5*valv[E.bnd[0]]
            valb1K = 0.5*valc[E.Kbnd]+0.5*valv[E.bnd[1]]
        elif figtype == 'utau_full':
            valb = val[E.nvol+E.nvert:]
            valb0K = (valc[E.Kbnd]+valv[E.bnd[0]]+valb)/3
            valb1K = (valc[E.Kbnd]+valv[E.bnd[1]]+valb)/3

        vals, m, M = minmax(val0K, val0L, val1K, val1L, valb0K, valb1K)
        nval0K = normalize(vals[0], m, M)
        nval0L = normalize(vals[1], m, M)
        nval1K = normalize(vals[2], m, M)
        nval1L = normalize(vals[3], m, M)
        nvalb0K = normalize(vals[4], m, M)
        nvalb1K = normalize(vals[5], m, M)
        dat = ([val0K[i] for i in range(E.nin)]
               + [val0L[i] for i in range(E.nin)]
               + [val1K[i] for i in range(E.nin)]
               + [val1L[i] for i in range(E.nin)]
               + [valb0K[i] for i in range(E.nbnd)]
               + [valb1K[i] for i in range(E.nbnd)])
        col0K = [paint(nval0K[i]) for i in range(E.nin)]
        col0L = [paint(nval0L[i]) for i in range(E.nin)]
        col1K = [paint(nval1K[i]) for i in range(E.nin)]
        col1L = [paint(nval1L[i]) for i in range(E.nin)]
        colb0K = [paint(nvalb0K[i]) for i in range(E.nbnd)]
        colb1K = [paint(nvalb1K[i]) for i in range(E.nbnd)]
        P = PolyCollectionWithData(indiam0K+indiam0L+indiam1K+indiam1L
                                   + bndiam0K+bndiam1K, dat,
                                   color=col0K+col0L+col1K+col1L+colb0K+colb1K,
                                   picker=True, pickradius=0)
    elif figtype == 'diam':
        indiam = [np.array([E.centres[E.Kin[i]],
                            E.vert[E.inner[0, i]],
                            E.centres[E.Lin[i]],
                            E.vert[E.inner[1, i]]]) for i in range(E.nin)]
        bndiam = [np.array([E.centres[E.Kbnd[i]],
                            E.vert[E.bnd[0, i]],
                            E.vert[E.bnd[1, i]]]) for i in range(E.nbnd)]
        
        vals, m, M = minmax(val)
        nval = normalize(vals[0], m, M)
        dat = val
        colin = [paint(nval[i]) for i in range(E.nin)]
        colb = [paint(nval[i]) for i in range(E.nin, E.nin+E.nbnd)]
        P = PolyCollectionWithData(indiam+bndiam, dat,
                                   color=colin+colb,
                                   picker=True, pickradius=0, alpha=alpha)
    else:
        raise ValueError('Argument figtype can only be: primal, dual, '
                         + 'utau, utau_full, diam')
    mplot.add_collection(P)
    mx, Mx, my, My = E.box
    mplot.set_xlim((1.1*mx-0.1*Mx, -0.1*mx+1.1*Mx))
    mplot.set_ylim((1.1*my-0.1*My, -0.1*my+1.1*My))
    mplot.set_aspect('equal')
    mplot.set_anchor('W')
    leg.set(ylim=(0, 1), xlim=(0, 1))
    leg.set_axis_off()
    leg.set_aspect('4')
    leg.set_anchor('E')
    
    for i in range(100):
        leg.fill([0, 0.25, 0.25, 0], [i/100, i/100, (i+1)/100, (i+1)/100],
                 color=paint(i/100))

    if 'legd' in data.keys():
        legd = data['legd']

    else:
        legd = 10
    textheight = 1/(legd - 1)
    wl = 0.45
    #leg.texts.clear()
    for i in range(legd):
        leg.text(wl, (i-0.25)*textheight, "{0:.2e}".format(m+i*(M-m)/(legd-1)),
                 fontsize=100*textheight)

    if 'mesh' in data.keys():
        s_i = E.vert[E.inner]
        s_b = E.vert[E.bnd]
        X_i = np.stack((s_i[0, :, 0], s_i[1, :, 0]))
        Y_i = np.stack((s_i[0, :, 1], s_i[1, :, 1]))
        X_b = np.stack((s_b[0, :, 0], s_b[1, :, 0]))
        Y_b = np.stack((s_b[0, :, 1], s_b[1, :, 1]))
        mplot.plot(X_i, Y_i, '-k')
        mplot.plot(X_b, Y_b, '-k')
    if 'centers' in data.keys():
        for k in range(E.nvol):
            mplot.text(E.centres[k, 0],
                       E.centres[k, 1],
                       str(k), fontdict={'color': 'black'})
    if 'vertices' in data.keys():
        for k in range(E.nvert):
            mplot.text(E.vert[k, 0],
                       E.vert[k, 1],
                       str(k), fontdict={'color': 'black'})
    if 'explore' in data.keys():
        leg.text(0, -0.1, 'Selected value:')
        printval = leg.text(0, -0.2, '')

        def onpick(ev):
            printval.set_text('{0:.5e}'.format(ev.artist.data[ev.ind[0]]))
            print(ev.artist.data[ev.ind[0]])
            plt.draw()
        fig.canvas.mpl_connect('pick_event', onpick)
    return fig, mplot, leg


def contourdiscrete(E, f, levels=None, figtype='primal', ax=None, color = 'black',
                    **kwargs):
    '''contourdiscrete(E, f, levels=0, ax=None, **kwargs)

    Return a contour plot associated with the (unstructered) mesh E of the
    values stored in f thought as given at the centres of the volumes.

    Parameters:
        E : Mesh type object
            The underlying mesh
        f : (E.nvol,) shape ndarray
            The height values over which the contour is drawn.
        levels : int or array-like, optional
            Determines the number and positions of the contour lines / regions.

            If an int n, use MaxNLocator, which tries to automatically choose
            no more than n+1 "nice" contour levels between vmin and vmax.

            If array-like, draw contour lines at the specified levels.
            The values must be in increasing order.
        ax : Axes optional
            Axes in which to draw. If not specified, will create a new figure
            and axes.
    Returns: TriContourSet
    Other parameters : see matplotlib.pyplot tricontour function
    '''
    val = E.discretize(f)   
    if ax is None:
        fig = plt.figure()
        ax = fig.gca()
    if figtype == 'primal':
        X = E.centres[:, 0]
        Y = E.centres[:, 1]
        v = val[:E.nvol]
    elif figtype == 'dual':
        X = E.vert[:, 0]
        Y = E.vert[:, 1]
        v = val[E.nvol:E.nvol+E.nvert]
    elif figtype == 'utau':
        X = np.concatenate((E.centres[:, 0], E.vert[:, 0]))
        Y = np.concatenate((E.centres[:, 1], E.vert[:, 1]))
        v = val[:E.nvol+E.nvert]
    elif figtype == 'utau_full':
        X = np.concatenate((E.centres[:, 0], E.vert[:, 0], E.xs_b[:, 0]))
        Y = np.concatenate((E.centres[:, 1], E.vert[:, 1], E.xs_b[:, 1]))
        v = val
    if levels is None:
        return ax.tricontour(X, Y, v, **kwargs)
    else:
        return ax.tricontour(X, Y, v, levels, colors = color, lw = 4, **kwargs)


def quiverdiscrete(E, U, V, C = None, figtype='primal', ax=None, **kwargs):
    valU = E.discretize(U)
    valV = E.discretize(V)
    if ax is None:
        fig = plt.figure()
        ax = fig.gca()
    if figtype == 'primal':
        X = E.centres[:, 0]
        Y = E.centres[:, 1]
        vu = valU[:E.nvol]
        vv = valV[:E.nvol]
    elif figtype == 'dual':
        X = E.vert[:, 0]
        Y = E.vert[:, 1]
        vu = valU[E.nvol:E.nvol+E.nvert]
        vv = valV[E.nvol:E.nvol+E.nvert]
    elif figtype == 'utau':
        X = np.concatenate((E.centres[:, 0], E.vert[:, 0]))
        Y = np.concatenate((E.centres[:, 1], E.vert[:, 1]))
        vu = valU[:E.nvol+E.nvert]
        vv = valV[:E.nvol+E.nvert]
    elif figtype == 'utau_full':
        X = np.concatenate((E.centres[:, 0], E.vert[:, 0], E.xs_b[:, 0]))
        Y = np.concatenate((E.centres[:, 1], E.vert[:, 1], E.xs_b[:, 1]))
        vu = valU
        vv = valV
    if C is None:
        return ax.quiver(X, Y, vu, vv, **kwargs)
    else:
        return ax.quiver(X, Y, vu, vv, C, **kwargs)


def plotdiscrete2(E, f, figtype='primal', **data):
    wng.warn("Don't use plotdiscrete2 use plotdiscrete", DeprecationWarning)
    return plotdiscrete(E, f, figtype, **data)


def DDFV(M, ddfvtype='classic'):
    '''
    E = DDFV(M, ddfvtype='classic')

    Return the full geometric DDFV structure associated to a Mesh object with
    constructing method ddfvtype

    Parameters
    ----------
    M : Mesh
        The basic Mesh object
    ddfvtype : 'classic', 'barycenter', optional
        The way of constructing diamond centers. The default is 'classic'.

    Returns
    -------
    E : DDFVStruct.

    '''
    E = DDFVStruct(M.centres, M.vert, M.inner, M.bnd, M.Kin, M.Lin, M.Kbnd,
                   ddfvtype)
    return E



