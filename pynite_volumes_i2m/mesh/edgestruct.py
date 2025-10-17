# -*- coding: utf-8 -*-
"""
Created on Thu Oct 26 09:44:55 2017


@author: julienolivier

Python module for managing meshes through edge structure.

Provides:

class Mesh : meshes described through their edges
function rectangle:  creates cartesian regular quadrangle meshes
function readmesh: creates mesh from .msh structure
function plotdiscrete: plots a discrete function on a mesh
"""
import warnings as wng
from copy import deepcopy
import matplotlib.pylab as plt
import matplotlib.collections as coll
import matplotlib.animation as anim
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import numpy.linalg as la
import os


_FLOAT_TEST = 1e-14


def findbox(*args, margin=0.0):
    """findbox(*args, margin=0.0)

    Find a box [mx, Mx]x[my, My] that contains all the points in args

    Parameters :
        an arbitrary number of ndarrays of shape (smthg, 2) containing the
        the points you want to box
    Keyword parameter :
        margin : can be used to enlarge the box. If zero, some points will be
        on the boundary of the box.

    Returns :
        mx, Mx, my, My : tuple for the box"""

    points, *args = args
    mx = np.amin(points[:, 0])
    Mx = np.amax(points[:, 0])
    my = np.amin(points[:, 1])
    My = np.amax(points[:, 1])

    while args != []:
        points, *args = args
        mx = min(mx, np.amin(points[:, 0]))
        Mx = max(Mx, np.amax(points[:, 0]))
        my = min(my, np.amin(points[:, 1]))
        My = max(My, np.amax(points[:, 1]))
    mx = mx-margin*(Mx-mx)
    Mx = Mx+margin*(Mx-mx)
    my = my-margin*(My-my)
    My = My+margin*(My-my)
    return mx, Mx, my, My


def printv(verb):
    """printv(verb)

    Return print if verb is True and a void function if verb is False"""
    if verb:
        return print
    else:
        def f(*args, **kwargs):
            return None
        return f


class Mesh():
    """The class to handle a mesh via its edges description.
    Meshes are only concerned with relations between volume names, edges names,
    vertex names etc... No geometry is contained in the Mesh object. Any
    geometric information about the mesh must be provided through inheritance
    of the Mesh class.

    Attributes :

    nvol: number of volumes
    vert: positions of the vertices
    nvert: number of vertices
    mx, Mx, my, My : window containing the mesh. Mesh can be drawn in
        [mx, Mx]x[my, My]
    inner: the inner edges
    nin: the number of inner edges
    bnd: the boundary edges
    nbnd: the number of boundary edges
    Kin, Lin: arrays such that the inner edge which has vertices at
        vert[inner[0, i]] and vert[inner[1, i]] bounds the volume whose centers
        are centres[Kin[i]] and centres[Lin[i]]
    Kbnd: array such that the boundary edge which has vertices at
        vert[bnd[0, j]] and vert[bnd[1, j]] bounds the volume whose center is
        centre[Kin[j]]

    -------------------------------------------------------
    Methods :

    plotmesh : plots a representation of the mesh
    """

    def __init__(self, c, v, ai, ae, Ki, Li, Kb):
        """Initialize an edge structure.

        c: the array of centers of shape (nvol, 2).
        v: the array of vertices of shape (nvert, 2).
        ai: an array inner edges of shape (2, smthg).
        ae: an array of boundary edges of shape (2, smthg).
        Ki, Li: arrays of volumes bounded by inner edges.
        Kb: array of volumes bounded by boundary edges.
        """
        self.centres = c
        self.vert = v
        self.inner = ai
        self.bnd = ae
        self.Kin = Ki
        self.Lin = Li
        self.Kbnd = Kb
        self.pointvars = {'centres', 'vert'}
        self.vectorvars = set()
        self.getinfo()
        self.getbox()


    # @classmethod
    # def emptymesh(cls):
    #     ef = np.array([], dtype=float)
    #     ei2 = np.array([[]], dtype=int)
    #     ei1 = np.array([], dtype=int)
    #     return cls(ef, ef, ei2, ei2, ei1, ei1, ei1)
    #    # return cls(ef, ef, ei2, ei2, ei1, ei1, ei1, True)

    def create_geometry(self):
        wng.warn('This is a Mesh object and is not supposed to handle'
                 + ' geometry. \n'
                 + 'Geometry should be handled by inheriting from Mesh.')

    def getbox(self):
        p = []
        for t in self.pointvars:
            p.append(getattr(self, t))
        self.box = findbox(*p)

    def getinfo(self):
        self.nvol = self.centres.shape[0]
        self.nvert = self.vert.shape[0]
        self.nin = self.inner.shape[1]
        self.nbnd = self.bnd.shape[1]

    def plotmesh(self, light=False, **how):
        """ Draw a plot of the mesh.

        Inner edges in blue lines. Boundary edges in magenta lines. Centers as
        circles. Vertices as squares. x_sigma as x. nKs as arrows.
        """
        if self.box is None:
            self.getbox()
        mx, Mx, my, My = self.box
        hx = 0.025*(Mx-mx)
        hy = 0.025*(My-my)
        ax = plt.gca()
        ax.set_xlim((1.1*mx-0.1*Mx, -0.1*mx+1.1*Mx))
        ax.set_ylim((1.1*my-0.1*My, -0.1*my+1.1*My))
        ax.set_aspect('equal')
        s_i = self.vert[self.inner]
        xs_i = 0.5*(s_i[0]+s_i[1])
        s_b = self.vert[self.bnd]
        xs_b = 0.5*(s_b[0]+s_b[1])
        X_i = np.stack((s_i[0, :, 0], s_i[1, :, 0]))
        Y_i = np.stack((s_i[0, :, 1], s_i[1, :, 1]))
        X_b = np.stack((s_b[0, :, 0], s_b[1, :, 0]))
        Y_b = np.stack((s_b[0, :, 1], s_b[1, :, 1]))
        plt.plot(X_i, Y_i, '-b')
        plt.plot(X_b, Y_b, '-m')
        if not light:
            plt.plot(self.vert[:, 0], self.vert[:, 1], 's', **how)
            plt.plot(self.centres[:, 0], self.centres[:, 1], 'go', **how)
            for k in range(self.nvol):
                plt.text(self.centres[k, 0]+hx,
                         self.centres[k, 1]+hy,
                         str(k), fontdict={'color': 'green'})
            for k in range(self.nvert):
                plt.text(self.vert[k, 0]+hx,
                         self.vert[k, 1]+hy,
                         str(k), fontdict={'color': 'blue'})
            xs_b = 1/2*(self.vert[self.bnd[0, :]] + self.vert[self.bnd[1, :]])
            xs_i = 1/2*(self.vert[self.inner[0, :]]
                        + self.vert[self.inner[1, :]])
            plt.plot(xs_b[:, 0], xs_b[:, 1], 'rx', **how)
            for k in range(self.nbnd):
                plt.text(xs_b[k, 0]+hx,
                         xs_b[k, 1]+hy,
                         str(k), fontdict={'color': 'red'})
            plt.plot(xs_i[:, 0], xs_i[:, 1], 'rx', **how)
            for k in range(self.nin):
                plt.text(xs_i[k, 0]+hx,
                         xs_i[k, 1]+hy,
                         str(k), fontdict={'color': 'red'})

    def plotmesh_light(self, **how):
        """ Draw a plot of the mesh.
        Inner edges in blue lines. Boundary edges in magenta lines. Centers as
        circles. Vertices as squares. x_sigma as x. nKs as arrows.
        """
        mx, Mx, my, My = self.box
#        hx = 0.025*(Mx-mx)
#        hy = 0.025*(My-my)
        if 'axis' in how.keys():
            ax = how['axis']
        else:
            ax = plt.gca()
        print(ax)
        ax.set_xlim((1.1*mx-0.1*Mx, -0.1*mx+1.1*Mx))
        ax.set_ylim((1.1*my-0.1*My, -0.1*my+1.1*My))
        ax.set_aspect('equal')
        s_i = self.vert[self.inner]
        s_b = self.vert[self.bnd]
        X_i = np.stack((s_i[0, :, 0], s_i[1, :, 0]))
        Y_i = np.stack((s_i[0, :, 1], s_i[1, :, 1]))
        X_b = np.stack((s_b[0, :, 0], s_b[1, :, 0]))
        Y_b = np.stack((s_b[0, :, 1], s_b[1, :, 1]))
        plt.plot(X_i, Y_i, '-b')
        plt.plot(X_b, Y_b, '-m')
        #  plt.plot(self.vert[:, 0], self.vert[:, 1], 's', **how)
        #  plt.plot(self.centres[:, 0], self.centres[:, 1], 'go', **how)

    def move_rigid(self, v=[0.0, 0.0], theta=None):
        """move_rigid(self, v, theta=None)

        Move the mesh rigidly in space by rotating it with theta and then
        translating with a constant vector v.
        If theta is None then there is no rotation
        If theta is a scalar then the rotation is of that scalar in radian
        around the physical point (0.0, 0.0)
        Otherwise theta must contain as its first argument the angle and as
        its second argument the origin of the rotation.
        """
        if theta is not None:
            if np.isscalar(theta):
                th = theta
                origin = np.zeros(2, dtype='float')
            else:
                th = theta[0]
                origin = theta[1]
            Q = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
            for t in self.pointvars:
                nt = origin+(getattr(self, t)-origin).dot(Q)
                setattr(self, t, nt)
            for t in self.vectorvars:
                nt = getattr(self, t).dot(Q)
                setattr(self, t, nt)
        for t in self.pointvars:
            nt = getattr(self, t)+v
            setattr(self, t, nt)
        self.getbox()

    def isadmissible(self):
        return True

    def transform(self, f):
        tentative = deepcopy(self)
        for t in self.pointvars:
            setattr(tentative, t, f(getattr(tentative, t)))
            tentative.create_geometry()
            if tentative.isadmissible():
                self = deepcopy(tentative)
                self.create_geometry()
            else:
                raise Exception('Could not transform')

    def savemesh(self, filename, replace=False, compressed=True):
        """savemesh(self, filename, compressed=True)

            Saves a mesh object. Based on numpy.savez. Will produce a .pvm
            file"""

        sin = filename.split('.')
        if len(sin) > 1:
            if sin[-1] == 'pvm':
                sin.pop()
            else:
                if len(sin[-1]) == 3:
                    wng.warn('If last part of the given name ' + filename
                             + ' was intended as an extension for the file'
                             + ', it will not. The result of the function'
                             + ' will be  a .pvm file')
            sout = '.'.join(sin) + self.__class__.__name__
        else:
            sout = filename + '.' + self.__class__.__name__
        if (not replace) and os.path.exists(sout+'.pvm'):
            raise FileExistsError('The file ' + sout + '.pvm already'
                                  + ' exists. If you want to replace it'
                                  + ' use replace=True in savemesh')
        if compressed:
            savefun = np.savez_compressed
        else:
            savefun = np.savez
        arrays = {}
        for a, v in self.__dict__.items():
            if isinstance(v, np.ndarray):
                arrays[a] = v
        savefun(sout, **arrays)
        os.rename(sout+'.npz', sout + '.pvm')


class Cartesian():
    def __init__(self, nx, ny, a=0, b=1, c=0, d=1, primal_num=None):
        self.box = np.array([a, b, c, d])
        self.nx = nx
        self.ny = ny
        self.hx = (b-a)/nx
        self.hy = (d-c)/ny
        if primal_num is None:
            T = np.array(np.divmod(np.arange(nx*ny), nx))
            T[[0, 1]] = T[[1, 0]]
            ij = T.T
            k = np.arange(nx*ny).reshape((ny, nx)).T

        else:
            ij = primal_num[1]
            k = primal_num[0]
            try:
                t1 = (k[ij[0], ij[1]] == np.arange(nx*ny)).all()
                t2 = False
                for i in range(nx):
                    ok = False
                    for j in range(ny):
                        if (ij[k][i, j] != np.array([i, j])).any():
                            break
                    else:
                        ok = True
                    if not ok:
                        break
                else:
                    t2 = True
            except Exception:
                raise
            else:
                if t1 or t2:
                    raise ValueError('Arguments passed through primal_num' +
                                     'are not invert from one another')

        self.k = k
        self.ij = ij

    def toMesh(self, period='None'):
        conc = np.concatenate
        arng = np.arange
        nx = self.nx
        ny = self.ny
        hx = self.hx
        hy = self.hy
        a = self.box[0]
        c = self.box[2]

        # Building centers
        cent = self.toPoints()

        # Building vertices
        T = np.array(np.divmod(np.arange((nx+1)*(ny+1)), nx+1))
        T[[0, 1]] = T[[1, 0]]
        ij_d = T.T
        k_d = np.arange((nx+1)*(ny+1)).reshape((ny+1, nx+1)).T
        v = np.array([a, c])+ij_d*np.array([hx, hy])

        # Building edges
        ei_v = np.stack((k_d[:nx, 1:ny].ravel(), k_d[1:, 1:ny].ravel()))
        ei_h = np.stack((k_d[1:nx, :ny].ravel('F'), k_d[1:nx, 1:].ravel('F')))
        Ki_v = self.k[:, :(ny-1)].ravel()
        Li_v = self.k[:, 1:].ravel()
        Ki_h = self.k[:(nx-1)].ravel('F')
        Li_h = self.k[1:].ravel('F')


        eb_bot = conc((arng(nx).reshape(1, nx), arng(1, nx+1).reshape(1, nx)))
        eb_top = conc((arng(ny*(nx+1), (nx+1)*ny+nx).reshape(1, nx),
                       arng(1+ny*(nx+1), (nx+1)*(ny+1)).reshape(1, nx)))
        eb_lft = conc((arng(0, ny*(nx+1), nx+1).reshape(1, ny),
                       arng(nx+1, (ny+1)*(nx+1), nx+1).reshape(1, ny)))
        eb_rgt = conc((arng(nx, nx+ny*(nx+1), nx+1).reshape(1, ny),
                       arng(2*nx+1, (ny+1)*(nx+1)+nx, nx+1).reshape(1, ny)))
        Kb_bot = self.k[:, 0]
        Kb_top = self.k[:, -1]
        Kb_lft = self.k[0]
        Kb_rgt = self.k[-1]
        if period == 'None':
            ei = conc((ei_v, ei_h), axis=1)
            Ki = conc((Ki_v, Ki_h))
            Li = conc((Li_v, Li_h))
            eb = conc((eb_bot, eb_top, eb_lft, eb_rgt), axis=1)
            Kb = conc((Kb_bot, Kb_top, Kb_lft, Kb_rgt))
            M = Mesh(cent, v, ei, eb, Ki, Li, Kb)
            return M
        elif period in {'tb', 'bt', 'vertical'}:
            ei = conc((ei_v, ei_h, eb_bot), axis=1)
            Ki = conc((Ki_v, Ki_h, arng(nx)))
            Li = conc((Li_v, Li_h, nx*(ny-1)+arng(nx)))
            eb = conc((eb_lft, eb_rgt), axis=1)
            Kb = conc((Kb_lft, Kb_rgt))
            M = Mesh(cent, v, ei, eb, Ki, Li, Kb)
            return M
        elif period in {'lr', 'rl', 'horizontal'}:
            ei = conc((ei_v, ei_h, eb_lft), axis=1)
            Ki = conc((Ki_v, Ki_h, arng(0, ny*nx, nx)))
            Li = conc((Li_v, Li_h, arng(nx-1, ny*nx, nx)))
            eb = conc((eb_top, eb_bot), axis=1)
            Kb = conc((Kb_top, Kb_bot))
            M = Mesh(cent, v, ei, eb, Ki, Li, Kb)
            return M
        elif period == 'both':
            ei = conc((ei_v, ei_h, eb_bot, eb_lft), axis=1)
            Ki = conc((Ki_v, Ki_h, arng(nx), arng(0, ny*nx, nx)))
            Li = conc((Li_v, Li_h, nx*(ny-1)+arng(nx), arng(nx-1, ny*nx, nx)))
            M = Mesh(cent, v, ei, np.empty((2, 0), dtype='int'), Ki, Li,
                     np.empty((1, 0), dtype='float'))
            return M

    def toPoints(self, shift=None, h=None):
        if h is None:
            h = np.array([self.hx, self.hy])
        if shift is None:
            shift = self.box[[0, 2]]+0.5*h
        c = shift + self.ij*h
        return c       

def load(filename):
    """load(filename)

    Loads a .pvm mesh previously saved with the savemesh method of a Mesh
    object or one of its subclasses"""
    fin = filename.split('.')
    meshtype = fin[-2]
    d = np.load(filename, allow_pickle=False)
    E = Mesh(d['centres'], d['vert'], d['inner'], d['bnd'], d['Kin'], d['Lin'],
             d['Kbnd'])
    return E


def vert_rectangle(nx, ny, a=0, b=1, c=0, d=1):
    """vert_rectangle(nx, ny, a=0, b=1, c=0, d=1)
    Create the edge data of the quadrangle mesh of a rectangle.

    Rectangle to mesh is [a, b]x[c, d]. Number of volumes by column is nx, by
    line is ny. Total number of volumes is thus nx*ny. Number of vertices is
    (nx+1)*(ny+1).
    """
    conc = np.concatenate
    arng = np.arange
    hx = (b-a)/nx
    hy = (d-c)/ny

    xv = a+hx*arng(nx+1)
    yv = c+hy*arng(ny+1)
    v = np.stack((np.tile(xv, ny+1), np.repeat(yv, nx+1)), axis=1)

    xc = a+hx*(0.5+np.arange(nx))
    yc = c+hy*(0.5+arng(ny))
    cent = np.stack((np.tile(xc,  ny), np.repeat(yc, nx)), axis=1)

    eb_bot = conc((arng(nx).reshape(1, nx),
                   arng(1, nx+1).reshape(1, nx)))
    Kb_bot = arng(nx)
    eb_top = conc((arng(ny*(nx+1), (nx+1)*ny+nx).reshape(1, nx),
                   arng(1+ny*(nx+1), (nx+1)*(ny+1)).reshape(1, nx)))
    Kb_top = (ny-1)*nx+arng(nx)
    eb_lft = conc((arng(0, ny*(nx+1), nx+1).reshape(1, ny),
                   arng(nx+1, (ny+1)*(nx+1), nx+1).reshape(1, ny)))
    Kb_lft = nx*arng(ny)
    eb_rgt = conc((arng(nx, nx+ny*(nx+1), nx+1).reshape(1, ny),
                   arng(2*nx+1, (ny+1)*(nx+1)+nx, nx+1).reshape(1, ny)))
    Kb_rgt = nx-1+nx*arng(ny)

    L = arng(1, nx).reshape(1, nx-1)
    Cd = (nx+1)*arng(0, ny).reshape(ny, 1)
    Cf = (nx+1)*arng(1, ny+1).reshape(ny, 1)
    ei_v = np.stack(((L+Cd).ravel(), (L+Cf).ravel()))
    Ki_v = arng(nx*ny).reshape(ny, nx)[:, :(nx-1)].ravel()
    Li_v = arng(nx*ny).reshape(ny, nx)[:, 1:nx].ravel()

    L = (nx+1)*arng(1, ny).reshape(1, ny-1)
    Cd = arng(0, nx).reshape(nx, 1)
    Cf = arng(1, nx+1).reshape(nx, 1)
    ei_h = np.stack(((L+Cd).ravel(), (L+Cf).ravel()))
    Ki_h = arng(nx*ny).reshape(ny, nx)[:(ny-1), :].ravel('F')
    Li_h = arng(nx*ny).reshape(ny, nx)[1:ny, :].ravel('F')

    return (cent, v,
            ei_v, ei_h,
            Ki_v, Ki_h,
            Li_v, Li_h,
            eb_bot, eb_top, eb_lft, eb_rgt,
            Kb_bot, Kb_top, Kb_lft, Kb_rgt)


def rectangle(nx, ny, a=0, b=1, c=0, d=1, period='None', split=False,
              num=False):
    """rectangle(nx, ny, a=0, b=1, c=0, d=1, period='None', split=False):
    Creates a cartesian mesh of a rectangle.

    Rectangle to mesh is [a, b]x[c, d]. Number of volumes by column is nx, by
    line is ny. Total number of volumes is thus nx*ny. Number of vertices is
    (nx+1)*(ny+1).

    If split is True, returns a tuple of 4 tuples one for each side of the
    rectangle containing two ndarrays the first one containing an ordered list
    of boundary edges and the second one an ordered list of vertices. The sides
    are given in the following order bottom, top, left, right

    If num is True, 
    """
    conc = np.concatenate
    arng = np.arange
    data = vert_rectangle(nx, ny, a, b, c, d)
    cent, v = data[:2]
    ei_v, ei_h = data[2:4]
    Ki_v, Ki_h = data[4:6]
    Li_v, Li_h = data[6:8]
    eb_bot, eb_top, eb_lft, eb_rgt = data[8:12]
    Kb_bot, Kb_top, Kb_lft, Kb_rgt = data[12:]
    if num:
        def ij(k):
            return np.array(np.divmod(k, ny))

        def k(ij):
            IJ = np.asarray(ij)
            return ny*IJ[0]+IJ[1]
    if period == 'None':
        ei = conc((ei_v, ei_h), axis=1)
        Ki = conc((Ki_v, Ki_h))
        Li = conc((Li_v, Li_h))
        eb = conc((eb_bot, eb_top, eb_lft, eb_rgt), axis=1)
        Kb = conc((Kb_bot, Kb_top, Kb_lft, Kb_rgt))
        M = Mesh(cent, v, ei, eb, Ki, Li, Kb)
        if not split:
            if not num:
                return M
            else:
                return M, (k, ij)
        else:
            bot = (arng(nx+1), arng(nx),
                   [2*nx], [2*nx+ny])
            top = (ny*(nx+1)+arng(nx+1), arng(nx, 2*nx),
                   [2*nx+ny-1], [2*nx+2*ny-1])
            lft = (arng(0, ny*(nx+1)+1, nx+1), arng(2*nx, 2*nx+ny),
                   [0], [nx])
            rgt = (arng(nx, (ny+1)*(nx+1), nx+1), arng(2*nx+ny, 2*(nx+ny)),
                   [nx-1], [2*nx-1])
            if not num:
                return M, (bot, top, lft, rgt)
            else:
                return M, (bot, top, lft, rgt), (k, ij)
    elif period in {'tb', 'bt', 'vertical'}:
        ei = conc((ei_v, ei_h, eb_bot), axis=1)
        Ki = conc((Ki_v, Ki_h, arng(nx)))
        Li = conc((Li_v, Li_h, nx*(ny-1)+arng(nx)))
        eb = conc((eb_lft, eb_rgt), axis=1)
        Kb = conc((Kb_lft, Kb_rgt))
        M = Mesh(cent, v, ei, eb, Ki, Li, Kb)
        if not split:
            if not num:
                return M
            else:
                return M, (k, ij)
        else:
            lft = (arng(2*nx, 2*nx+ny), arng(0, ny*(nx+1)+1, ny))
            rgt = (arng(2*nx+ny, 2*(nx+ny)), arng(nx, (ny+1)*(nx+1), ny))
            return M, (lft, rgt)
    elif period in {'lr', 'rl', 'horizontal'}:
        ei = conc((ei_v, ei_h, eb_lft), axis=1)
        Ki = conc((Ki_v, Ki_h, arng(0, ny*nx, nx)))
        Li = conc((Li_v, Li_h, arng(nx-1, ny*nx, nx)))
        eb = conc((eb_top, eb_bot), axis=1)
        Kb = conc((Kb_top, Kb_bot))
        M = Mesh(cent, v, ei, eb, Ki, Li, Kb)
        if not split:
            if not num:
                return M
            else:
                return M, (k, ij)
        else:
            top = (arng(nx, 2*nx), ny*(nx+1)+arng(nx+1))
            lft = (arng(2*nx, 2*nx+ny), arng(0, ny*(nx+1)+1, ny))
            if not num:
                return M, top, bot
            else:
                return M, (top, bot), (k, ij)
    elif period == 'both':
        ei = conc((ei_v, ei_h, eb_bot, eb_lft), axis=1)
        Ki = conc((Ki_v, Ki_h, arng(nx), arng(0, ny*nx, nx)))
        Li = conc((Li_v, Li_h, nx*(ny-1)+arng(nx), arng(nx-1, ny*nx, nx)))
        M = Mesh(cent, v, ei, np.empty((2, 0), dtype='int'), Ki, Li,
                 np.empty((1, 0), dtype='float'))
        if not num:
            return M
        else:
            return M, (k, ij)



def plotdiscrete(E, f, **data):
    """plot(E, f, **data)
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
    """
    height = 0.775

    def name_legd(val):
        legd = 10
        wl, hl = 0.35, 1/legd
        q = np.argsort(val)
        del leg.texts[:]
        for i in range(legd+1):
            leg.text(wl+0.1, i*hl-0.01,
                     "{0:.2e}".format(val[q[int(i*len(val)/(legd+1))]]))

    if 'fig' in data.keys():
        fig = data['fig']
    else:
        fig = plt.gcf()
    if 'title' in data.keys():
        fig.suptitle(data['title'])
    if 'cmap' in data.keys():
        paint = data['cmap']
    else:
        paint = plt.cm.get_cmap()
    if callable(f):
        val = f(E.centres)
    else:
        val = f
    m = np.min(val)
    M = np.max(val)
    if 'scale' not in data.keys() or data['scale'] == 'free':
        if m == M:
            nf = val/M
        else:
            nf = (val-m)/(M-m)
    else:
        vinf, vsup = data['scale']
        if 'warning' in data.keys() and data['warning'] == 'on':
            if vinf > m:
                wng.warn('Plot scale cannot handle low values of the function')
            if vsup < M:
                wng.warn('Plot scale cannot handle' +
                         'high values of the function')
        val[val < vinf] = vinf
        val[val > vsup] = vsup
        nf = (val-vinf)/(vsup-vinf)
    if not fig.axes:
        mx, Mx, my, My = E.box
        mplot = fig.add_axes([0.125, 0.1, 0.8, height])
        mplot.set_xlim((1.1*mx-0.1*Mx, -0.1*mx+1.1*Mx))
        mplot.set_ylim((1.1*my-0.1*My, -0.1*my+1.1*My))
        mplot.set_aspect('equal')
        mplot.set_anchor('W')
        leg = fig.add_axes([0.8, 0.1, 0.1, height])
        leg.set(ylim=(0, 1), xlim=(0, 1))
        leg.set_axis_off()
        leg.set_anchor('W')
        for i in range(100):
            plt.fill([0, 0.25, 0.25, 0], [i/100, i/100, (i+1)/100, (i+1)/100],
                     color=paint(i/100))
        if 'scale' in data.keys() and data['scale'] != 'free':
            name_legd(val)
    else:
        mplot = fig.axes[-2]
        leg = fig.axes[-1]

    if 'scale' not in data.keys() or data['scale'] == 'free':
        name_legd(val)

    indiamK = [np.array([E.centres[E.Kin[i]],
                        E.vert[E.inner[0, i]],
                        E.vert[E.inner[1, i]]]) for i in range(E.nin)]
    colK = [paint(nf[E.Kin[i]]) for i in range(E.nin)]
    indiamL = [np.array([E.centres[E.Lin[i]],
                        E.vert[E.inner[0, i]],
                        E.vert[E.inner[1, i]]]) for i in range(E.nin)]
    colL = [paint(nf[E.Lin[i]]) for i in range(E.nin)]
    bndiamK = [np.array([E.centres[E.Kbnd[i]],
                        E.vert[E.bnd[0, i]],
                        E.vert[E.bnd[1, i]]]) for i in range(E.nbnd)]
    colbnd = [paint(nf[E.Kbnd[i]]) for i in range(E.nbnd)]

    P = coll.PolyCollection(indiamK+indiamL+bndiamK,
                            color=colK+colL+colbnd)
    mplot.add_collection(P)
    print(mplot)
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
    return fig, mplot, leg


def contourdiscrete(E, f, levels=None, ax=None, **kwargs):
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
    if ax is None:
        fig = plt.figure()
        ax = fig.gca()
    if levels is None:
        return ax.tricontour(E.centres[:, 0], E.centres[:, 1], f, **kwargs)
    else:
        return ax.tricontour(E.centres[:, 0], E.centres[:, 1], f, levels,
                             **kwargs)


def surf(E, f, ax=None, **kwargs):
    if ax is None:
        fig = plt.figure()
        ax = fig.gca(projection='3d')
    ax.plot_trisurf(E.centres[:, 0], E.centres[:, 1], f, **kwargs)


def adjacency(G, subg=None):
    """
    adjacency(G)

    Builds the adjacency map of the graph of the subgraph of G composed of
    edges in subg.

    Parameters
    ----------
    G : ndarray
        array of shape (2, n) of integers. G represents a symmetrical graph
        whose vertices names are the values inside G and two vertices V and W
        are connected by an edge if there is an i such that G[0, i]=V and
        G[1, i]=W or vice-versa
    subg : array like
        indexes describing a subgraph of G. If None then consider the whole
        graph

    Returns
    -------
    A : dict
        adjacency map of the subgraph. Each key S is the number of a vertex in
        G such that there is an edge in I whose vertex is S and the item
        associated is a set of all couples (T , e) such that (T, S) is an edge
        of the subgraph
    """
    if subg is None:
        subg = np.arange(G.shape[1])
    n = len(subg)
    S = G[:, subg]
    A = {S[0, 0]: {(S[1, 0], subg[0])}, S[1, 0]: {(S[0, 0], subg[0])}}
    for i in range(1, n):
        if S[0, i] in A.keys():
            A[S[0, i]].add((S[1, i], subg[i]))
        else:
            A[S[0, i]] = {(S[1, i], subg[i])}
        if S[1, i] in A.keys():
            A[S[1, i]].add((S[0, i], subg[i]))
        else:
            A[S[1, i]] = {(S[0, i], subg[i])}
    return A


def connexcomp(E, I, where='boundary'):

    if where in {'boundary', 'bnd'}:
        G = E.bnd
    elif where in {'inside', 'inner'}:
        G = E.inner
    A = adjacency(G, I)
    B = deepcopy(A)
    # First check for extremities and multiple points
    ex = []
    for s in A.keys():
        if len(A[s]) != 2:
            ex.extend(len(A[s])*[s])
    L = []  # for "line" connex components
    C = []  # for cycles

    # If there are extremities or multiple points, start from them until you
    # reach another extremity or a multiple point then stop
    while ex:
        print(ex)
        L0 = []
        s0 = ex.pop()
        s1, i1 = A[s0].pop()
        for (so, io) in B[s0]:
            if so != s1:
                L0.append(io)
        orders = [s0, s1]
        ordere = [i1]
        A[s1].remove((s0, i1))
        while s1 not in ex:
            sold = s1
            s1, i1 = A[s1].pop()
            orders.append(s1)
            ordere.append(i1)
            A[s1].remove((sold, i1))
            del A[sold]
        ex.remove(s1)
        if s1 not in ex:
            del A[s1]
        if (s0 not in ex) and (s1 != s0):
            del A[s0]
        if s1 == s0:
            C.append((np.array(orders), np.array(ordere)))
        else:
            L1 = []
            for (so, io) in B[s1]:
                if so != orders[-2]:
                    L1.append(io)
            L.append((np.array(orders), np.array(ordere), L0, L1))

    # At this stage there are only cycles that can be left.
    while A:
        s0, S0 = A.popitem()
        (s1, i1) = S0.pop()
        orders = [s0, s1]
        ordere = [i1]
        while s1 != s0:
            sold = s1
            s1, i1 = (A[s1] - {(orders[-2], ordere[-1])}).pop()
            orders.append(s1)
            ordere.append(i1)
            del A[sold]
        C.append((np.array(orders), np.array(ordere)))
    return L, C


def locate(E, f, where='boundary', eps=None):
    """locate(E, f, where='boundary', eps=None)

    locate edges of E where both vertices satisfy f=0

    Parameters
    ----------
    E : Mesh
        Mesh object where you want to locate edges
    f : function
        Criterion to be satisfied. Must be callable on ndarray of shape (n, 2)
        and return an array of shape (n,)
    where : str, optional
        restricts the type of edges 'boundary' for only boundary edges,
        'inside' for inner edges. The default is 'boundary'.
    eps : float, optional
        configures how well the criterion must be satisfied.
        The default is None to use the default value.

    Returns
    -------
    ndarray
        the array of edges satisfying the criterion. Edge numbers are relative
        to the area where the edges have been looked for.

    """
    if eps is None:
        eps = _FLOAT_TEST
    F = np.abs(f(E.vert)) <= eps
    if where in {'boundary', 'bnd'}:
        G = E.bnd
    elif where in {'inside', 'inner'}:
        G = E.inner
    S0 = F[G[0]]
    S1 = F[G[1]]
    B = np.logical_and(S0, S1)
    return np.where(B)[0]


# def test_bnd_con(E, I):
#     """test_bnd_con(E, I)

#     Assuming I is a valid ndarray of boundary edges indexes of Mesh E, tests
#     if the collection of edges form a connex path inside the boundary of E.
#     If it is so, returns an ordered list of vertices along the path and the
#     list of the indexes of edges associated.
#     """
#     A = adjacency(E.bnd, I)
#     nex = 0
#     ex = []
#     for s in A.keys():
#         if len(A[s]) == 1:
#             nex += 1
#             ex.append(s)
#     if nex > 2:
#         raise ValueError("The given list of edges does not cover a connex"
#                          + " part of the boundary")
#     else:
#         s0 = ex.pop()
#         s1, i1 = A[s0].pop()
#         orders = [s0, s1]
#         ordere = [i1]
#         while s1 != ex[0]:
#             s1, i1 = (A[s1] - {(orders[-2], ordere[-1])}).pop()
#             orders.append(s1)
#             ordere.append(i1)
#         return np.array(orders), np.array(ordere)


def test_comp_glue(E1, I1, E2, I2, verb=False, eps=None):
    """test_comp_glue(E1, I1, E2, I2, verb=False, eps=None)

    Test the compatibility of meshes E1 and E2 to be glued along their
    boundary edges of indexes I1 for E1 and I2 for E2.
    verb = True activates verbosity mode
    eps = None parametrizes the proximity of the float
    """
    if eps is None:
        eps = _FLOAT_TEST
    prt = printv(verb)
    if len(I1) != len(I2):
        prt('Not the same amount of edges to glue on both meshes')
        return False, None
    L1, C1 = connexcomp(E1, I1)
    if {len(L1), len(C1)} != {0, 1}:
        prt('The part of the boundary given for E1 is not connex')
        return False, 0
    elif len(L1) == 1:
        orders1, ordere1 = L1[0]
    else:
        orders1, ordere1 = C1[0]

    L2, C2 = connexcomp(E2, I2)
    if {len(L2), len(C2)} != {0, 1}:
        prt('The part of the boundary given for E2 is not connex')
        return False, 1
    elif len(L2) == 1:
        orders2, ordere2 = L2[0]
    else:
        orders2, ordere2 = C2[0]

    def testside(os1, os2, oe1, oe2):
        S1 = E1.vert[os1]
        S2 = E2.vert[os2]
        N = (np.linalg.norm(S2-S1-(S2[0]-S1[0]), 2, 0) > eps).nonzero()[0]
        if len(N) != 0:
            return False, (0, N)
        else:
            Q = ((E1.nKs_b[oe1, 0]*E2.nKs_b[oe2, 0]
                 + E1.nKs_b[oe1, 1]*E2.nKs_b[oe2, 1]) > 0).nonzero()[0]
            if len(Q) != 0:
                return False, (1, oe1[Q])
            else:
                return True, (os1, os2, oe1, oe2)
    t1, q1 = testside(orders1, orders2, ordere1, ordere2)
    if t1:
        return t1, q1
    elif q1[0] == 1:
        prt('Found a vertex match but the two meshes overlap!')
        return False, (orders1, ordere1, orders2, ordere2, q1[1])
    t2, q2 = testside(orders1, orders2[-1::-1], ordere1, ordere2[-1::-1])
    if t2:
        return t2, q2
    elif q2[0] == 1:
        prt('Found a vertex match but the two meshes overlap!')
        return False, (orders1, ordere1, orders2[-1::-1], ordere2[-1::-1],
                       q2[1])
    else:
        prt('Mismatch between the two boundary parts')
        return False, (q1[1], q2[1])


def glue(E1, I1, E2, I2, verb=False, eps=1e-10, keep=False):
    """glue(E1, I1, E2, I2, verb=False, eps=1e-10)

    Glue the two meshes E1 and E2 along the part of the boundaries designated
    by the boundary indexes I1 for E1 and I2 for E2 provided they are
    compatible. By convention E1 will not be moved.

    verb : set to True to activate verbosity mode
    eps : parametrizes the equality of the floats
    keep : set to True to keep the building meshes E1 and E2. Set to False to
           only keep the resulting mesh, (E1 and E2 are deleted)"""
    conc = np.concatenate
    prt = printv(verb)
    t, Sl = test_comp_glue(E1, I1, E2, I2, verb, eps)
    if not t:
        raise ValueError('Cannot glue both meshes along asked edges.'
                         + ' Run test_comp_glue(E1, I1, E2, I2, True) for more'
                         + ' details.')
    S1, S2, Ip1, Ip2 = Sl
    n = len(S1)
    u = E1.vert[S1[0]]-E2.vert[S2[0]]
    prt('Translate points of E2 by a vector', u)
    centres = conc((E1.centres, E2.centres+u))
    # The strategy here is to rename the vertices of E2 so that the ones that
    # must merge with vertices of E1 are the n first ones.
    decv = E1.nvert-n
    p = np.arange(E2.nvert)  # p is strictly the permutation of names in E2

    # phi will associate the definitive names
    # of E2 vertices with respect to their
    # original ones
    phi = np.arange(E2.nvert)+decv
    N = set(np.arange(n))
    S2s = set(S2)
    itk = S2s & N  # This represents the vertices that don't need renaming
    avi = N - itk  # These are the vertices name available for renaming
    for i in range(n):
        if S2[i] in itk:
            p[S2[i]] = S2[i]
            phi[S2[i]] = S1[i]
        else:
            j = avi.pop()
            p[j] = S2[i]
            phi[j] = S2[i]+decv
            p[S2[i]] = j
            phi[S2[i]] = S1[i]
    vertex = conc((E1.vert, E2.vert[p][n:]+u))
    # The inner edges are ordered as follow:
    #   * edges of E1 first
    #   * edges of E2 second
    #   * former boundary edges that become inner edges in the process
    inner = conc((E1.inner, phi[E2.inner], E1.bnd[:, I1]), axis=1)
    # For K and L we make sure that the normal vector points from K to L.
    Kin = conc((E1.Kin, E2.Kin+E1.nvol, E1.Kbnd[I1]))
    Lin = conc((E1.Lin, E2.Lin+E1.nvol, E2.Kbnd[I2]))
    ab1 = np.delete(E1.bnd, I1, axis=1)
    ab2 = phi[np.delete(E2.bnd, I2, axis=1)]
    bnd = conc((ab1, ab2), axis=1)
    Kbnd = conc((np.delete(E1.Kbnd, I1), np.delete(E2.Kbnd, I2)+E1.nvol))
    E = Mesh(centres, vertex, inner, bnd, Kin, Lin, Kbnd)
    if not keep:
        del E1
        del E2
    return E


def markbyf(E, f, eps=1e-10):
    """markbyf(E, f, eps=1e-10)

    Mark edges of Mesh E whose centers xs satisfy f(xs)<=eps
    f must operate on ndarrays of shape (N, 2)

    Return first the ndarray of indexes of boundary edges of E and second the
    ndarray of indexes inner edges of E which satisfy the criterion"""
    Ib = (f(E.xs_b) <= eps).nonzero()[0]
    Ii = (f(E.xs_i) <= eps).nonzero()[0]
    return Ib, Ii
