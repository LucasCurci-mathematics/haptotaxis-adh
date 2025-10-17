#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 17 13:08:02 2022

@author: lucas
"""

from scipy import stats
from pynite_volumes_i2m.exact import general2 as gen
import matplotlib.pyplot as plt
import numpy as np
from pynite_volumes_i2m.stdvf import geometry as geo
from pynite_volumes_i2m.stdvf import DDFV_mesh as ddfvm
from pynite_volumes_i2m.stdvf import DDFV_basics as ddfv
from pynite_volumes_i2m.mesh import edgestruct as es
import sys
sys.path.append("../../../pynite_volumes_i2m")

conc = np.concatenate
gms = geo.multscalar
gmmv = geo.multmatvect

plt.close('all')

plt.rcParams['axes.formatter.min_exponent'] = 2
plt.rcParams.update({'font.size': 40})
plt.rcParams['text.usetex'] = True
plt.rc('legend', fontsize=40)


# Construction du gradient par diamant

def grad(M, f):
    fd = M.discretize(f, 'mesh')
    os = fd.shape[1:]  # arrival space of f
    p = fd[:M.nvol]
    d = fd[M.nvol:M.nvol+M.nvert]
    pb = fd[M.nvol+M.nvert:]
    g_i = np.empty((M.nin, 2) + os, dtype=fd.dtype)
    g_b = np.empty((M.nbnd, 2) + os, dtype=fd.dtype)
    g_i[:, 0] = (0.5/M.mesD_i
                 * ((p[M.Lin]-p[M.Kin]).T*M.NKL_i[:, 0]
                    + (d[M.inner[1]]-d[M.inner[0]]).T*M.N01_i[:, 0])).T
    g_i[:, 1] = (0.5/M.mesD_i
                 * ((p[M.Lin]-p[M.Kin]).T*M.NKL_i[:, 1]
                    + (d[M.inner[1]]-d[M.inner[0]]).T*M.N01_i[:, 1])).T
    g_b[:, 0] = (0.5/M.mesD_b
                 * ((pb-p[M.Kbnd]).T*M.NKs_b[:, 0]
                    + (d[M.bnd[1]]-d[M.bnd[0]]).T*M.N01_b[:, 0])).T
    g_b[:, 1] = (0.5/M.mesD_b
                 * ((pb-p[M.Kbnd]).T*M.NKs_b[:, 1]
                    + (d[M.bnd[1]]-d[M.bnd[0]]).T*M.N01_b[:, 1])).T
    return conc((g_i, g_b))


def grad_tau_primal(M, f):
    fd = M.grad(f)
    fd_in = fd[:M.nin]  # discrete gradient on inner diams
    fd_bnd = fd[M.nin:]  # discrete gradient on boundary diams
    grad_t = np.zeros((M.nvol, 2))

    for i in range(M.nin):
        grad_t[M.Kin[i]] += fd_in[i] * (M.m0Ks_i[i] + M.m1Ks_i[i])
        grad_t[M.Lin[i]] += fd_in[i] * (M.m0Ls_i[i] + M.m1Ls_i[i])

    for i in range(M.nbnd):
        grad_t[M.Kbnd[i]] += fd_bnd[i]*(M.m0Ks_b[i] + M.m1Ks_b[i])

    for k in range(M.nvol):
        grad_t[k] = (1/M.volp[k]) * grad_t[k]

    return grad_t


def grad_tau_star(M, f):
    fd = M.grad(f)
    fd_in = fd[:M.nin]  # discrete gradient on inner diams
    fd_bnd = fd[M.nin:]  # discrete gradient on boundary diams

    grad_t_star = np.zeros((M.nvert, 2))

    for i in range(M.nin):
        S0 = M.inner[0, i]
        S1 = M.inner[1, i]
        grad_t_star[S0] += fd_in[i] * (M.m0Ks_i[i] + M.m0Ls_i[i])
        grad_t_star[S1] += fd_in[i] * (M.m1Ks_i[i] + M.m1Ls_i[i])

    for i in range(M.nbnd):
        S0 = M.bnd[0, i]
        S1 = M.bnd[1, i]
        grad_t_star[S0] += fd_bnd[i] * (M.m0Ks_b[i])
        grad_t_star[S1] += fd_bnd[i] * (M.m1Ks_b[i])

    for k in range(M.nvert):
        grad_t_star[k] = (1/M.vold[k]) * grad_t_star[k]

    return grad_t_star


def grad_tau(M, f, D_bnd):
    phiC, phiV, phiC_bnd, phiV_bnd = D_bnd
    ind = np.where(phiV > -1)[0]
    grad_t = np.zeros((len(phiC) + len(phiV[ind]), 2))
    grad_t[phiC, :] = M.grad_tau_primal(f)
    grad_t[phiV[ind], :] = M.grad_tau_star(f)[ind]
    return grad_t


def grad_tau_primal_bis(M, f):
    f_d = M.discretize(f, 'mesh')
    f_aux_cen = f_d[:M.nvol]  # discrete gradient on inner diams
    f_aux_bord = f_d[M.nvol + M.nvert:]
    grad_t = np.zeros((M.nvol, 2))

    for i in range(M.nin):

        grad_t[M.Kin[i]] += 0.5 * ((f_aux_cen[M.Lin[i]] - f_aux_cen[M.Kin[i]])
                                   * (M.NKL_i[i]))

        grad_t[M.Lin[i]] -= 0.5 * ((f_aux_cen[M.Kin[i]] - f_aux_cen[M.Lin[i]])
                                   * (M.NKL_i[i]))

    for i in range(M.nbnd):

        grad_t[M.Kbnd[i]] += (((f_aux_bord[i] - f_aux_cen[M.Kbnd[i]]))
                              * (M.NKs_b[i]))

    for k in range(M.nvol):
        grad_t[k] = (1 / M.volp[k]) * grad_t[k]

    return grad_t


def grad_tau_star_bis(M, f):

    f_d = M.discretize(f, 'mesh')
    f_aux = f_d[M.nvol: M.nvol + M.nvert]
    grad_t_star = np.zeros((M.nvert, 2))

    for i in range(M.nin):
        S0 = M.inner[0, i]
        S1 = M.inner[1, i]

        grad_t_star[S0] += ((f_aux[S1] - f_aux[S0])
                            * (M.N01K_i[i]))

        grad_t_star[S1] -= ((f_aux[S0] - f_aux[S1])
                            * (M.N01L_i[i]))

    for i in range(M.nbnd):
        S0 = M.bnd[0, i]
        S1 = M.bnd[1, i]
        grad_t_star[S0] += 0.5 * ((f_aux[S1] - f_aux[S0])
                                  * (M.N01_b[i]))

        grad_t_star[S1] -= 0.5 * ((f_aux[S0] - f_aux[S1])
                                  * (M.N01_b[i]))

    for k in range(M.nvert):
        grad_t_star[k] = (1/M.vold[k]) * grad_t_star[k]

    return grad_t_star


def grad_tau_bis(M, f, D_bnd):
    phiC, phiV, phiC_bnd, phiV_bnd = D_bnd
    ind = np.where(phiV > -1)[0]
    grad_t = np.zeros((len(phiC) + len(phiV[ind]), 2))
    grad_t[phiC, :] = grad_tau_primal_bis(M, f)
    grad_t[phiV[ind], :] = grad_tau_star_bis(M, f)[ind]

    return grad_t


test_func_1 = True
test_func_2 = False
test_func_3 = False

test_bis = False

# Repertoire de maillage

rep_mesh = '../../mesh_files/pvm/'

fig1, ax = plt.subplots(1, 1)

leg = {'rect2': 'Maillage Rectangle',
       'rectlocraf_2_2_center_h_band': 'Maillage Rectangle localement raffiné',
       'mesh1': 'Maillage Triangle'}
col = {'rect2': 'blue',
       'rectlocraf_2_2_center_h_band': 'orange',
       'mesh1': 'green'}

for mesh_name in ['rect2', 'rectlocraf_2_2_center_h_band', 'mesh1']:
    mesh_size = []
    err_maillage_inf = []
    err_maillage_L2 = []
    err_maillage_h1 = []

    err_maillage_inf_bis = []
    err_maillage_L2_bis = []
    err_maillage_h1_bis = []

    if mesh_name == 'mesh1':
        imin = 3
        imax = 7
    else:
        imin = 4
        imax = 8
    for i in range(imin, imax):
        nom_maillage = rep_mesh + mesh_name + '_' + str(i) + '.Mesh.pvm'

        M = es.load(nom_maillage)
        scale_x, scale_y = 100, 100
        M.centres[:, 0] *= scale_x
        M.centres[:, 1] *= scale_y
        M.vert[:, 0] *= scale_x
        M.vert[:, 1] *= scale_y

        M = ddfvm.DDFV(M, 'barycenter')
        mesh_size.append(M.size)

        # Definition de la solution exacte
        if test_func_1:
            #expr_f = 'X+Y'
            expr_f = 'X**2+Y**2'

        if test_func_2:
            expr_f = 'exp(-((((X-50)/3)**2)+((Y-50)/3)**2))'

        if test_func_3:
            expr_f = '0.5+0.5*tanh(0.01*((X-50)**2 + (Y-50)**2 - (15**2)))'

        ue_expr_f = gen.parse(expr_f)

        def ue_f(x):
            return eval(gen.ev(ue_expr_f, X='x[..., 0]', Y='x[..., 1]'))

        def grad_ue_f(x):
            dx_ue_expr, dy_ue_expr = gen.gradient(ue_expr_f, 'X', 'Y')
            gx = eval(
                gen.ev(dx_ue_expr, X='x[..., 0]', Y='x[..., 1]')) * np.ones(len(x))
            gy = eval(
                gen.ev(dy_ue_expr, X='x[..., 0]', Y='x[..., 1]')) * np.ones(len(x))
            return np.stack((gx, gy), axis=-1)

        # Definition de condition Dirichlet au bord

        def M_bnd(E, ue):
            return {'dirstr': ((np.arange(E.nbnd), ue(E.xs_b)), (E.bndvert, ue(E.vert)))}

        def M_bnd_x(E, ue):
            return {'dirstr': ((np.arange(E.nbnd), ue(E.xs_b)[:, 0]), (E.bndvert, ue(E.vert)[:, 0]))}

        def M_bnd_y(E, ue):
            return {'dirstr': ((np.arange(E.nbnd), ue(E.xs_b)[:, 1]), (E.bndvert, ue(E.vert)[:, 1]))}

        D_bnd_f = ddfv.DDFVnumbering(M, M_bnd(M, ue_f))

        D_bnd_grad_f = ddfv.DDFVnumbering(M, M_bnd(M, grad_ue_f))

        # Gradient approché puis reconstruit sur toutes les mailles

        grad_ue_appf = grad_tau(M, ue_f, D_bnd_f)

        grad_ue_appf_bis = grad(M, ue_f)

        grad_ue_app_x = ddfv.reconstructsol(
            M, grad_ue_appf[:, 0], M_bnd_x(M, grad_ue_f), D_bnd_grad_f)

        grad_ue_app_y = ddfv.reconstructsol(
            M, grad_ue_appf[:, 1], M_bnd_y(M, grad_ue_f), D_bnd_grad_f)

        # Gradient approché et exact

        grad_ue_app = np.array([grad_ue_app_x, grad_ue_app_y]).T
        if test_bis:
            grad_ue_app_bis = np.array(
                [grad_ue_appf_bis[:, 0], grad_ue_appf_bis[:, 1]]).T

        grad_ue_exa = M.discretize(grad_ue_f)
        if test_bis:
            grad_ue_exa_bis = M.discretize(grad_ue_f, 'diam')

        err = grad_ue_app-grad_ue_exa
        if test_bis:
            err_bis = grad_ue_app_bis - grad_ue_exa_bis

        print('Error norme L2', M.norm(err, 'mesh'))
        print('Error norme H1', M.h1norm(err, 'semi'))

        if test_bis:
            print('Error norme L2 grad diam', M.norm(err_bis, 'diam'))
            print('Error norm H1', np.linalg.norm(M.h1norm(err), 2))

        err_maillage_L2.append(M.norm(err, 'mesh'))
        err_maillage_h1.append(np.linalg.norm(M.h1norm(err, 'semi'), 2))
        if test_bis:
            err_maillage_L2_bis.append(M.norm(err_bis, 'diam'))
            err_maillage_h1_bis.append(np.linalg.norm(M.h1norm(err_bis), 2))

    p_err_f = stats.linregress(np.log(mesh_size), (np.log(err_maillage_L2)))[0]
    print('Slope rho L2 ', p_err_f)
    mesh_size = np.array(mesh_size)/100
    plt.loglog(mesh_size, (err_maillage_L2), 'x-',
               label=leg[mesh_name], linewidth=10, color=col[mesh_name],figure = fig1)

    plt.xlabel(r'Pas du maillage /100', fontsize=30)
    plt.ylabel(r'Erreur $e^{\mathcal{T}}$', fontsize=30)
    #ax.set_xlim([0.2, 5])
    ticks = [0.002, 0.005, 0.01, 0.02, 0.04]
    ax.set_xticks(ticks, ticks)
    plt.title('$L^2$ error gradient')
    plt.legend(fontsize=30)

# plt.figure(1)
# p_err_f = stats.linregress(np.log(mesh_size), (np.log(err_maillage_h1)))[0]
# print('Slope rho H1 ', p_err_f)
# plt.loglog(mesh_size,(err_maillage_h1),label= 'Pente erreur H1 = %1.2f' %(p_err_f,))
# plt.xlabel(r'Pas du maillage $h$',fontsize=30)
# plt.ylabel(r'Erreur $e^{\mathcal{T}}$', fontsize=30)
# #plt.title('$H1$ error')
# plt.legend(fontsize=30)

# if test_bis:
#     p_err_f_bis = stats.linregress(np.log(mesh_size), (np.log(err_maillage_L2_bis)))[0]
#     print('Slope rho L2 ', p_err_f)
#     plt.loglog(mesh_size,(err_maillage_L2_bis),'x-',label= 'Error f slope grad diam = %1.2f' %(p_err_f_bis,))
#     plt.xlabel('Mesh size')
#     plt.ylabel('Error')
#     plt.title('$L^2$ error gradient')
#     plt.legend()
