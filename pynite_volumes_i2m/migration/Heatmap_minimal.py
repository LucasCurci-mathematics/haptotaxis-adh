#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 12 14:52:45 2023

@author: lucascurci
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import ListedColormap
import library_migration as migr
from pynite_volumes_i2m.mesh import edgestruct as es
from pynite_volumes_i2m.stdvf import DDFV_basics as ddfv
from pynite_volumes_i2m.stdvf import DDFV_mesh as ddfvm

plt.close('all')
plt.rcParams.update({'font.size': 30})

cadran_pos = True

#Paths where mesh files are saved

rep_mesh = '../../mesh_files/pvm/'

def M_bnd0(E):
    return {'dirstr': ((np.arange(E.nbnd) , 0 * (np.arange(len(E.xs_b)))), (E.bndvert , 0 * np.arange(len(E.vert))))} 


def postreatment_datas_adh(names_array,nametest,niter,rep_result):

    out = migr.fileread(names_array,nametest,niter,rep_result)
    uf_aux = out[0]
    Test_d = eval(out[6][50])
    Test_a0 = eval(out[6][51])
    Test_alpha = eval(out[6][52])     
    Test_beta = eval(out[6][53]) 
    Test_sigma = eval(out[6][54]) 
    d = out[1]
    a_0 = out[2]
    alpha = out[3]
    beta = out[4]
    sigma = out[5]
    cell_bar_x = out[8]
    cell_bar_y = out[9]
    uf_rho , uf_u, uf_v, uf_adh, grad_rho_x, grad_rho_y = uf_aux
    dt =  float(out[6][61])
    Tmax = float(out[6][62])
    n = int(out[7])
    M = es.load(rep_mesh + out[6][63] + '.Mesh.pvm')
    M.centres[:,0] *= int(out[6][67])
    M.centres[:,1] *= int(out[6][68])
    M.vert[:,0] *= int(out[6][67])
    M.vert[:,1] *= int(out[6][68])
    M = ddfvm.DDFV(M,'barycenter')
    Adh_max = out[10]
    
    post_out = []

    D_bnd_rho = ddfv.DDFVnumbering(M,M_bnd0(M))
    D_bnd_u = ddfv.DDFVnumbering(M,M_bnd0(M))
    D_bnd_v = ddfv.DDFVnumbering(M,M_bnd0(M))
    D_bnd_adh = ddfv.DDFVnumbering(M,M_bnd0(M))
    u_rho = ddfv.reconstructsol(M,uf_rho,M_bnd0(M),D_bnd_rho)
    u_u = ddfv.reconstructsol(M,uf_u,M_bnd0(M),D_bnd_u)
    u_v = ddfv.reconstructsol(M,uf_v,M_bnd0(M),D_bnd_v)
    u_adh =  ddfv.reconstructsol(M,uf_adh,M_bnd0(M),D_bnd_adh)
    post_out.append(M)
    post_out.append(dt)
    post_out.append(Tmax)
    post_out.append(n)
    post_out.append(u_rho)
    post_out.append(u_u)
    post_out.append(u_v)
    post_out.append(u_adh)
    post_out.append(d)
    post_out.append(a_0)
    post_out.append(alpha)
    post_out.append(beta)
    post_out.append(sigma)
    post_out.append(cell_bar_x)
    post_out.append(cell_bar_y)
    post_out.append(Test_d)
    post_out.append(Test_a0)
    post_out.append(Test_alpha)
    post_out.append(Test_beta)
    post_out.append(Test_sigma)
    post_out.append(Adh_max)
    return post_out

def postreatment_datas_integrin(names_array,nametest,niter,rep_result):

    out = migr.fileread(names_array,nametest,niter,rep_result)
    uf_aux = out[0]
    Test_a_on = eval(out[6][54])
    Test_alpha = eval(out[6][55])     
    Test_beta = eval(out[6][56]) 
    Test_sigma = eval(out[6][57]) 
    Test_ILmax = eval(out[6][58]) 
    a_on = out[1]
    alpha = out[2]
    beta = out[3]
    sigma = out[4]
    IL_max = out[5]
    cell_bar_x = out[8]
    cell_bar_y = out[9]
    uf_rho , uf_u, uf_v, uf_integrin_l, grad_rho_x, grad_rho_y = uf_aux
    dt =  float(out[6][65])
    Tmax = float(out[6][66])
    n = int(out[7])
    M = es.load(rep_mesh + out[6][67] + '.Mesh.pvm')
    M.centres[:,0] *= int(out[6][71])
    M.centres[:,1] *= int(out[6][72])
    M.vert[:,0] *= int(out[6][71])
    M.vert[:,1] *= int(out[6][72])
    M = ddfvm.DDFV(M,'barycenter')
    
    post_out = []

    D_bnd_rho = ddfv.DDFVnumbering(M,M_bnd0(M))
    D_bnd_u = ddfv.DDFVnumbering(M,M_bnd0(M))
    D_bnd_v = ddfv.DDFVnumbering(M,M_bnd0(M))
    D_bnd_integrin_l = ddfv.DDFVnumbering(M,M_bnd0(M))
    u_rho = ddfv.reconstructsol(M,uf_rho,M_bnd0(M),D_bnd_rho)
    u_u = ddfv.reconstructsol(M,uf_u,M_bnd0(M),D_bnd_u)
    u_v = ddfv.reconstructsol(M,uf_v,M_bnd0(M),D_bnd_v)
    u_integrin_l =  ddfv.reconstructsol(M,uf_integrin_l,M_bnd0(M),D_bnd_integrin_l)
    post_out.append(M)
    post_out.append(dt)
    post_out.append(Tmax)
    post_out.append(n)
    post_out.append(u_rho)
    post_out.append(u_u)
    post_out.append(u_v)
    post_out.append(u_integrin_l)
    post_out.append(a_on)
    post_out.append(alpha)
    post_out.append(beta)
    post_out.append(sigma)
    post_out.append(IL_max)
    post_out.append(cell_bar_x)
    post_out.append(cell_bar_y)
    post_out.append(Test_a_on)
    post_out.append(Test_alpha)
    post_out.append(Test_beta)
    post_out.append(Test_sigma)
    post_out.append(Test_ILmax)
    return post_out

def IPA(nametest,test_time=40.0):
        
    rep_result = '../../../../Migration/Resultats_numeriques/Results/Test_migration_minimal/Test_migration_adh/Test_bicouplage_a1/Test_bicouplage_alpha0=3_beta0=2'
    data_names = []

    data_names.append("uf_aux")    
    data_names.append("d")
    data_names.append("a0")     
    data_names.append("alpha")
    data_names.append("beta")
    data_names.append("sigma")
    data_names.append("param")
    data_names.append("n")
    data_names.append("cell_bar_x")
    data_names.append("cell_bar_y")    
    data_names.append("Adh_max")   

    (M, dt, Tmax, n, rho , u , v , adh, d, a_0, alpha, beta, sigma, cell_bar_x, cell_bar_y,
     Test_d, Test_a0, Test_beta, Test_sigma, Test_alpha, Adh_max) = postreatment_datas_adh(data_names ,nametest,test_time,rep_result) 
           
    return 50 - cell_bar_y[int(test_time*100)] 

def IPA_integrin(nametest,test_time=40.0):
        
    rep_result = '../../../../Migration/Resultats_numeriques/Results/Test_migration_minimal/Test_migration_integrin/Test_bicouplage/'
    data_names = []

    data_names.append("uf_aux")     
    data_names.append("a_on")        
    data_names.append("alpha")
    data_names.append("beta")
    data_names.append("sigma")
    data_names.append("IL_max")
    data_names.append("param")
    data_names.append("n")
    data_names.append("cell_bar_x")
    data_names.append("cell_bar_y")    
    data_names.append("Integrin_l_max")
    
    (M, dt, Tmax, n, rho , u , v, integrin_l, a_on, alpha, beta, sigma, IL_max, cell_bar_x, cell_bar_y,
    Test_a_on, Test_alpha, Test_beta, Test_sigma, Test_ILmax) = postreatment_datas_integrin(data_names ,nametest,test_time,rep_result)
       
    return 50 - cell_bar_y[int(test_time*100)]     

if cadran_pos:
##Cadran superieur droit

    A = np.zeros((8,8))
    A[0,:] = [IPA('Test_alpha=0_beta=0'), IPA('Test_alpha=0_beta=0.2'),
              IPA('Test_alpha=0_beta=5'), IPA('Test_alpha=0_beta=10'),
              IPA('Test_alpha=0_beta=20'), IPA('Test_alpha=0_beta=30'),
              IPA('Test_alpha=0_beta=40'), IPA('Test_alpha=0_beta=60')]
    
    A[1,:] = [IPA('Test_alpha=0.1_beta=0'), IPA('Test_alpha=0.1_beta=0.2'),
              IPA('Test_alpha=0.1_beta=5'), IPA('Test_alpha=0.1_beta=10'),
              IPA('Test_alpha=0.1_beta=20'), IPA('Test_alpha=0.1_beta=30'),
              IPA('Test_alpha=0.1_beta=40'), IPA('Test_alpha=0.1_beta=60')]
    
    A[2,:] = [IPA('Test_alpha=2.5_beta=0'), IPA('Test_alpha=2.5_beta=0.2'),
              IPA('Test_alpha=2.5_beta=5'), IPA('Test_alpha=2.5_beta=10'),
              IPA('Test_alpha=2.5_beta=20'), IPA('Test_alpha=2.5_beta=30'),
              IPA('Test_alpha=2.5_beta=40'), IPA('Test_alpha=2.5_beta=60')]
    
    A[3,:] = [IPA('Test_alpha=5_beta=0'), IPA('Test_alpha=5_beta=0.2'),
              IPA('Test_alpha=5_beta=5'), IPA('Test_alpha=5_beta=10'),
              IPA('Test_alpha=5_beta=20'), IPA('Test_alpha=5_beta=30'),
              IPA('Test_alpha=5_beta=40'), IPA('Test_alpha=5_beta=60')]
    
    A[4,:] = [IPA('Test_alpha=10_beta=0'), IPA('Test_alpha=10_beta=0.2'),
              IPA('Test_alpha=10_beta=5'), IPA('Test_alpha=10_beta=10'),
              IPA('Test_alpha=10_beta=20'), IPA('Test_alpha=10_beta=30'),
              IPA('Test_alpha=10_beta=40'), IPA('Test_alpha=10_beta=60')]
    
    A[5,:] = [IPA('Test_alpha=15_beta=0'), IPA('Test_alpha=15_beta=0.2'),
              IPA('Test_alpha=15_beta=5'), IPA('Test_alpha=15_beta=10'),
              IPA('Test_alpha=15_beta=20'), IPA('Test_alpha=15_beta=30'),
              IPA('Test_alpha=15_beta=40'), IPA('Test_alpha=15_beta=60')]
    
    A[6,:] = [IPA('Test_alpha=20_beta=0'), IPA('Test_alpha=20_beta=0.2'),
              IPA('Test_alpha=20_beta=5'), IPA('Test_alpha=20_beta=10'),
              IPA('Test_alpha=20_beta=20'), IPA('Test_alpha=20_beta=30'),
              IPA('Test_alpha=20_beta=40'), IPA('Test_alpha=20_beta=60')]
    
    A[7,:] = [IPA('Test_alpha=30_beta=0'), IPA('Test_alpha=30_beta=0.2'),
              IPA('Test_alpha=30_beta=5'), IPA('Test_alpha=30_beta=10'),
              IPA('Test_alpha=30_beta=20'), IPA('Test_alpha=30_beta=30'),
              IPA('Test_alpha=30_beta=40'), IPA('Test_alpha=30_beta=60')]

    ##Create a bicolormap/gradient colormap of Reds for plotting adhesive bands
    
    vmin = A.min()
    vmax = A.max()
    v = max(abs(vmin),abs(vmax))
    
    colors_div = [(0.2,0,0), (0.5,0,0),(1, 1, 1), (0.9, 0, 0) ,(1, 0, 0)] 
    
    Red_bicolor_div = LinearSegmentedColormap.from_list(
            "Custom", colors_div, N=3)  
    
    Red_bicolor_div_r = Red_bicolor_div.reversed()
    
    Red_gradient_div = LinearSegmentedColormap.from_list(
            "Custom", colors_div, N=1000)
    
    Red_gradient_r_div = Red_gradient_div.reversed()
    
    colormap = Red_gradient_div
    
    x = [0, 0.2, 5, 10, 20, 30,40,60]
        
    y = [0, 0.1, 2.5, 5, 10, 15, 20, 30]        
    
    default_x_ticks = range(len(x))
    
    default_y_ticks = range(len(y))
    
    methods = ['None']
    
    fig,ax = plt.subplots()
    
    X,Y = np.meshgrid(x,y)
    
    plt.contour(X,Y,A,[0], colors = 'k')
    im = plt.contourf(X,Y,A, 100, cmap=Red_gradient_div)
        
    ax.set_xlabel(r'$\beta_1$', fontsize=30)
    ax.set_ylabel(r'$\alpha_1$', fontsize=30)
    ax.xaxis.set_label_position('bottom') 
    ax.set_title('')
    
    #ax.xaxis.tick_top()
    cb = fig.colorbar(im, ax=ax, location ='bottom') 
    plt.clim(-v,v)
    cb.set_label(label='Index of preferential adhesion' , size=20, weight='bold')
    cb.ax.tick_params(labelsize='large')

else : 
#Cadran complet

    A = np.zeros((13,11))
    
    A[0,:] = [IPA('Test_alpha=-15_beta=-10'), IPA('Test_alpha=-15_beta=-5'),
              IPA('Test_alpha=-15_beta=-0.2'), 
              IPA('Test_alpha=-15_beta=0'), IPA('Test_alpha=-15_beta=0.2'),          
              IPA('Test_alpha=-15_beta=5'), IPA('Test_alpha=-15_beta=10'),
              IPA('Test_alpha=-15_beta=20'), IPA('Test_alpha=-15_beta=30'),
              IPA('Test_alpha=-15_beta=40'), IPA('Test_alpha=-15_beta=60')]
    
    A[1,:] = [IPA('Test_alpha=-10_beta=-10'), IPA('Test_alpha=-10_beta=-5'),
              IPA('Test_alpha=-10_beta=-0.2'), 
              IPA('Test_alpha=-10_beta=0'), IPA('Test_alpha=-10_beta=0.2'),
              IPA('Test_alpha=-10_beta=5'), IPA('Test_alpha=-10_beta=10'),
              IPA('Test_alpha=-10_beta=20'), IPA('Test_alpha=-10_beta=30'),
              IPA('Test_alpha=-10_beta=40'), IPA('Test_alpha=-10_beta=60')]
    
    A[2,:] = [IPA('Test_alpha=-5_beta=-10'), IPA('Test_alpha=-5_beta=-5'),
              IPA('Test_alpha=-5_beta=-0.2'), 
              IPA('Test_alpha=-5_beta=0'), IPA('Test_alpha=-5_beta=0.2'),
              IPA('Test_alpha=-5_beta=5'), IPA('Test_alpha=-5_beta=10'),
              IPA('Test_alpha=-5_beta=20'), IPA('Test_alpha=-5_beta=30'),
              IPA('Test_alpha=-5_beta=40'), IPA('Test_alpha=-5_beta=60')]
    
    A[3,:] = [IPA('Test_alpha=-2.5_beta=-10'), IPA('Test_alpha=-2.5_beta=-5'),
              IPA('Test_alpha=-2.5_beta=-0.2'), 
              IPA('Test_alpha=-2.5_beta=0'), IPA('Test_alpha=-2.5_beta=0.2'),
              IPA('Test_alpha=-2.5_beta=5'), IPA('Test_alpha=-2.5_beta=10'),
              IPA('Test_alpha=-2.5_beta=20'), IPA('Test_alpha=-2.5_beta=30'),
              IPA('Test_alpha=-2.5_beta=40'), IPA('Test_alpha=-2.5_beta=60')]
    
    A[4,:] = [IPA('Test_alpha=-0.1_beta=-10'), IPA('Test_alpha=-0.1_beta=-5'),
              IPA('Test_alpha=-0.1_beta=-0.2'), 
              IPA('Test_alpha=-0.1_beta=0'), IPA('Test_alpha=-0.1_beta=0.2'),
              IPA('Test_alpha=-0.1_beta=5'), IPA('Test_alpha=-0.1_beta=10'),
              IPA('Test_alpha=-0.1_beta=20'), IPA('Test_alpha=-0.1_beta=30'),
              IPA('Test_alpha=-0.1_beta=40'), IPA('Test_alpha=-0.1_beta=60')]
    
    A[5,:] = [IPA('Test_alpha=0_beta=-10'), IPA('Test_alpha=0_beta=-5'),
              IPA('Test_alpha=0_beta=-0.2'), 
              IPA('Test_alpha=0_beta=0'), IPA('Test_alpha=0_beta=0.2'),          
              IPA('Test_alpha=0_beta=5'), IPA('Test_alpha=0_beta=10'),
              IPA('Test_alpha=0_beta=20'), IPA('Test_alpha=0_beta=30'),
              IPA('Test_alpha=0_beta=40'), IPA('Test_alpha=0_beta=60')]
    
    A[6,:] = [IPA('Test_alpha=0.1_beta=-10'), IPA('Test_alpha=0.1_beta=-5'),
              IPA('Test_alpha=0.1_beta=-0.2'), 
              IPA('Test_alpha=0.1_beta=0'), IPA('Test_alpha=0.1_beta=0.2'),
              IPA('Test_alpha=0.1_beta=5'), IPA('Test_alpha=0.1_beta=10'),
              IPA('Test_alpha=0.1_beta=20'), IPA('Test_alpha=0.1_beta=30'),
              IPA('Test_alpha=0.1_beta=40'), IPA('Test_alpha=0.1_beta=60')]
    
    A[7,:] = [IPA('Test_alpha=2.5_beta=-10'), IPA('Test_alpha=2.5_beta=-5'),
              IPA('Test_alpha=2.5_beta=-0.2'), 
              IPA('Test_alpha=2.5_beta=0'), IPA('Test_alpha=2.5_beta=0.2'),
              IPA('Test_alpha=2.5_beta=5'), IPA('Test_alpha=2.5_beta=10'),
              IPA('Test_alpha=2.5_beta=20'), IPA('Test_alpha=2.5_beta=30'),
              IPA('Test_alpha=2.5_beta=40'), IPA('Test_alpha=2.5_beta=60')]
    
    A[8,:] = [IPA('Test_alpha=5_beta=-10'), IPA('Test_alpha=5_beta=-5'),
              IPA('Test_alpha=5_beta=-0.2'), 
              IPA('Test_alpha=5_beta=0'), IPA('Test_alpha=5_beta=0.2'),
              IPA('Test_alpha=5_beta=5'), IPA('Test_alpha=5_beta=10'),
              IPA('Test_alpha=5_beta=20'), IPA('Test_alpha=5_beta=30'),
              IPA('Test_alpha=5_beta=40'), IPA('Test_alpha=5_beta=60')]
    
    A[9,:] = [IPA('Test_alpha=10_beta=-10'), IPA('Test_alpha=10_beta=-5'),
              IPA('Test_alpha=10_beta=-0.2'), 
              IPA('Test_alpha=10_beta=0'), IPA('Test_alpha=10_beta=0.2'),
              IPA('Test_alpha=10_beta=5'), IPA('Test_alpha=10_beta=10'),
              IPA('Test_alpha=10_beta=20'), IPA('Test_alpha=10_beta=30'),
              IPA('Test_alpha=10_beta=40'), IPA('Test_alpha=10_beta=60')]
    
    A[10,:] = [IPA('Test_alpha=15_beta=-10'), IPA('Test_alpha=15_beta=-5'),
              IPA('Test_alpha=15_beta=-0.2'), 
              IPA('Test_alpha=15_beta=0'), IPA('Test_alpha=15_beta=0.2'),
              IPA('Test_alpha=15_beta=5'), IPA('Test_alpha=15_beta=10'),
              IPA('Test_alpha=15_beta=20'), IPA('Test_alpha=15_beta=30'),
              IPA('Test_alpha=15_beta=40'), IPA('Test_alpha=15_beta=60')]
    
    A[11,:] = [IPA('Test_alpha=20_beta=-10'), IPA('Test_alpha=20_beta=-5'),
              IPA('Test_alpha=20_beta=-0.2'), 
              IPA('Test_alpha=20_beta=0'), IPA('Test_alpha=20_beta=0.2'),
              IPA('Test_alpha=20_beta=5'), IPA('Test_alpha=20_beta=10'),
              IPA('Test_alpha=20_beta=20'), IPA('Test_alpha=20_beta=30'),
              IPA('Test_alpha=20_beta=40'), IPA('Test_alpha=20_beta=60')]
    
    A[12,:] = [IPA('Test_alpha=30_beta=-10'), IPA('Test_alpha=30_beta=-5'),
              IPA('Test_alpha=30_beta=-0.2'), 
              IPA('Test_alpha=30_beta=0'), IPA('Test_alpha=30_beta=0.2'),
              IPA('Test_alpha=30_beta=5'), IPA('Test_alpha=30_beta=10'),
              IPA('Test_alpha=30_beta=20'), IPA('Test_alpha=30_beta=30'),
              IPA('Test_alpha=30_beta=40'), IPA('Test_alpha=30_beta=60')]
    
    ##Create a bicolormap/gradient colormap of Reds for plotting adhesive bands
    
    vmin = A.min()
    vmax = A.max()
    v = max(abs(vmin),abs(vmax))
    
    
    colors_div = [(0.2,0,0), (0.5,0,0),(1, 1, 1), (0.9, 0, 0) ,(1, 0, 0)] 
    
    
    Red_bicolor_div = LinearSegmentedColormap.from_list(
            "Custom", colors_div, N=3)  
    
    Red_bicolor_div_r = Red_bicolor_div.reversed()
    
    Red_gradient_div = LinearSegmentedColormap.from_list(
            "Custom", colors_div, N=1000)
    
    Red_gradient_r_div = Red_gradient_div.reversed()
    
    colormap = Red_gradient_div
        
    x = [-10,-5,-0.2, 0, 0.2, 5, 10, 20, 30, 40, 60]
        
    y = [-15,-10,-5,-2.5, -0.1, 0, 0.1, 2.5, 5, 10, 15, 20, 30]
    
    #y = [-60,-30, -15,-10,-5,-2.5, -0.1, 0, 0.1, 2.5, 5, 10, 15, 20, 30]
    
    default_x_ticks = range(len(x))
    
    default_y_ticks = range(len(y))
    
    methods = ['None']
    
    fig,ax = plt.subplots()
    
    X,Y = np.meshgrid(x,y)
    
    #B = A [:,:7]
    plt.contour(X,Y,A,[0], colors = 'k')
    im = plt.contourf(X,Y,A, 100, cmap=Red_gradient_div)
    
    #im = plt.imshow(A,interpolation='bilinear',cmap=Red_gradient_div)
    
    ax.set_xlabel(r'$\beta_1$', fontsize=30)
    ax.set_ylabel(r'$\alpha_1$', fontsize=30)
    ax.xaxis.set_label_position('bottom') 
    ax.set_title('')
    
    #ax.xaxis.tick_top()
    cb = fig.colorbar(im, ax=ax, location ='bottom') 
    plt.clim(-v,v)
    cb.set_label(label='Index of preferential adhesion' , size=20, weight='bold')
    cb.ax.tick_params(labelsize='large')
