#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Created on Tue Nov 22 10:15:37 2022

@author: lucascurci
"""

import sys
sys.path.append("../../../pynite_volumes_i2m")
from pynite_volumes_i2m.mesh import edgestruct as es
from pynite_volumes_i2m.stdvf import DDFV_basics as ddfv
from pynite_volumes_i2m.stdvf import DDFV_mesh as ddfvm
import manage_postreatment as cfg_pt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import library_migration as migr

plt.rcParams['font.size'] = "40"
plt.close('all')

rep_filename = 'Tests_XML/'

filename = input('Enter a data file : ')

filename = rep_filename + filename
 
param = cfg_pt.load_example(filename)

#Simulation parameter

numtest = param[1]
test_time = param[2]
trajectory = param[3]
velocity = param[4]
contouring = param[5]
migration_plot = param[6]
band_plot = param[7]
fast_display_band = param[8]
compare_two_plots = param[9]

#Test name, colors and legend

Test1 = param[10]
Test2 = param[11]
Test3 = param[12]
Test4 = param[13]
Test5 = param[14]
Test6 = param[15]
Test7 = param[16]
Test8 = param[17]
Test9 = param[18]
Test10 = param[19]

color1 = param[20]
color2 = param[21]
color3 = param[22]
color4 = param[23]
color5 = param[24]
color6 = param[25]
color7 = param[26]
color8 = param[27]
color9 = param[28]
color10 = param[29]

legend1 = param[30]
legend2 = param[31]
legend3 = param[32]
legend4 = param[33]
legend5 = param[34]
legend6 = param[35]
legend7 = param[36]
legend8 = param[37]
legend9 = param[38]
legend10 = param[39]

##Box size

Nx = param[40]
Ny = param[41]

##Figure Title

title = param[42]

#Chose the parameter to test

test_detachment = param[43]
test_creation = param[44]
test_propulsion = param[45]
test_pol = param[46]
test_contractility = param[47]
test_ligand = param[48]
test_angles = param[49]
test_pentes_gradient = param[50] 

##Create a bicolormap/gradient colormap of Reds for plotting adhesive bands

colors = [(0.4, 0, 0),(1, 0, 0)] 

Red_bicolor = LinearSegmentedColormap.from_list(
        "Custom", colors, N=2)  

Red_bicolor_r = Red_bicolor.reversed()

Red_gradient = LinearSegmentedColormap.from_list(
        "Custom", colors, N=100)  

Red_gradient_r = Red_gradient.reversed()

#Choice of colormap

colormap_param = param[51]

if colormap_param == 'Red_bicolor':
    colormap = Red_bicolor
    
elif colormap_param == 'Red_bicolor_r':
    colormap = Red_bicolor_r
    
elif colormap_param == 'Red_gradient':
    colormap = Red_gradient
    
elif colormap_param == 'Red_gradient_r':
    colormap = Red_gradient_r    
    
else:
    raise ValueError('Not a valid choice. Chose a str in the following list : '  
                     + 'Red_bicolor ; Red_bicolor_r ; Red_gradient ; Red_gradient_r')

#Directory where the parameters are save

rep_result = param[52]

Test_aux = [Test1,Test2,Test3,Test4,Test5,Test6,Test7,Test8,Test9,Test10]
Test = []
for i in range(len(Test_aux)):
    if not Test_aux[i] == '':
        Test.append(Test_aux[i])

# Color_aux = [color1,color2,color3,color4,color5,color6,color7,color8,color9,color10]
# Color = []
# for i in range(len(Color_aux)):
#     if not Color_aux[i] == '':
#         Color.append(Color_aux[i])

colors2 = [(240/255,248/255,1),(0, 0, 1)] 

Blue_gradient = LinearSegmentedColormap.from_list(
        "Custom", colors2, N = len(Test)+10)

Color = [mcolors.rgb2hex(Blue_gradient(i)) for i in range(2,Blue_gradient.N,3)]

Legend_aux = [legend1,legend2,legend3,legend4,legend5,legend6,legend7,legend8,legend9,legend10]
Legend = []
for i in range(len(Legend_aux)):
    if not Legend_aux[i] == '':
        Legend.append(Legend_aux[i])

#Paths where mesh files are saved

rep_mesh = '../../mesh_files/pvm/'

def M_bnd0(E):
    return {'dirstr': ((np.arange(E.nbnd) , 0 * (np.arange(len(E.xs_b)))), (E.bndvert , 0 * np.arange(len(E.vert))))} 

#Datas postreatment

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


##Create a bicolormap/gradient colormap of Reds for plotting adhesive bands

colors = [(0.4, 0, 0),(1, 0, 0)] 

Red_bicolor = LinearSegmentedColormap.from_list(
        "Custom", colors, N=2)  

Red_bicolor_r = Red_bicolor.reversed()

Red_gradient = LinearSegmentedColormap.from_list(
        "Custom", colors, N=100)  

Red_gradient_r = Red_gradient.reversed()
    
#Initial figure plots

if band_plot == True:     

    fig2, ax2 = plt.subplots(1, 2,
                            gridspec_kw={'width_ratios': [10, 1]},
                            figsize=(20, 8),
                            num=2,clear=True)

    fig3 = plt.figure(3)
    ax3 = fig3.gca()

    fig4, ax4 = plt.subplots(1, 2,
                            gridspec_kw={'width_ratios': [10, 1]},
                            figsize=(20, 8),
                            num=4,clear=True)
    
if not band_plot :
    
    fig2 = plt.figure(2)
    ax2 = fig2.gca()
    
    fig3 = plt.figure(3)
    ax3= fig3.gca()
    
    fig4 = plt.figure(4)
    ax4 = fig4.gca()    
  
    
for i in range(len(Test)):
    nametest = Test[i]
    color = Color[i]
    legend = Legend[i]
    
    figtitle='t=%0.2f'%test_time   
    (M, dt, Tmax, n, rho , u , v , adh, d, a_0, alpha, beta, sigma, cell_bar_x, cell_bar_y,
     Test_d, Test_a0, Test_beta, Test_sigma, Test_alpha, Adh_max) = postreatment_datas_adh(data_names ,nametest,test_time,rep_result)
    
    if migration_plot == True:          
        migr.affichesol_adh(M, rho, adh , u , v ,None, cell_bar_x[n],
                            cell_bar_y[n],figtitle, Red_gradient_r , split=False)  
                        
    if trajectory == True:   
        
        if band_plot == True:    
            
            ax2[0].axis([0,Nx,0,Ny])            
            if test_detachment == True:
                ddfvm.plotdiscrete(M, d, 'utau', cmap = colormap, axes=(ax2[0], ax2[1]), fig = fig2)
            if test_creation == True:                
                ddfvm.plotdiscrete(M, a_0, 'utau', cmap = colormap, axes=(ax2[0], ax2[1]), fig = fig2)
            if test_propulsion == True:                
                ddfvm.plotdiscrete(M, alpha, 'utau', cmap = colormap, axes=(ax2[0], ax2[1]), fig = fig2)                
            if test_pol == True:                
                ddfvm.plotdiscrete(M, beta, 'utau', cmap = colormap, axes=(ax2[0], ax2[1]), fig = fig2)      
                
            ax2[0].plot(cell_bar_x[:n+2],cell_bar_y[:n+2], lw=2 , color = color,label = legend)
            ax2[0].legend()
            ax2[0].set_title('Cell mass center trajectory')         
            X = 50 * np.concatenate((np.ones(25),np.zeros(150),np.ones(25)))
            I = np.where(X==0) 
            X[I] = None
            ax2[0].plot(X,'--', color = 'black')
            
        else:
            plt.figure(fig2)    
            plt.axis([0,Nx,0,Ny])
            plt.plot(50*np.ones(1000),'--', color = 'k')
            plt.plot(cell_bar_x[:n+2], cell_bar_y[:n+2], lw=5 , color = color,label = legend )
            plt.legend(fontsize=30)
            plt.title('Cell mass center velocity')               
                   
    if velocity == True:    
        
        plt.figure(fig3)    
        tps = np.arange(0,Tmax,dt)
        vitesse = (cell_bar_x[1:] - cell_bar_x[:-1])/dt
        plt.plot(tps[:n+1],vitesse[:n+1], lw=2 , color = color,label = legend )
        plt.legend()
        plt.title('Cell mass center velocity')       
                
    if contouring == True :  
        
        if band_plot == True:
            ax4[0].axis([0,Nx,0,Ny])
            
            if test_detachment:
                ddfvm.plotdiscrete(M, d, 'utau', cmap = colormap, axes=(ax4[0], ax4[1]), fig = fig4)   
            if test_creation:                
                ddfvm.plotdiscrete(M, a_0, 'utau', cmap = colormap, axes=(ax4[0], ax4[1]), fig = fig4)                   
            if test_propulsion:                
                ddfvm.plotdiscrete(M, alpha, 'utau', cmap = colormap, axes=(ax4[0], ax4[1]), fig = fig4)   
            if test_pol:                
                ddfvm.plotdiscrete(M, beta, 'utau', cmap = colormap, axes=(ax4[0], ax4[1]), fig = fig4)        
                
            ddfvm.contourdiscrete(M, rho, [0.25], figtype = 'utau', ax = ax4[0], color=color)            
            ax4[0].plot([], color, label = legend)
            ax4[0].legend()
            ax4[0].set_title('Cell position at time ' +str(test_time))
            
        else:            
            plt.figure(fig4)
            plt.axis([0,Nx,0,Ny])                    
            ddfvm.contourdiscrete(M, rho, [0.25],linewidths = 10, figtype = 'dual', ax = ax4, color=color)
            plt.plot(50*np.ones(1000),'--', color = 'k')
            ax4.plot([], color, label = legend)
            plt.legend(fontsize = 40)
            plt.title('Cell position at time ' +str(test_time))
        
if band_plot == True:
    ax2[1].remove()
    ax4[1].remove()
    

##### This section is for the first Result tested in the postreatment.xml file  
    
if fast_display_band:    
    
    nametest = Test[0]    
    Tmax = min(migr.fileread(data_names,nametest,1.0,rep_result)[6][62])
    mesh_name = migr.fileread(data_names,nametest,1.0,rep_result)[6][63]
    Test_time = []        
    
    for i in range(1,int(Tmax)+1):
        Test_time.append(float(i))
            
    for test_time in Test_time:
        nametest = Test[0]
        test_time_affich = test_time
        figtitle = 'Cell at time t =' + str(test_time_affich)
        (M, dt, Tmax, n, rho , u , v, adh, d, a_0, alpha, beta, sigma, cell_bar_x, cell_bar_y,Test_d, Test_a0, Test_beta, Test_sigma,Test_alpha, Adh_max) = postreatment_datas_adh(data_names ,nametest,test_time,rep_result)
        
        if test_creation:
            migr.affichesol_adh(M, rho, adh , u , v , a_0 , cell_bar_x[n] , 
                   cell_bar_y[n], figtitle, Red_gradient, split=False , timelapse=1,
                   title_band = 'Level of $a_0$')
        if test_detachment:            
            migr.affichesol_adh(M, rho, adh , u , v , d, cell_bar_x[n] , 
                   cell_bar_y[n], figtitle, Red_gradient, split=False , timelapse=1,
                   title_band = 'Level of $a_1$')
            
        plt.savefig('Solution_rho_adh_time_' + str(int(test_time_affich))
            + '_' + str(mesh_name) +'_test' + str(numtest) + '.png')
        

### This section is only for the first two Results tested in the postreatment.xml file          
        
if compare_two_plots:
    
    nametest1 = Test[0]
    nametest2 = Test[1]
    Tmax = min(migr.fileread(data_names,nametest1,1.0,rep_result)[6][62],
               migr.fileread(data_names,nametest2,1.0,rep_result)[6][62])
    Test_time = []   
    
    for i in range(1,int(Tmax)+1):
        Test_time.append(float(i))
            
    for test_time in Test_time :
        
        test_time_affich = test_time
        figtitle = 'Cell at time t =' + str(test_time_affich)
        (M, dt, Tmax, n, rho1 , u1 , v1, adh1, d, a_0, alpha, beta, sigma, cell_bar_x1, 
         cell_bar_y1,Test_d, Test_a0, Test_beta, Test_sigma,Test_alpha, Test_ILmax) = postreatment_datas_adh(data_names ,nametest1,test_time,rep_result)        
        (M, dt, Tmax, n, rho2 , u2 , v2, adh2, d, a_0, alpha, beta, sigma, cell_bar_x2, 
         cell_bar_y2,Test_d, Test_a0, Test_beta, Test_sigma,Test_alpha, Test_ILmax) = postreatment_datas_adh(data_names ,nametest2,test_time,rep_result)
        
        rho = [rho1,rho2]
        u = [u1,u2] 
        v = [v1,v2]
        cell_bar_x = [cell_bar_x1[n],cell_bar_x2[n]]
        cell_bar_y = [cell_bar_y1[n],cell_bar_y2[n]]        
        
        if test_creation:    
            
            migr.affichesol_fast(M, rho , u , v , a_0 , cell_bar_x , 
                       cell_bar_y, figtitle, Red_gradient_r, split=False , compare_plot=True, timelapse=1,
                       title_band='Level of $a_0$')
            
        if test_detachment:          
            
            migr.affichesol_fast(M, rho , u , v , d , cell_bar_x , 
                       cell_bar_y, figtitle, Red_gradient_r, split=False , compare_plot=True, timelapse=1,
                       title_band='Level of $a_1$')
            
        plt.savefig('Solution_rho_adh_time_' + str(int(test_time_affich))
            +'_test' + str(numtest) + '.png')
    
