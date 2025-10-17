#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr  3 18:43:12 2023

@author: lucascurci
"""


import sys
import os
sys.path.append("../../../pynite_volumes_i2m")
from pynite_volumes_i2m.mesh import edgestruct as es
from pynite_volumes_i2m.stdvf import DDFV_mesh as ddfvm
from pynite_volumes_i2m.stdvf import DDFV_basics as ddfv
from pynite_volumes_i2m.stdvf import geometry as geo
import scipy.sparse as spsp
import scipy.sparse.linalg as spla
import numpy as np
import manage_integrin_ligand as cfg3
import library_migration as migr
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

conc = np.concatenate
gms = geo.multscalar
gmmv = geo.multmatvect

nametest = 'Test1'
test_time = 1.0

rep_filename = 'Results/' + str(nametest) + '/'

filename = rep_filename + input('Enter a data file : ')
 
param = cfg3.load_example(filename)

#Paths where mesh files are saved

rep_mesh = '../../mesh_files/pvm/'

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


out = migr.fileread(data_names ,nametest,test_time)
uf_aux = out[0]
a_on = out[1]
alpha = out[2]
beta = out[3]
sigma = out[4]
IL_max = out[5]
cell_bar_x_old = out[8]
cell_bar_y_old = out[9]
Integrin_l_max_old = out[10]
uf_rho , uf_u, uf_v, uf_integrin_l, grad_rho_x, grad_rho_y = uf_aux
n = int(out[7])
dt = out[6][65]
M = es.load(rep_mesh + out[6][67] + '.Mesh.pvm')
M.centres[:,0] *= int(out[6][71])
M.centres[:,1] *= int(out[6][72])
M.vert[:,0] *= int(out[6][71])
M.vert[:,1] *= int(out[6][72])
M = ddfvm.DDFV(M,'barycenter')


D_rho = param[2]
D_p =  param[3]
delta0 = param[5]
mu = param[6]
r = param[7]
sigma = param[8]
zeta = param[9]
tau_1 = param[10]
tau_2 = param[11]
alpha_0 =  param[12]
alpha_1 = param[13]
gamma = param[14]
beta_0 = param[15]
beta = param[16]
eps = param[17]
omega = param[18]      
 

#Adhesion parameter

#Integrin linking and unlinking parameters

a_on = param[19]
IL_max = param[21]
d_out = param[22]

#Linking/unlinking parameter
a_on_h0 = param[24]
a_on_h1 = param[25]
a_on_h2 = param[26]
a_on_v0 = param[27]
a_on_v1 = param[28]
a_on_v2 = param[29]

#Convection term in rho equation related to ahdesion
alpha_h0 = param[30]
alpha_h1 = param[31]
alpha_h2 = param[32]
alpha_v0 = param[33]
alpha_v1 = param[34]
alpha_v2 = param[35]

#Adhesion polymersation term 
beta_h0 = param[36]
beta_h1 = param[37]
beta_h2 = param[38]
beta_v0 = param[39]
beta_v1 = param[40]
beta_v2 = param[41]

#Contractility term
sigma_h0 = param[42]
sigma_h1 = param[43]
sigma_h2 = param[44]
sigma_v0 = param[45]
sigma_v1 = param[46]
sigma_v2 = param[47]

#Integrin ligand term
ILmax_h0 = param[48]
ILmax_h1 = param[49]
ILmax_h2 = param[50]
ILmax_v0 = param[51]
ILmax_v1 = param[52]
ILmax_v2 = param[53]

#Choice of parameter to be tested

Test_a_on = param[54]
Test_alpha = param[55]
Test_beta = param[56]
Test_sigma = param[57]
Test_ILmax = param[58]

#Choice of adhesive bands : horizontal or verical

h_band = param[59]
v_band = param[60]
square_band = param[61]
gradient_band = param[62]
test_angle = True

#Choice of coupling with integrin dynamics

couplage_propulsion = param[63]
couplage_polymerisation = param[64]
    
if Test_a_on:
    
    def a_on(x):
        
        if h_band:
            return   a_on_h0 * (x[:,1] > 50)  + a_on_h1 * (x[:,1] <= 50)        
                
        if square_band:
            return (a_on_h0 * (x[:,1] >= 50) + a_on_h0 * (x[:,1] < 50) * (x[:,0] < 50)
                    + a_on_h1 * (x[:,1] < 50) * (x[:,0] >= 50))
                
        if v_band:
            return  (a_on_v0 * (x[:,0] < 45)  + a_on_v1 * (45 <= x[:,0]) * (x[:,0] <= 95) 
                    + a_on_v0  * (95 <= x[:,0]) * (x[:,0] <= 145) 
                    + a_on_v1 * (145 <= x[:,0]) * (x[:,0] <= 195))        
        if gradient_band:
            return (a_on_h0 + (1/50) * (x[:,1] - 25) * (a_on_h1-a_on_h0) * (x[:,1] > 25) * (x[:,1] < 75)  
                    + (a_on_h1-a_on_h0) * (x[:,1] >= 75))
else:
    a_on = param[19]
    
    
if Test_alpha:
    
    def alpha(x):
    
        if h_band:
            return  alpha_h0 * (x[:,1] > 50)  + alpha_h1 * (x[:,1] <= 50)    
        
        if square_band:
            return (alpha_h0 * (x[:,1] >= 50) + alpha_h0 * (x[:,1] < 50) * (x[:,0] < 50)
                    +alpha_h1 * (x[:,1] < 50) * (x[:,0] >= 50))
        
        if v_band:
            return  (alpha_v0 * (x[:,0] < 45)  + alpha_v1 * (45 <= x[:,0]) * (x[:,0] <= 95) 
                    + alpha_v0  * (95 <= x[:,0]) * (x[:,0] <= 145) 
                    + alpha_v1 * (145 <= x[:,0]) * (x[:,0] <= 195))        
        if gradient_band:
            return (alpha_h0 + (1/50) * (x[:,1] - 25) * (alpha_h1-alpha_h0) * (x[:,1] > 25) * (x[:,1] < 75)  
                    + (alpha_h1-alpha_h0) * (x[:,1] >= 75))
else:
   alpha = param[13]   
   
    
if Test_beta:
    
    def beta(x):
        
        if h_band:
            return   beta_h0 * (x[:,1] > 50)  + beta_h1 * (x[:,1] <= 50)        
                
        if square_band:
            return (beta_h0 * (x[:,1] >= 50) + beta_h0 * (x[:,1] < 50) * (x[:,0] < 50)
                    +beta_h1 * (x[:,1] < 50) * (x[:,0] >= 50))
                
        if v_band:
            return  (beta_v0 * (x[:,0] < 45)  + beta_v1 * (45 <= x[:,0]) * (x[:,0] <= 95) 
                    + beta_v0  * (95 <= x[:,0]) * (x[:,0] <= 145) 
                    + beta_v1 * (145 <= x[:,0]) * (x[:,0] <= 195))        
        if gradient_band:
            return (beta_h0 + (1/50) * (x[:,1] - 25) * (beta_h1-beta_h0) * (x[:,1] > 25) * (x[:,1] < 75)  
                    + (beta_h1-beta_h0) * (x[:,1] >= 75))
else:
    beta = param[16]
        

    
if Test_sigma:
    
    def sigma(x):
        
        if h_band:
            return   sigma_h0 * (x[:,1] > 50)  + sigma_h1 * (x[:,1] <= 50)        
                
        if square_band:
            return (sigma_h0 * (x[:,1] >= 50) + sigma_h0 * (x[:,1] < 50) * (x[:,0] < 50)
                    + sigma_h1 * (x[:,1] < 50) * (x[:,0] >= 50))
                
        if v_band:
            return  (sigma_v0 * (x[:,0] < 45)  + sigma_v1 * (45 <= x[:,0]) * (x[:,0] <= 95) 
                    + sigma_v0  * (95 <= x[:,0]) * (x[:,0] <= 145) 
                    + sigma_v1 * (145 <= x[:,0]) * (x[:,0] <= 195))
        
        if gradient_band:
            return (sigma_h0 + (1/50) * (x[:,1] - 25) * (sigma_h1-sigma_h0) * (x[:,1] > 25) * (x[:,1] < 75)  
                    + (sigma_h1-sigma_h0) * (x[:,1] >= 75))

else:
    sigma = param[8]        
    
if Test_ILmax:
    
    def IL_max(x):
        
        if h_band:
            return   ILmax_h0 * (x[:,1] > 50)  + ILmax_h1 * (x[:,1] <= 50)        
                
        if square_band:
            return (ILmax_h0 * (x[:,1] >= 50) + ILmax_h0 * (x[:,1] < 50) * (x[:,0] < 50)
                    + ILmax_h1 * (x[:,1] < 50) * (x[:,0] >= 50))
                
        if v_band:
            return  (ILmax_v0 * (x[:,0] > 75)  + ILmax_v1 * (x[:,0] <= 75))

        if gradient_band:
            return (ILmax_h0 + (1/20) * (x[:,1] - 40) * (ILmax_h1-ILmax_h0) * (x[:,1] > 40) * (x[:,1] < 60)  
                    + (ILmax_h1-ILmax_h0) * (x[:,1] >= 60))
        

else:
    IL_max = param[21]        
    
    
#Time discretisation     

dt = param[65]
Tmax = param[66]
    
tps = np.arange(0,Tmax + dt/2, dt)
Nt = len(tps)  

#Paths where mesh/figures/tex files are saved

rep_mesh = '../../mesh_files/pvm/'

rep_results = 'Tex/'

# Choice of a mesh or a set of refined meshes 
mesh_name = param[67]
latex_mesh_name = param[68]

#Create a new directory to save test files
directory = str(nametest) 
parent_dir = "Results/"
path = os.path.join(parent_dir, directory)


rep_figure = path  + '/'    
     
q_coeff = 1.0

def q(x):
    return q_coeff * np.ones(x.shape[0], dtype='float')
    
#Rescaling of the display box    
    
scale_x = param[71]
scale_y = param[72]    

#Cell initial center 

cell_cen_x = param[73]
cell_cen_y = param[74]
eps1 = param[75]

#Saving times

t0 = param[76]        
t1 = param[77]
t2 = param[78]
t3 = param[79]
t_display = param[80]

#Choose of a colormap
colormap_param = param[85]

colors = [(0.4, 0, 0),(1, 0, 0)] 

Red_bicolor = LinearSegmentedColormap.from_list(
        "Custom", colors, N=2)  

Red_bicolor_r = Red_bicolor.reversed()

Red_gradient = LinearSegmentedColormap.from_list(
        "Custom", colors, N=100)  

Red_gradient_r = Red_gradient.reversed()

if colormap_param == 'Red_bicolor':
    cmap = Red_bicolor
    
elif colormap_param == 'Red_bicolor_r':
    cmap = Red_bicolor_r
    
elif colormap_param == 'Red_gradient':
    cmap = Red_gradient
    
elif colormap_param == 'Red_gradient_r':
    cmap = Red_gradient_r    
    
else:
    raise ValueError('Not a valid choice. Chose a str in the following list : '  
                     + 'Red_bicolor ; Red_bicolor_r ; Red_gradient ; Red_gradient_r')


#Choice of the set of exact solutions 

numtest = param[86]

##Generating a mp4 file if true

Video_file = True

# Identity function

def id(u):
    return u

#Allen Cahn function

if couplage_propulsion:
            
    def f_AC(u,delta,alpha):
        rho_n = u[0]
        u_n  = u[1]
        v_n = u[2]
        p_n = np.array([u_n,v_n]).T 
        IL_n = u[3]
        grad_rho_n = u[4:].T
        return rho_n - dt*rho_n*(1 - rho_n) * (delta - rho_n) * zeta  - dt * (alpha_0 + alpha * IL_n)  * gms(p_n , grad_rho_n)
    
else:
    
    def f_AC(u,delta,alpha):
        rho_n = u[0]
        u_n  = u[1]
        v_n = u[2]
        p_n = np.array([u_n,v_n]).T 
        grad_rho_n = u[4:].T
        return rho_n - dt*rho_n*(1 - rho_n) * (delta - rho_n) * zeta  - dt * alpha  * gms(p_n , grad_rho_n)


#Actin function (first coordinate)

if couplage_polymerisation:
    
    def f_act_u(u,beta):
        rho_n = u[0]
        u_n = u[1]
        v_n = u[2]
        p_n = np.array([u_n,v_n]).T
        IL_n = u[3] 
        grad_rho_n = u[4:].T

        return u_n + ((dt*(- tau_1 * u_n - tau_2 * ((1 - rho_n)**2) * u_n)) * omega
                - dt * ((beta_0 + beta * IL_n) * grad_rho_n[:,0]) / (np.sqrt(1 + eps * (gms(grad_rho_n, grad_rho_n))))
                - dt * gamma * gms(p_n, grad_rho_n) * u_n)

    #Actin function (second coordinate)
        
    def f_act_v(u,beta):
        rho_n = u[0]
        u_n = u[1]
        v_n = u[2]
        p_n = np.array([u_n,v_n]).T
        IL_n = u[3] 
        grad_rho_n = u[4:].T  
        return v_n + ((dt*(- tau_1 * v_n - tau_2 * ((1 - rho_n)**2) * v_n)) * omega
                - dt * ((beta_0 + beta * IL_n)* grad_rho_n[:,1]) / (np.sqrt(1 + eps * (gms(grad_rho_n, grad_rho_n))))
                - dt * gamma * gms(p_n , grad_rho_n) * v_n)
    
      
else:
    
    def f_act_u(u,beta):
        rho_n = u[0]
        u_n = u[1]
        v_n = u[2]
        p_n = np.array([u_n,v_n]).T
        grad_rho_n = u[4:].T
    
        return u_n + ((dt*(- tau_1 * u_n - tau_2 * ((1 - rho_n)**2) * u_n)) * omega
                - dt * (beta * grad_rho_n[:,0]) / (np.sqrt(1 + eps * (gms(grad_rho_n, grad_rho_n))))
                - dt * gamma * gms(p_n, grad_rho_n) * u_n)
    
    #Actin function (second coordinate)
        
    def f_act_v(u,beta):
        rho_n = u[0]
        u_n = u[1]
        v_n = u[2]
        p_n = np.array([u_n,v_n]).T
        grad_rho_n = u[4:].T  
        return v_n + ((dt*(- tau_1 * v_n - tau_2 * ((1 - rho_n)**2) * v_n)) * omega
                - dt * (beta * grad_rho_n[:,1]) / (np.sqrt(1 + eps * (gms(grad_rho_n, grad_rho_n))))
                - dt * gamma * gms(p_n , grad_rho_n) * v_n)

#Adhesion function
                   
def f_integrin_l(u,a_on,IL_max):   
    rho_n = u[0]     
    u_n = u[1]
    v_n = u[2]
    IL_n = u[3]     
    return IL_n + (dt * a_on * ((u_n**2) + (v_n**2)) * rho_n  * (1 - (IL_n/IL_max))
                   -dt * d_out * ((1 - rho_n)**2) * IL_n) 


    
def M_bnd0(E):
   return {'dirstr': ((np.arange(E.nbnd) , 0 * (np.arange(len(E.xs_b)))), (E.bndvert , 0 * np.arange(len(E.vert))))} 

# Numbering the unknowns
    
    
D_bnd_rho = ddfv.DDFVnumbering(M,M_bnd0(M))
D_bnd_u = ddfv.DDFVnumbering(M,M_bnd0(M))
D_bnd_v = ddfv.DDFVnumbering(M,M_bnd0(M))
D_bnd_integrin_l = ddfv.DDFVnumbering(M,M_bnd0(M))
        
#Initial filtering on dual meshes

phiC_rho, phiV_rho, phiC_bnd_rho, phiV_bnd_rho = D_bnd_rho
indvert_rho = np.where(D_bnd_rho[1]>-1)[0]
Nunk_rho = M.nvol + len(indvert_rho)

phiC_u, phiV_u, phiC_bnd_u, phiV_bnd_u = D_bnd_u
indvert_u = np.where(D_bnd_u[1]>-1)[0]
Nunk_u = M.nvol + len(indvert_u)

phiC_v, phiV_v, phiC_bnd_v, phiV_bnd_v = D_bnd_v
indvert_v = np.where(D_bnd_v[1]>-1)[0]
Nunk_v = M.nvol + len(indvert_v)
    
        
phiC_integrin_l, phiV_integrin_l, phiC_bnd_integrin_l, phiV_bnd_integrin_l = D_bnd_integrin_l
indvert_integrin_l = np.where(D_bnd_integrin_l[1]>-1)[0]
Nunk_integrin_l = M.nvol + len(indvert_integrin_l)


#Assembling matrices of diffusion for rho, u, v and A 
    
row_rho,col_rho,val_rho = ddfv.DDFVlaplace_mat(M, M_bnd0(M),D_bnd_rho)
row_u,col_u,val_u = ddfv.DDFVlaplace_mat(M, M_bnd0(M),D_bnd_u)
row_v,col_v,val_v = ddfv.DDFVlaplace_mat(M, M_bnd0(M),D_bnd_v)
    
row1_rho, col1_rho, val1_rho = ddfv.DDFVvolume(M , D_bnd_rho , q)
row1_u, col1_u, val1_u = ddfv.DDFVvolume(M , D_bnd_u , q)
row1_v, col1_v, val1_v = ddfv.DDFVvolume(M , D_bnd_v , q)
    
row_rho = np.concatenate((row_rho,row1_rho))
col_rho = np.concatenate((col_rho,col1_rho))

val_rho = np.concatenate((dt*D_rho*val_rho,val1_rho))
A_rho = spsp.csr_matrix((val_rho, (row_rho, col_rho)),shape=(Nunk_rho,Nunk_rho))

row_u = np.concatenate((row_u,row1_u))
col_u = np.concatenate((col_u,col1_u))

val_u = np.concatenate((dt*D_p*val_u,val1_u))
A_u = spsp.csr_matrix((val_u, (row_u, col_u)),shape=(Nunk_u,Nunk_u))

row_v = np.concatenate((row_v,row1_v))
col_v = np.concatenate((col_v,col1_v))

val_v = np.concatenate((dt*D_p*val_v,val1_v))
A_v = spsp.csr_matrix((val_v, (row_v, col_v)),shape=(Nunk_v,Nunk_v))

# Initialisation

u_rho = ddfv.reconstructsol(M,uf_rho,M_bnd0(M),D_bnd_rho)
u_u = ddfv.reconstructsol(M,uf_u,M_bnd0(M),D_bnd_u)
u_v = ddfv.reconstructsol(M,uf_v,M_bnd0(M),D_bnd_v)
u_integrin_l = ddfv.reconstructsol(M,uf_integrin_l,M_bnd0(M),D_bnd_integrin_l)
    
grad_rho = np.array([grad_rho_x, grad_rho_y]).T

u_aux = np.array([u_rho, u_u, u_v, u_integrin_l])
uf_aux = np.array([uf_rho, uf_u, uf_v, uf_integrin_l, grad_rho[:,0],grad_rho[:,1]])

#Initial center of mass

cell_bar_x = np.zeros(Nt)
cell_bar_y = np.copy(cell_bar_x)
Integrin_max = np.copy(cell_bar_x)
Integrin_l_max = np.copy(cell_bar_x)

cell_bar_x[:len(cell_bar_x_old)] = cell_bar_x_old
cell_bar_y[:len(cell_bar_y_old)] = cell_bar_y_old
Integrin_l_max[:len(Integrin_l_max_old)] = Integrin_l_max_old

#Filtering unknowns     


if Test_a_on:
    a_on = M.discretize(a_on)
    a_onf = np.zeros(Nunk_rho)
    a_onf[phiC_rho] = a_on[phiC_rho]
    a_onf[phiV_rho[indvert_rho]] = a_on[M.nvol + indvert_rho]
    
if Test_alpha:
    alpha = M.discretize(alpha)
    alphaf = np.zeros(Nunk_rho)
    alphaf[phiC_rho] = alpha[phiC_rho]
    alphaf[phiV_rho[indvert_rho]] = alpha[M.nvol + indvert_rho]

if Test_beta:
    beta = M.discretize(beta)
    betaf = np.zeros(Nunk_rho)
    betaf[phiC_rho] = beta[phiC_rho]
    betaf[phiV_rho[indvert_rho]] = beta[M.nvol + indvert_rho]
        
if Test_sigma:
    sigma = M.discretize(sigma)
    sigmaf = np.zeros(Nunk_rho)
    sigmaf[phiC_rho] = sigma[phiC_rho]
    sigmaf[phiV_rho[indvert_rho]] = sigma[M.nvol + indvert_rho]  
    
if Test_ILmax:
    IL_max = M.discretize(IL_max)
    IL_maxf = np.zeros(Nunk_rho)
    IL_maxf[phiC_rho] = IL_max[phiC_rho]
    IL_maxf[phiV_rho[indvert_rho]] = IL_max[M.nvol + indvert_rho]          

#Ploting numerical solution at time t = 0 if a single mesh is tested

figtitle='t=%0.2f'%tps[n+1]
if Test_a_on and not(Test_ILmax) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
    migr.affichesol_integrin_ligand_logistique(M,u_rho, u_integrin_l , u_u , u_v ,a_on,  cell_bar_x[n],
                        cell_bar_y[n],figtitle, cmap, split=False, title_band='Level of $a_{on}$')            
    
if Test_ILmax and not(Test_a_on) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):            
    migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , IL_max, cell_bar_x[n],
                        cell_bar_y[n],figtitle, cmap, split=False, title_band='Level of ligand')       
            
if Test_alpha and not(Test_ILmax) and not(Test_a_on) and not(Test_beta) and not(Test_sigma):          
    migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , alpha, cell_bar_x[n],
                        cell_bar_y[n],figtitle, cmap , split=False, title_band='Level of alpha')                
    
if Test_beta and not(Test_ILmax) and not(Test_a_on)  and not(Test_alpha) and not(Test_sigma):            
    migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , beta, cell_bar_x[n],
                        cell_bar_y[n],figtitle, cmap , split=False, title_band='Level of beta')                 

if Test_sigma and not(Test_ILmax) and not(Test_a_on) and not(Test_alpha) and not(Test_beta):            
    migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , sigma, cell_bar_x[n],
                        cell_bar_y[n],figtitle, cmap , split=False, title_band='Level of sigma')          
    
if not(Test_ILmax) and not(Test_a_on) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
    migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , None , cell_bar_x[n],
                        cell_bar_y[n],figtitle, cmap , split=False)   

           
plt.savefig(rep_figure +'Solution_rho_adh_time_' + str(5 + int(test_time))  + '_' + str(mesh_name) +'_test' + str(numtest) + '.png')
    
kprime = 1
    
#Exact solution at initial time t = 0

for nprime in range(n+1,Nt-1):
        
        #Assembling RHS for rho

        if Test_alpha and not(Test_sigma):
                
            delta = (delta0 + mu * 0.5 * np.sum(M.volp * u_rho[: M.nvol]) 
                    + mu * 0.5 * np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]) 
                    - mu * np.pi*(r**2) - sigma * (uf_u**2 + uf_v**2))
            
            rrhs_rho, drhs_rho = ddfv.DDFVvolume_term_parameter(M, f_AC, uf_aux, D_bnd_rho, delta,alphaf)

        if Test_sigma and not(Test_alpha):      
            
            delta = (delta0 + mu * 0.5 * np.sum(M.volp * u_rho[: M.nvol]) 
                    + mu * 0.5 * np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]) 
                    - mu * np.pi*(r**2) - sigmaf * (uf_u**2 + uf_v**2))
            
            rrhs_rho, drhs_rho = ddfv.DDFVvolume_term_parameter(M, f_AC, uf_aux, D_bnd_rho, delta,alpha)
            
        if not(Test_sigma) and not(Test_alpha):
            
            delta = (delta0 + mu * 0.5 * np.sum(M.volp * u_rho[: M.nvol]) 
                    + mu * 0.5 * np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]) 
                    - mu * np.pi*(r**2) - sigma * (uf_u**2 + uf_v**2))                
            
            rrhs_rho, drhs_rho = ddfv.DDFVvolume_term_parameter(M, f_AC, uf_aux, D_bnd_rho, delta,alpha)
            
            
        if Test_sigma and Test_alpha:
            
            delta = (delta0 + mu * 0.5 * np.sum(M.volp * u_rho[: M.nvol]) 
                    + mu * 0.5 * np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]) 
                    - mu * np.pi*(r**2) - sigma * (uf_u**2 + uf_v**2))                
            
            rrhs_rho, drhs_rho = ddfv.DDFVvolume_term_parameter(M, f_AC, uf_aux, D_bnd_rho, delta,alphaf)   
            
        b_rho = spsp.csc_matrix((drhs_rho, (rrhs_rho, np.zeros(rrhs_rho.shape, dtype='int'))),
                            shape=(Nunk_rho, 1))        
        
        #Assembling RHS for u
            
        if Test_beta:
            rrhs_u, drhs_u = ddfv.DDFVvolume_term_parameter(M, f_act_u, uf_aux, D_bnd_u,betaf)
              
        if not(Test_beta):                
            rrhs_u, drhs_u = ddfv.DDFVvolume_term_parameter(M, f_act_u, uf_aux, D_bnd_u,beta)
            
        b_u = spsp.csc_matrix((drhs_u, (rrhs_u, np.zeros(rrhs_u.shape, dtype='int'))),
                            shape=(Nunk_u, 1))
        
        #Assembling RHS for v
                               
        if Test_beta:
            rrhs_v, drhs_v = ddfv.DDFVvolume_term_parameter(M, f_act_v, uf_aux, D_bnd_v,betaf)
              
        if not(Test_beta):                
            rrhs_v, drhs_v = ddfv.DDFVvolume_term_parameter(M, f_act_v, uf_aux, D_bnd_v,beta)     
                            
        b_v = spsp.csc_matrix((drhs_v, (rrhs_v, np.zeros(rrhs_v.shape, dtype='int'))),
                            shape=(Nunk_v, 1))
        
         
        #Assembling RHS for IL
        
        if Test_ILmax and not(Test_a_on):
            b_integrin_l = f_integrin_l(uf_aux,a_on,IL_maxf)  
            
        if Test_a_on and not(Test_ILmax):
            b_integrin_l = f_integrin_l(uf_aux,a_onf,IL_max)  
            
        if not(Test_ILmax) and not(Test_a_on):  
            b_integrin_l = f_integrin_l(uf_aux,a_on,IL_max)                
            
        if Test_ILmax and Test_a_on:
            b_integrin_l = f_integrin_l(uf_aux,a_onf,IL_maxf)  
                
        #System resolution
        uf_rho = spla.spsolve(A_rho, b_rho)
        uf_u = spla.spsolve(A_u, b_u)
        uf_v = spla.spsolve(A_v, b_v)
        uf_integrin_l = b_integrin_l  
        
        #Correction stabilité
        
        # I_0 = np.where(uf_rho < 0)
        # uf_rho[I_0] = 0
        # I_1 = np.where(uf_rho > 1)
        # uf_rho[I_1] = 1
        
        #Extension of the solution to all vertices

        u_rho = ddfv.reconstructsol(M,uf_rho,M_bnd0(M),D_bnd_rho)
        u_u = ddfv.reconstructsol(M,uf_u,M_bnd0(M),D_bnd_u)
        u_v = ddfv.reconstructsol(M,uf_v,M_bnd0(M),D_bnd_v)            
        u_integrin_l = ddfv.reconstructsol(M,uf_integrin_l,M_bnd0(M),D_bnd_integrin_l)  
            
        #Auxiliary vectors for the next iteration
        
        grad_rho = M.grad_tau(u_rho,D_bnd_rho)
        uf_aux = np.array([uf_rho, uf_u, uf_v, uf_integrin_l, grad_rho[:,0],grad_rho[:,1]])
        

        #Cell mass center
        
        cell_bar_x[nprime+1] = (0.5 * np.sum(M.volp * M.centres[:,0] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol])
                    + 0.5 * np.sum(M.vold * M.vert[:,0] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))

        
        cell_bar_y[nprime+1] = (0.5 * np.sum(M.volp * M.centres[:,1] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol]) 
                    + 0.5 * np.sum(M.vold * M.vert[:,1] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))  
        
        Integrin_l_max[nprime+1] = max(u_integrin_l)                        
                    
        #Plot the numerical solution at every time step if a single mesh is tested          
        if (nprime+1) % t_display == 0 :            
            
                figtitle='t=%0.3f'%tps[nprime+1]   
                if Test_a_on and not(Test_ILmax) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
                    migr.affichesol_integrin_ligand_logistique(M,u_rho, u_integrin_l , u_u , u_v , a_on, cell_bar_x[nprime+1] , 
                                    cell_bar_y[nprime+1], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of $a_{on}$')
                    
                if Test_ILmax and not(Test_a_on) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):                   
                    migr.affichesol_integrin_ligand_logistique(M,u_rho, u_integrin_l , u_u , u_v , IL_max , cell_bar_x[nprime+1] , 
                                    cell_bar_y[nprime+1], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of ligand')
                    
                if Test_alpha and not(Test_a_on) and not(Test_beta) and not(Test_sigma) and not(Test_ILmax):  
                    migr.affichesol_integrin_ligand_logistique(M,u_rho, u_integrin_l , u_u , u_v , alpha, cell_bar_x[nprime+1] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of alpha')    

                    
                if Test_beta and not(Test_ILmax) and not(Test_a_on) and not(Test_alpha) and not(Test_sigma):  
                    migr.affichesol_integrin_ligand_logistique(M, u_rho , u_integrin_l , u_u , u_v , beta, cell_bar_x[nprime+1] , 
                                    cell_bar_y[nprime+1], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of beta')    
                    
                if Test_sigma and not(Test_ILmax) and not(Test_a_on) and not(Test_alpha) and not(Test_beta):  
                    migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , sigma, cell_bar_x[nprime+1] , 
                                    cell_bar_y[nprime+1], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of sigma')    
                
                if not(Test_ILmax) and not(Test_a_on) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
                    migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , None, cell_bar_x[nprime+1],
                                        cell_bar_y[nprime+1],figtitle, cmap, split=False, timelapse=1)                                            
                                   
        if (nprime+1) % t_display == 0:
            plt.savefig(rep_figure +'Solution_rho_adh_time_' + str(5 + int(test_time) +int(kprime)) 
                + '_' + str(mesh_name) +'_test' + str(numtest) + '.png')
            
            kprime += 1
            
        #Creating a list of datas to save at given times
            
        data_files= []
        data_names = []
        
        data_files.append(uf_aux)
        data_files.append(a_on)
        data_files.append(alpha)            
        data_files.append(beta)            
        data_files.append(sigma)        
        data_files.append(IL_max)
        data_files.append(param)
        data_files.append(nprime)
        data_files.append(cell_bar_x)
        data_files.append(cell_bar_y)
        data_files.append(Integrin_l_max)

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
            
        if (nprime+1) % t_display == 0:
            migr.filesave(data_files, data_names, numtest, (nprime+1)*dt) 
            
if Video_file:
    migr.animation_result_init(Nt,t_display,numtest,mesh_name)  
            


