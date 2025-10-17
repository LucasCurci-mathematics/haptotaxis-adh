#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 16 10:27:23 2023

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
import manage as cfg
import library_migration as migr
import matplotlib.pyplot as plt

conc = np.concatenate
gms = geo.multscalar
gmmv = geo.multmatvect

nametest = 'Test1'
test_time = 1.0

rep_filename = 'Results/' + str(nametest) + '/'

filename = rep_filename + input('Enter a data file : ')
 
param = cfg.load_example(filename)

#Paths where mesh files are saved

rep_mesh = '../../mesh_files/pvm/'

data_names = []

data_names.append("uf_aux")
data_names.append("alpha")   
data_names.append("beta")                       
data_names.append("sigma")                                          
data_names.append("param")
data_names.append("n")
data_names.append("cell_bar_x")
data_names.append("cell_bar_y")

out = migr.fileread(data_names ,nametest,test_time)
uf_aux = out[0]
alpha = out[1]
beta = out[2]
sigma = out[3]
cell_bar_x_old = out[6]
cell_bar_y_old = out[7]
uf_rho , uf_u, uf_v, grad_rho_x, grad_rho_y = uf_aux
n = int(out[5])
dt = out[4][42]
M = es.load(rep_mesh + out[4][44] + '.Mesh.pvm')
M.centres[:,0] *= int(out[4][48])
M.centres[:,1] *= int(out[4][49])
M.vert[:,0] *= int(out[4][48])
M.vert[:,1] *= int(out[4][49])
M = ddfvm.DDFV(M,'barycenter')

D_rho = param[2]
D_p =  param[3]
D_adh = param[4]
delta0 = param[5]
mu = param[6]
r = param[7]
sigma = param[8]
zeta = param[9]
tau_1 = param[10]
tau_2 = param[11]
alpha_0 = param[12]
gamma = param[13]
beta = param[14]
eps = param[15]
omega = param[16]      

#Convection term spacialized
alpha_h0 = param[17]
alpha_h1 = param[18]
alpha_h2 = param[19]
alpha_v0 = param[20]
alpha_v1 = param[21]
alpha_v2 = param[22]


#Adhesion polymersation term 
beta_h0 = param[23]
beta_h1 = param[24]
beta_h2 = param[25]
beta_v0 = param[26]
beta_v1 = param[27]
beta_v2 = param[28]

#Contractility term
sigma_h0 = param[29]
sigma_h1 = param[30]
sigma_h2 = param[31]
sigma_v0 = param[32]
sigma_v1 = param[33]
sigma_v2 = param[34]

#Choice of parameter to be tested

Test_alpha = param[35]
Test_beta = param[36]
Test_sigma = param[37]

#Choice of adhesive bands : horizontal or verical

h_band = param[38]
v_band = param[39]
square_band = param[40]
gradient_band = param[41]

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
   alpha = param[12]   
   
    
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
    beta = param[14]
        

    
if Test_sigma:
    
    def sigma(x):
        
        if h_band:
            return   sigma_h0 * (x[:,1] > 50)  + sigma_h1 * (x[:,1] <= 50)        
                
        if square_band:
            return (sigma_h0 * (x[:,1] >= 50) + sigma_h0 * (x[:,1] < 50) * (x[:,0] < 50)
                    +beta_h1 * (x[:,1] < 50) * (x[:,0] >= 50))
                
        if v_band:
            return  (sigma_v0 * (x[:,0] < 45)  + sigma_v1 * (45 <= x[:,0]) * (x[:,0] <= 95) 
                    + sigma_v0  * (95 <= x[:,0]) * (x[:,0] <= 145) 
                    + sigma_v1 * (145 <= x[:,0]) * (x[:,0] <= 195))        
        if gradient_band:
            return (sigma_h0 + (1/50) * (x[:,1] - 25) * (sigma_h1-sigma_h0) * (x[:,1] > 25) * (x[:,1] < 75)  
                    + (sigma_h1-sigma_h0) * (x[:,1] >= 75))

else:
    sigma = param[8]        


#Time discretisation     

dt = param[42]
Tmax = param[43]
    
tps = np.arange(0,Tmax + dt/2, dt)
Nt = len(tps)  

#Paths where mesh/figures/tex files are saved

rep_mesh = '../../mesh_files/pvm/'

rep_results = 'Tex/'

# Choice of a mesh or a set of refined meshes 

mesh_name = param[44]
latex_mesh_name = param[45]

#Create a new directory to save test files
directory = str(nametest) 
parent_dir = "Results/"
path = os.path.join(parent_dir, directory)


rep_figure = path  + '/'    
     
q_coeff = 1.0

def q(x):
    return q_coeff * np.ones(x.shape[0], dtype='float')
    
#Rescaling of the display box    
    
scale_x = param[48]
scale_y = param[49]    

#Cell initial center 

cell_cen_x = param[50]
cell_cen_y = param[51]
eps1 = param[52]

#Saving times

t0 = param[53]        
t1 = param[54]
t2 = param[55]
t3 = param[56]
t_display = param[57]

#Choice of the set of exact solutions 

numtest = param[60]

##Generating a mp4 file if true

Video_file = True

# Identity function

def id(u):
    return u

#Allen Cahn function
        
def f_AC(u,delta,alpha_0):
    rho_n = u[0]
    u_n  = u[1]
    v_n = u[2]
    p_n = np.array([u_n,v_n]).T 
    grad_rho_n = u[3:].T
    return rho_n - dt * rho_n*(1 - rho_n) * (delta - rho_n) * zeta  - dt * (alpha * gms(p_n , grad_rho_n))

#Actin function (first coordinate)
    
def f_act_u(u,beta):
    rho_n = u[0]
    u_n = u[1]
    v_n = u[2]
    p_n = np.array([u_n,v_n]).T
    grad_rho_n = u[3:].T

    return u_n + ((dt*(- tau_1 * u_n - tau_2 * ((1 - rho_n)**2) * u_n)) * omega
            - dt * (beta * grad_rho_n[:,0]) / (np.sqrt(1 + eps * (gms(grad_rho_n, grad_rho_n))))
            - dt * gamma * gms(p_n, grad_rho_n) * u_n)

#Actin function (second coordinate)
    
def f_act_v(u,beta):
    rho_n = u[0]
    u_n = u[1]
    v_n = u[2]
    p_n = np.array([u_n,v_n]).T
    grad_rho_n = u[3:].T  
    return v_n + ((dt*(- tau_1 * v_n - tau_2 * ((1 - rho_n)**2) * v_n)) * omega
            - dt * (beta * grad_rho_n[:,1]) / (np.sqrt(1 + eps * (gms(grad_rho_n, grad_rho_n))))
            - dt * gamma * gms(p_n , grad_rho_n) * v_n)


    
def M_bnd0(E):
   return {'dirstr': ((np.arange(E.nbnd) , 0 * (np.arange(len(E.xs_b)))), (E.bndvert , 0 * np.arange(len(E.vert))))} 

# Numbering the unknowns
    
    
D_bnd_rho = ddfv.DDFVnumbering(M,M_bnd0(M))
D_bnd_u = ddfv.DDFVnumbering(M,M_bnd0(M))
D_bnd_v = ddfv.DDFVnumbering(M,M_bnd0(M))
        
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
    
#Filtering unknowns     

grad_rho = np.array([grad_rho_x, grad_rho_y]).T

u_aux = np.array([u_rho, u_u, u_v])
uf_aux = np.array([uf_rho, uf_u, uf_v, grad_rho[:,0],grad_rho[:,1]])


cell_bar_x = np.zeros(Nt)
cell_bar_y = np.copy(cell_bar_x)

cell_bar_x[:len(cell_bar_x_old)] = cell_bar_x_old
cell_bar_y[:len(cell_bar_y_old)] = cell_bar_y_old

#Initial center of mass
    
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

#Ploting numerical solution at time t = 0 if a single mesh is tested

figtitle='t=%0.2f'%(tps[n+1])

if Test_alpha and not(Test_beta) and not(Test_sigma):          
    migr.affichesol(M, u_rho, u_u , u_v, cell_bar_x[n], cell_bar_y[n],figtitle , split=False)                
    
if Test_beta and not(Test_alpha) and not(Test_sigma):            
    migr.affichesol(M, u_rho, u_u , u_v , cell_bar_x[n], cell_bar_y[n],figtitle , split=False)                 

if Test_sigma and not(Test_alpha) and not(Test_beta):            
    migr.affichesol(M, u_rho, u_u , u_v, cell_bar_x[n], cell_bar_y[n],figtitle , split=False)             
            
if not(Test_alpha) and not(Test_beta) and not(Test_sigma):
    migr.affichesol(M, u_rho, u_u , u_v , cell_bar_x[n], cell_bar_y[n],figtitle , split=False)    
           
plt.savefig(rep_figure +'Solution_rho_adh_time_' + str(int(test_time)) + '_' + str(mesh_name) +'_test' + str(numtest) + '.png')
    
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
        
        
        #System resolution
        uf_rho = spla.spsolve(A_rho, b_rho)
        uf_u = spla.spsolve(A_u, b_u)
        uf_v = spla.spsolve(A_v, b_v)
        
        #Correction stabilité
        
        # I_0 = np.where(uf_rho < 0)
        # uf_rho[I_0] = 0
        # I_1 = np.where(uf_rho > 1)
        # uf_rho[I_1] = 1
        
        #Extension of the solution to all vertices

        u_rho = ddfv.reconstructsol(M,uf_rho,M_bnd0(M),D_bnd_rho)
        u_u = ddfv.reconstructsol(M,uf_u,M_bnd0(M),D_bnd_u)
        u_v = ddfv.reconstructsol(M,uf_v,M_bnd0(M),D_bnd_v) 
            
        #Auxiliary vectors for the next iteration
        
        grad_rho = M.grad_tau(u_rho,D_bnd_rho)
        uf_aux = np.array([uf_rho, uf_u, uf_v, grad_rho[:,0],grad_rho[:,1]])        

        #Cell mass center
        
        cell_bar_x[nprime+1] = (0.5 * np.sum(M.volp * M.centres[:,0] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol])
                    + 0.5 * np.sum(M.vold * M.vert[:,0] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))

        
        cell_bar_y[nprime+1] = (0.5 * np.sum(M.volp * M.centres[:,1] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol]) 
                    + 0.5 * np.sum(M.vold * M.vert[:,1] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))  
                        
                    
        #Plot the numerical solution at every time step if a single mesh is tested   
        
        if (nprime+1) % t_display == 0 :
            figtitle='t=%0.3f'%(tps[nprime+1])
            if Test_alpha and not(Test_beta) and not(Test_sigma):
                migr.affichesol(M, u_rho, u_u , u_v, cell_bar_x[nprime+1] , 
                                cell_bar_y[nprime+1], figtitle , split=False , timelapse=1)
                
            if Test_beta and not(Test_alpha) and not(Test_sigma):                   
                migr.affichesol(M, u_rho, u_u , u_v, cell_bar_x[nprime+1] , 
                                cell_bar_y[nprime+1], figtitle , split=False , timelapse=1)
                                
            if Test_sigma and not(Test_alpha) and not(Test_sigma) and not(Test_beta):  
                migr.affichesol(M, u_rho, u_u , u_v, cell_bar_x[nprime+1], 
                                cell_bar_y[nprime+1], figtitle , split=False , timelapse=1)    
            
            if not(Test_alpha) and not(Test_beta) and not(Test_sigma):
                migr.affichesol(M, u_rho, u_u , u_v, cell_bar_x[nprime+1],
                                    cell_bar_y[nprime+1],figtitle , split=False, timelapse=1)   
                
                                   
        if (nprime+1) % t_display == 0:
            plt.savefig(rep_figure +'Solution_rho_adh_time_' + str(int(test_time) +int(kprime)) 
                + '_' + str(mesh_name) +'_test' + str(numtest) + '.png')
            
            kprime += 1
            
        #Creating a list of datas to save at given times
            
        data_files= []
        data_names = []
        
        data_files.append(uf_aux)
        data_files.append(alpha)            
        data_files.append(beta)            
        data_files.append(sigma)
        data_files.append(param)
        data_files.append(nprime)
        data_files.append(cell_bar_x)
        data_files.append(cell_bar_y)
        
        data_names.append("uf_aux")
        data_names.append("alpha")                       
        data_names.append("beta")            
        data_names.append("sigma")
        data_names.append("param")
        data_names.append("n")
        data_names.append("cell_bar_x")
        data_names.append("cell_bar_y")
            
        if (nprime+1) % t_display == 0:          
            migr.filesave(data_files, data_names, numtest, (nprime+1)*dt) 
            
if Video_file:
    migr.animation_result(Nt,t_display,numtest,mesh_name)  
            


