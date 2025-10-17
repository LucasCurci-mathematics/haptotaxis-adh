#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 20 16:03:38 2022

@author: lucas
"""
import sys
import os
import shutil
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
from pynite_volumes_i2m.exact import general2 as gen
from scipy import stats

conc = np.concatenate
gms = geo.multscalar
gmmv = geo.multmatvect

plt.close('all')

##Choose a data file to test

rep_filename = 'Tests_XML/'

input_filename = input('Enter a data file : ')

filename = rep_filename + input_filename
 
param = cfg.load_example(filename)

#Using the exact solution of the equation for calibration if True 

exact_sol = param[1]
    
#Biological parameters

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
alpha = param[12]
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

imin = param[46]
imax = param[47]

if imax < imin:
    nmail = 1
    single = True
    imin = 0
    imax = 0
    errorLinfL2 = False            
    errorL2H1 = False          
    if exact_sol:
        error_time = True           #Choice of error to compute (time)
    else:
        error_time = False
    

else:
    nmail = int(imax - imin + 1)
    errLinfL2 = np.zeros((nmail,4))    # Creation du vecteur d'erreur Linf L2
    errL2H1 = np.zeros((nmail,4))    # Creation du vecteur d'erreur L2 H1
    mesh_size = np.zeros(nmail) 
    single = False
    errorLinfL2 = True             #Choice of error to compute (LinfL2)
    errorL2H1 = True               #Choice of error to compute (L2H1)
    error_time = False           
    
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

#Coefficients for initial condition on p and A

u0 = param[58]
v0 = param[59]

#Choice of the set of exact solutions 

numtest = param[60]

#Create a new directory to save test files
directory = 'Test' + str(numtest) 
parent_dir = "Results/"
path = os.path.join(parent_dir, directory)

if os.path.isdir(path) == True:
    choice = input('File already exits. Do you want to remove it ? [y/n] :')
    if (choice in {'y','yes','Yes','Y'}):
        shutil.rmtree(path) 
    elif (choice in {'n','no','No','N'}):
        raise FileExistsError('File already exists')
    else:
        raise ValueError('Not a valid choice')
        
os.mkdir(path)
shutil.copy(filename, path)

if single:
    rep_figure = path  + '/'
    
else:    
    rep_figure = 'Figures/'

if exact_sol:
    
    if numtest == param[61]:
        
        expr_rho = param[62]
        expr_u = param[63]
        expr_v = param[64]
        latex_rho = param[65]
        latex_u = param[66]
        latex_v = param[67]
        
#Testing the value of max(rho) - min(rho) if true

max_min_rho = True

##Generating a Latex file if true

Latex_file = False

##Generating a Latex file if true

Video_file = True

##Defining q

q_coeff = 1.0

def q(x):
    return q_coeff * np.ones(x.shape[0], dtype='float')

if exact_sol:    
    
    #Defining a set of fuctions used as exact solutions

    ue_expr_rho = gen.parse(expr_rho)
    
    ue_expr_u = gen.parse(expr_u)
    
    ue_expr_v = gen.parse(expr_v)
    
    def ue_rho(t):
        def ue_rho_t(x):
            return eval(gen.ev(ue_expr_rho, T = str(t), X = 'x[..., 0]', Y = 'x[..., 1]'))
        return ue_rho_t

    def ue_u(t):
        def ue_u_t(x):
            return eval(gen.ev(ue_expr_u, T = str(t), X = 'x[..., 0]', Y = 'x[..., 1]'))
        return ue_u_t
    
    def ue_v(t):
        def ue_v_t(x):
            return eval(gen.ev(ue_expr_v, T = str(t), X = 'x[..., 0]', Y = 'x[..., 1]'))
        return ue_v_t
       
    nom_rho = str("$ \\rho(t,x,y) = $ ") + str(latex_rho)       

    nom_u = str("$u(t,x,y) = $ \n ") + str(latex_u)

    nom_v = str("$v(t,x,y) = $ \n ") + str(latex_v)

#Initial condtion for biological tests

if not exact_sol:
    
    def rho_0(x):   
        return ((1/2) -  (1/2) * np.tanh(((x[:,0] - cell_cen_x) ** 2 
                        + (x[:,1] -  cell_cen_y) ** 2 - r **2) * eps1))             
    def u_0(x):
        return u0 * rho_0(x)
    
    def v_0(x):
        return v0 * rho_0(x)

    nom_rho = None
    nom_u = None
    nom_v = None
    
# Identity function

def id(u):
    return u

#Allen Cahn function
        
def f_AC(u,delta,alpha_0):
    rho_n = u[0]
    u_n  = u[1]
    v_n = u[2]    
    p_n = np.array([u_n,v_n]).T
    #ubis_n = np.ones(len(u_n))
    #vbis_n = np.zeros(len(v_n))
    #pbis_n = np.array([ubis_n,vbis_n]).T 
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

#Sources
   
def source_rho(t,delta):
    
    def s_rho(x):
        
        rho = ue_expr_rho
        u = ue_expr_u
        v = ue_expr_v
        dt_rho = gen.diff(rho,'T')
        Delta_rho = gen.laplacian(rho,'X', 'Y') 
        dx_rho, dy_rho = gen.gradient(rho, 'X', 'Y')
        
        return eval(gen.ev(dt_rho - D_rho * Delta_rho 
                + (1 - rho) * (delta - rho)* rho * zeta
                + alpha * (u * dx_rho + v * dy_rho), T = str(t), X ='x[..., 0]', Y='x[..., 1]'))
        
    return s_rho

def source_u(t):
    
    def s_u(x):
        
        rho = ue_expr_rho
        u = ue_expr_u
        v = ue_expr_v
        dt_u = gen.diff(u,'T')
        Delta_u = gen.laplacian(u,'X', 'Y') 
        dx_rho, dy_rho = gen.gradient(rho, 'X', 'Y')
            
        return eval(gen.ev(dt_u - D_p * Delta_u + (tau_1*u + tau_2*(1 - rho) * u) * omega
            + beta * (dx_rho) / ((1 + eps * (dx_rho ** 2 + dy_rho ** 2))**(0.5))
            + gamma * (u * dx_rho + v * dy_rho) * u , T = str(t) ,  X='x[..., 0]', Y='x[..., 1]'))
        
    return s_u
    
def source_v(t):    
    
    def s_v(x):
        
        rho = ue_expr_rho
        u = ue_expr_u
        v = ue_expr_v
        dt_v = gen.diff(v,'T')
        Delta_v = gen.laplacian(v,'X', 'Y') 
        dx_rho, dy_rho = gen.gradient(rho, 'X', 'Y')
        
        return eval(gen.ev(dt_v - D_p*Delta_v + (tau_1*u + tau_2*(1-rho)*u) * omega
            + beta * (dy_rho) / ((1 + eps * (dx_rho**2 + dy_rho**2))**(0.5))
            + gamma * (u * dx_rho + v * dy_rho) * v, T = str(t) ,X='x[..., 0]', Y='x[..., 1]'))
    return s_v
    
       
if max_min_rho:
    
    max_rho_tab = np.zeros(nmail)
    min_rho_tab = np.zeros(nmail)
    
k = -1
kprime = 1

for i in range(imin,imax+1):
    
    k += 1 
    if single : 
        nom_maillage = rep_mesh + mesh_name + '.Mesh.pvm'
        
    else:
        nom_maillage = rep_mesh + mesh_name + '_' + str(i) +'.Mesh.pvm'
  
    M = es.load(nom_maillage)
        
    M.centres[:,0] *= scale_x

    M.centres[:,1] *= scale_y
    
    M.vert[:,0] *= scale_x
    
    M.vert[:,1] *= scale_y
    
    #transformation DDFVMesh
    
    M = ddfvm.DDFV(M,'barycenter')
    
    # Construction of boundary conditions
    # Strong Dirichlet everywhere
    
    if exact_sol:
            
        def M_bnd(t,E,Ue):
            return {'dirstr': ((np.arange(E.nbnd) , Ue(t)(E.xs_b)) , (E.bndvert , Ue(t)(E.vert)))} 
        
    if not exact_sol:
        
         def M_bnd0(E):
            return {'dirstr': ((np.arange(E.nbnd) , 0 * (np.arange(len(E.xs_b)))), (E.bndvert , 0 * np.arange(len(E.vert))))} 
        
    # Numbering the unknowns
    
    if exact_sol:
            
        D_bnd_rho = ddfv.DDFVnumbering(M,M_bnd(0,M,ue_rho))
        D_bnd_u = ddfv.DDFVnumbering(M,M_bnd(0,M,ue_u))
        D_bnd_v = ddfv.DDFVnumbering(M,M_bnd(0,M,ue_v))
        
    if not exact_sol:
        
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
    
    #Assembling matrices of diffusion for rho, u, v et A 
    
    if exact_sol:
        row,col,val = ddfv.DDFVlaplace_mat(M, M_bnd(0,M,ue_rho),D_bnd_rho)
        
    if not exact_sol:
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
    
    if exact_sol:
    
        u_rho = M.discretize(ue_rho(0))
        u_u = M.discretize(ue_u(0))
        u_v = M.discretize(ue_v(0))
    
    if not exact_sol:
        
        u_rho = M.discretize(rho_0)
        u_u = M.discretize(u_0)        
        u_v = M.discretize(v_0)              
        u_p = np.array([u_u,u_v])
        
    #Filtering unknowns     
    uf_rho = np.zeros(Nunk_rho)
    uf_rho[phiC_rho] = u_rho[phiC_rho]
    uf_rho[phiV_rho[indvert_rho]] = u_rho[M.nvol + indvert_rho]
    
    uf_u = np.zeros(Nunk_u)
    uf_u[phiC_u] = u_u[phiC_u]
    uf_u[phiV_u[indvert_u]] = u_u[M.nvol + indvert_u]
    
    uf_v = np.zeros(Nunk_v)
    uf_v[phiC_v] = u_v[phiC_v]
    uf_v[phiV_v[indvert_v]] = u_v[M.nvol + indvert_v]
       
    grad_rho = M.grad_tau(u_rho , D_bnd_rho)
    
    u_aux = np.array([u_rho, u_u, u_v])
    uf_aux = np.array([uf_rho, uf_u, uf_v, grad_rho[:,0],grad_rho[:,1]])

    #Initial center of mass

    cell_bar_x = np.zeros(Nt)
    cell_bar_y = np.copy(cell_bar_x)
    
    cell_bar_x[0] = (0.5 * np.sum(M.volp * M.centres[:,0] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol])
                    + 0.5 * np.sum(M.vold * M.vert[:,0] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))
    
    cell_bar_y[0] = (0.5 * np.sum(M.volp * M.centres[:,1] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol]) 
                    + 0.5 * np.sum(M.vold * M.vert[:,1] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))  
    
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
    
    #Initial traction distribution
    
    int_rho = 0.5 * np.sum(M.volp * u_rho[: M.nvol]) + 0.5 * np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert])
    
    Tr = - u_rho * (u_p.T - ((0.5 * np.sum(M.volp * u_p[:,: M.nvol] * u_rho[: M.nvol], axis = -1) 
                    + 0.5 * np.sum(M.vold * u_p[:,M.nvol :M.nvol+ M.nvert] * u_rho[M.nvol :M.nvol+ M.nvert],axis = -1))
                    / int_rho)).T
            
    #Initial retrograde flow
    
    retro_flow = - M.grad_tau(u_u**2 + u_v**2, D_bnd_rho)
    retro_flow_x = ddfv.reconstructsol(M,retro_flow[:,0],M_bnd0(M),D_bnd_rho)
    retro_flow_y = ddfv.reconstructsol(M,retro_flow[:,1],M_bnd0(M),D_bnd_rho)
    
    #Max and min of rho at time t = 0
    
    if max_min_rho:
        
        max_rho = max(u_rho)
        min_rho = min(u_rho)
        
    if single:
        
        #Ploting numerical solution at time t = 0 if a single mesh is tested
        figtitle='t=%0.2f'%tps[0]
        migr.affichesol(M, u_rho, u_u , u_v , cell_bar_x[0] , cell_bar_y[0], figtitle , split=False)
        plt.savefig(rep_figure +'Solution_rho_adh_time_' + str(0) + '_' + str(mesh_name) +'_test' + str(numtest) + '.png')


    print('Number of unknowns rho',Nunk_rho)
    print('Number of unknowns u',Nunk_u)
    print('Number of unknowns v',Nunk_v)
        
    #Exact solution at initial time t = 0
    
    if exact_sol: 
           
        uexa_rho = M.discretize(ue_rho(0))
        uexa_u = M.discretize(ue_u(0))
        uexa_v = M.discretize(ue_v(0))
        
        delta_exa = (delta0 + mu * 0.5 * np.sum(M.volp * uexa_rho[: M.nvol]) 
                    + mu * 0.5 * np.sum(M.vold * uexa_rho[M.nvol :M.nvol+ M.nvert]))    
        
        if errorLinfL2:
            
            #Initial error
            
            e_rho_all = M.norm(u_rho - uexa_rho,'mesh')
            e_u_all = M.norm(u_u - uexa_u,'mesh')
            e_v_all = M.norm(u_v - uexa_v,'mesh')
    
        if errorL2H1:
            
            #Initial error        
            
            e1_rho_all = dt * M.h1norm(u_rho - uexa_rho)**2
            e1_u_all = dt * M.h1norm(u_u - uexa_u)**2
            e1_v_all = dt * M.h1norm(u_v - uexa_v)**2
            
        if error_time:
            err_time_rho = np.zeros(Nt)    # Creation of a time error vector
            err_time_u = np.zeros(Nt)     # Creation of a time error vector
            err_time_v = np.zeros(Nt)     # Creation of a time error vector    
            
            err_time_rho[0] =  M.norm(u_rho - uexa_rho,'mesh')
            err_time_u[0] =  M.norm(u_u - uexa_u,'mesh')
            err_time_v[0] =  M.norm(u_v - uexa_v,'mesh')
              
    for n in range(Nt-1):
        
        #Assembling RHS for rho
        
        if exact_sol:
            
            delta = (delta0 + mu * 0.5 * np.sum(M.volp * u_rho[: M.nvol]) 
                    + mu * 0.5 * np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert])) 
                                         
            
            row_rhs_rho, val_rhs_rho = ddfv.DDFVlaplace_rhs(M,M_bnd(tps[n+1],M, ue_rho),D_bnd_rho)     
            rrhs_rho,drhs_rho = ddfv.DDFVsource(M , source_rho(n*dt,delta_exa) , D_bnd_rho)
            rrhs_rho2, drhs_rho2 = ddfv.DDFVvolume_term_parameter(M, f_AC, uf_aux, D_bnd_rho, delta)
            
            rrhs_rho = np.concatenate((rrhs_rho,row_rhs_rho))
            drhs_rho = np.concatenate((dt*drhs_rho , dt*D_rho*val_rhs_rho))
            
            rrhs_rho = np.concatenate((rrhs_rho,rrhs_rho2))
            drhs_rho = np.concatenate((drhs_rho, drhs_rho2))
        
        if not exact_sol:
            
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
            
            
        b_rho = spsp.csc_matrix((drhs_rho, (rrhs_rho, np.zeros(rrhs_rho.shape, dtype='int'))),
                            shape=(Nunk_rho, 1))        
                            
        #Assembling RHS for u
        
        if exact_sol:
        
            row_rhs_u, val_rhs_u = ddfv.DDFVlaplace_rhs(M, M_bnd(tps[n+1],M, ue_u),D_bnd_u)          
            rrhs_u,drhs_u = ddfv.DDFVsource(M,source_u(n*dt), D_bnd_u)
            rrhs_u2, drhs_u2 = ddfv.DDFVvolume_term_parameter(M, f_act_u, uf_aux, D_bnd_u)
            
            rrhs_u = np.concatenate((rrhs_u,row_rhs_u))
            drhs_u = np.concatenate((dt*drhs_u,dt*D_p*val_rhs_u))
        
            rrhs_u = np.concatenate((rrhs_u,rrhs_u2))
            drhs_u = np.concatenate((drhs_u, drhs_u2))
                    
        if not exact_sol:
            
            if Test_beta:
                rrhs_u, drhs_u = ddfv.DDFVvolume_term_parameter(M, f_act_u, uf_aux, D_bnd_u,betaf)
                  
            if not(Test_beta):                
                rrhs_u, drhs_u = ddfv.DDFVvolume_term_parameter(M, f_act_u, uf_aux, D_bnd_u,beta)

        b_u = spsp.csc_matrix((drhs_u, (rrhs_u, np.zeros(rrhs_u.shape, dtype='int'))),
                            shape=(Nunk_u, 1))
        
        #Assembling RHS for v
        
        if exact_sol:
         
            row_rhs_v, val_rhs_v = ddfv.DDFVlaplace_rhs(M, M_bnd(tps[n+1],M, ue_v),D_bnd_v)     
            rrhs_v,drhs_v = ddfv.DDFVsource(M , source_v(n*dt) , D_bnd_v)
            rrhs_v2, drhs_v2 = ddfv.DDFVvolume_term_parameter(M, f_act_v, uf_aux, D_bnd_v)   
            
            rrhs_v = np.concatenate((rrhs_v,row_rhs_v))
            drhs_v = np.concatenate((dt*drhs_v,dt*D_p*val_rhs_v))
        
            rrhs_v = np.concatenate((rrhs_v,rrhs_v2))
            drhs_v = np.concatenate((drhs_v,drhs_v2))             
            
        if not exact_sol:
            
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
        
        if exact_sol:
        
            u_rho = ddfv.reconstructsol(M,uf_rho,M_bnd((n+1)*dt,M,ue_rho),D_bnd_rho)
            u_u = ddfv.reconstructsol(M,uf_u,M_bnd((n+1)*dt,M,ue_u),D_bnd_u)
            u_v = ddfv.reconstructsol(M,uf_v,M_bnd((n+1)*dt,M,ue_v),D_bnd_v)
            
            
        if not exact_sol:
            
            u_rho = ddfv.reconstructsol(M,uf_rho,M_bnd0(M),D_bnd_rho)
            u_u = ddfv.reconstructsol(M,uf_u,M_bnd0(M),D_bnd_u)
            u_v = ddfv.reconstructsol(M,uf_v,M_bnd0(M),D_bnd_v)
            u_p = np.array([u_u,u_v])
            
        #Exact solution
        
        if exact_sol:   
            
            uexa_rho = M.discretize(ue_rho((n+1)*dt))
            uexa_u = M.discretize(ue_u((n+1)*dt))
            uexa_v = M.discretize(ue_v((n+1)*dt))
            
            delta_exa = (delta0 + mu * 0.5 * np.sum(M.volp * uexa_rho[: M.nvol]) 
                    + mu * 0.5 * np.sum(M.vold * uexa_rho[M.nvol :M.nvol+ M.nvert]))    
        
        #Max and min of rho 
        
        if max_min_rho:
            
            max_rho = max(max_rho,max(u_rho))
            min_rho = min(min_rho,min(u_rho))
            
            max_rho_tab[k] = max_rho
            min_rho_tab[k] = min_rho
                                
        #Auxiliary vectors for the next iteration
        
        grad_rho = M.grad_tau(u_rho,D_bnd_rho)
        uf_aux = np.array([uf_rho, uf_u, uf_v, grad_rho[:,0],grad_rho[:,1]])
        
        #Cell mass center
        
        cell_bar_x[n+1] = (0.5 * np.sum(M.volp * M.centres[:,0] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol])
                    + 0.5 * np.sum(M.vold * M.vert[:,0] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))

        
        cell_bar_y[n+1] = (0.5 * np.sum(M.volp * M.centres[:,1] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol]) 
                    + 0.5 * np.sum(M.vold * M.vert[:,1] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))  
                
        #Traction force        
        
        int_rho = 0.5 * np.sum(M.volp * u_rho[: M.nvol]) + 0.5 * np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert])
    
        Tr = - u_rho * (u_p.T - ( (0.5 * np.sum(M.volp * u_p[:,: M.nvol] * u_rho[: M.nvol], axis =-1) 
                    + 0.5 * np.sum(M.vold * u_p[:,M.nvol :M.nvol+ M.nvert] * u_rho[M.nvol :M.nvol+ M.nvert], axis = -1)) 
                    / int_rho)).T
                
        #Retrograde flow
        
        retro_flow = - M.grad_tau(u_u**2 + u_v**2, D_bnd_rho)
        retro_flow_x = ddfv.reconstructsol(M,retro_flow[:,0],M_bnd0(M),D_bnd_rho)
        retro_flow_y = ddfv.reconstructsol(M,retro_flow[:,1],M_bnd0(M),D_bnd_rho)
        
        if exact_sol: 
        
            if errorLinfL2 :        
                
                #Computation of errors LinfL2   
                
                e_rho_all = max(e_rho_all , M.norm(u_rho - uexa_rho,'mesh'))    
                e_u_all = max(e_u_all , M.norm(u_u - uexa_u,'mesh'))    
                e_v_all = max(e_v_all , M.norm(u_v - uexa_v,'mesh'))
                
            if errorL2H1 :       
                
                #Computation of errors L2H1
                
                e1_rho_all = e1_rho_all + dt * M.h1norm(u_rho - uexa_rho)**2
                e1_u_all = e1_u_all + dt * M.h1norm(u_u - uexa_u)**2
                e1_v_all = e1_v_all + dt * M.h1norm(u_v - uexa_v)**2
                
        if single:   
                        
            if exact_sol:             
                err_time_rho[n+1] =  M.norm(u_rho - uexa_rho,'mesh')
                err_time_u[n+1] =  M.norm(u_u - uexa_u,'mesh')
                err_time_v[n+1] =  M.norm(u_v - uexa_v,'mesh')
                
                if (n == Nt - 2):
                
                #Print the errors at the last time step              
                
                    if errorLinfL2:
                        print('Error rho mesh LinfL2' , e_rho_all)
                        print('Error u mesh LinfL2' , e_u_all)
                        print('Error v mesh LinfL2' , e_v_all)
                        
                    if errorL2H1:
                        print('Error rho mesh L2H1' , np.sqrt(e1_rho_all))
                        print('Error u mesh L2H1' , np.sqrt(e1_u_all))
                        print('Error v mesh L2H1' , np.sqrt(e1_v_all))
                        
            #Plot the numerical solution at every time step if a single mesh is tested   
            
            if (n+1) % t_display == 0 :
                figtitle='t=%0.3f'%tps[n+1]   
                migr.affichesol(M, u_rho , u_u , u_v , cell_bar_x[n], cell_bar_y[n], figtitle ,split=False)
                
            if (n+1) % t_display == 0:
                plt.savefig(rep_figure +'Solution_rho_adh_time_' + str(int(kprime)) 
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
            data_files.append(n)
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
                        
            if (n+1) % t_display == 0 :            
                migr.filesave(data_files, data_names, numtest, (n+1)*dt) 
                
        else :
            
            if (n == Nt - 2):
                
                #Print the error and plot the numerical solution only at the last time step 
                #if a set of meshes is tested
                
                if exact_sol: 
                
                    mesh_size[k] = M.size
                    if errorLinfL2:
                        print('Error rho mesh LinfL2' , e_rho_all)
                        print('Error u mesh LinfL2' , e_u_all)
                        print('Error v mesh LinfL2' , e_v_all)
                        errLinfL2[k] = np.array([e_rho_all, e_u_all, e_v_all])
                        
                    if errorL2H1:
                        print('Error rho mesh L2H1' , np.sqrt(e1_rho_all))
                        print('Error u mesh L2H1' , np.sqrt(e1_u_all))
                        print('Error v mesh L2H1' , np.sqrt(e1_v_all))                 
                        errL2H1[k] = np.array([np.sqrt(e1_rho_all), np.sqrt(e1_u_all), np.sqrt(e1_v_all)])
                    
                figtitle='t=%0.3f'%tps[n+1]
                migr.affichesol(M, u_rho , u_u , u_v , cell_bar_x[n] , cell_bar_y[n] , figtitle , split=False)

                if i == imax:
                    plt.savefig(rep_figure +'Solution_set_'+ str(mesh_name) +'_test' + str(numtest) + '.png')
                 
if exact_sol: 
            
    if not single:
    
        if errorLinfL2 :
            
            #LinfL2 error curve
            
            plt.figure(2)
            p_err_rho = stats.linregress(np.log(mesh_size), (np.log(errLinfL2.T[0])))[0]
            print('Slope rho LinfL2 ', p_err_rho)
            plt.loglog(mesh_size,(errLinfL2) .T[0],label= 'Error rho slope = %1.2f' %(p_err_rho,))
            
            p_err_u = stats.linregress(np.log(mesh_size), np.log(errLinfL2.T[1]))[0]
            print('Slope u LinfL2' ,p_err_u)
            p_err_v = stats.linregress(np.log(mesh_size), np.log(errLinfL2.T[2]))[0]
            print('Slope v LinfL2 ', p_err_v)
            p_err_p = stats.linregress(np.log(mesh_size) , np.log(np.sqrt((errLinfL2).T[1]**2 + (errLinfL2).T[2]**2)))[0]
            print('Slope p LinfL2 ', p_err_p)
            plt.loglog(mesh_size,np.sqrt((errLinfL2).T[1]**2 + (errLinfL2).T[2]**2) , label = 'Error p slope =  %1.2f' %(p_err_p,))
                        
            plt.xlabel('Mesh size')
            plt.ylabel('Error')
            plt.title('$L^{\infty}_t(L^2_x)$ error')
            plt.legend()   
            plt.savefig(rep_figure + 'Error_LinfL2_set_'+ str(mesh_name) +'_test' + str(numtest) + '.png')
                
        if errorL2H1:
            
            #L2H1 error curve
            
            plt.figure(3)
            p_err_rho = stats.linregress(np.log(mesh_size), (np.log(errL2H1.T[0])))[0]
            print('Slope rho L2H1', p_err_rho)
            plt.loglog(mesh_size,(errL2H1).T[0], label = 'Error rho slope = %1.2f' %(p_err_rho,))
            
            p_err_u = stats.linregress(np.log(mesh_size), np.log(errL2H1.T[1]))[0]
            print('Slope u L2H1' ,p_err_u)
            p_err_v = stats.linregress(np.log(mesh_size), np.log(errL2H1.T[2]))[0]
            print('Slope v L2H1 ', p_err_v)
            p_err_p = stats.linregress(np.log(mesh_size) , np.log(np.sqrt((errL2H1).T[1]**2 + (errL2H1).T[2]**2)))[0]
            print('Slope p L2H1', p_err_p)
            plt.loglog(mesh_size,np.sqrt((errL2H1).T[1]**2 + (errL2H1).T[2]**2) , label = 'Error p slope =  %1.2f' %(p_err_p,))
                        
            plt.xlabel('Mesh size')
            plt.ylabel('Error')
            plt.title('$L^{2}_t(H^1_x)$ error')
            plt.legend()    
            plt.savefig(rep_figure + 'Error_L2H1_set_'+ str(mesh_name) +'_test' + str(numtest) + '.png')
                
    if single:  
    
        if error_time :
            
            #LinfL2 error curve
            
            plt.figure(4)
            p_err_rho = stats.linregress(np.log(tps[1:]), (np.log(err_time_rho[1:])))[0]
            print('Slope rho LinfL2 ', p_err_rho)
            plt.loglog(tps, err_time_rho,label= 'Error rho slope = %1.2f' %(p_err_rho,))
            
            p_err_u = stats.linregress(np.log(tps[1:]), (np.log(err_time_u[1:])))[0]
            print('Slope u LinfL2' ,p_err_u)
            p_err_v = stats.linregress(np.log(tps[1:]), (np.log(err_time_v[1:])))[0]
            print('Slope v LinfL2 ', p_err_v)
            p_err_p = stats.linregress(np.log(tps[1:]) , np.log(np.sqrt((err_time_u[1:])**2 + (err_time_v[1:])**2)))[0]
            print('Slope p LinfL2 ', p_err_p)
            plt.loglog(tps,np.sqrt((err_time_u)**2 + (err_time_v)**2), label = 'Error p slope =  %1.2f' %(p_err_p,))
                        
            plt.xlabel('Time')
            plt.ylabel('L2 Error')
            plt.title('Time error')
            plt.legend()  
            plt.savefig(rep_figure + 'Error_time_'+ str(mesh_name) +'_test' + str(numtest) + '.png')
            
if Video_file:    
     migr.animation_result(Nt,t_display,numtest,mesh_name)            
            
if Latex_file:
    
    migr.latex_output(single, exact_sol, max_min_rho, errorLinfL2, errorL2H1, error_time,
                  mesh_name, numtest, latex_mesh_name, nom_rho, nom_u, nom_v,
                  scale_x, scale_y, imin, imax, dt, Tmax, Nt, D_rho, D_p,
                  tau_1, tau_2, omega, beta, gamma, alpha, zeta, eps, delta0, mu,
                  sigma, min_rho_tab,max_rho_tab, t0, t1, t2, t3, M)