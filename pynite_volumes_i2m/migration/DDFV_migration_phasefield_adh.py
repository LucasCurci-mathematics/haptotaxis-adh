#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  7 13:32:47 2022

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
import manage_adh as cfg2
import library_migration as migr
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pynite_volumes_i2m.exact import general2 as gen
from scipy import stats
#from time import perf_counter

conc = np.concatenate
gms = geo.multscalar
gmmv = geo.multmatvect

plt.close('all')

##Choose a data file to test

rep_filename = 'Tests_XML/'

filename = input('Enter a data file : ')

filename = rep_filename + filename
 
param = cfg2.load_example(filename)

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
alpha_0 = param[12]
alpha_1 = param[13]
gamma = param[14]
beta_0 = param[15]
beta = param[16]
eps = param[17]
omega = param[18]      

#Adhesion parameter

#Creation
a_0_h0 = param[19]
a_0_h1 = param[20]
a_0_h2 = param[21]
a_0_v0 = param[22]
a_0_v1 = param[23]
a_0_v2 = param[24]

#Detatchment
d_h0  = param[25]
d_h1 = param[26]
d_h2 = param[27]
d_v0 = param[28]
d_v1 = param[29]
d_v2 = param[30]
d_out = param[31]

#Convection term in rho equation related to ahdesion
alpha_h0 = param[32]
alpha_h1 = param[33]
alpha_h2 = param[34]
alpha_v0 = param[35]
alpha_v1 = param[36]
alpha_v2 = param[37]

#Adhesion polymersation term 
beta_h0 = param[38]
beta_h1 = param[39]
beta_h2 = param[40]
beta_v0 = param[41]
beta_v1 = param[42]
beta_v2 = param[43]

#Contractility term
sigma_h0 = param[44]
sigma_h1 = param[45]
sigma_h2 = param[46]
sigma_v0 = param[47]
sigma_v1 = param[48]
sigma_v2 = param[49]

#Choice of parameter to be tested

Test_d = param[50]
Test_a0 = param[51]
Test_alpha = param[52]
Test_beta = param[53]
Test_sigma = param[54]

#Choice of adhesive bands : horizontal or verical

h_band = param[55]
v_band = param[56]
square_band = param[57]
gradient_band = param[58]
test_angle=True

#Choice of coupling with integrin dynamics

couplage_propulsion = param[59]
couplage_polymerisation = param[60]

if Test_d:
    
    def d(x):
        
        if h_band:
            return  (d_h0 * (x[:,1] > 50)  + d_h1 * (x[:,1] <= 50))
        
        if square_band:
            return (d_h0 * (x[:,1] >= 50) + d_h0 * (x[:,1] < 50) * (x[:,0] < 50)
                    +d_h1 * (x[:,1] < 50) * (x[:,0] >= 50))
        
        if v_band:
            return  (d_v0 * (x[:,0] < 45)  + d_v1 * (45 <= x[:,0]) * (x[:,0] <= 95) 
                    + d_v0  * (95 <= x[:,0]) * (x[:,0] <= 145) 
                    + d_v1 * (145 <= x[:,0]) * (x[:,0] <= 195))
        if gradient_band:
            return d_h0 + (1/50) * (x[:,1] - 25) * (d_h1-d_h0) * (x[:,1] > 25) * (x[:,1] < 75)  + (d_h1-d_h0) * (x[:,1] >= 75)
        
else:
    d = param[25]
    
if Test_a0:
    
    def a_0(x):
        
        if h_band:
            return   a_0_h0 * (x[:,1] > 50)  + a_0_h1 * (x[:,1] <= 50)        
                
        if square_band:
            return (a_0_h0 * (x[:,1] >= 50) + a_0_h0 * (x[:,1] < 50) * (x[:,0] < 50)
                    +a_0_h1 * (x[:,1] < 50) * (x[:,0] >= 50))
                
        if v_band:
            return  (a_0_v0 * (x[:,0] < 45)  + a_0_v1 * (45 <= x[:,0]) * (x[:,0] <= 95) 
                    + a_0_v0  * (95 <= x[:,0]) * (x[:,0] <= 145) 
                    + a_0_v1 * (145 <= x[:,0]) * (x[:,0] <= 195))        
        if gradient_band:
            return a_0_h0 + (1/50) * (x[:,1] - 25) * (a_0_h1-a_0_h0) * (x[:,1] > 25) * (x[:,1] < 75)  + (a_0_h1-a_0_h0) * (x[:,1] >= 75)

else:
    a_0 = param[19]   
    
    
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

dt = param[61]
Tmax = param[62]
    
tps = np.arange(0,Tmax + dt/2, dt)
Nt = len(tps)  

#Paths where mesh/figures/tex files are saved

rep_mesh = '../../mesh_files/pvm/'

rep_results = 'Tex/'

# Choice of a mesh or a set of refined meshes 

mesh_name = param[63]
latex_mesh_name = param[64]

imin = param[65]
imax = param[66]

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
    
scale_x = param[67]
scale_y = param[68]    

#Cell initial center 

cell_cen_x = param[69]
cell_cen_y = param[70]
eps1 = param[71]

#Saving times

t0 = param[72]        
t1 = param[73]
t2 = param[74]
t3 = param[75]
t_display = param[76]

#Coefficients for initial condition on p and A

u0 = param[77]
v0 = param[78]
A0 = param[79]

#Choose of a colormap
colormap_param = param[80]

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

numtest = param[81]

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
    
    if numtest == param[82]:
        
        expr_rho = param[83]
        expr_u = param[84]
        expr_v = param[85]
        expr_adh = param[86]
        latex_rho = param[87]
        latex_u = param[88]
        latex_v = param[89]
        latex_adh = param[90]
        
#Testing the value of max(rho) - min(rho) if true

max_min_rho = False

##Generating a Latex file if true

Latex_file = False

##Generating a mp4 file if true

Video_file = True

#Plot the gradient of adhesion at initial time

grad_adh_plot = True

##Defining q

q_coeff = 1.0

def q(x):
    return q_coeff * np.ones(x.shape[0], dtype='float')


if exact_sol:    
    
    #Defining a set of fuctions used as exact solutions

    ue_expr_rho = gen.parse(expr_rho)
    
    ue_expr_u = gen.parse(expr_u)
    
    ue_expr_v = gen.parse(expr_v)
    
    ue_expr_adh = gen.parse(expr_adh)

    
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
    
    def ue_adh(t):
        def ue_adh_t(x):
            return eval(gen.ev(ue_expr_adh, T = str(t), X = 'x[..., 0]', Y = 'x[..., 1]'))
        return ue_adh_t
        
            
    nom_rho = str("$ \\rho(t,x,y) = $ ") + str(latex_rho)       

    nom_u = str("$u(t,x,y) = $ \n ") + str(latex_u)

    nom_v = str("$v(t,x,y) = $ \n ") + str(latex_v)

    nom_adh = str("$A(t,x,y) = $ \n ") + str(latex_adh)
    
#Initial condtion for biological tests
    
if not exact_sol:
    
    def rho_0(x):   
        return (1/2) -  (1/2) * np.tanh(((x[:,0] - cell_cen_x) ** 2 + (x[:,1] - cell_cen_y) ** 2 - r **2) * eps1)
            
    def u_0(x):
        return u0 * rho_0(x)
    
    def second_coordinate(u1,theta):
        if abs(theta) > np.pi/2:
            raise ValueError('Change the value of u0 with the opposite sign and choose an angle with an absolute value less than pi/2')
        if (theta == 0):
            u2 = 0
        elif ((theta % (np.pi/2)) == 0):
            if abs(u1) > 0.5:
                u2 = np.sign(theta // (np.pi/2))
            else:
                u2 = 0
        else:
            u2 = abs(u1) * np.tan(theta)
        return u2
        
    def v_0(x):
        return v0 * rho_0(x)
        

    def A_0(x):
        return  A0 * (x[:,0] < 35) * (rho_0(x))  + A0 * (x[:,0] >= 35) * (rho_0(x))
        
    nom_rho = None
    nom_u = None
    nom_v = None
    nom_adh = None
    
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
        A_n = u[3]
        grad_rho_n = u[4:].T
        return rho_n - dt*rho_n*(1 - rho_n) * (delta - rho_n) * zeta  - dt * (alpha_0 + alpha * A_n ) * gms(p_n , grad_rho_n)
    
else:
    
    def f_AC(u,delta,alpha):
        rho_n = u[0]
        u_n  = u[1]
        v_n = u[2]
        p_n = np.array([u_n,v_n]).T 
        grad_rho_n = u[4:].T
        return rho_n - dt*rho_n*(1 - rho_n) * (delta - rho_n) * zeta  - dt * (alpha_0)  * gms(p_n , grad_rho_n)
        
    
#Actin function (first coordinate)

if couplage_polymerisation:
    
    def f_act_u(u,beta):
        rho_n = u[0]
        u_n = u[1]
        v_n = u[2]
        p_n = np.array([u_n,v_n]).T
        A_n = u[3]
        grad_rho_n = u[4:].T

        return u_n + ((dt*(- tau_1 * u_n - tau_2 * ((1 - rho_n)**2) * u_n)) * omega
                - dt * ((beta_0 + beta * A_n) * grad_rho_n[:,0]) / (np.sqrt(1 + eps * (gms(grad_rho_n, grad_rho_n))))
                - dt * gamma * gms(p_n, grad_rho_n) * u_n)

    #Actin function (second coordinate)
        
    def f_act_v(u,beta):
        rho_n = u[0]
        u_n = u[1]
        v_n = u[2]
        p_n = np.array([u_n,v_n]).T
        A_n = u[3] 
        grad_rho_n = u[4:].T  
        return v_n + ((dt*(- tau_1 * v_n - tau_2 * ((1 - rho_n)**2) * v_n)) * omega
                - dt * ((beta_0 + beta * A_n)* grad_rho_n[:,1]) / (np.sqrt(1 + eps * (gms(grad_rho_n, grad_rho_n))))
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

def f_adh(u, a_0,d):
    rho_n = u[0]
    u_n = u[1]
    v_n = u[2]
    A_n = u[3]
    return A_n + dt*(a_0 * rho_n*(u_n**2) + a_0 * rho_n*(v_n**2) - d * A_n 
                     - d_out * ((1 - rho_n)**2) *A_n) 

#Sources
   
def source_rho(t,delta):
    
    def s_rho(x):
        
        rho = ue_expr_rho
        u = ue_expr_u
        v = ue_expr_v
        A =  ue_expr_adh
        dt_rho = gen.diff(rho,'T')
        Delta_rho = gen.laplacian(rho,'X', 'Y') 
        dx_rho, dy_rho = gen.gradient(rho, 'X', 'Y')
        
        return eval(gen.ev(dt_rho - D_rho * Delta_rho 
                + (1 - rho) * (delta - rho)* rho * zeta
                + alpha * A * (u * dx_rho + v * dy_rho), T = str(t), X ='x[..., 0]', Y='x[..., 1]'))
    
    return s_rho
    
def source_u(t):
    
    def s_u(x):
        
        rho = ue_expr_rho
        u = ue_expr_u
        v = ue_expr_v
        A = ue_expr_adh
        dt_u = gen.diff(u,'T')
        Delta_u = gen.laplacian(u,'X', 'Y') 
        dx_rho, dy_rho = gen.gradient(rho, 'X', 'Y')
            
        return eval(gen.ev(dt_u - D_p * Delta_u + (tau_1*u + tau_2*(1 - rho) * u) * omega
            + (beta_0 + beta * A)  * (dx_rho) / ((1 + eps * (dx_rho ** 2 + dy_rho ** 2))**(0.5))
            + gamma * (u * dx_rho + v * dy_rho) * u , T = str(t) ,  X='x[..., 0]', Y='x[..., 1]'))
        
    return s_u
    
def source_v(t):    
    
    def s_v(x):
        rho = ue_expr_rho
        u = ue_expr_u
        v = ue_expr_v        
        A = ue_expr_adh
        dt_v = gen.diff(v,'T')
        Delta_v = gen.laplacian(v,'X', 'Y') 
        dx_rho, dy_rho = gen.gradient(rho, 'X', 'Y')
        
        return eval(gen.ev(dt_v - D_p*Delta_v + (tau_1*u + tau_2*(1-rho)*u) * omega
            + (beta_0 + beta * A) * (dy_rho) / ((1 + eps * (dx_rho**2 + dy_rho**2))**(0.5))
            + gamma * (u * dx_rho + v * dy_rho) * v, T = str(t) ,X='x[..., 0]', Y='x[..., 1]'))
    return s_v
    
def source_adh(t):    
    
    def s_adh(x):
        rho = ue_expr_rho
        u = ue_expr_u
        v = ue_expr_v
        A =  ue_expr_adh
        dt_A = gen.diff(A,'T')
        Delta_A = gen.laplacian(A,'X', 'Y') 
        dx_rho, dy_rho = gen.gradient(rho, 'X', 'Y')
      
        return  eval(gen.ev(dt_A - D_adh * Delta_A - a_0 * rho * (u**2)
                 - a_0 * rho * (v**2) + d * A + d_out *((1- rho)**2) * A 
                 , T = str(t) , X='x[..., 0]', Y='x[..., 1]'))
        
    return s_adh
        
if max_min_rho:
    max_rho_tab = np.zeros(nmail)
    min_rho_tab = np.zeros(nmail)
    
#t_start = perf_counter()
    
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
        D_bnd_adh = ddfv.DDFVnumbering(M,M_bnd(0,M,ue_adh))
        
        
    if not exact_sol:
        
        D_bnd_rho = ddfv.DDFVnumbering(M,M_bnd0(M))
        D_bnd_u = ddfv.DDFVnumbering(M,M_bnd0(M))
        D_bnd_v = ddfv.DDFVnumbering(M,M_bnd0(M))
        D_bnd_adh = ddfv.DDFVnumbering(M,M_bnd0(M))
            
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
    
    phiC_adh, phiV_adh, phiC_bnd_adh, phiV_bnd_adh = D_bnd_adh
    indvert_adh = np.where(D_bnd_adh[1]>-1)[0]
    Nunk_adh = M.nvol + len(indvert_adh)
        
    #Assembling matrices of diffusion for rho, u, v and A 
    
    if exact_sol:
        row_rho,col_rho,val_rho = ddfv.DDFVlaplace_mat(M, M_bnd(0,M,ue_rho),D_bnd_rho)        
        row_u,col_rho,val_rho = ddfv.DDFVlaplace_mat(M, M_bnd(0,M,ue_u),D_bnd_u)        
        row_v,col_u,val_v = ddfv.DDFVlaplace_mat(M, M_bnd(0,M,ue_v),D_bnd_v)
        row_adh,col_adh,val_adh = ddfv.DDFVlaplace_mat(M, M_bnd(0,M,ue_adh),D_bnd_adh)          
        
    if not exact_sol:
        row_rho,col_rho,val_rho = ddfv.DDFVlaplace_mat(M, M_bnd0(M),D_bnd_rho)
        row_u,col_u,val_u = ddfv.DDFVlaplace_mat(M, M_bnd0(M),D_bnd_u)
        row_v,col_v,val_v = ddfv.DDFVlaplace_mat(M, M_bnd0(M),D_bnd_v)
        row_adh,col_adh,val_adh = ddfv.DDFVlaplace_mat(M, M_bnd0(M),D_bnd_adh)
        
    row1_rho, col1_rho, val1_rho = ddfv.DDFVvolume(M , D_bnd_rho , q)
    row1_u, col1_u, val1_u = ddfv.DDFVvolume(M , D_bnd_u , q)
    row1_v, col1_v, val1_v = ddfv.DDFVvolume(M , D_bnd_v , q)
    row1_adh, col1_adh, val1_adh = ddfv.DDFVvolume(M , D_bnd_adh , q)
        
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
    
    row_adh = np.concatenate((row_adh,row1_adh))
    col_adh = np.concatenate((col_adh,col1_adh))
    
    val_adh = np.concatenate((dt * D_adh*val_adh,val1_adh))
    A_adh = spsp.csr_matrix((val_adh, (row_adh, col_adh)),shape=(Nunk_adh,Nunk_adh))
    
    # Initialisation
    
    if exact_sol:
    
        u_rho = M.discretize(ue_rho(0))
        u_u = M.discretize(ue_u(0))
        u_v = M.discretize(ue_v(0))
        u_adh = M.discretize(ue_adh(0))
    
    if not exact_sol:
        
        u_rho = M.discretize(rho_0)
        u_u = M.discretize(u_0)
        u_v = M.discretize(v_0)              
        u_adh = M.discretize(A_0)        
        
        if test_angle:
            
            for i in range(len(u_u)):
                u_v[i] = second_coordinate(u_u[i], v0)
                
            if ((v0 % np.pi) == 0):
                pass
            elif ((v0 % (np.pi/2)) == 0):
                u_u = 0 * u_u        
            
            u_p = np.array([u_u,u_v]).T        
            for i in range(len(u_u)):
                if abs(u_p[i,0]**2 + u_p[i,1]**2) > 0.5:
                    u_p[i] = u_p[i]/np.sqrt((u_p[i,0]**2 + u_p[i,1]**2))  
            u_u = u_p[:,0]
            u_v = u_p[:,1]
            
        else:
            u_v = M.discretize(v_0)      
        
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
    
    uf_adh = np.zeros(Nunk_adh)
    uf_adh[phiC_adh] = u_adh[phiC_adh]
    uf_adh[phiV_adh[indvert_adh]] = u_adh[M.nvol + indvert_adh]
    
    grad_rho = M.grad_tau(u_rho , D_bnd_rho)
    
    u_aux = np.array([u_rho, u_u, u_v, u_adh])
    uf_aux = np.array([uf_rho, uf_u, uf_v, uf_adh, grad_rho[:,0],grad_rho[:,1]])
    
    #Initial center of mass

    cell_bar_x = np.zeros(Nt)
    cell_bar_y = np.copy(cell_bar_x)
    Adh_max = np.copy(cell_bar_x)
    
    cell_bar_x[0] = (0.5 * np.sum(M.volp * M.centres[:,0] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol])
                    + 0.5 * np.sum(M.vold * M.vert[:,0] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))
    
    cell_bar_y[0] = (0.5 * np.sum(M.volp * M.centres[:,1] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol]) 
                    + 0.5 * np.sum(M.vold * M.vert[:,1] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))  
    
    Adh_max[0] = A0
    
    if Test_d:
        d = M.discretize(d)
        df = np.zeros(Nunk_rho)
        df[phiC_rho] = d[phiC_rho]
        df[phiV_rho[indvert_rho]] = d[M.nvol + indvert_rho]
        
    if Test_a0:
        a_0 = M.discretize(a_0)
        a_0f = np.zeros(Nunk_rho)
        a_0f[phiC_rho] = a_0[phiC_rho]
        a_0f[phiV_rho[indvert_rho]] = a_0[M.nvol + indvert_rho]
        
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
        
    #Max and min of rho at time t = 0
    if max_min_rho:
        
        max_rho = max(u_rho)
        min_rho = min(u_rho)
        
    if single:    
        
        cpt = 0
        if Test_d:
            cpt+=1
        if Test_alpha:
            cpt+=1
        if Test_beta:
            cpt+=1
        if Test_sigma:
            cpt+=1
        if Test_a0:
            cpt+=1
            
        if cpt > 1:
            raise ValueError('Cannot display two or more space-dependant parameter')
            
        if grad_adh_plot:     
            
            #Ploting numerical solution at time t = 0 if a single mesh is tested with gradient_adhesion
            figtitle='t=%0.2f'%tps[0]
            if Test_d and not(Test_a0) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
                migr.affichesol_adh(M, u_rho, u_adh , u_u , u_v ,d,  cell_bar_x[0],
                                    cell_bar_y[0],figtitle,  cmap,  grad_adh_plot=True, 
                                    split=False, title_band='Level of $a_1$')
                
            if Test_a0 and not(Test_d) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):          
                migr.affichesol_adh(M, u_rho, u_adh , u_u , u_v , a_0, cell_bar_x[0],
                                    cell_bar_y[0],figtitle, cmap, grad_adh_plot=True, 
                                    split=False, title_band='Level of $a_0$')
            
            if Test_alpha and not(Test_d) and not(Test_a0) and not(Test_beta) and not(Test_sigma):          
                migr.affichesol_adh(M, u_rho, u_adh , u_u , u_v , alpha, cell_bar_x[0],
                                    cell_bar_y[0],figtitle, cmap, grad_adh_plot=True, 
                                    split=False, title_band='Level of alpha')                
                
            if Test_beta and not(Test_d) and not(Test_a0) and not(Test_alpha) and not(Test_sigma):            
                migr.affichesol_adh(M, u_rho, u_adh , u_u , u_v , beta, cell_bar_x[0],
                                    cell_bar_y[0],figtitle, cmap, grad_adh_plot=True, 
                                    split=False, title_band='Level of beta')                 
            
            if Test_sigma and not(Test_d) and not(Test_a0) and not(Test_alpha) and not(Test_beta):            
                migr.affichesol_adh(M, u_rho, u_adh , u_u , u_v , sigma, cell_bar_x[0],
                                    cell_bar_y[0],figtitle,  cmap, grad_adh_plot=True, 
                                    split=False, title_band='Level of sigma')             
                        
            if not(Test_d) and not(Test_a0) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
                migr.affichesol_adh(M, u_rho, u_adh , u_u , u_v , None , cell_bar_x[0],
                                    cell_bar_y[0],figtitle, cmap, split=False)   
                    
                    
            ##### En construction : prise en compte de deux paramètre ou plus en simultané 
                    
            plt.savefig(rep_figure +'Solution_rho_adh_gradient_time_' + str(0) + '_' + str(mesh_name) +'_test' + str(numtest) + '.png')
            
        
        #Ploting numerical solution at time t = 0 if a single mesh is tested
        figtitle='Cell at time t=%0.2f'%tps[0]
        if Test_d and not(Test_a0) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
            migr.affichesol_adh(M, u_rho , u_adh, u_u, u_v ,d,  cell_bar_x[0],
                                cell_bar_y[0], figtitle , cmap, split=False, 
                                title_band='Level of $a_1$')
            
        if Test_a0 and not(Test_d) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):          
            migr.affichesol_adh(M, u_rho, u_adh , u_u , u_v , a_0, cell_bar_x[0],
                                cell_bar_y[0],figtitle , cmap, split=False, 
                                title_band='Level of $a_0$')
        
        if Test_alpha and not(Test_d) and not(Test_a0) and not(Test_beta) and not(Test_sigma):          
            migr.affichesol_adh(M, u_rho, u_adh , u_u , u_v , alpha, cell_bar_x[0],
                                cell_bar_y[0],figtitle , cmap, split=False, 
                                title_band='Level of alpha')                
            
        if Test_beta and not(Test_d) and not(Test_a0) and not(Test_alpha) and not(Test_sigma):            
            migr.affichesol_adh(M, u_rho, u_adh , u_u , u_v , beta, cell_bar_x[0],
                                cell_bar_y[0],figtitle , cmap, split=False, 
                                title_band='Level of beta')                 
        
        if Test_sigma and not(Test_d) and not(Test_a0) and not(Test_alpha) and not(Test_beta):            
            migr.affichesol_adh(M, u_rho, u_adh , u_u , u_v , sigma, cell_bar_x[0],
                                cell_bar_y[0],figtitle , cmap, split=False, 
                                title_band='Level of sigma')             
                    
        if not(Test_d) and not(Test_a0) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
            migr.affichesol_adh(M, u_rho, u_adh , u_u , u_v , None , cell_bar_x[0],
                                cell_bar_y[0],figtitle, cmap, split=False)   
            
            
    ##### En construction : prise en compte de deux paramètre ou plus en simultané 
            
        plt.savefig(rep_figure +'Solution_rho_adh_time_' + str(0) + '_' + str(mesh_name) +'_test' + str(numtest) + '.png')
        
    print('Number of unknowns rho',Nunk_rho)
    print('Number of unknowns u',Nunk_u)
    print('Number of unknowns v',Nunk_v)
    print('Number of unknowns adh',Nunk_adh)
        
    #Exact solution at initial time t = 0
    if exact_sol: 
           
        uexa_rho = M.discretize(ue_rho(0))
        uexa_u = M.discretize(ue_u(0))
        uexa_v = M.discretize(ue_v(0))
        uexa_adh = M.discretize(ue_adh(0))
        
        delta_exa = (delta0 + mu * 0.5 * np.sum(M.volp * uexa_rho[: M.nvol]) 
                    + mu * 0.5 * np.sum(M.vold * uexa_rho[M.nvol :M.nvol+ M.nvert]))    
        
        if errorLinfL2:
            
            #Initial error
            
            e_rho_all = M.norm(u_rho - uexa_rho,'mesh')
            e_u_all = M.norm(u_u - uexa_u,'mesh')
            e_v_all = M.norm(u_v - uexa_v,'mesh')
            e_adh_all = M.norm(u_adh - uexa_adh,'mesh')
    
        if errorL2H1:
            
            #Initial error        
            
            e1_rho_all = dt * M.h1norm(u_rho - uexa_rho)**2
            e1_u_all = dt * M.h1norm(u_u - uexa_u)**2
            e1_v_all = dt * M.h1norm(u_v - uexa_v)**2
            e1_adh_all = dt * M.h1norm(u_adh - uexa_adh)**2
            
        if error_time:
            err_time_rho = np.zeros(Nt)    # Creation du vecteur d'erreur en temps
            err_time_u = np.zeros(Nt)    # Creation du vecteur d'erreur en temps
            err_time_v = np.zeros(Nt)    # Creation du vecteur d'erreur en temps
            err_time_adh = np.zeros(Nt)    # Creation du vecteur d'erreur en temps
    
            
            err_time_rho[0] =  M.norm(u_rho - uexa_rho,'mesh')
            err_time_u[0] =  M.norm(u_u - uexa_u,'mesh')
            err_time_v[0] =  M.norm(u_v - uexa_v,'mesh')
            err_time_adh[0] =  M.norm(u_adh - uexa_adh,'mesh')
              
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
                
                
            if Test_sigma and Test_alpha:
                
                delta = (delta0 + mu * 0.5 * np.sum(M.volp * u_rho[: M.nvol]) 
                        + mu * 0.5 * np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]) 
                        - mu * np.pi*(r**2) - sigma * (uf_u**2 + uf_v**2))                
                
                rrhs_rho, drhs_rho = ddfv.DDFVvolume_term_parameter(M, f_AC, uf_aux, D_bnd_rho, delta,alphaf)                
                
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
        
        #Assembling RHS for A 
        if exact_sol:
                       
            row_rhs_adh, val_rhs_adh = ddfv.DDFVlaplace_rhs(M,  M_bnd(tps[n+1],M, ue_adh),D_bnd_adh)                 
            rrhs_adh,drhs_adh = ddfv.DDFVsource(M,source_adh(n*dt) , D_bnd_adh)
            rrhs_adh2, drhs_adh2 = ddfv.DDFVvolume_term_parameter(M, f_adh, uf_aux, D_bnd_adh)   
                         
            rrhs_adh = np.concatenate((rrhs_adh,row_rhs_adh))
            drhs_adh = np.concatenate((dt*drhs_adh,dt*D_adh*val_rhs_adh))
            
            rrhs_adh = np.concatenate((rrhs_adh, rrhs_adh2))
            drhs_adh = np.concatenate((drhs_adh, drhs_adh2))
    
        if not exact_sol:
            
            if Test_d and not(Test_a0):
                rrhs_adh, drhs_adh = ddfv.DDFVvolume_term_parameter(M, f_adh, uf_aux, D_bnd_adh, a_0, df) 
                
            if Test_a0 and not(Test_d):
                rrhs_adh, drhs_adh = ddfv.DDFVvolume_term_parameter(M, f_adh, uf_aux, D_bnd_adh, a_0f, d)   
                
            if not(Test_d) and not(Test_a0): 
                rrhs_adh, drhs_adh = ddfv.DDFVvolume_term_parameter(M, f_adh, uf_aux, D_bnd_adh, a_0, d)     
                
            if Test_d and Test_a0:                
                rrhs_adh, drhs_adh = ddfv.DDFVvolume_term_parameter(M, f_adh, uf_aux, D_bnd_adh, a_0f, df)   
                

        b_adh = spsp.csc_matrix((drhs_adh, (rrhs_adh, np.zeros(rrhs_adh.shape, dtype='int'))),
                            shape=(Nunk_adh, 1))
        
        #System resolution
        uf_rho = spla.spsolve(A_rho, b_rho)
        uf_u = spla.spsolve(A_u, b_u)
        uf_v = spla.spsolve(A_v, b_v)
        uf_adh = spla.spsolve(A_adh, b_adh)
        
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
            u_adh = ddfv.reconstructsol(M,uf_adh,M_bnd((n+1)*dt,M,ue_adh),D_bnd_adh)
            
            
        if not exact_sol:
            
            u_rho = ddfv.reconstructsol(M,uf_rho,M_bnd0(M),D_bnd_rho)
            u_u = ddfv.reconstructsol(M,uf_u,M_bnd0(M),D_bnd_u)
            u_v = ddfv.reconstructsol(M,uf_v,M_bnd0(M),D_bnd_v)
            u_adh = ddfv.reconstructsol(M,uf_adh,M_bnd0(M),D_bnd_adh)          
            
        #Exact solution
        if exact_sol:   
            
            uexa_rho = M.discretize(ue_rho((n+1)*dt))
            uexa_u = M.discretize(ue_u((n+1)*dt))
            uexa_v = M.discretize(ue_v((n+1)*dt))
            uexa_adh = M.discretize(ue_adh((n+1)*dt))
            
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
        uf_aux = np.array([uf_rho, uf_u, uf_v, uf_adh, grad_rho[:,0],grad_rho[:,1]])
        

        #Cell mass center
        
        cell_bar_x[n+1] = (0.5 * np.sum(M.volp * M.centres[:,0] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol])
                    + 0.5 * np.sum(M.vold * M.vert[:,0] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))

        
        cell_bar_y[n+1] = (0.5 * np.sum(M.volp * M.centres[:,1] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol]) 
                    + 0.5 * np.sum(M.vold * M.vert[:,1] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))  
                        
        Adh_max[n+1] = max(u_adh)
                
        if exact_sol: 
        
            if errorLinfL2 :        
                
                #Computation of errors LinfL2   
                e_rho_all = max(e_rho_all , M.norm(u_rho - uexa_rho,'mesh'))    
                e_u_all = max(e_u_all , M.norm(u_u - uexa_u,'mesh'))    
                e_v_all = max(e_v_all , M.norm(u_v - uexa_v,'mesh'))
                e_adh_all =  max(e_adh_all , M.norm(u_adh - uexa_adh,'mesh'))
                
            if errorL2H1 :       
                
                #Computation of errors L2H1
                e1_rho_all = e1_rho_all + dt * M.h1norm(u_rho - uexa_rho)**2
                e1_u_all = e1_u_all + dt * M.h1norm(u_u - uexa_u)**2
                e1_v_all = e1_v_all + dt * M.h1norm(u_v - uexa_v)**2
                e1_adh_all =  e1_adh_all + dt * M.h1norm(u_adh - uexa_adh)**2
                
            
        if single:   
                        
            if exact_sol:             
                err_time_rho[n+1] =  M.norm(u_rho - uexa_rho,'mesh')
                err_time_u[n+1] =  M.norm(u_u - uexa_u,'mesh')
                err_time_v[n+1] =  M.norm(u_v - uexa_v,'mesh')
                err_time_adh[n+1] =  M.norm(u_adh - uexa_adh,'mesh')
                
                if (n == Nt - 2):
                
                #Print the errors at the last time step              
                
                    if errorLinfL2:
                        print('Error rho mesh LinfL2' , e_rho_all)
                        print('Error u mesh LinfL2' , e_u_all)
                        print('Error v mesh LinfL2' , e_v_all)
                        print('Error adh mesh LinfL2' , e_adh_all)    
                        
                    if errorL2H1:
                        print('Error rho mesh L2H1' , np.sqrt(e1_rho_all))
                        print('Error u mesh L2H1' , np.sqrt(e1_u_all))
                        print('Error v mesh L2H1' , np.sqrt(e1_v_all))
                        print('Error adh mesh L2H1' ,np.sqrt(e1_adh_all))            
                        
                                            
            #Plot the numerical solution at every time step if a single mesh is tested          
            if (n+1) % t_display == 0 :
                figtitle='t=%0.3f'%tps[n+1]   
                if Test_d and not(Test_a0) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
                    migr.affichesol_adh(M, u_rho , u_adh , u_u , u_v , d, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of $a_1$')
                    
                if Test_a0 and not(Test_d) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):                   
                    migr.affichesol_adh(M, u_rho , u_adh , u_u , u_v , a_0 , cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of $a_0$')
                    
                if Test_alpha and not(Test_d) and not(Test_a0) and not(Test_beta) and not(Test_sigma):  
                    migr.affichesol_adh(M, u_rho , u_adh , u_u , u_v , alpha, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of alpha')    

                    
                if Test_beta and not(Test_d) and not(Test_a0) and not(Test_alpha) and not(Test_sigma):  
                    migr.affichesol_adh(M, u_rho , u_adh , u_u , u_v , beta, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of beta')    
                    
                if Test_sigma and not(Test_d) and not(Test_a0) and not(Test_alpha) and not(Test_beta):  
                    migr.affichesol_adh(M, u_rho , u_adh , u_u , u_v , sigma, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of sigma')    
                
                if not(Test_d) and not(Test_a0) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
                    migr.affichesol_adh(M, u_rho, u_adh , u_u , u_v , None, cell_bar_x[n],
                                        cell_bar_y[n], figtitle, cmap, split=False, timelapse=1)   
                                    
                
                    
    ##### En construction : prise en compte de deux paramètre ou plus en simultané 
                                        
                    
            if (n+1) % t_display == 0:
                plt.savefig(rep_figure +'Solution_rho_adh_time_' + str(int(kprime)) 
                    + '_' + str(mesh_name) +'_test' + str(numtest) + '.png')

                kprime += 1            
            
            #Creating a list of datas to save at given times                
            data_files= []
            data_names = []
                
            data_files.append(uf_aux)
            data_files.append(d)
            data_files.append(a_0)
            data_files.append(alpha)            
            data_files.append(beta)            
            data_files.append(sigma)
            data_files.append(param)
            data_files.append(n)
            data_files.append(cell_bar_x)
            data_files.append(cell_bar_y)
            data_files.append(Adh_max)
            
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
                        
            if (n+1) % t_display == 0:            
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
                        print('Error adh mesh LinfL2' , e_adh_all)    
                        errLinfL2[k] = np.array([e_rho_all, e_u_all, e_v_all, e_adh_all])
                        
                    if errorL2H1:
                        print('Error rho mesh L2H1' , np.sqrt(e1_rho_all))
                        print('Error u mesh L2H1' , np.sqrt(e1_u_all))
                        print('Error v mesh L2H1' , np.sqrt(e1_v_all))
                        print('Error adh mesh L2H1' ,np.sqrt(e1_adh_all))                     
                        errL2H1[k] = np.array([np.sqrt(e1_rho_all), np.sqrt(e1_u_all), np.sqrt(e1_v_all), np.sqrt(e1_adh_all)])
                    
                figtitle='t=%0.3f'%tps[n+1]

                if Test_d and not(Test_a0) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
                    migr.affichesol_adh(M, u_rho , u_adh , u_u , u_v ,d, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of $a_1$')
                    
                if Test_a0 and not(Test_d) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):                   
                    migr.affichesol_adh(M, u_rho , u_adh , u_u , u_v , a_0 , cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of $a_0$')
                    
                if Test_alpha and not(Test_d) and not(Test_a0) and not(Test_beta) and not(Test_sigma):  
                    migr.affichesol_adh(M, u_rho , u_adh , u_u , u_v , alpha, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of alpha')    

                    
                if Test_beta and not(Test_d) and not(Test_a0) and not(Test_alpha) and not(Test_sigma):  
                    migr.affichesol_adh(M, u_rho , u_adh , u_u , u_v , beta, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of beta')    
                    
                if Test_sigma and not(Test_d) and not(Test_a0) and not(Test_alpha) and not(Test_beta):  
                    migr.affichesol_adh(M, u_rho , u_adh , u_u , u_v , sigma, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of sigma')    
                    
                if not(Test_d) and not(Test_a0) and not(Test_alpha) and not(Test_beta) and not(Test_sigma) :
                    migr.affichesol_adh(M, u_rho, u_adh , u_u , u_v , None, cell_bar_x[n],
                                        cell_bar_y[n], figtitle, cmap, split=False, timelapse=1)                                      
                    
    ##### En construction : prise en compte de deux paramètre ou plus en simultané                     
                                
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
            
            p_err_A = stats.linregress(np.log(mesh_size), np.log(errLinfL2.T[3]))[0]
            print('Slope A LinfL2' ,p_err_A)
            plt.loglog(mesh_size,(errLinfL2).T[3],label = 'Error adh slope =  %1.2f' %(p_err_A,))
            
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
            
            p_err_A = stats.linregress(np.log(mesh_size), np.log(errL2H1.T[3]))[0]
            print('Slope A L2H1' , p_err_A)
            plt.loglog(mesh_size,(errL2H1).T[3],label = 'Error adh slope =  %1.2f' %(p_err_A,))
            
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
            
            p_err_A = stats.linregress(np.log(tps[1:]), (np.log(err_time_adh[1:])))[0]
            print('Slope A LinfL2' ,p_err_A)
            plt.loglog(tps, err_time_adh ,label = 'Error adh slope =  %1.2f' %(p_err_A,))
            
            plt.xlabel('Time')
            plt.ylabel('L2 Error')
            plt.title('Time error')
            plt.legend()  
            plt.savefig(rep_figure + 'Error_time_'+ str(mesh_name) +'_test' + str(numtest) + '.png')
            
if Video_file:
     migr.animation_result(Nt,t_display,numtest,mesh_name)            
            
if Latex_file:
    migr.latex_output(single, exact_sol, max_min_rho, errorLinfL2, errorL2H1, error_time,
                 mesh_name, numtest, latex_mesh_name, nom_rho, nom_u, nom_v, nom_adh,
                 scale_x, scale_y, imin, imax, dt, Tmax, Nt, D_rho, D_p, D_adh, a_0, 
                 tau_1, tau_2, omega, beta, gamma, alpha, zeta, eps, delta0, mu,
                 sigma, min_rho_tab,max_rho_tab, t0, t1, t2, t3, M)