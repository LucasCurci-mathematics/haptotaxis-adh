
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 27 17:03:22 2023

@author: lucascurci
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
import manage_integrin_ligand as cfg3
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
 
param = cfg3.load_example(filename)

#Using the exact solution of the equation for calibration if True

exact_sol = param[1]
    
#Biological parameters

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
a_off = param[20]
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
                    +a_on_h1 * (x[:,1] < 50) * (x[:,0] >= 50))
                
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
            
            return (alpha_h0 + (1/20) * (x[:,1] - 25) * (alpha_h1-alpha_h0) * (x[:,1] > 25) * (x[:,1] < 75)  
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
            return (ILmax_h0 * (x[:,1] <= 50) + ILmax_h0 * (x[:,1] > 50) * (x[:,0] < 50)
                    + ILmax_h1 * (x[:,1] > 50) * (x[:,0] >= 50))
                
        if v_band:
            return  (ILmax_v0 * (x[:,0] > 75)  + ILmax_v1 * (x[:,0] <= 75))

        
        if gradient_band:
            return (ILmax_h0 + (1/20) * (x[:,1] - 40) * (ILmax_h1-ILmax_h0) * (x[:,1] > 40) * (x[:,1] < 60)  
                    + (ILmax_h1-ILmax_h0) * (x[:,1] >= 60))
        
        raise ValueError()   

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

imin = param[69]
imax = param[70]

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

#Coefficients for initial condition on p and A

u0 = param[81]
v0 = param[82]
I0 = param[83]
IL0 = param[84]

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
    
    if numtest == param[86]:
        
        expr_rho = param[87]
        expr_u = param[88]
        expr_v = param[89]
        expr_integrin_l = param[90]
        latex_rho = param[91]
        latex_u = param[92]
        latex_v = param[93] 
        latex_integrin_l = param[94]
        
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
        
    ue_expr_integrin_l = gen.parse(expr_integrin_l)

    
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
    
    def ue_integrin_l(t):
        def ue_integrin_l_t(x):
            return eval(gen.ev(ue_expr_integrin_l, T = str(t), X = 'x[..., 0]', Y = 'x[..., 1]'))
        return ue_integrin_l_t
        
    
            
    nom_rho = str("$ \\rho(t,x,y) = $ ") + str(latex_rho)       

    nom_u = str("$u(t,x,y) = $ \n ") + str(latex_u)

    nom_v = str("$v(t,x,y) = $ \n ") + str(latex_v)
    
    nom_integrin = str("$I_{L} (t,x,y) = $ \n ") + str(latex_integrin_l)    
        
#Initial condtion for biological tests
    
if not exact_sol:
    
    def rho_0(x):   
        return  (1/2) -  (1/2) * np.tanh(((x[:,0] - 25) ** 2 + (x[:,1] - 75) ** 2 - r **2) * eps1)
                
    
    def rho_1(x):   
        return  (1/2) -  (1/2) * np.tanh(((x[:,0] - 25) ** 2 + (x[:,1] - 25) ** 2 - r **2) * eps1)
            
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
    
    def u_1(x):
        return u0 * rho_1(x)
    
    def v_1(x):
        return v0 * rho_1(x)
        
    def IL_0(x):         
        return  IL0 * (x[:,0] < 35) * (rho_0(x))  + IL0 * (x[:,0] >= 35) * (rho_0(x))
    
    nom_rho = None
    nom_u = None
    nom_v = None
    nom_integrin = None    
    nom_integrin_l = None
    
    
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
               
def f_integrin_l(u,a_on,IL_max):   
    rho_n = u[0]     
    u_n = u[1]
    v_n = u[2]
    IL_n = u[3]     
    return IL_n + (dt * a_on * ((u_n**2) + (v_n**2)) * rho_n * (1 - (IL_n/IL_max))
                   -dt * d_out * ((1 - rho_n)**2) * IL_n) 

#Sources
   
def source_rho(t,delta):
    
    def s_rho(x):
        
        rho = ue_expr_rho
        u = ue_expr_u
        v = ue_expr_v
        IL = ue_expr_integrin_l
        dt_rho = gen.diff(rho,'T')
        Delta_rho = gen.laplacian(rho,'X', 'Y') 
        dx_rho, dy_rho = gen.gradient(rho, 'X', 'Y')
        
        return eval(gen.ev(dt_rho - D_rho * Delta_rho 
                + (1 - rho) * (delta - rho)* rho * zeta
                + (alpha_0 + alpha * IL) * (u * dx_rho + v * dy_rho), T = str(t), X ='x[..., 0]', Y='x[..., 1]'))
    
    return s_rho
    
def source_u(t):
    
    def s_u(x):
        
        rho = ue_expr_rho
        u = ue_expr_u
        v = ue_expr_v        
        IL = ue_expr_integrin_l
        dt_u = gen.diff(u,'T')
        Delta_u = gen.laplacian(u,'X', 'Y') 
        dx_rho, dy_rho = gen.gradient(rho, 'X', 'Y')
            
        return eval(gen.ev(dt_u - D_p * Delta_u + (tau_1*u + tau_2*(1 - rho) * u) * omega
            + (beta_0 + beta * IL) * (dx_rho) / ((1 + eps * (dx_rho ** 2 + dy_rho ** 2))**(0.5))
            + gamma * (u * dx_rho + v * dy_rho) * u , T = str(t) ,  X='x[..., 0]', Y='x[..., 1]'))
        
    return s_u
    
def source_v(t):    
    
    def s_v(x):
        rho = ue_expr_rho
        u = ue_expr_u
        v = ue_expr_v
        IL = ue_expr_integrin_l
        dt_v = gen.diff(v,'T')
        Delta_v = gen.laplacian(v,'X', 'Y') 
        dx_rho, dy_rho = gen.gradient(rho, 'X', 'Y')
        
        return eval(gen.ev(dt_v - D_p*Delta_v + (tau_1*u + tau_2*(1-rho)*u) * omega
            + (beta_0 + beta * IL) * (dy_rho) / ((1 + eps * (dx_rho**2 + dy_rho**2))**(0.5))
            + gamma * (u * dx_rho + v * dy_rho) * v, T = str(t) ,X='x[..., 0]', Y='x[..., 1]'))
    return s_v
    

def source_integrin_l(t):    
    
    def s_integrin_l(x):
        rho = ue_expr_rho
        u = ue_expr_u
        v = ue_expr_v
        IL = ue_expr_integrin_l
        dt_IL = gen.diff(IL,'T')
        dx_rho, dy_rho = gen.gradient(rho, 'X', 'Y')
      
        return  eval(gen.ev(dt_IL + a_on * rho * ((u**2) + (v**2))  
                            * (1 - (IL/IL_max)) - d_out * ((1-rho)**2)*IL), 
                     T = str(t) , X='x[..., 0]', Y='x[..., 1]')
        
    return s_integrin_l
        
        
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
        D_bnd_integrin_l = ddfv.DDFVnumbering(M,M_bnd(0,M,ue_integrin_l))
        
        
    if not exact_sol:
        
        D_bnd_rho = ddfv.DDFVnumbering(M,M_bnd0(M))
        D_bnd_u = ddfv.DDFVnumbering(M,M_bnd0(M))
        D_bnd_v = ddfv.DDFVnumbering(M,M_bnd0(M))   
        D_bnd_rho1 = ddfv.DDFVnumbering(M,M_bnd0(M))
        D_bnd_u1 = ddfv.DDFVnumbering(M,M_bnd0(M))
        D_bnd_v1 = ddfv.DDFVnumbering(M,M_bnd0(M))   
        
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
    
    phiC_rho1, phiV_rho1, phiC_bnd_rho1, phiV_bnd_rho1 = D_bnd_rho1
    indvert_rho1 = np.where(D_bnd_rho1[1]>-1)[0]
    Nunk_rho1 = M.nvol + len(indvert_rho1)
    
    phiC_u1, phiV_u1, phiC_bnd_u1, phiV_bnd_u1 = D_bnd_u1
    indvert_u1 = np.where(D_bnd_u[1]>-1)[0]
    Nunk_u1 = M.nvol + len(indvert_u1)
    
    phiC_v1, phiV_v1, phiC_bnd_v1, phiV_bnd_v1 = D_bnd_v1
    indvert_v1= np.where(D_bnd_v1[1]>-1)[0]
    Nunk_v1 = M.nvol + len(indvert_v1)
            
    phiC_integrin_l, phiV_integrin_l, phiC_bnd_integrin_l, phiV_bnd_integrin_l = D_bnd_integrin_l
    indvert_integrin_l = np.where(D_bnd_integrin_l[1]>-1)[0]
    Nunk_integrin_l = M.nvol + len(indvert_integrin_l)
    
    #Assembling matrices of diffusion for rho, u, v and A 
    
    if exact_sol:
        row_rho,col_rho,val_rho = ddfv.DDFVlaplace_mat(M, M_bnd(0,M,ue_rho),D_bnd_rho)        
        row_u,col_rho,val_rho = ddfv.DDFVlaplace_mat(M, M_bnd(0,M,ue_u),D_bnd_u)        
        row_v,col_u,val_v = ddfv.DDFVlaplace_mat(M, M_bnd(0,M,ue_v),D_bnd_v)     
        
    if not exact_sol:
        row_rho,col_rho,val_rho = ddfv.DDFVlaplace_mat(M, M_bnd0(M),D_bnd_rho)
        row_u,col_u,val_u = ddfv.DDFVlaplace_mat(M, M_bnd0(M),D_bnd_u)
        row_v,col_v,val_v = ddfv.DDFVlaplace_mat(M, M_bnd0(M),D_bnd_v)        
        
        row_rho1,col_rho1,val_rho1 = ddfv.DDFVlaplace_mat(M, M_bnd0(M),D_bnd_rho1)
        row_u1,col_u1,val_u1 = ddfv.DDFVlaplace_mat(M, M_bnd0(M),D_bnd_u1)
        row_v1,col_v1,val_v1 = ddfv.DDFVlaplace_mat(M, M_bnd0(M),D_bnd_v1)
        
        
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
    
    
    row1_rho1, col1_rho1, val1_rho1 = ddfv.DDFVvolume(M , D_bnd_rho1 , q)
    row1_u1, col1_u1, val1_u1 = ddfv.DDFVvolume(M , D_bnd_u1 , q)
    row1_v1, col1_v1, val1_v1 = ddfv.DDFVvolume(M , D_bnd_v1 , q)
        
    row_rho1 = np.concatenate((row_rho1,row1_rho1))
    col_rho1 = np.concatenate((col_rho1,col1_rho1))
    
    val_rho1 = np.concatenate((dt*D_rho*val_rho1,val1_rho1))
    A_rho1 = spsp.csr_matrix((val_rho1, (row_rho1, col_rho1)),shape=(Nunk_rho1,Nunk_rho1))
    
    row_u1 = np.concatenate((row_u1,row1_u1))
    col_u1 = np.concatenate((col_u1,col1_u1))
    
    val_u1 = np.concatenate((dt*D_p*val_u1,val1_u1))
    A_u1 = spsp.csr_matrix((val_u, (row_u1, col_u1)),shape=(Nunk_u1,Nunk_u1))
    
    row_v1 = np.concatenate((row_v1,row1_v1))
    col_v1 = np.concatenate((col_v1,col1_v1))
    
    val_v1 = np.concatenate((dt*D_p*val_v1,val1_v1))
    A_v1 = spsp.csr_matrix((val_v1, (row_v1, col_v1)),shape=(Nunk_v,Nunk_v))
                      
    # Initialisation
    
    if exact_sol:
    
        u_rho = M.discretize(ue_rho(0))
        u_u = M.discretize(ue_u(0))
        u_v = M.discretize(ue_v(0)) 
        u_integrin_l = M.discretize(ue_integrin_l(0))           
    
    if not exact_sol:
        
        u_rho = M.discretize(rho_0)
        u_u = M.discretize(u_0)
        u_v = M.discretize(v_0)   
        
        u_rho1 = M.discretize(rho_1)
        u_u1 = M.discretize(u_1)
        u_v1 = M.discretize(v_1)           

        u_integrin_l = M.discretize(IL_0)
        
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
    
    uf_rho1 = np.zeros(Nunk_rho1)
    uf_rho1[phiC_rho1] = u_rho1[phiC_rho1]
    uf_rho1[phiV_rho1[indvert_rho1]] = u_rho1[M.nvol + indvert_rho1]
    
    uf_u1 = np.zeros(Nunk_u1)
    uf_u1[phiC_u1] = u_u1[phiC_u1]
    uf_u1[phiV_u1[indvert_u1]] = u_u1[M.nvol + indvert_u1]
    
    uf_v1 = np.zeros(Nunk_v1)
    uf_v1[phiC_v1] = u_v1[phiC_v1]
    uf_v1[phiV_v[indvert_v]] = u_v[M.nvol + indvert_v]
        
    uf_integrin_l = np.zeros(Nunk_integrin_l)
    uf_integrin_l[phiC_integrin_l] = u_integrin_l[phiC_integrin_l]
    uf_integrin_l[phiV_integrin_l[indvert_integrin_l]] = u_integrin_l[M.nvol + indvert_integrin_l]
        
    grad_rho = M.grad_tau(u_rho , D_bnd_rho)    
    
    grad_rho1 = M.grad_tau(u_rho1 , D_bnd_rho1)
    
    uf_aux = np.array([uf_rho, uf_u, uf_v, uf_integrin_l, grad_rho[:,0],grad_rho[:,1]])    
    
    uf_aux1 = np.array([uf_rho1, uf_u1, uf_v1, uf_integrin_l, grad_rho1[:,0],grad_rho1[:,1]])
    
    #Initial center of mass

    cell_bar_x = np.zeros(Nt)
    cell_bar_y = np.copy(cell_bar_x)
    Integrin_l_max = np.copy(cell_bar_x)
    
    cell_bar_x[0] = (0.5 * np.sum(M.volp * M.centres[:,0] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol])
                    + 0.5 * np.sum(M.vold * M.vert[:,0] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))
    
    cell_bar_y[0] = (0.5 * np.sum(M.volp * M.centres[:,1] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol]) 
                    + 0.5 * np.sum(M.vold * M.vert[:,1] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))  
    
    Integrin_l_max[0] = IL0
        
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
            
    #Max and min of rho at time t = 0
    
    if max_min_rho:
        
        max_rho = max(u_rho)
        min_rho = min(u_rho)
        
    if single:    
        
        cpt = 0
        if Test_a_on:
            cpt+=1
        if Test_alpha:
            cpt+=1
        if Test_beta:
            cpt+=1
        if Test_sigma:
            cpt+=1
        if Test_ILmax:
            cpt+=1
            
        if cpt > 1:
            raise ValueError('Cannot display two or more space-dependant parameter')
            
        if grad_adh_plot:      
            #Ploting numerical solution at time t = 0 if a single mesh is tested with gradient_adhesion
            figtitle='t=%0.2f'%tps[0]
            if Test_a_on and not(Test_ILmax) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
                migr.affichesol_integrin_ligand_logistique(M,u_rho, u_integrin_l , u_u , u_v ,a_on,  cell_bar_x[0],
                                    cell_bar_y[0],figtitle, cmap, grad_adh_plot=True, split=False, title_band='Level of $a_{on}$')           

            if Test_ILmax and not(Test_a_on) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):            
                migr.affichesol_integrin_ligand_logistique(M, u_rho + u_rho1, u_integrin_l , u_u + u_u1 , u_v + u_v1 , IL_max, cell_bar_x[0],
                                    cell_bar_y[0],figtitle, cmap, grad_adh_plot=True, split=False, title_band='Level of ligand')       
                        
            if Test_alpha and not(Test_ILmax) and not(Test_a_on) and not(Test_beta) and not(Test_sigma):          
                migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , alpha, cell_bar_x[0],
                                    cell_bar_y[0],figtitle, cmap, grad_adh_plot=True, split=False, title_band='Level of alpha')                
                
            if Test_beta and not(Test_ILmax) and not(Test_a_on)  and not(Test_alpha) and not(Test_sigma):            
                migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , beta, cell_bar_x[0],
                                    cell_bar_y[0],figtitle, cmap, grad_adh_plot=True, split=False, title_band='Level of beta')                 
            
            if Test_sigma and not(Test_ILmax) and not(Test_a_on) and not(Test_alpha) and not(Test_beta):            
                migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , sigma, cell_bar_x[0],
                                    cell_bar_y[0],figtitle, cmap, grad_adh_plot=True, split=False, title_band='Level of sigma')          
                
            if not(Test_ILmax) and not(Test_a_on) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
                migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , None , cell_bar_x[0],
                                    cell_bar_y[0],figtitle, cmap, split=False)   
                        
                        
            ##### En construction : prise en compte de deux paramètre ou plus en simultané 
                        
            plt.savefig(rep_figure +'Solution_rho_adh_gradient_time_' + str(0) + '_' + str(mesh_name) +'_test' + str(numtest) + '.png')
            
        
        #Ploting numerical solution at time t = 0 if a single mesh is tested
        figtitle='t=%0.2f'%tps[0]
        if Test_a_on and not(Test_ILmax) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
            migr.affichesol_integrin_ligand_logistique(M,u_rho, u_integrin_l , u_u , u_v ,a_on,  cell_bar_x[0],
                                cell_bar_y[0],figtitle, cmap, split=False, title_band='Level of $a_{on}$')            
            
        if Test_ILmax and not(Test_a_on) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):            
            migr.affichesol_integrin_ligand_logistique(M, u_rho + u_rho1, u_integrin_l , u_u + u_u1 , u_v + u_v1 , IL_max, cell_bar_x[0],
                                cell_bar_y[0],figtitle, cmap, split=False, title_band='Level of ligands')       
                    
        if Test_alpha and not(Test_ILmax) and not(Test_a_on) and not(Test_beta) and not(Test_sigma):          
            migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , alpha, cell_bar_x[0],
                                cell_bar_y[0],figtitle, cmap, split=False, title_band='Level of alpha')                
            
        if Test_beta and not(Test_ILmax) and not(Test_a_on)  and not(Test_alpha) and not(Test_sigma):            
            migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , beta, cell_bar_x[0],
                                cell_bar_y[0],figtitle, cmap, split=False, title_band='Level of beta')                 
        
        if Test_sigma and not(Test_ILmax) and not(Test_a_on) and not(Test_alpha) and not(Test_beta):            
            migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , sigma, cell_bar_x[0],
                                cell_bar_y[0],figtitle, cmap, split=False, title_band='Level of sigma')          
            
        if not(Test_ILmax) and not(Test_a_on) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
            migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , None , cell_bar_x[0],
                                cell_bar_y[0],figtitle, cmap, split=False)   
                        
    ##### En construction : prise en compte de deux paramètre ou plus en simultané 
            
        plt.savefig(rep_figure +'Solution_rho_adh_time_' + str(0) + '_' + str(mesh_name) +'_test' + str(numtest) + '.png')
        
    print('Number of unknowns rho',Nunk_rho)
    print('Number of unknowns u',Nunk_u)
    print('Number of unknowns v',Nunk_v)
    print('Number of unknowns integrin linked',Nunk_integrin_l)
        
    #Exact solution at initial time t = 0
    if exact_sol: 
           
        uexa_rho = M.discretize(ue_rho(0))
        uexa_u = M.discretize(ue_u(0))
        uexa_v = M.discretize(ue_v(0))   
        uexa_integrin_l = M.discretize(ue_integrin_l(0))
        
        delta_exa = (delta0 + mu * 0.5 * np.sum(M.volp * uexa_rho[: M.nvol]) 
                    + mu * 0.5 * np.sum(M.vold * uexa_rho[M.nvol :M.nvol+ M.nvert]))    
        
        if errorLinfL2:
            
            #Initial error
            
            e_rho_all = M.norm(u_rho - uexa_rho,'mesh')
            e_u_all = M.norm(u_u - uexa_u,'mesh')
            e_v_all = M.norm(u_v - uexa_v,'mesh')          
            e_integrin_l_all = M.norm(u_integrin_l - uexa_integrin_l,'mesh')    
            e_integrin_l_all = M.norm(u_integrin_l - uexa_integrin_l,'mesh')
    
        if errorL2H1:
            
            #Initial error        
            
            e1_rho_all = dt * M.h1norm(u_rho - uexa_rho)**2
            e1_u_all = dt * M.h1norm(u_u - uexa_u)**2
            e1_v_all = dt * M.h1norm(u_v - uexa_v)**2        
            e1_integrin_l_all = dt * M.h1norm(u_integrin_l - uexa_integrin_l)**2            
            e1_integrin_l_all = dt * M.h1norm(u_integrin_l - uexa_integrin_l)**2
            
        if error_time:
            err_time_rho = np.zeros(Nt)    # Creation du vecteur d'erreur en temps
            err_time_u = np.zeros(Nt)    # Creation du vecteur d'erreur en temps
            err_time_v = np.zeros(Nt)    # Creation du vecteur d'erreur en temps        
            err_time_integrin_l = np.zeros(Nt)    # Creation du vecteur d'erreur en temps
    
            
            err_time_rho[0] =  M.norm(u_rho - uexa_rho,'mesh')
            err_time_u[0] =  M.norm(u_u - uexa_u,'mesh')
            err_time_v[0] =  M.norm(u_v - uexa_v,'mesh')       
            err_time_integrin_l[0] =  M.norm(u_integrin_l - uexa_integrin_l,'mesh')
              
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
                
                
                delta1= (delta0 + mu * 0.5 * np.sum(M.volp * u_rho1[: M.nvol]) 
                        + mu * 0.5 * np.sum(M.vold * u_rho1[M.nvol :M.nvol+ M.nvert]) 
                        - mu * np.pi*(r**2) - sigma * (uf_u1**2 + uf_v1**2))     
                
                
                rrhs_rho, drhs_rho = ddfv.DDFVvolume_term_parameter(M, f_AC, uf_aux, D_bnd_rho, delta,alpha)
                
                rrhs_rho1, drhs_rho1 = ddfv.DDFVvolume_term_parameter(M, f_AC, uf_aux1, D_bnd_rho1, delta1,alpha)
                
                
            if Test_sigma and Test_alpha:
                
                delta = (delta0 + mu * 0.5 * np.sum(M.volp * u_rho[: M.nvol]) 
                        + mu * 0.5 * np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]) 
                        - mu * np.pi*(r**2) - sigma * (uf_u**2 + uf_v**2))                
                
                rrhs_rho, drhs_rho = ddfv.DDFVvolume_term_parameter(M, f_AC, uf_aux, D_bnd_rho, delta,alphaf)                

        b_rho = spsp.csc_matrix((drhs_rho, (rrhs_rho, np.zeros(rrhs_rho.shape, dtype='int'))),
                            shape=(Nunk_rho, 1))  
                
        b_rho1 = spsp.csc_matrix((drhs_rho1, (rrhs_rho1, np.zeros(rrhs_rho1.shape, dtype='int'))),
                            shape=(Nunk_rho1, 1))        
                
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
                
                rrhs_u1, drhs_u1 = ddfv.DDFVvolume_term_parameter(M, f_act_u, uf_aux1, D_bnd_u1,beta)

        b_u = spsp.csc_matrix((drhs_u, (rrhs_u, np.zeros(rrhs_u.shape, dtype='int'))),
                            shape=(Nunk_u, 1))
        
        b_u1 = spsp.csc_matrix((drhs_u1, (rrhs_u1, np.zeros(rrhs_u1.shape, dtype='int'))),
                            shape=(Nunk_u1, 1))
        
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
                
                
                rrhs_v1, drhs_v1 = ddfv.DDFVvolume_term_parameter(M, f_act_v, uf_aux1, D_bnd_v1,beta)
                            
        b_v = spsp.csc_matrix((drhs_v, (rrhs_v, np.zeros(rrhs_v.shape, dtype='int'))),
                            shape=(Nunk_v, 1))
        b_v1 = spsp.csc_matrix((drhs_v1, (rrhs_v1, np.zeros(rrhs_v1.shape, dtype='int'))),
                            shape=(Nunk_v1, 1))
        
        #Assembling RHS for IL
        if exact_sol:
                                  
            rrhs_integrin_l,drhs_integrin_l = ddfv.DDFVsource(M,source_integrin_l(n*dt) , D_bnd_integrin_l)
            rrhs_integrin_l2, drhs_integrin_l2 = ddfv.DDFVvolume_term_parameter(M, f_integrin_l, uf_aux, D_bnd_integrin_l)   
                                     
            rrhs_integrin_l = np.concatenate((rrhs_integrin_l, rrhs_integrin_l2))
            drhs_integrin_l = np.concatenate((dt*drhs_integrin_l,drhs_integrin_l2))
                
        if not exact_sol:            
            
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
        
        uf_rho1 = spla.spsolve(A_rho1, b_rho1)
        uf_u1 = spla.spsolve(A_u1, b_u1)
        uf_v1 = spla.spsolve(A_v1, b_v1)
        uf_integrin_l = b_integrin_l
          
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
            u_integrin_l = ddfv.reconstructsol(M,uf_integrin_l,M_bnd((n+1)*dt,M,ue_integrin_l),D_bnd_integrin_l)
            
        if not exact_sol:
            
            u_rho = ddfv.reconstructsol(M,uf_rho,M_bnd0(M),D_bnd_rho)
            u_u = ddfv.reconstructsol(M,uf_u,M_bnd0(M),D_bnd_u)
            u_v = ddfv.reconstructsol(M,uf_v,M_bnd0(M),D_bnd_v)            
            
            
            u_rho1 = ddfv.reconstructsol(M,uf_rho1,M_bnd0(M),D_bnd_rho1)
            u_u1 = ddfv.reconstructsol(M,uf_u1,M_bnd0(M),D_bnd_u1)
            u_v1 = ddfv.reconstructsol(M,uf_v1,M_bnd0(M),D_bnd_v1)
            
            u_integrin_l = ddfv.reconstructsol(M,uf_integrin_l,M_bnd0(M),D_bnd_integrin_l)    
        
        #Exact solution
        if exact_sol:   
            
            uexa_rho = M.discretize(ue_rho((n+1)*dt))
            uexa_u = M.discretize(ue_u((n+1)*dt))
            uexa_v = M.discretize(ue_v((n+1)*dt))
            uexa_integrin_l = M.discretize(ue_integrin_l((n+1)*dt))
            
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
        uf_aux = np.array([uf_rho, uf_u, uf_v, uf_integrin_l, grad_rho[:,0],grad_rho[:,1]])
        
        
        grad_rho1 = M.grad_tau(u_rho1,D_bnd_rho1)
        uf_aux1 = np.array([uf_rho1, uf_u1, uf_v1, uf_integrin_l, grad_rho1[:,0],grad_rho1[:,1]])
        

        #Cell mass center
        
        cell_bar_x[n+1] = (0.5 * np.sum(M.volp * M.centres[:,0] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol])
                    + 0.5 * np.sum(M.vold * M.vert[:,0] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))

        
        cell_bar_y[n+1] = (0.5 * np.sum(M.volp * M.centres[:,1] * u_rho[: M.nvol]) / np.sum(M.volp * u_rho[: M.nvol]) 
                    + 0.5 * np.sum(M.vold * M.vert[:,1] * u_rho[M.nvol :M.nvol+ M.nvert]) / np.sum(M.vold * u_rho[M.nvol :M.nvol+ M.nvert]))  
                        
        Integrin_l_max[n+1] = max(u_integrin_l)
        
        if exact_sol: 
        
            if errorLinfL2 :        
                
                #Computation of errors LinfL2   
                e_rho_all = max(e_rho_all , M.norm(u_rho - uexa_rho,'mesh'))    
                e_u_all = max(e_u_all , M.norm(u_u - uexa_u,'mesh'))    
                e_v_all = max(e_v_all , M.norm(u_v - uexa_v,'mesh'))
                e_integrin_l_all =  max(e_integrin_l_all , M.norm(u_integrin_l - uexa_integrin_l,'mesh'))
                
            if errorL2H1 :       
                
                #Computation of errors L2H1
                e1_rho_all = e1_rho_all + dt * M.h1norm(u_rho - uexa_rho)**2
                e1_u_all = e1_u_all + dt * M.h1norm(u_u - uexa_u)**2
                e1_v_all = e1_v_all + dt * M.h1norm(u_v - uexa_v)**2
                e1_integrin_l_all =  e1_integrin_l_all + dt * M.h1norm(u_integrin_l - uexa_integrin_l)**2                   
                err_time_integrin_l[n+1] =  M.norm(u_integrin_l - uexa_integrin_l,'mesh')
                
            
        if single:   
                        
            if exact_sol:             
                err_time_rho[n+1] =  M.norm(u_rho - uexa_rho,'mesh')
                err_time_u[n+1] =  M.norm(u_u - uexa_u,'mesh')
                err_time_v[n+1] =  M.norm(u_v - uexa_v,'mesh')
                err_time_integrin_l[n+1] =  M.norm(u_integrin_l - uexa_integrin_l,'mesh')
                
                if (n == Nt - 2):
                
                #Print the errors at the last time step              
                
                    if errorLinfL2:
                        print('Error rho mesh LinfL2' , e_rho_all)
                        print('Error u mesh LinfL2' , e_u_all)
                        print('Error v mesh LinfL2' , e_v_all)
                        print('Error integrin linked mesh LinfL2' , e_integrin_l_all)    
                        
                    if errorL2H1:
                        print('Error rho mesh L2H1' , np.sqrt(e1_rho_all))
                        print('Error u mesh L2H1' , np.sqrt(e1_u_all))
                        print('Error v mesh L2H1' , np.sqrt(e1_v_all))
                        print('Error integrin linked mesh L2H1' ,np.sqrt(e1_integrin_l_all))    
                        
                                            
            #Plot the numerical solution at every time step if a single mesh is tested         
            
            if (n+1) in{1,2,3,4,5} or (n+1) % t_display == 0:
                
                figtitle='t=%0.3f'%tps[n+1]   
                if Test_a_on and not(Test_ILmax) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
                    migr.affichesol_integrin_ligand_logistique(M,u_rho, u_integrin_l , u_u , u_v , a_on, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of $a_{on}$')
                    
                if Test_ILmax and not(Test_a_on) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):                   
                    migr.affichesol_integrin_ligand_logistique(M, u_rho + u_rho1, u_integrin_l , u_u + u_u1 , u_v + u_v1  , IL_max , cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of ligand')
                    
                if Test_alpha and not(Test_a_on) and not(Test_beta) and not(Test_sigma) and not(Test_ILmax):  
                    migr.affichesol_integrin_ligand_logistique(M,u_rho, u_integrin_l , u_u , u_v , alpha, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of alpha')    

                    
                if Test_beta and not(Test_ILmax) and not(Test_a_on) and not(Test_alpha) and not(Test_sigma):  
                    migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , beta, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of beta')    
                    
                if Test_sigma and not(Test_ILmax) and not(Test_a_on) and not(Test_alpha) and not(Test_beta):  
                    migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , sigma, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of sigma')    
                
                if not(Test_ILmax) and not(Test_a_on) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
                    migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , None, cell_bar_x[n],
                                        cell_bar_y[n],figtitle, cmap, split=False, timelapse=1)
                                        
                    
    ##### En construction : prise en compte de deux paramètre ou plus en simultané 
                                        
                    
            if (n+1) in{1,2,3,4,5} or (n+1) % t_display == 0:
                plt.savefig(rep_figure +'Solution_rho_adh_time_' + str(int(kprime)) 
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
            data_files.append(n)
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
                        print('Error integrin linked mesh LinfL2' , e_integrin_l_all)    
                        errLinfL2[k] = np.array([e_rho_all, e_u_all, e_v_all,
                                                 e_integrin_l_all])
                        
                    if errorL2H1:
                        print('Error rho mesh L2H1' , np.sqrt(e1_rho_all))
                        print('Error u mesh L2H1' , np.sqrt(e1_u_all))
                        print('Error v mesh L2H1' , np.sqrt(e1_v_all))
                        print('Error integrin linked mesh L2H1' ,np.sqrt(e1_integrin_l_all)) 
                        errL2H1[k] = np.array([np.sqrt(e1_rho_all), np.sqrt(e1_u_all), 
                                               np.sqrt(e1_v_all), np.sqrt(e_integrin_l_all)])
                    
                figtitle='t=%0.3f'%tps[n+1]

                if Test_a_on and not(Test_ILmax) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
                    migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v ,a_on, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of $a_{on}$')
                    
                if Test_ILmax and not(Test_a_on) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):                   
                    migr.affichesol_integrin_ligand_logistique(M, u_rho + u_rho1, u_integrin_l , u_u + u_u1 , u_v + u_v1  , IL_max , cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of ligand')
                    
                if Test_alpha and not(Test_ILmax) and not(Test_a_on) and not(Test_beta) and not(Test_sigma):  
                    migr.affichesol_integrin_ligand_logistique(M, u_rho, u_integrin_l , u_u , u_v , alpha, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of alpha')    
                    
                if Test_beta and not(Test_ILmax) and not(Test_a_on) and not(Test_alpha) and not(Test_sigma):  
                    migr.affichesol_integrin_ligand_logistique(M, u_rho , u_integrin_l , u_u , u_v , beta, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of beta')    
                    
                if Test_sigma and not(Test_ILmax) and not(Test_a_on) and not(Test_alpha) and not(Test_beta):  
                    migr.affichesol_integrin_ligand_logistique(M, u_rho , u_integrin_l , u_u , u_v , sigma, cell_bar_x[n] , 
                                    cell_bar_y[n], figtitle, cmap, split=False , timelapse=1,
                                    title_band='Level of sigma')    
                    
                if not(Test_ILmax) and not(Test_a_on) and not(Test_alpha) and not(Test_beta) and not(Test_sigma):
                    migr.affichesol_integrin_ligand_logistique(M, u_integrin_l , u_u , u_v , None, cell_bar_x[n],
                                        cell_bar_y[n],figtitle, cmap, split=False, timelapse=1)                                       
                    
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
            
            p_err_I = stats.linregress(np.log(mesh_size), np.log(errLinfL2.T[3]))[0]
            print('Slope I LinfL2' ,p_err_I)
            plt.loglog(mesh_size,(errLinfL2).T[3],label = 'Error integrin slope =  %1.2f' %(p_err_I,))            
            
            p_err_IL = stats.linregress(np.log(mesh_size), np.log(errLinfL2.T[4]))[0]
            print('Slope IL LinfL2' ,p_err_IL)
            plt.loglog(mesh_size,(errLinfL2).T[4],label = 'Error adh linked slope =  %1.2f' %(p_err_IL,))
            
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
            
            p_err_integrin = stats.linregress(np.log(mesh_size), np.log(errL2H1.T[3]))[0]
            print('Slope I L2H1' , p_err_I)
            plt.loglog(mesh_size,(errL2H1).T[3],label = 'Error I slope =  %1.2f' %(p_err_I,))            
            
            p_err_IL = stats.linregress(np.log(mesh_size), np.log(errL2H1.T[4]))[0]
            print('Slope IL L2H1' , p_err_IL)
            plt.loglog(mesh_size,(errL2H1).T[4],label = 'Error adh linked slope =  %1.2f' %(p_err_IL,))         
            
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
                  
            p_err_IL = stats.linregress(np.log(tps[1:]), (np.log(err_time_integrin_l[1:])))[0]
            print('Slope IL LinfL2' ,p_err_IL)
            plt.loglog(tps, err_time_integrin_l ,label = 'Error adh linked slope =  %1.2f' %(p_err_IL,))      
            
            plt.xlabel('Time')
            plt.ylabel('L2 Error')
            plt.title('Time error')
            plt.legend()  
            plt.savefig(rep_figure + 'Error_time_'+ str(mesh_name) +'_test' + str(numtest) + '.png')
            
if Video_file:
    migr.animation_result_init(Nt,t_display,numtest,mesh_name)            
            
if Latex_file:
    migr.latex_output(single, exact_sol, max_min_rho, errorLinfL2, errorL2H1, error_time,
                 mesh_name, numtest, latex_mesh_name, nom_rho, nom_u, nom_v, nom_integrin,
                 scale_x, scale_y, imin, imax, dt, Tmax, Nt, D_rho, D_p, a_on, tau_1,
                 tau_2, omega, beta, gamma, alpha, zeta, eps, delta0, mu,
                 sigma, min_rho_tab,max_rho_tab, t0, t1, t2, t3, M)
            
#t_stop = perf_counter()
#print(t_stop-t_start)



