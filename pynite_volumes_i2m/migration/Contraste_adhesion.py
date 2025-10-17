#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 24 22:30:58 2024

@author: lcurci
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
test_ligandmax = True
test_ligandmax_aon = False
test_aon = False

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

def IPA(nametest,rep_res,test_time=50.0):
        
    rep_result = ('../../../../Migration/Resultats_numeriques/Results/Test_migration_minimal'+ 
                  '/Test_migration_integrin/Test_couplage_propulsion/' + str(rep_res))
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


def IPA_aon(nametest,rep_res,test_time=50.0):
        
    rep_result = ('../../../../Migration/Resultats_numeriques/Results/Test_migration_minimal'+ 
                  '/Test_migration_integrin/Test_couplage_propulsion/' + str(rep_res))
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
       
    return  50  - cell_bar_y[int(test_time*100)] 



def CA(nametest,rep_res):
    rep_result = ('../../../../Migration/Resultats_numeriques/Results/Test_migration_minimal'+ 
                  '/Test_migration_integrin/Test_couplage_propulsion/' + str(rep_res))
    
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
    Test_a_on, Test_alpha, Test_beta, Test_sigma, Test_ILmax) = postreatment_datas_integrin(data_names ,nametest,1.0,rep_result)
        
    return (max(IL_max) - min(IL_max)) / (max(IL_max))   

def CA_aon(nametest,rep_res):
    
    rep_result = ('../../../../Migration/Resultats_numeriques/Results/Test_migration_minimal'+ 
                  '/Test_migration_integrin/Test_couplage_propulsion/'+str(rep_res))
    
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
    Test_a_on, Test_alpha, Test_beta, Test_sigma, Test_ILmax) = postreatment_datas_integrin(data_names ,nametest,1.0,rep_result)

    return (max(a_on) - min(a_on)) / (max(a_on))   


#####Imax

I1 = ['Test_ligand_mix=10_10','Test_ligand_mix=10_8','Test_ligand_mix=10_6',
      'Test_ligand_mix=10_5','Test_ligand_mix=10_4','Test_ligand_mix=10_2',
      'Test_ligand_mix=10_1','Test_ligand_mix=10_0.8','Test_ligand_mix=10_0.6',
      'Test_ligand_mix=10_0.5','Test_ligand_mix=10_0.4','Test_ligand_mix=10_0.2',
      'Test_ligand_mix=10_0.1','Test_ligand_mix=10_0.08','Test_ligand_mix=10_0.06',
      'Test_ligand_mix=10_0.05','Test_ligand_mix=10_0.04','Test_ligand_mix=10_0.02',
      'Test_ligand_mix=10_0.01', 'Test_ligand_mix=10_0.008','Test_ligand_mix=10_0.006', 
      'Test_ligand_mix=10_0.005', 'Test_ligand_mix=10_0.004','Test_ligand_mix=10_0.002',
      'Test_ligand_mix=10_0.001','Test_ligand_mix=10_0.0008', 'Test_ligand_mix=10_0.0006',      
      'Test_ligand_mix=10_0.0005', 'Test_ligand_mix=10_0.0004','Test_ligand_mix=10_0.0002',
       'Test_ligand_mix=10_0.0001']

I2 = ['Test_ligand_mix=0.05_0.05','Test_ligand_mix=0.05_0.04','Test_ligand_mix=0.05_0.03',
      'Test_ligand_mix=0.05_0.02','Test_ligand_mix=0.05_0.01','Test_ligand_mix=0.05_0.008',
      'Test_ligand_mix=0.05_0.006','Test_ligand_mix=0.05_0.004', 'Test_ligand_mix=0.05_0.002',
      'Test_ligand_mix=0.05_0.001','Test_ligand_mix=0.05_0.0008','Test_ligand_mix=0.05_0.0006',
      'Test_ligand_mix=0.05_0.0004','Test_ligand_mix=0.05_0.0002','Test_ligand_mix=0.05_0.0001',
      'Test_ligand_mix=0.05_0.00008','Test_ligand_mix=0.05_0.00006']

I3 = ['Test_ligand_mix=0.01_0.01','Test_ligand_mix=0.01_0.008','Test_ligand_mix=0.01_0.006',
       'Test_ligand_mix=0.01_0.004','Test_ligand_mix=0.01_0.002','Test_ligand_mix=0.01_0.001',
       'Test_ligand_mix=0.01_0.0008','Test_ligand_mix=0.01_0.0006','Test_ligand_mix=0.01_0.0004',
       'Test_ligand_mix=0.01_0.0002','Test_ligand_mix=0.01_0.0001','Test_ligand_mix=0.01_0.00008',
       'Test_ligand_mix=0.01_0.00006']

I4 = ['Test_ligand_mix=0.1_0.08','Test_ligand_mix=0.1_0.06','Test_ligand_mix=0.1_0.02',
       'Test_ligand_mix=0.1_0.01','Test_ligand_mix=0.1_0.005','Test_ligand_mix=0.1_0.001',
       'Test_ligand_mix=0.1_0.0005','Test_ligand_mix=0.1_0.0001','Test_ligand_mix=0.1_0.00005']

I5 = ['Test_ligand_mix=1_0.99'  ,'Test_ligand_mix=1_0.95'  ,'Test_ligand_mix=1_0.9',
      'Test_ligand_mix=1_0.8'   ,'Test_ligand_mix=1_0.7'   ,'Test_ligand_mix=1_0.6',
      'Test_ligand_mix=1_0.5'   ,'Test_ligand_mix=1_0.4'   , 'Test_ligand_mix=1_0.3',
      'Test_ligand_mix=1_0.2'   ,'Test_ligand_mix=1_0.1'   ,'Test_ligand_mix=1_0.08',
      'Test_ligand_mix=1_0.06'  ,'Test_ligand_mix=1_0.05'  ,'Test_ligand_mix=1_0.04',
      'Test_ligand_mix=1_0.03'  ,'Test_ligand_mix=1_0.02'  ,'Test_ligand_mix=1_0.01',
      'Test_ligand_mix=1_0.008' ,'Test_ligand_mix=1_0.006' ,'Test_ligand_mix=1_0.005', 
      'Test_ligand_mix=1_0.004' ,'Test_ligand_mix=1_0.002' ,'Test_ligand_mix=1_0.001',
      'Test_ligand_mix=1_0.0008','Test_ligand_mix=1_0.0006', 'Test_ligand_mix=1_0.0005']


I5bis = ['Test_ligand_mix=1_0.99'  ,'Test_ligand_mix=1_0.95'  ,'Test_ligand_mix=1_0.9'  ,
      'Test_ligand_mix=1_0.8'   ,'Test_ligand_mix=1_0.7'   ,'Test_ligand_mix=1_0.6'  ,
      'Test_ligand_mix=1_0.5'   ,'Test_ligand_mix=1_0.4'   ,'Test_ligand_mix=1_0.3'  ,
      'Test_ligand_mix=1_0.2'   ,'Test_ligand_mix=1_0.1'   ,'Test_ligand_mix=1_0.05' ,
      'Test_ligand_mix=1_0.01'  ,'Test_ligand_mix=1_0.005' ,'Test_ligand_mix=1_0.001',
      'Test_ligand_mix=1_0.0005']

####aon

A1 = ['Test_aon_mix=0.1_0.099','Test_aon_mix=0.1_0.095','Test_aon_mix=0.1_0.09',
      'Test_aon_mix=0.1_0.08','Test_aon_mix=0.1_0.07','Test_aon_mix=0.1_0.06',
      'Test_aon_mix=0.1_0.05','Test_aon_mix=0.1_0.04','Test_aon_mix=0.1_0.03',
      'Test_aon_mix=0.1_0.02','Test_aon_mix=0.1_0.01','Test_aon_mix=0.1_0.009',
      'Test_aon_mix=0.1_0.008','Test_aon_mix=0.1_0.007','Test_aon_mix=0.1_0.006',
      'Test_aon_mix=0.1_0.005','Test_aon_mix=0.1_0.004','Test_aon_mix=0.1_0.003',
      'Test_aon_mix=0.1_0.002','Test_aon_mix=0.1_0.001','Test_aon_mix=0.1_0.0008',
      'Test_aon_mix=0.1_0.0006','Test_aon_mix=0.1_0.0005']

A2 = ['Test_aon_mix=0.01_0.0098','Test_aon_mix=0.01_0.009','Test_aon_mix=0.01_0.008',
        'Test_aon_mix=0.01_0.007','Test_aon_mix=0.01_0.006','Test_aon_mix=0.01_0.005',
        'Test_aon_mix=0.01_0.004','Test_aon_mix=0.01_0.003','Test_aon_mix=0.01_0.002',
        'Test_aon_mix=0.01_0.001','Test_aon_mix=0.01_0.0005','Test_aon_mix=0.01_0.0001']

if test_ligandmax:            
    
    X1 = np.zeros(len(I1))
    Y1 = np.zeros(len(I1))
    
    for i in range(len(I1)):
        X1[i] = CA(I1[i],'Test_Imax/Test_bande/a_on=0.01/Ligand_max=10')
        Y1[i] = IPA(I1[i],'Test_Imax/Test_bande/a_on=0.01/Ligand_max=10')
        
    X2 = np.zeros(len(I2))
    Y2 = np.zeros(len(I2))
    
    for i in range(len(I2)):
        X2[i] = CA(I2[i],'Test_Imax/Test_bande/a_on=0.01/Ligand_max=0.05')
        Y2[i] = IPA(I2[i],'Test_Imax/Test_bande/a_on=0.01/Ligand_max=0.05')
        
    X3 = np.zeros(len(I3))
    
    Y3 = np.zeros(len(I3))
    
    for i in range(len(I3)):
        X3[i] = CA(I3[i],'Test_Imax/Test_bande/a_on=0.01/Ligand_max=0.01')
        Y3[i] = IPA(I3[i],'Test_Imax/Test_bande/a_on=0.01/Ligand_max=0.01')    
        
    X4 = np.zeros(len(I4))
    
    Y4 = np.zeros(len(I4))
    
    for i in range(len(I4)):
        X4[i] = CA(I4[i],'Test_Imax/Test_bande/a_on=0.01/Ligand_max=0.1')
        Y4[i] = IPA(I4[i],'Test_Imax/Test_bande/a_on=0.01/Ligand_max=0.1')

    X5 = np.zeros(len(I5))
    
    Y5 = np.zeros(len(I5))
    
    for i in range(len(I5)):
        X5[i] = CA(I5[i],'Test_Imax/Test_bande/a_on=0.01/Ligand_max=1')
        Y5[i] = IPA(I5[i],'Test_Imax/Test_bande/a_on=0.01/Ligand_max=1')        
    
    plt.plot(X1,Y1,linewidth=5,label='$I_{max}^h=10$')    
    plt.plot(X5,Y5,linewidth=5,label='$I_{max}^h=1$')
    plt.plot(X2,Y2,linewidth=5,label='$I_{max}^h=0.05$')
    plt.plot(X3,Y3,linewidth=5,label='$I_{max}^h=0.01$')
    plt.xlabel("Contraste d'adhésion")
    plt.ylabel('Indice de Déviation')
    plt.grid()
    plt.legend(fontsize =30)
      
if test_ligandmax_aon:

    X5 = np.zeros(len(I5))
    
    Y5 = np.zeros(len(I5))
    
    for i in range(len(I5)):
        X5[i] = CA(I5[i],'Test_Imax/Test_bande/a_on=0.1/Ligand_max=1')
        Y5[i] = IPA(I5[i],'Test_Imax/Test_bande/a_on=0.1/Ligand_max=1')
    
    X5bis = np.zeros(len(I5bis))
    
    Y5bis = np.zeros(len(I5bis))
    
    for i in range(len(I5bis)):
        X5bis[i] = CA(I5bis[i],'Test_Imax/Test_bande/a_on=0.01/Ligand_max=1')
        Y5bis[i] = IPA(I5bis[i],'Test_Imax/Test_bande/a_on=0.01/Ligand_max=1')        

    plt.plot(X5,Y5,linewidth=5,label='$I_{max}^h=1, \,a_{on} = 0.1$')
    plt.plot(X5bis,Y5bis,linewidth=5,label='$I_{max}^h=1, \,a_{on} = 0.01$')
    plt.xlabel("Contraste d'adhésion")
    plt.ylabel('Indice de Déviation')
    plt.grid()
    plt.legend(fontsize =30)

if test_aon:
       
    X6 = np.zeros(len(A1)+1)
    
    Y6 = np.zeros(len(A1)+1)
    
    for i in range(len(A1)):
        X6[i+1] = CA_aon(A1[i],'Test_aon/Test_bande/Imax=10/aon=0.1')
        Y6[i+1] = IPA_aon(A1[i],'Test_aon/Test_bande/Imax=10/aon=0.1')  
        
    X7 = np.zeros(len(A2)+1)
    
    Y7 = np.zeros(len(A2)+1)
    
    for i in range(len(A2)):
        X7[i+1] = CA_aon(A2[i],'Test_aon/Test_bande/Imax=10/aon=0.01')
        Y7[i+1] = IPA_aon(A2[i],'Test_aon/Test_bande/Imax=10/aon=0.01')
          
    A1[0] = 0
    A2[0] = 0
    
    plt.plot(X6[1:],Y6[1:],linewidth = 5,label = '$a_{on}^h=0.1$')
    plt.plot(X7[1:],Y7[1:],linewidth = 5,label = '$a_{on}^h=0.01$')
    plt.xlabel("Contraste d'adhésion")
    plt.ylabel('Indice de Déviation')
    plt.grid()
    plt.legend(fontsize =30)
    


        

