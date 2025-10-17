#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 10 00:48:11 2023

@author: lucascurci
"""

import defusedxml.ElementTree as ET
import numpy as np

def load_example(filename):
    
    ex = ET.parse(filename)
    comp = ex.getroot()
    cmd  = "outfile = " + comp.attrib['name'] + '_' + comp.attrib['output_file'] + '\n'
    numtest = comp.attrib['output_file'] 
    has_exact = False
    
    for part in comp:
        if part.tag == "physics":
            
            for param in part:
                
                if param.tag == "diffusion":
                    D = np.zeros(len(param.attrib.items()))
                    k = -1
                    for key, value in param.attrib.items():
                        k += 1
                        cmd += "D_" + key + " = " + value + "\n"
                        D[k] = value
                        
                if param.tag == "free_energy":
                    cmd += "delta0 = " + param.attrib['delta0'] + "\n"
                    delta0 = float(param.attrib['delta0'])
                    cmd += "mu = " + param.attrib['mu'] + "\n"
                    mu = float(param.attrib['mu'])
                    cmd += "cell radius = " + param.attrib['radius'] + "\n"
                    r = float(param.attrib['radius'])
                    cmd += "sigma = " + param.attrib['sigma'] + "\n"
                    sigma = float(param.attrib['sigma'])
                    cmd += "zeta = " + param.attrib['activation'] + "\n"
                    zeta = float(param.attrib['activation'])    
                    
                if param.tag == "relaxation":
                    cmd += "tau_1 = " + param.attrib['global'] + "\n"
                    tau_1 = float(param.attrib['global'])
                    cmd += "tau_2 = " + param.attrib['inner'] + "\n"
                    tau_2 = float(param.attrib['inner'])
                    
                if param.tag == "convection":
                    cmd += "alpha_0 = " + param.attrib['rho_const'] + "\n"
                    alpha_0 = float(param.attrib['rho_const'])
                    cmd += "alpha = " + param.attrib['rho'] + "\n"
                    alpha = float(param.attrib['rho'])
                    cmd += "gamma = " + param.attrib['p'] + "\n"
                    gamma =  float(param.attrib['p'])
                    
                if param.tag == "p_creation":                    
                    cmd += "beta_0 = " + param.attrib['strength_const'] + "\n"
                    beta_0 = float(param.attrib['strength_const'])
                    cmd += "beta = " + param.attrib['strength'] + "\n"
                    beta = float(param.attrib['strength'])
                    cmd += "eps = " + param.attrib['regularization'] + "\n"
                    eps = float(param.attrib['regularization'])
                    
                if param.tag == "switch":
                    cmd += "omega = " + param.attrib['relaxation'] + "\n"
                    omega = float(param.attrib['relaxation'])
                    
        if part.tag == "adhesion":
            
            for param in part:
                
                if param.tag == "integrin_coeff":
                        cmd += "a_on = " + param.attrib['a_on'] + "\n"
                        a_on = float(param.attrib['a_on'])
                        cmd += "a_off = " + param.attrib['a_off'] + "\n"
                        a_off = float(param.attrib['a_off'])
                        cmd += "IL_max = " + param.attrib['IL_max'] + "\n"
                        IL_max = float(param.attrib['IL_max'])
                        cmd += "d_out = " + param.attrib['d_out'] + "\n"
                        d_out = float(param.attrib['d_out'])
                        cmd += "d2_out = " + param.attrib['d2_out'] + "\n"
                        d2_out = float(param.attrib['d2_out'])                        
                    
                if param.tag == "integrin_linking":
                        cmd += "a_on_h_0 = " + param.attrib['h_band_1'] + "\n"
                        a_on_h0 = float(param.attrib['h_band_1'])
                        cmd += "a_on_h_1 = " + param.attrib['h_band_2'] + "\n"
                        a_on_h1 = float(param.attrib['h_band_2'])
                        cmd += "a_on_h_2 = " + param.attrib['h_band_3'] + "\n"
                        a_on_h2 = float(param.attrib['h_band_3'])
                        cmd += "a_on_v_0 = " + param.attrib['v_band_1'] + "\n"
                        a_on_v0 = float(param.attrib['v_band_1'])
                        cmd += "a_on_v_1 = " + param.attrib['v_band_2'] + "\n"
                        a_on_v1 = float(param.attrib['v_band_2'])
                        cmd += "a_on_v_2 = " + param.attrib['v_band_3'] + "\n"
                        a_on_v2 = float(param.attrib['v_band_3'])     
                        
                if param.tag == "adhesion_conv":
                        cmd += "alpha_h_0 = " + param.attrib['h_band_1'] + "\n"
                        alpha_h0 = float(param.attrib['h_band_1'])
                        cmd += "alpha_h_1 = " + param.attrib['h_band_2'] + "\n"
                        alpha_h1 = float(param.attrib['h_band_2'])
                        cmd += "alpha_h_2 = " + param.attrib['h_band_3'] + "\n"
                        alpha_h2 = float(param.attrib['h_band_3'])
                        cmd += "alpha_v_0 = " + param.attrib['v_band_1'] + "\n"
                        alpha_v0 = float(param.attrib['v_band_1'])
                        cmd += "alpha_v_1 = " + param.attrib['v_band_2'] + "\n"
                        alpha_v1 = float(param.attrib['v_band_2'])
                        cmd += "alpha_v_2 = " + param.attrib['v_band_3'] + "\n"
                        alpha_v2 = float(param.attrib['v_band_3'])                        
                        
                if param.tag == "actin_pol":
                        cmd += "beta_h_0 = " + param.attrib['h_band_1'] + "\n"
                        beta_h0 = float(param.attrib['h_band_1'])
                        cmd += "beta_h_1 = " + param.attrib['h_band_2'] + "\n"
                        beta_h1 = float(param.attrib['h_band_2'])
                        cmd += "beta_h_2 = " + param.attrib['h_band_3'] + "\n"
                        beta_h2 = float(param.attrib['h_band_3'])
                        cmd += "beta_v_0 = " + param.attrib['v_band_1'] + "\n"
                        beta_v0 = float(param.attrib['v_band_1'])
                        cmd += "beta_v_1 = " + param.attrib['v_band_2'] + "\n"
                        beta_v1 = float(param.attrib['v_band_2'])
                        cmd += "beta_v_2 = " + param.attrib['v_band_3'] + "\n"
                        beta_v2 = float(param.attrib['v_band_3'])                            
                
                if param.tag == "contractility":
                        cmd += "sigma_h_0 = " + param.attrib['h_band_1'] + "\n"
                        sigma_h0 = float(param.attrib['h_band_1'])
                        cmd += "sigma_h_1 = " + param.attrib['h_band_2'] + "\n"
                        sigma_h1 = float(param.attrib['h_band_2'])
                        cmd += "sigma_h_2 = " + param.attrib['h_band_3'] + "\n"
                        sigma_h2 = float(param.attrib['h_band_3'])
                        cmd += "sigma_v_0 = " + param.attrib['v_band_1'] + "\n"
                        sigma_v0 = float(param.attrib['v_band_1'])
                        cmd += "sigma_v_1 = " + param.attrib['v_band_2'] + "\n"
                        sigma_v1 = float(param.attrib['v_band_2'])
                        cmd += "sigma_v_2 = " + param.attrib['v_band_3'] + "\n"
                        sigma_v2 = float(param.attrib['v_band_3'])  
                        
                if param.tag == "adhesion_ligand":
                        cmd += "ILmax_h_0 = " + param.attrib['h_band_1'] + "\n"
                        ILmax_h0 = float(param.attrib['h_band_1'])
                        cmd += "ILmax_h_1 = " + param.attrib['h_band_2'] + "\n"
                        ILmax_h1 = float(param.attrib['h_band_2'])
                        cmd += "ILmax_h_2 = " + param.attrib['h_band_3'] + "\n"
                        ILmax_h2 = float(param.attrib['h_band_3'])
                        cmd += "ILmax_v_0 = " + param.attrib['v_band_1'] + "\n"
                        ILmax_v0 = float(param.attrib['v_band_1'])
                        cmd += "ILmax_v_1 = " + param.attrib['v_band_2'] + "\n"
                        ILmax_v1 = float(param.attrib['v_band_2'])
                        cmd += "ILmax_v_2 = " + param.attrib['v_band_3'] + "\n"
                        ILmax_v2 = float(param.attrib['v_band_3'])                      
                        
                if param.tag == "choice_setting":
                        cmd += "Test_a_on = " + param.attrib['Test_a_on']+"\n"
                        Test_a_on = eval(param.attrib['Test_a_on'])
                        cmd += "Test_alpha = " + param.attrib['Test_alpha']+"\n"
                        Test_alpha = eval(param.attrib['Test_alpha'])    
                        cmd += "Test_beta = " + param.attrib['Test_beta']+"\n"
                        Test_beta = eval(param.attrib['Test_beta'])          
                        cmd += "Test_sigma = " + param.attrib['Test_sigma']+"\n"
                        Test_sigma = eval(param.attrib['Test_sigma'])                     
                        cmd += "Test_ILmax = " + param.attrib['Test_ILmax']+"\n"
                        Test_ILmax = eval(param.attrib['Test_ILmax'])
                        h_band = eval(param.attrib['h_band'])                           
                        cmd += "v_band = " + param.attrib['v_band']+"\n"
                        v_band = eval(param.attrib['v_band'])       
                        cmd += "square_band = " + param.attrib['square_band']+"\n"
                        square_band = eval(param.attrib['square_band'])                           
                        cmd += "gradient_band = " + param.attrib['gradient_band']+"\n"
                        gradient_band = eval(param.attrib['gradient_band'])  
                
                if param.tag == "choice_coupling":
                        cmd += "propulsion = " + param.attrib['propulsion']+"\n"
                        couplage_propulsion = eval(param.attrib['propulsion'])
                        cmd += "polymerisation = " + param.attrib['polymerisation']+"\n"
                        couplage_polymerisation = eval(param.attrib['polymerisation'])    
                                                                
        if part.tag == "simulation":
            
            for param in part:
                if param.tag == "time":
                    cmd += "dt = " + param.attrib['time_step'] + "\n"
                    dt = float(param.attrib['time_step'])
                    cmd += "Tmax = " + param.attrib['max_time'] + "\n"
                    Tmax = float(param.attrib['max_time'])
                    
                if param.tag == "space":
                    cmd += "mesh_name ='" + param.attrib['mesh_name']+"'\n"
                    mesh_name = param.attrib['mesh_name']
                    cmd += "latex_mesh_name ='" + param.attrib['latex_mesh_name']+"'\n"
                    latex_mesh_name = param.attrib['latex_mesh_name']
                    cmd += "imin = " + param.attrib['coarsest'] + "\n"
                    imin = int(param.attrib['coarsest'])
                    cmd += "imax = " + param.attrib['finest'] + "\n"    
                    imax = int(param.attrib['finest'])
                    cmd += "scale_x = " + param.attrib['box_size_x'] + "\n"    
                    scale_x = int(param.attrib['box_size_x'])
                    cmd += "scale_y = " + param.attrib['box_size_y'] + "\n"    
                    scale_y = int(param.attrib['box_size_y'])
                    
                if param.tag == "cell_init_position":
                    cmd += "cell_init_center_x = " + param.attrib['cell_cen_x'] + "\n"
                    cell_cen_x = float(param.attrib['cell_cen_x'])
                    cmd += "cell_init_center_y = " + param.attrib['cell_cen_y'] + "\n"
                    cell_cen_y = float(param.attrib['cell_cen_y'])   
                    cmd += "cell_init_stiffness = " + param.attrib['cell_stiffness'] + "\n"
                    eps1 = float(param.attrib['cell_stiffness'])    
                    
                
                if param.tag == "save_times":
                    cmd += "t0 = " + param.attrib['t0']+"\n"
                    t0 = float(param.attrib['t0'])
                    cmd += "t1 = " + param.attrib['t1']+"\n"
                    t1 = float(param.attrib['t1'])
                    cmd += "t2 = " + param.attrib['t2'] + "\n"
                    t2 = float(param.attrib['t2'])
                    cmd += "t3 = " + param.attrib['t3']+"\n"
                    t3 = float(param.attrib['t3'])
                    cmd += "t_display = " + param.attrib['t_display']+"\n"
                    t_display = float(param.attrib['t_display'])
                    
                if param.tag == "init_cond":
                    cmd += "u0 = " + param.attrib['u0']+"\n"
                    u0 = float(param.attrib['u0'])
                    cmd += "v0 = " + param.attrib['v0'] + "\n"
                    v0 = eval(param.attrib['v0'])
                    cmd += "I0 = " + param.attrib['I0']+"\n"
                    I0 = float(param.attrib['I0'])                    
                    cmd += "IL_0 = " + param.attrib['IL_0']+"\n"
                    IL_0 = float(param.attrib['IL_0'])
                
                if param.tag == "colormap":
                    cmd += "choice_colormap = " + param.attrib['choice_colormap']+"\n"
                    colormap = str(param.attrib['choice_colormap'])
                                         
        if part.tag == "exact":
            
            has_exact = True
            
            for param in part:
                if param.tag == "rho":
                    cmd += "expr_rho = " + param.attrib['expr_rho']+"\n"
                    expr_rho = param.attrib['expr_rho']
                    cmd += "latex_name_rho = " + param.attrib['latex_rho']+"\n"
                    latex_rho = param.attrib['latex_rho']                    
                if param.tag == "u":
                    cmd += "expr_u = " + param.attrib['expr_u']+"\n"
                    expr_u = param.attrib['expr_u']
                    cmd += "latex_name_u = " + param.attrib['latex_u']+"\n"
                    latex_u = param.attrib['latex_u']                    
                if param.tag == "v":
                    cmd += "expr_v = " + param.attrib['expr_v']+"\n"
                    expr_v = param.attrib['expr_v']
                    cmd += "latex_name_v = " + param.attrib['latex_v']+"\n"
                    latex_v = param.attrib['latex_v']                    
                if param.tag == "integrin":
                    cmd += "expr_integrin = " + param.attrib['expr_integrin']+"\n"
                    expr_integrin = param.attrib['expr_integrin']
                    cmd += "latex_name_integrin = " + param.attrib['latex_integrin']+"\n"
                    latex_integrin = param.attrib['latex_integrin']                    
                if param.tag == "integrin_linked":
                    cmd += "expr_integrin_l = " + param.attrib['expr_integrin_l']+"\n"
                    expr_integrin_l = param.attrib['expr_integrin_l']
                    cmd += "latex_name_integrin_l = " + param.attrib['latex_integrin_l']+"\n"
                    latex_integrin_l = param.attrib['latex_integrin_l']                    


    print(cmd)
    
    if has_exact:
        return (cmd, has_exact, D[0], D[1] , D[2], delta0, mu, r , sigma, zeta,
                tau_1, tau_2, alpha_0, alpha , gamma , beta_0, beta, eps , omega, 
                a_on, a_off, IL_max, d_out, d2_out, a_on_h0, a_on_h1, a_on_h2, a_on_v0, 
                a_on_v1 , a_on_v2, alpha_h0, alpha_h1, alpha_h2, alpha_v0, alpha_v1 , 
                alpha_v2, beta_h0, beta_h1, beta_h2, beta_v0, beta_v1, beta_v2, 
                sigma_h0, sigma_h1, sigma_h2, sigma_v0, sigma_v1 , sigma_v2,
                ILmax_h0, ILmax_h1, ILmax_h2, ILmax_v0, ILmax_v1, ILmax_v2, 
                Test_a_on, Test_alpha, Test_beta, Test_sigma, Test_ILmax, h_band, 
                v_band, square_band, gradient_band, couplage_propulsion,
                couplage_polymerisation, dt , Tmax, mesh_name, latex_mesh_name, imin, imax, 
                scale_x, scale_y, cell_cen_x, cell_cen_y, eps1, t0,t1, t2, t3, 
                t_display, u0, v0, I0, IL_0, colormap, numtest, expr_rho, expr_u, 
                expr_v, expr_integrin, expr_integrin_l, latex_rho, latex_u,latex_v,
                latex_integrin,latex_integrin_l)
        
        
    if not has_exact:
        return (cmd, has_exact, D[0], D[1] , D[2], delta0, mu, r , sigma, zeta,
                tau_1, tau_2, alpha_0, alpha, gamma , beta_0, beta, eps , omega, 
                a_on, a_off, IL_max, d_out, d2_out, a_on_h0, a_on_h1, a_on_h2, a_on_v0, 
                a_on_v1 , a_on_v2, alpha_h0, alpha_h1, alpha_h2, alpha_v0, 
                alpha_v1 , alpha_v2, beta_h0, beta_h1, beta_h2, beta_v0, beta_v1, beta_v2, 
                sigma_h0, sigma_h1, sigma_h2, sigma_v0, sigma_v1 , sigma_v2, 
                ILmax_h0, ILmax_h1, ILmax_h2, ILmax_v0, ILmax_v1, ILmax_v2,  
                Test_a_on, Test_alpha, Test_beta, Test_sigma, Test_ILmax, h_band, 
                v_band, square_band, gradient_band, couplage_propulsion,
                couplage_polymerisation, dt , Tmax, mesh_name, latex_mesh_name, 
                imin, imax,  scale_x, scale_y, cell_cen_x, cell_cen_y, eps1, t0, 
                t1, t2, t3, t_display, u0, v0, I0, IL_0, colormap, numtest)
