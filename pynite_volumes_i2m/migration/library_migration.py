#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 14 10:41:20 2022

@author: lucas
"""

import sys
sys.path.append("../../../pynite_volumes_i2m")
from pynite_volumes_i2m.stdvf import DDFV_mesh as ddfvm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import LineCollection
import numpy as np
import matplotlib.pyplot as plt
import cv2


#Paths where mesh/figures/tex files are saved

rep_mesh = '../../mesh_files/pvm/'

rep_results = 'Tex/'

rep_figure = 'Figures/'


def filesave(variables_array , names_array, numtest, niter):
    
    size = len(variables_array)
    if len(variables_array) != len(names_array):
        sys.exit("filesave : different sizes")
        
    for i in range(size):

        filename = ('Results/Test'+ str(numtest) + '/'  + names_array[i] 
                    + '_time_' + str(niter) + '.npy')
        np.save(filename,variables_array[i])
    
        
##Create a bicolormap/gradient colormap of Reds for plotting adhesive bands

colors = [(0.4, 0, 0),(1, 0, 0)] 

Red_bicolor = LinearSegmentedColormap.from_list(
        "Custom", colors, N=2)  

Red_bicolor_r = Red_bicolor.reversed()

Red_gradient = LinearSegmentedColormap.from_list(
        "Custom", colors, N=100)  

Red_gradient_r = Red_gradient.reversed()

def fileread(names_array,nametest,niter,rep_result = ''):
    
    size=len(names_array)
    variables_array=[]
    if rep_result == '' :
        for i in range(size):
            filename = ('Results/' + str(nametest) +  '/' + names_array[i] 
                        + '_time_' + str(niter) + '.npy')
            variables_array.append(np.load(filename))
    else:
        for i in range(size):
            filename = (str(rep_result) + '/' + str(nametest) +  '/' 
                        + names_array[i] + '_time_' + str(niter) + '.npy')
            variables_array.append(np.load(filename))
        
            
    return variables_array  


def affichesol(m, rho, U, V, cell_bar_x,cell_bar_y, figtitle, quiver_plot = True,
               barycenter = False, transversal_plot = False, split=True, 
               timelapse = 1, all_meshes = False):
    
    """
    Plot a figure with several subfigures of functions on meshes.

    Parameters
    ----------
    m : mesh

    rho: function (defined on a mesh)
          function represented on the figure (can be on different meshes).
          
    U,V : functions (defined on a mesh)
          functions represented as a vector field (U,V) with quivers on the figure  
          
    cell_bar_x, cell_bar_y : scalars
          scalars representing the position of the cell barycenter 
          
    quiver_plot: boolean, optional
          DESCRIPTION. If True, quivers are plotted to represent the vector 
          field (U,V). If false no quivers are plotted
          
    barycenter : boolean, optional
          DESCRIPTION. If True, the cell barycenter is plotted as a cross 'x'
          on the figure. If False the barycenter is not plotted        
          
    transversal_plot : boolean, optional  
          DESCRIPTION. If True, add an additional plot on the figure below the
          plot of rho, wich reprensent the view of the cell in one dimension
          on the line x ≈ 50. This line is reprensented in the first plot 
          as a black line. If False this is not plotted.
          
    split : boolean, optional
          DESCRIPTION. If True, several figures are plotted
          on screen, each one above previous. If False, each figure is cleared
          before plotting next one. The default is True
          
    timelapse : float, optional
          DESCRIPTION. Number of seconds before clearing previous figure if
          'split' is True. The default is 6.
          
    all_meshes : boolean, optionnal
          DESCRIPTION. If True the function rho is represented in a column
          on three meshes : primal, dual ans utau . If False it is only plotted
          on the mesh utau           
          
    Returns
    -------
    None.

    """
    
    if transversal_plot == True:
        fig2, ax = plt.subplots(2, 2,
                                gridspec_kw={'width_ratios': [5, 5]},
                                figsize=(20, 10),
                                num=1,clear=True)   
        
        h = min(m.mes_i/2)
        #h =  round(max(m.mes_i/2),8)
        
        # set titles
        
        fig2.suptitle(figtitle, fontsize=12,y=1)
        ax[0,0].set_title('rho', fontsize=12)
        ax[0,0].set_ylabel('utau', fontsize=12)
        
        ax[1,0].set_title('Transversal view of the cell', fontsize=12)
        ax[1,1].set_title('Transversal view of the cell', fontsize=12)
        ax[1,0].set_ylabel('primal', fontsize=12)
        ax[1,1].set_ylabel('dual', fontsize=12)

        ind_y_50_primal = np.where(m.centres[:,1] == 50 + h)
        ax_x_50_primal = m.centres[ind_y_50_primal][:,0]
        rho_coupe_50_primal = rho[ind_y_50_primal]
        
        ind_y_50_dual = np.where(m.vert[:,1] == 50)
        ax_x_50_dual = m.vert[ind_y_50_dual][:,0]
        rho_coupe_50_dual = rho[len(m.centres):][ind_y_50_dual]
                
        ax[1,0].plot(ax_x_50_primal,rho_coupe_50_primal,color = 'k')
        ax[1,1].plot(ax_x_50_dual,rho_coupe_50_dual,color = 'red')
        ax[1,0].set_ylim((-0.25,1.5))
        ax[1,1].set_ylim((-0.25,1.5))
        
        U_aux = np.copy(U)
        V_aux = np.copy(V)
        
        for i in range(m.nvol):     
            if not i % 30 == 0:                 
                U_aux[:m.nvol][i] = 0
                V_aux[:m.nvol][i] = 0        
        for i in range(m.nvert):     
                U_aux[m.nvol: m.nvol + m.nvert][i] = 0
                V_aux[m.nvol: m.nvol + m.nvert][i] = 0             
        
        W = np.hypot(U_aux,V_aux)   
                
        ind_sub = np.where(abs(W) <  0.1 * max(W) + 1e-12)
        U_aux[ind_sub] = None
        V_aux[ind_sub] = None 
        
        # draw subfigures
        
        plt.set_cmap('plasma')
        ddfvm.plotdiscrete(m, rho, 'utau', fig=fig2, axes = (ax[0,0], ax[0,1]), 
                           explore=True)
        if quiver_plot:
            ddfvm.quiverdiscrete(m, U_aux, V_aux, figtype = 'utau', ax=ax[0,0],
                                 color = 'black', scale = 40, width = 0.003)
                
        if transversal_plot == True:
            X = np.arange(0,200,1)
            Y_50_centers = (50 + h) * np.ones(len(X))
            Y_50_vertices = 50 * np.ones(len(X))
                                            
            ax[0,0].plot(X, Y_50_centers, color = 'black')
            ax[0,0].plot(X, Y_50_vertices, color = 'red')                        

        if split is False:
            
            plt.pause(timelapse)
        
        if barycenter == True:                  
            ax[0,0].plot([cell_bar_x], [cell_bar_y], 'x')
        
        return fig2, ax

        
    else:
        
        if (all_meshes == False):
        
            nb_mesh = 1
            fig2, ax = plt.subplots(nb_mesh, 2,
                                    gridspec_kw={'width_ratios': [10, 1]},
                                    figsize=(20, 10*nb_mesh),
                                    num=1,clear=True)   
            # set titles
            fig2.suptitle(figtitle, fontsize=12,y=1)
            ax[0].set_title('rho', fontsize=12)
            ax[0].set_ylabel('utau', fontsize=12)
            
            U_aux = np.copy(U)
            V_aux = np.copy(V)
            
            for i in range(m.nvol):     
                if not i % 20 == 0:                 
                    U_aux[:m.nvol][i] = 0
                    V_aux[:m.nvol][i] = 0        
            for i in range(m.nvert):     
                    U_aux[m.nvol: m.nvol + m.nvert][i] = 0
                    V_aux[m.nvol: m.nvol + m.nvert][i] = 0             
            
            W = np.hypot(U_aux,V_aux)   
                    
            ind_sub = np.where(abs(W) <  0.1 * max(W) + 1e-12)
            U_aux[ind_sub] = None
            V_aux[ind_sub] = None 
            
            # draw subfigures
            
            #Plot on utau mesh
            plt.set_cmap('plasma')
            ddfvm.plotdiscrete(m, rho, 'utau', fig=fig2, axes = (ax[0], ax[1]), 
                               explore=True)
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux, V_aux, figtype = 'utau', ax=ax[0],
                                     color = 'black', scale = 40, width = 0.003)
                
            # ddfvm.contourdiscrete(m, rho, [0.25], ax=ax[0], 
            #                       figtype = 'dual')            
            
            if split is False:
                plt.pause(timelapse)
                
            if barycenter == True:                  
                ax[0].plot([cell_bar_x], [cell_bar_y], 'x')                
            
            return fig2, ax
    
        else :
                
            nb_mesh = 3
            fig2, ax = plt.subplots(nb_mesh, 2,
                                    gridspec_kw={'width_ratios': [4, 1]},
                                    figsize=(20, 4*nb_mesh),
                                    num=1,clear=True)   
            # set titles
            fig2.suptitle(figtitle, fontsize=12,y=1)
            ax[0, 0].set_title('rho', fontsize=12)
            ax[0, 0].set_ylabel('primal', fontsize=12)
            ax[1, 0].set_ylabel('dual', fontsize=12)
            ax[2, 0].set_ylabel('utau', fontsize=12)
                        
            U_aux_primal = np.copy(U)
            V_aux_primal = np.copy(V)
            
            U_aux_dual = np.copy(U)
            V_aux_dual = np.copy(V)
                    
            for i in range(m.nvol):     
                if not i % 10 == 0:                 
                    U_aux_primal[:m.nvol][i] = 0
                    V_aux_primal[:m.nvol][i] = 0 
                                        
                U_aux_dual[:m.nvol][i] = 0
                V_aux_dual[:m.nvol][i] = 0 
                    
            for i in range(m.nvert):    
                if not i % 5 == 0:   
                    U_aux_dual[m.nvol: m.nvol + m.nvert][i] = 0
                    V_aux_dual[m.nvol: m.nvol + m.nvert][i] = 0
                         
                U_aux_primal[m.nvol: m.nvol + m.nvert][i] = 0
                V_aux_primal[m.nvol: m.nvol + m.nvert][i] = 0      
                
            
            W_primal = np.hypot(U_aux_primal,V_aux_primal)   
            W_dual = np.hypot(U_aux_dual,V_aux_dual)   
                    
            ind_sub_primal = np.where(abs(W_primal) <  0.1 * max(W_primal) + 1e-12)
            ind_sub_dual = np.where(abs(W_dual) <  0.1 * max(W_dual) + 1e-12)
            
            U_aux_primal[ind_sub_primal] = None
            V_aux_primal[ind_sub_primal] = None 
            
            U_aux_dual[ind_sub_dual] = None
            V_aux_dual[ind_sub_dual] = None   

                                
            # draw subfigures
            plt.set_cmap('plasma')
            
            #Plot on primal mesh
            ddfvm.plotdiscrete(m, rho, 'primal',fig=fig2, axes=(ax[0, 0], ax[0, 1]), 
                               explore=True)
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux_primal, V_aux_primal, figtype = 'primal', 
                                     ax=ax[0, 0], color = 'black', scale = 40, 
                                     width = 0.003)
        
            #Plot on dual mesh
            ddfvm.plotdiscrete(m, rho, 'dual',fig=fig2, axes=(ax[1, 0], ax[1, 1]), 
                               explore=True)
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux_dual, V_aux_dual, figtype ='dual', 
                                     ax=ax[1, 0], color = 'black', scale = 40, 
                                     width = 0.003)
            
            #Plot on utau mesh
            ddfvm.plotdiscrete(m, rho, 'utau',fig=fig2, axes=(ax[2, 0], ax[2, 1]), 
                               explore=True)
            if quiver_plot == True:
                  ddfvm.quiverdiscrete(m, U_aux_primal, V_aux_primal, figtype='utau', 
                                       ax=ax[2, 0], color = 'black', scale = 40, 
                                       width = 0.003)
            if split is False:
                plt.pause(timelapse)
                
            return fig2,ax
        
def affichesol_adh(m, rho, adh, U, V, parameter, cell_bar_x,cell_bar_y, figtitle, 
                   colormap, split = True, timelapse = 1, grad_adh_plot = True , 
                   quiver_plot = False, barycenter = True, contour_plot = True, 
                   contour_level = 0.25, all_meshes = False, 
                   title_band = ''):
    
    """
    Plot a figure with several subfigures of functions on meshes.

    Parameters
    ----------
    m : mesh

    rho: function (defined on a mesh)
          function represented on the figure as a contour line withe coutour 
          level to specify.
          
    adh : function (defined on a mesh)
          function represented on the figure (can be on different meshes).
          
    U,V : functions (defined on a mesh)
          functions represented as a vector field (U,V) with quivers on the figure  
      
    parameter: function (defined on a mesh)
          functions represented on the figure (optionnal)
          Description: If None only display rho and adh. Else plot the levels 
          of the parameter rates in the right box of computations.
          
    cell_bar_x, cell_bar_y : scalars
          scalars representing the position of the cell barycenter 
          
          
    quiver_plot: boolean, optional
          DESCRIPTION. If True, quivers are plotted to represent the vector 
          field (U,V). If false no quivers are plotted 
          
          
    barycenter : boolean, optional
          DESCRIPTION. If True, the cell barycenter is plotted as a cross 'x'
          on the figure. If False the barycenter is not plotted      
    
    contour_level : scalar, optionnal
           DESCRIPTION. A scalar wich represent the line level plotted for the 
           contour of rho    
          
    contour_plot: boolean, optional
          DESCRIPTION. If True, a contour line is plotted to represent the level
          line of rho at the specified contour_level. If False no line level is
          plotted
          
    split : boolean, optional
          DESCRIPTION. If True, several figures are plotted
          on screen, each one above previous. If False, each figure is cleared
          before plotting next one. The default is True
          
    timelapse : float, optional
          DESCRIPTION. Number of seconds before clearing previous figure if
          'split' is True. The default is 6.
    colormap : 
                   
    all_meshes : boolean, optionnal
          DESCRIPTION. If True the function rho is represented in a column
          on three meshes : primal, dual ans utau . If False it is only plotted
          on the mesh utau     
          
    title_band : string, optionnal
          DESCRIPTION Gives a title to the plot of an adhesive band with 
          parameter != None. Unused if parameter ==None
          
    Returns
    -------
    None.
    """       
    
    if (type(parameter) != type(None)):
        
        if grad_adh_plot:
            fig2, ax = plt.subplots(2, 6,
                                    gridspec_kw={'width_ratios': [10,1,10,1,10,1]},
                                    figsize=(20, 10),
                                    num=1,clear=True)   
            
            h = min(m.mes_i/2)
            #h =  round(max(m.mes_i/2),8)
            
            # set titles
            
            fig2.suptitle(figtitle, fontsize=12,y=1)
            ax[0,0].set_title(' adh', fontsize=12)
            ax[0,0].set_ylabel('utau', fontsize=12)
            ax[0,2].set_title('rho', fontsize=12)        
            ax[0,4].set_title(title_band, fontsize=12)
            ax[1,0].remove()
            ax[1,1].remove()
            ax[1,2].set_title('Transversal view of the adh gradient', fontsize=12)        
            ax[1,3].remove()
            ax[1,4].remove()        
            ax[1,5].remove()           

            ind_x_50 = np.where(m.centres[:,0] == 50+h)
            ax_y_50 = m.centres[ind_x_50][:,1]
            grad_adh_coupe_50 = parameter[ind_x_50]
            
            grad_adh_coupe_50 = np.flipud(grad_adh_coupe_50)
            
            cols = grad_adh_coupe_50
            
            points = np.array([ax_y_50,grad_adh_coupe_50]).T.reshape(-1,1,2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            
            lc = LineCollection(segments, cmap = colormap)
            lc.set_array(cols)
            lc.set_linewidth(2)
            line = ax[1,2].add_collection(lc)
            fig2.colorbar(line, ax=ax[1,2])
                            
            ax[1,2].plot([])
            ax[1,2].set_ylim((min(parameter)-0.1,max(parameter) + 0.1))
            
            U_aux = np.copy(U)
            V_aux = np.copy(V)
            
            for i in range(m.nvol):     
                if not i % 20  == 0:                 
                    U_aux[:m.nvol][i] = 0
                    V_aux[:m.nvol][i] = 0        
            for i in range(m.nvert):     
                    U_aux[m.nvol: m.nvol + m.nvert][i] = 0
                    V_aux[m.nvol: m.nvol + m.nvert][i] = 0             
            
            W = np.hypot(U_aux,V_aux)   
                    
            ind_sub = np.where(abs(W) <  0.1 * max(W) + 1e-12)
            U_aux[ind_sub] = None
            V_aux[ind_sub] = None 
            
            # draw subfigures
        
            plt.set_cmap('bwr')
            ddfvm.plotdiscrete(m, adh, 'utau', fig=fig2, axes = (ax[0,0], ax[0,1]), 
                               explore = True)
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0,0], 
                                      figtype = 'dual')            

            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux, V_aux, figtype = 'utau', ax=ax[0,0],
                                     color = 'black', scale = 40, width = 0.003)
                
            plt.set_cmap('plasma')
            ddfvm.plotdiscrete(m, rho, 'utau', fig=fig2, axes = (ax[0,2], ax[0,3]), 
                               explore = True)        
            
            
            ddfvm.plotdiscrete(m, parameter, 'utau', cmap = colormap, fig=fig2, 
                               axes = (ax[0,4], ax[0,5]), explore = True)
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[4], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0,4], 
                                      figtype = 'dual')            
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux, V_aux, figtype = 'utau', ax=ax[0,4],
                                     color = 'black', scale = 40, width = 0.003)     

            if split is False:
                plt.pause(timelapse)
                        
            if barycenter == True:                  
                ax[0,2].plot([cell_bar_x], [cell_bar_y], 'x')
                

            return fig2, ax
        
        else:                                      
            fig2, ax = plt.subplots(1, 6, 
                                    gridspec_kw={'width_ratios': [4,1,4,1,4,1]},
                                    figsize=(20, 10), num=1,clear=True)   
                
            # set titles
            fig2.suptitle(figtitle, fontsize=12,y=1)
            ax[0].set_title(' adh', fontsize=12)
            ax[0].set_ylabel('utau', fontsize=12)
            ax[2].set_title('rho', fontsize=12)        
            ax[4].set_title(title_band, fontsize=12)
            
            U_aux = np.copy(U)
            V_aux = np.copy(V)
            
            for i in range(m.nvol):     
                if not i % 20 == 0:                 
                    U_aux[:m.nvol][i] = 0
                    V_aux[:m.nvol][i] = 0        
            for i in range(m.nvert):     
                    U_aux[m.nvol: m.nvol + m.nvert][i] = 0
                    V_aux[m.nvol: m.nvol + m.nvert][i] = 0             
            
            W = np.hypot(U_aux,V_aux)   
                    
            ind_sub = np.where(abs(W) <  0.1 * max(W) + 1e-12)
            U_aux[ind_sub] = None
            V_aux[ind_sub] = None 
            
            # draw subfigures
        
            plt.set_cmap('bwr')
            ddfvm.plotdiscrete(m, adh, 'utau', fig=fig2, axes = (ax[0], ax[1]), 
                                explore = True)
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                                      figtype = 'dual')            
    
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux, V_aux, figtype = 'utau', ax=ax[0],
                                      color = 'black', scale = 40, width = 0.003)
                
            plt.set_cmap('plasma')
            ddfvm.plotdiscrete(m, rho, 'utau', fig=fig2, axes = (ax[2], ax[3]),
                                explore = True)                  
            ddfvm.plotdiscrete(m, parameter, 'utau', cmap = colormap, fig=fig2, 
                                axes = (ax[4], ax[5]), explore = True)
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[4], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[4], 
                                      figtype = 'dual')            
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux, V_aux, figtype = 'utau', ax=ax[4],
                                      color = 'black', scale = 40, width = 0.003)                        
    
            if split is False:
                plt.pause(timelapse)
                        
            if barycenter == True:                  
                ax[2].plot([cell_bar_x], [cell_bar_y], 'x')
               
            return fig2, ax

    else:
        
        if (all_meshes == False):
        
            nb_mesh = 1
            fig2, ax = plt.subplots(nb_mesh, 4,
                                    gridspec_kw={'width_ratios': [10, 1,10,1]},
                                    figsize=(20, 10*nb_mesh),
                                    num=1,clear=True)   
            # set titles
            fig2.suptitle(figtitle, fontsize=12,y=1)
            ax[0].set_title('adh', fontsize=12)
            ax[0].set_ylabel('utau', fontsize=12)
            ax[2].set_title('rho', fontsize=12)    
                    
            U_aux = np.copy(U)
            V_aux = np.copy(V)
            
            for i in range(m.nvol):     
                if not i % 20 == 0:                 ###Bon nombre de fleche pour la gamme mesh1_6 et rectlocraf_2_6 prendre 20 pour rect2_6
                    U_aux[:m.nvol][i] = 0
                    V_aux[:m.nvol][i] = 0      
                    
            for i in range(m.nvert):    
                    U_aux[m.nvol: m.nvol + m.nvert][i] = 0
                    V_aux[m.nvol: m.nvol + m.nvert][i] = 0             
            
            W = np.hypot(U_aux,V_aux)   
            ind_sub = np.where(W <  0.1 * max(W) + 1e-12)
            U_aux[ind_sub] = None
            V_aux[ind_sub] = None 
            
            # draw subfigures
            
            #Plot on utau mesh
            plt.set_cmap('bwr')
            ddfvm.plotdiscrete(m, adh, 'utau', fig=fig2, axes = (ax[0], ax[1]), 
                               explore = True)
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                #                      figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                                      figtype = 'dual')
        
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux, V_aux, figtype = 'utau', ax=ax[0],
                                     color = 'black', scale = 40, width = 0.003)
            plt.set_cmap('plasma')
            ddfvm.plotdiscrete(m, rho, 'utau', fig=fig2, axes = (ax[2], ax[3]), 
                               explore = True)        
            
            if split is False:            
                plt.pause(timelapse)
                            
            return fig2,ax
        
        else :
            nb_mesh = 3
            fig2, ax = plt.subplots(nb_mesh, 4,
                                    gridspec_kw={'width_ratios': [4, 1, 4, 1]},
                                    figsize=(15, 4*nb_mesh),
                                    num=1,clear=True)   
            # set titles
            fig2.suptitle(figtitle, fontsize=12,y=1)
            ax[0, 0].set_title('adh', fontsize=12)
            ax[0, 2].set_title('rho', fontsize=12)
            ax[0, 0].set_ylabel('primal', fontsize=12)
            ax[1, 0].set_ylabel('dual', fontsize=12)
            ax[2, 0].set_ylabel('utau', fontsize=12)
            
            U_aux_primal = np.copy(U)
            V_aux_primal = np.copy(V)
            
            U_aux_dual = np.copy(U)
            V_aux_dual = np.copy(V)
            
            for i in range(m.nvol):     
                if not i % 12 == 0:                 
                    U_aux_primal[:m.nvol][i] = 0
                    V_aux_primal[:m.nvol][i] = 0 
                                
            U_aux_dual[:m.nvol][i] = 0
            V_aux_dual[:m.nvol][i] = 0 
            
            for i in range(m.nvert):    
                if not i % 10 == 0:   
                    U_aux_dual[m.nvol: m.nvol + m.nvert][i] = 0
                    V_aux_dual[m.nvol: m.nvol + m.nvert][i] = 0
                     
            U_aux_primal[m.nvol: m.nvol + m.nvert][i] = 0
            V_aux_primal[m.nvol: m.nvol + m.nvert][i] = 0   
            
            W_primal = np.hypot(U_aux_primal,V_aux_primal)   
            W_dual = np.hypot(U_aux_dual,V_aux_dual)   
                    
            ind_sub_primal = np.where(abs(W_primal) <  0.1 * max(W_primal) + 1e-12)
            ind_sub_dual = np.where(abs(W_dual) <  0.1 * max(W_dual) + 1e-12)
            
            U_aux_primal[ind_sub_primal] = None
            V_aux_primal[ind_sub_primal] = None 
            
            U_aux_dual[ind_sub_dual] = None
            V_aux_dual[ind_sub_dual] = None                   
            
            # draw subfigures
            
            plt.set_cmap('bwr')
            
            #Plot on primal mesh
            ddfvm.plotdiscrete(m, adh, 'primal', fig=fig2, axes=(ax[0, 0], ax[0, 1]))
            if contour_level == True:
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0, 0], 
                                      figtype = 'primal')
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux_primal, V_aux_primal, figtype = 'primal', 
                                     ax=ax[0, 0], color = 'black', scale = 40, 
                                     width = 0.003)
                
            #Plot on dual mesh
            ddfvm.plotdiscrete(m, adh, 'dual',fig=fig2, axes=(ax[1, 0], ax[1, 1]))
            if contour_level == True:
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[1, 0], 
                                      figtype='dual')
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux_dual, V_aux_dual, figtype ='dual', 
                                     ax=ax[1, 0], color = 'black', scale = 40, 
                                     width = 0.003)
                
            #Plot on utau mesh
            ddfvm.plotdiscrete(m, adh, 'utau',fig=fig2, axes=(ax[2, 0], ax[2, 1]))
            if contour_level == True:
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[2, 0], 
                                      figtype='utau')
            if quiver_plot:
                ddfvm.quiverdiscrete(m, U_aux_primal, V_aux_primal, figtype='utau', 
                                     ax=ax[2, 0], color = 'black', scale = 40, 
                                     width = 0.003)    
                
            plt.set_cmap('plasma')   
                
            #Plot on primal mesh
            ddfvm.plotdiscrete(m, rho, 'primal', fig=fig2, axes=(ax[0, 2], ax[0, 3]))      
            if contour_level == True:
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0, 2], 
                                      figtype = 'primal')
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux_primal, V_aux_primal, figtype = 'primal', 
                                     ax=ax[0, 2], color = 'black', scale = 40, 
                                     width = 0.003)
                
            #Plot on dual mesh
            ddfvm.plotdiscrete(m, rho, 'dual',fig=fig2, axes=(ax[1, 2], ax[1, 3]))
            if contour_level == True:
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[1, 2], 
                                      figtype='dual')
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux_dual, V_aux_dual, figtype ='dual', 
                                     ax=ax[1, 2], color = 'black', scale = 40, 
                                     width = 0.003)
                
            #Plot on utau mesh
            ddfvm.plotdiscrete(m, rho, 'utau',fig=fig2, axes=(ax[2, 2], ax[2, 3]))
            if contour_level == True:
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[2, 2], 
                                      figtype='utau')
            if quiver_plot:
                ddfvm.quiverdiscrete(m, U_aux_primal, V_aux_primal, figtype='utau', 
                                     ax=ax[2, 2], color = 'black', scale = 40, 
                                     width = 0.003)    
            
            if split is False:
                plt.pause(timelapse)
                
            return fig2,ax
    
def affichesol_integrin_ligand(m, rho, integrin, integrin_l, U, V, parameter, 
                               cell_bar_x,cell_bar_y, figtitle, colormap, 
                               split = True, timelapse=1, quiver_plot = True, 
                               barycenter = True, contour_plot = True, 
                               grad_adh_plot = False, contour_level = 0.25, 
                               all_meshes = False, title_band = ''):
    """
    Plot a figure with several subfigures of functions on meshes.

    Parameters
    ----------
    m : mesh

    rho: function (defined on a mesh)
          function represented on the figure as a contour line withe coutour 
          level to specify.
          
    integrin, integrin_l : functions (defined on a mesh)
          functions represented on the figure (can be on different meshes).
          
    U,V : functions (defined on a mesh)
          functions represented as a vector field (U,V) with quivers on the figure  
      
    parameter: function (defined on a mesh)
          functions represented on the figure (optionnal)
          Description: If None only display rho and adh. Else plot the levels 
          of the parameter rates in the right box of computations.
          
    cell_bar_x, cell_bar_y : scalars
          scalars representing the position of the cell barycenter 
          
          
    quiver_plot: boolean, optional
          DESCRIPTION. If True, quivers are plotted to represent the vector 
          field (U,V). If false no quivers are plotted 
          
          
    barycenter : boolean, optional
          DESCRIPTION. If True, the cell barycenter is plotted as a cross 'x'
          on the figure. If False the barycenter is not plotted      
    
    contour_level : scalar, optionnal
           DESCRIPTION. A scalar wich represent the line level plotted for the 
           contour of rho    
          
    contour_plot: boolean, optional
          DESCRIPTION. If True, a contour line is plotted to represent the level
          line of rho at the specified contour_level. If False no line level is
          plotted
          
    split : boolean, optional
          DESCRIPTION. If True, several figures are plotted
          on screen, each one above previous. If False, each figure is cleared
          before plotting next one. The default is True
          
    timelapse : float, optional
          DESCRIPTION. Number of seconds before clearing previous figure if
          'split' is True. The default is 6.
          
    colormap : str, optional
          DESCRIPTION.   If True, plot the levels of some parameter rates in the box
          of computations.
          
    all_meshes : boolean, optionnal
          DESCRIPTION. If True the function rho is represented in a column
          on three meshes : primal, dual ans utau . If False it is only plotted
          on the mesh utau     
          
    title_band : string, optionnal
          DESCRIPTION Gives a title to the plot of an adhesive band with 
          parameter != None. Unused if parameter ==None
                    
    Returns
    -------
    None.
    """
    
    if (type(parameter) != type(None)):
        
        if grad_adh_plot:
            
            fig2, ax = plt.subplots(2, 6,
                                    gridspec_kw={'width_ratios': [10,1,10,1,10,1]},
                                    figsize=(20, 10),
                                    num=1,clear=True)   
            
            h = min(m.mes_i/2)
            #h =  round(max(m.mes_i/2),8)
            
            # set titles
            
            fig2.suptitle(figtitle, fontsize=12,y=1)
            ax[0,0].set_title(' integrin', fontsize=12)
            ax[0,0].set_ylabel('utau', fontsize=12)
            ax[0,2].set_title('integrin linked', fontsize=12)        
            ax[0,4].set_title(title_band, fontsize=12)
            ax[1,0].remove()
            ax[1,1].remove()
            ax[1,2].set_title('Transversal view of the adh gradient', fontsize=12)        
            ax[1,3].remove()
            ax[1,4].remove()        
            ax[1,5].remove()         

            ind_x_50 = np.where(m.centres[:,0] == 50+h)
            ax_y_50 = m.centres[ind_x_50][:,1]
            grad_adh_coupe_50 = parameter[ind_x_50]
                            
            grad_adh_coupe_50 = np.flipud(grad_adh_coupe_50)
            
            cols = grad_adh_coupe_50
            
            points = np.array([ax_y_50,grad_adh_coupe_50]).T.reshape(-1,1,2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            
            lc = LineCollection(segments, cmap = colormap)
            lc.set_array(cols)
            lc.set_linewidth(2)
            line = ax[1,2].add_collection(lc)
            fig2.colorbar(line, ax=ax[1,2])
                            
            ax[1,2].plot([])
            ax[1,2].set_ylim((min(parameter)-0.5,max(parameter) + 0.5))
            
            U_aux = np.copy(U)
            V_aux = np.copy(V)
            
            for i in range(m.nvol):     
                if not i % 30 == 0:                 
                    U_aux[:m.nvol][i] = 0
                    V_aux[:m.nvol][i] = 0        
            for i in range(m.nvert):     
                    U_aux[m.nvol: m.nvol + m.nvert][i] = 0
                    V_aux[m.nvol: m.nvol + m.nvert][i] = 0             
            
            W = np.hypot(U_aux,V_aux)   
                    
            ind_sub = np.where(abs(W) <  0.1 * max(W) + 1e-12)
            U_aux[ind_sub] = None
            V_aux[ind_sub] = None 
            
            # draw subfigures
        
            plt.set_cmap('bwr')
            ddfvm.plotdiscrete(m, integrin, 'utau', fig=fig2, 
                               axes = (ax[0,0], ax[0,1]), explore = True)
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0,0], 
                                      figtype = 'dual')            

            plt.set_cmap('plasma')
            ddfvm.plotdiscrete(m, integrin_l, 'utau', fig=fig2, 
                               axes = (ax[0,2], ax[0,3]), explore = True)      
            
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[4], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0,2], 
                                      figtype = 'dual')              
            
            ddfvm.plotdiscrete(m, parameter, 'utau', cmap = colormap, fig=fig2, 
                               axes = (ax[0,4], ax[0,5]), explore = True)
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[4], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0,4], 
                                      figtype = 'dual')            
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux, V_aux, figtype = 'utau', ax=ax[0,4],
                                     color = 'black', scale = 40, width = 0.003)            

            if split is False:
                plt.pause(timelapse)
                        
            if barycenter == True:                  
                ax[0,2].plot([cell_bar_x], [cell_bar_y], 'x')
                
            return fig2, ax
                
        else:                
                  
            fig2, ax = plt.subplots(1, 6, 
                                    gridspec_kw={'width_ratios': [4,1,4,1,4,1]},
                                    figsize=(20, 10), num=1,clear=True)   
                
            # set titles
            fig2.suptitle(figtitle, fontsize=12,y=1)
            ax[0].set_title('integrin', fontsize=12)
            ax[0].set_ylabel('utau', fontsize=12)
            ax[2].set_title('integrin linked', fontsize=12)        
            ax[4].set_title(title_band, fontsize=12)
            
            U_aux = np.copy(U)
            V_aux = np.copy(V)
            
            for i in range(m.nvol):     
                if not i % 20 == 0:                 
                    U_aux[:m.nvol][i] = 0
                    V_aux[:m.nvol][i] = 0        
            for i in range(m.nvert):     
                    U_aux[m.nvol: m.nvol + m.nvert][i] = 0
                    V_aux[m.nvol: m.nvol + m.nvert][i] = 0             
            
            W = np.hypot(U_aux,V_aux)   
                    
            ind_sub = np.where(abs(W) <  0.1 * max(W) + 1e-12)
            U_aux[ind_sub] = None
            V_aux[ind_sub] = None 
            
            # draw subfigures
        
            plt.set_cmap('bwr')
            ddfvm.plotdiscrete(m, integrin, 'utau', fig=fig2, 
                               axes = (ax[0], ax[1]), explore = True)
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                                      figtype = 'dual')        
                
            plt.set_cmap('viridis')
            ddfvm.plotdiscrete(m, integrin_l, 'utau', fig=fig2, 
                               axes = (ax[2], ax[3]), explore = True)             
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[4], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[2], 
                                      figtype = 'dual')                              
            
            
            ddfvm.plotdiscrete(m, parameter, 'utau', cmap = colormap, fig=fig2, 
                               axes = (ax[4], ax[5]), explore = True)
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[4], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[4], 
                                      figtype = 'dual')            
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux, V_aux, figtype = 'utau', ax=ax[4],
                                     color = 'black', scale = 40, width = 0.003)                        
            if split is False:
                plt.pause(timelapse)
                        
            if barycenter == True:                  
                ax[2].plot([cell_bar_x], [cell_bar_y], 'x')
               
            return fig2, ax
    
    else:
        
        if (all_meshes == False):
    
            nb_mesh = 1
            fig2, ax = plt.subplots(nb_mesh, 4,
                                    gridspec_kw={'width_ratios': [10, 1,10,1]},
                                    figsize=(20, 10*nb_mesh),
                                    num=1,clear=True)   
            # set titles
            fig2.suptitle(figtitle, fontsize=12,y=1)
            ax[0].set_title('integrin', fontsize=12)
            ax[0].set_ylabel('utau', fontsize=12)
            ax[2].set_title('integrin linked', fontsize=12)    
                    
            U_aux = np.copy(U)
            V_aux = np.copy(V)
            
            for i in range(m.nvol):     
                if not i % 20 == 0:                 ###Bon nombre de fleche pour la gamme mesh1_6 et rectlocraf_2_6 prendre 20 pour rect2_6
                    U_aux[:m.nvol][i] = 0
                    V_aux[:m.nvol][i] = 0      
                    
            for i in range(m.nvert):    
                    U_aux[m.nvol: m.nvol + m.nvert][i] = 0
                    V_aux[m.nvol: m.nvol + m.nvert][i] = 0             
            
            W = np.hypot(U_aux,V_aux)   
            ind_sub = np.where(W <  0.1 * max(W) + 1e-12)
            U_aux[ind_sub] = None
            V_aux[ind_sub] = None 
            
            # draw subfigures
            
            #Plot on utau mesh
            plt.set_cmap('bwr')
            ddfvm.plotdiscrete(m, integrin, 'utau', fig=fig2, 
                               axes = (ax[0], ax[1]), explore = True)
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                                      figtype = 'dual')
        
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux, V_aux, figtype = 'utau', ax=ax[0],
                                     color = 'black', scale = 40, width = 0.003)
            plt.set_cmap('viridis')
            ddfvm.plotdiscrete(m, integrin_l, 'utau', fig=fig2, 
                               axes = (ax[2], ax[3]),  explore = True)    
            
            if contour_plot == True:          
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[2], 
                                      figtype = 'dual')
        
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux, V_aux, figtype = 'utau', ax=ax[2],
                                     color = 'black', scale = 40, width = 0.003)
            
            if split is False:            
                plt.pause(timelapse)
                            
            return fig2,ax
        
        else :
            nb_mesh = 3
            fig2, ax = plt.subplots(nb_mesh, 4,
                                    gridspec_kw={'width_ratios': [4, 1, 4, 1]},
                                    figsize=(15, 4*nb_mesh),
                                    num=2,clear=True)   
            # set titles
            fig2.suptitle(figtitle, fontsize=12,y=1)
            ax[0, 0].set_title('u', fontsize=12)
            ax[0, 2].set_title('v', fontsize=12)
            ax[0, 0].set_ylabel('primal', fontsize=12)
            ax[1, 0].set_ylabel('dual', fontsize=12)
            ax[2, 0].set_ylabel('utau', fontsize=12)
            
            U_aux_primal = np.copy(U)
            V_aux_primal = np.copy(V)
            
            U_aux_dual = np.copy(U)
            V_aux_dual = np.copy(V)
            
            for i in range(m.nvol):     
                if not i % 12 == 0:                 
                    U_aux_primal[:m.nvol][i] = 0
                    V_aux_primal[:m.nvol][i] = 0 
                                
            U_aux_dual[:m.nvol][i] = 0
            V_aux_dual[:m.nvol][i] = 0 
            
            for i in range(m.nvert):    
                if not i % 10 == 0:   
                    U_aux_dual[m.nvol: m.nvol + m.nvert][i] = 0
                    V_aux_dual[m.nvol: m.nvol + m.nvert][i] = 0
                     
            U_aux_primal[m.nvol: m.nvol + m.nvert][i] = 0
            V_aux_primal[m.nvol: m.nvol + m.nvert][i] = 0   
            
            W_primal = np.hypot(U_aux_primal,V_aux_primal)   
            W_dual = np.hypot(U_aux_dual,V_aux_dual)   
                    
            ind_sub_primal = np.where(abs(W_primal) <  0.1 * max(W_primal) + 1e-12)
            ind_sub_dual = np.where(abs(W_dual) <  0.1 * max(W_dual) + 1e-12)
            
            U_aux_primal[ind_sub_primal] = None
            V_aux_primal[ind_sub_primal] = None 
            
            U_aux_dual[ind_sub_dual] = None
            V_aux_dual[ind_sub_dual] = None                   
            
            # draw subfigures
            
            plt.set_cmap('bwr')
            
            #Plot on primal mesh
            ddfvm.plotdiscrete(m, integrin, 'primal', fig=fig2, 
                               axes=(ax[0, 0], ax[0, 1]))
            if contour_level == True:
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0, 0], 
                                      figtype = 'primal')
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux_primal, V_aux_primal, 
                                     figtype = 'primal', ax=ax[0, 0], 
                                     color = 'black', scale = 40, 
                                     width = 0.003)
                
            #Plot on dual mesh
            ddfvm.plotdiscrete(m, integrin, 'dual',fig=fig2, 
                               axes=(ax[1, 0], ax[1, 1]))
            if contour_level == True:
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[1, 0], 
                                      figtype='dual')
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux_dual, V_aux_dual, figtype ='dual', 
                                     ax=ax[1, 0], color = 'black', scale = 40, 
                                     width = 0.003)
                
            #Plot on utau mesh
            ddfvm.plotdiscrete(m, integrin, 'utau',fig=fig2, 
                               axes=(ax[2, 0], ax[2, 1]))
            if contour_level == True:
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[2, 0], 
                                      figtype='utau')
            if quiver_plot:
                ddfvm.quiverdiscrete(m, U_aux_primal, V_aux_primal, figtype='utau', 
                                     ax=ax[2, 0], color = 'black', scale = 40, 
                                     width = 0.003)    
            
            if split is False:
                plt.pause(timelapse)
                
            return fig2,ax
    
def affichesol_integrin_ligand_logistique(m, rho, integrin_l, U, V, parameter, 
                               cell_bar_x,cell_bar_y, figtitle, colormap, 
                               split = True, timelapse=1, quiver_plot = False, 
                               barycenter = True, contour_plot = True, 
                               grad_adh_plot = False, contour_level = 0.25, 
                               all_meshes = False, title_band = ''):
    """
    Plot a figure with several subfigures of functions on meshes.

    Parameters
    ----------
    m : mesh

    rho: function (defined on a mesh)
          function represented on the figure as a contour line withe coutour 
          level to specify.
          
    integrin_l : function (defined on a mesh)
          function represented on the figure (can be on different meshes).
          
    U,V : functions (defined on a mesh)
          functions represented as a vector field (U,V) with quivers on the figure  
      
    parameter: function (defined on a mesh)
          functions represented on the figure (optionnal)
          Description: If None only display rho and adh. Else plot the levels 
          of the parameter rates in the right box of computations.
          
    cell_bar_x, cell_bar_y : scalars
          scalars representing the position of the cell barycenter 
          
          
    quiver_plot: boolean, optional
          DESCRIPTION. If True, quivers are plotted to represent the vector 
          field (U,V). If false no quivers are plotted 
          
          
    barycenter : boolean, optional
          DESCRIPTION. If True, the cell barycenter is plotted as a cross 'x'
          on the figure. If False the barycenter is not plotted      
    
    contour_level : scalar, optionnal
           DESCRIPTION. A scalar wich represent the line level plotted for the 
           contour of rho    
          
    contour_plot: boolean, optional
          DESCRIPTION. If True, a contour line is plotted to represent the level
          line of rho at the specified contour_level. If False no line level is
          plotted
          
    split : boolean, optional
          DESCRIPTION. If True, several figures are plotted
          on screen, each one above previous. If False, each figure is cleared
          before plotting next one. The default is True
          
    timelapse : float, optional
          DESCRIPTION. Number of seconds before clearing previous figure if
          'split' is True. The default is 6.
          
    colormap : str, optional
          DESCRIPTION.   If True, plot the levels of some parameter rates in the box
          of computations.
          
    all_meshes : boolean, optionnal
          DESCRIPTION. If True the function rho is represented in a column
          on three meshes : primal, dual ans utau . If False it is only plotted
          on the mesh utau     
          
    title_band : string, optionnal
          DESCRIPTION Gives a title to the plot of an adhesive band with 
          parameter != None. Unused if parameter ==None
                    
    Returns
    -------
    None.
    """
    
    if (type(parameter) != type(None)):
        
        if grad_adh_plot:
            
            fig2, ax = plt.subplots(2, 6,
                                    gridspec_kw={'width_ratios': [10,1,10,1,10,1]},
                                    figsize=(20, 10),
                                    num=1,clear=True)   
            
            h = min(m.mes_i/2)
            #h =  round(max(m.mes_i/2),8)
            
            # set titles
            
            fig2.suptitle(figtitle, fontsize=12,y=1)
            ax[0,0].set_title(' integrin linked', fontsize=12)
            ax[0,0].set_ylabel('utau', fontsize=12)
            ax[0,2].set_title('rho', fontsize=12)        
            ax[0,4].set_title(title_band, fontsize=12)
            ax[1,0].remove()
            ax[1,1].remove()
            ax[1,2].set_title('Transversal view of the adh gradient', fontsize=12)        
            ax[1,3].remove()
            ax[1,4].remove()        
            ax[1,5].remove()         

            ind_x_50 = np.where(m.centres[:,0] == 50+h)
            ax_y_50 = m.centres[ind_x_50][:,1]
            grad_adh_coupe_50 = parameter[ind_x_50]
                            
            grad_adh_coupe_50 = np.flipud(grad_adh_coupe_50)
            
            cols = grad_adh_coupe_50
            
            points = np.array([ax_y_50,grad_adh_coupe_50]).T.reshape(-1,1,2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            
            lc = LineCollection(segments, cmap = colormap)
            lc.set_array(cols)
            lc.set_linewidth(2)
            line = ax[1,2].add_collection(lc)
            fig2.colorbar(line, ax=ax[1,2])
                            
            ax[1,2].plot([])
            ax[1,2].set_ylim((min(parameter)-0.5,max(parameter) + 0.5))
            
            U_aux = np.copy(U)
            V_aux = np.copy(V)
            
            for i in range(m.nvol):     
                if not i % 20 == 0:                 
                    U_aux[:m.nvol][i] = 0
                    V_aux[:m.nvol][i] = 0        
            for i in range(m.nvert):     
                    U_aux[m.nvol: m.nvol + m.nvert][i] = 0
                    V_aux[m.nvol: m.nvol + m.nvert][i] = 0             
            
            W = np.hypot(U_aux,V_aux)   
                    
            ind_sub = np.where(abs(W) <  0.1 * max(W) + 1e-12)
            U_aux[ind_sub] = None
            V_aux[ind_sub] = None 
            
            # draw subfigures
        
            plt.set_cmap('viridis')
            ddfvm.plotdiscrete(m, integrin_l, 'utau', fig=fig2, 
                               axes = (ax[0,0], ax[0,1]), explore = True)
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0,0], 
                                      figtype = 'dual')            

            plt.set_cmap('plasma')
            ddfvm.plotdiscrete(m, rho, 'utau', fig=fig2, 
                               axes = (ax[0,2], ax[0,3]), explore = True)    
         
            
            ddfvm.plotdiscrete(m, parameter, 'utau', cmap = colormap, fig=fig2, 
                               axes = (ax[0,4], ax[0,5]), explore = True)
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[4], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0,4], 
                                      figtype = 'dual')            
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux, V_aux, figtype = 'utau', ax=ax[0,4],
                                     color = 'black', scale = 40, width = 0.003)            

            if split is False:
                plt.pause(timelapse)
                        
            if barycenter == True:                  
                ax[0,2].plot([cell_bar_x], [cell_bar_y], 'x')
                
            return fig2, ax
                
        else:                
                  
            fig2, ax = plt.subplots(1, 4, 
                                    gridspec_kw={'width_ratios': [4,1,4,1]},
                                    figsize=(20, 10), num=1,clear=True)   
                
            # set titles
            fig2.suptitle(figtitle, fontsize=12,y=1)
            ax[0].set_title('integrin linked', fontsize=12)
            ax[0].set_ylabel('utau', fontsize=12)    
            ax[2].set_title(title_band, fontsize=12)
            
            U_aux = np.copy(U)
            V_aux = np.copy(V)
            
            for i in range(m.nvol):     
                if not i % 20 == 0:                 
                    U_aux[:m.nvol][i] = 0
                    V_aux[:m.nvol][i] = 0        
            for i in range(m.nvert):     
                    U_aux[m.nvol: m.nvol + m.nvert][i] = 0
                    V_aux[m.nvol: m.nvol + m.nvert][i] = 0             
            
            W = np.hypot(U_aux,V_aux)   
                    
            ind_sub = np.where(abs(W) <  0.1 * max(W) + 1e-12)
            U_aux[ind_sub] = None
            V_aux[ind_sub] = None 
            
            # draw subfigures
        
            plt.set_cmap('viridis')
            ddfvm.plotdiscrete(m, integrin_l, 'utau', fig=fig2, 
                               axes = (ax[0], ax[1]), explore = True)
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                                      figtype = 'dual')        
                
            
            ddfvm.plotdiscrete(m, parameter, 'utau', cmap = colormap, fig=fig2, 
                               axes = (ax[2], ax[3]), explore = True)
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[4], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[2], 
                                      figtype = 'dual')            
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux, V_aux, figtype = 'utau', ax=ax[2],
                                     color = 'black', scale = 40, width = 0.003)                        
            if split is False:
                plt.pause(timelapse)
                        
            if barycenter == True:                  
                ax[0].plot([cell_bar_x], [cell_bar_y], 'x')
               
            return fig2, ax
    
    else:
        
        if (all_meshes == False):
    
            nb_mesh = 1
            fig2, ax = plt.subplots(nb_mesh, 2,
                                    gridspec_kw={'width_ratios': [10, 1]},
                                    figsize=(20, 10*nb_mesh),
                                    num=1,clear=True)   
            # set titles
            fig2.suptitle(figtitle, fontsize=12,y=1)
            ax[0].set_title('integrin linked', fontsize=12)
            ax[0].set_ylabel('utau', fontsize=12)
                    
            U_aux = np.copy(U)
            V_aux = np.copy(V)
            
            for i in range(m.nvol):     
                if not i % 20 == 0:                 ###Bon nombre de fleche pour la gamme mesh1_6 et rectlocraf_2_6 prendre 20 pour rect2_6
                    U_aux[:m.nvol][i] = 0
                    V_aux[:m.nvol][i] = 0      
                    
            for i in range(m.nvert):    
                    U_aux[m.nvol: m.nvol + m.nvert][i] = 0
                    V_aux[m.nvol: m.nvol + m.nvert][i] = 0             
            
            W = np.hypot(U_aux,V_aux)   
            ind_sub = np.where(W <  0.1 * max(W) + 1e-12)
            U_aux[ind_sub] = None
            V_aux[ind_sub] = None 
            
            # draw subfigures
            
            #Plot on utau mesh
            plt.set_cmap('viridis')
            ddfvm.plotdiscrete(m, integrin_l, 'utau', fig=fig2, 
                               axes = (ax[0], ax[1]), explore = True)
            if contour_plot == True:
                # ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                #                       figtype = 'primal')
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0], 
                                      figtype = 'dual')
        
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux, V_aux, figtype = 'utau', ax=ax[0],
                                     color = 'black', scale = 40, width = 0.003)
                
            if split is False:            
                plt.pause(timelapse)
                            
            return fig2,ax
        
        else :
            nb_mesh = 3
            fig2, ax = plt.subplots(nb_mesh, 4,
                                    gridspec_kw={'width_ratios': [10, 1, 10,1]},
                                    figsize=(15, 4*nb_mesh),
                                    num=1,clear=True)   
            # set titles
            fig2.suptitle(figtitle, fontsize=12,y=1)
            ax[0, 0].set_title('integrin linked', fontsize=12)            
            ax[0, 2].set_title('rho', fontsize=12)
            ax[0, 0].set_ylabel('primal', fontsize=12)
            ax[1, 0].set_ylabel('dual', fontsize=12)
            ax[2, 0].set_ylabel('utau', fontsize=12)
            
            U_aux_primal = np.copy(U)
            V_aux_primal = np.copy(V)
            
            U_aux_dual = np.copy(U)
            V_aux_dual = np.copy(V)
            
            for i in range(m.nvol):     
                if not i % 12 == 0:                 
                    U_aux_primal[:m.nvol][i] = 0
                    V_aux_primal[:m.nvol][i] = 0 
                                
            U_aux_dual[:m.nvol][i] = 0
            V_aux_dual[:m.nvol][i] = 0 
            
            for i in range(m.nvert):    
                if not i % 10 == 0:   
                    U_aux_dual[m.nvol: m.nvol + m.nvert][i] = 0
                    V_aux_dual[m.nvol: m.nvol + m.nvert][i] = 0
                     
            U_aux_primal[m.nvol: m.nvol + m.nvert][i] = 0
            V_aux_primal[m.nvol: m.nvol + m.nvert][i] = 0   
            
            W_primal = np.hypot(U_aux_primal,V_aux_primal)   
            W_dual = np.hypot(U_aux_dual,V_aux_dual)   
                    
            ind_sub_primal = np.where(abs(W_primal) <  0.1 * max(W_primal) + 1e-12)
            ind_sub_dual = np.where(abs(W_dual) <  0.1 * max(W_dual) + 1e-12)
            
            U_aux_primal[ind_sub_primal] = None
            V_aux_primal[ind_sub_primal] = None 
            
            U_aux_dual[ind_sub_dual] = None
            V_aux_dual[ind_sub_dual] = None                   
            
            # draw subfigures
            
            plt.set_cmap('viridis')
            
            #Plot on primal mesh
            ddfvm.plotdiscrete(m, integrin_l, 'primal', fig=fig2, 
                               axes=(ax[0, 0], ax[0, 1]))
            if contour_level == True:
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0, 0], 
                                      figtype = 'primal')
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux_primal, V_aux_primal, 
                                     figtype = 'primal', ax=ax[0, 0], 
                                     color = 'black', scale = 40, 
                                     width = 0.003)
                
            #Plot on dual mesh
            ddfvm.plotdiscrete(m, integrin_l, 'dual',fig=fig2, 
                               axes=(ax[1, 0], ax[1, 1]))
            if contour_level == True:
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[1, 0], 
                                      figtype='dual')
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux_dual, V_aux_dual, figtype ='dual', 
                                     ax=ax[1, 0], color = 'black', scale = 40, 
                                     width = 0.003)
                
            #Plot on utau mesh
            ddfvm.plotdiscrete(m, integrin_l, 'utau',fig=fig2, 
                               axes=(ax[2, 0], ax[2, 1]))
            if contour_level == True:
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[2, 0], 
                                      figtype='utau')
            if quiver_plot:
                ddfvm.quiverdiscrete(m, U_aux_primal, V_aux_primal, figtype='utau', 
                                     ax=ax[2, 0], color = 'black', scale = 40, 
                                     width = 0.003)    
                
            plt.set_cmap('plasma')   
                
            #Plot on primal mesh
            ddfvm.plotdiscrete(m, rho, 'primal', fig=fig2, axes=(ax[0, 2], ax[0, 3]))      
            if contour_level == True:
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[0, 2], 
                                      figtype = 'primal')
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux_primal, V_aux_primal, figtype = 'primal', 
                                     ax=ax[0, 2], color = 'black', scale = 40, 
                                     width = 0.003)
                
            #Plot on dual mesh
            ddfvm.plotdiscrete(m, rho, 'dual',fig=fig2, axes=(ax[1, 2], ax[1, 3]))
            if contour_level == True:
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[1, 2], 
                                      figtype='dual')
            if quiver_plot == True:
                ddfvm.quiverdiscrete(m, U_aux_dual, V_aux_dual, figtype ='dual', 
                                     ax=ax[1, 2], color = 'black', scale = 40, 
                                     width = 0.003)
                
            #Plot on utau mesh
            ddfvm.plotdiscrete(m, rho, 'utau',fig=fig2, axes=(ax[2, 2], ax[2, 3]))
            if contour_level == True:
                ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax[2, 2], 
                                      figtype='utau')
            if quiver_plot:
                ddfvm.quiverdiscrete(m, U_aux_primal, V_aux_primal, figtype='utau', 
                                     ax=ax[2, 2], color = 'black', scale = 40, 
                                     width = 0.003)    
            
            if split is False:
                plt.pause(timelapse)
                
            return fig2,ax    
        
        
def affichesol_fast(m, rho, U, V, parameter, cell_bar_x,cell_bar_y, figtitle, 
                   colormap, split = True, timelapse = 1, quiver_plot = True, barycenter = True, 
                   contour_plot = True, compare_plot = False, contour_level = 0.25, title_band = ''):
    
    """
    Plot a figure with several subfigures of functions on meshes.

    Parameters
    ----------
    m : mesh

    rho: function (defined on a mesh)
          function represented on the figure as a contour line withe coutour 
          level to specify.
          
    func : function (defined on a mesh)
          function represented on the figure (can be on different meshes).
          
    U,V : functions (defined on a mesh)
          functions represented as a vector field (U,V) with quivers on the figure  
      
    parameter: function (defined on a mesh)
          functions represented on the figure (optionnal)
          Description: If None only display rho and adh. Else plot the levels 
          of the parameter rates in the right box of computations.
          
    cell_bar_x, cell_bar_y : scalars
          scalars representing the position of the cell barycenter 
          
          
    quiver_plot: boolean, optional
          DESCRIPTION. If True, quivers are plotted to represent the vector 
          field (U,V). If false no quivers are plotted 
          
          
    barycenter : boolean, optional
          DESCRIPTION. If True, the cell barycenter is plotted as a cross 'x'
          on the figure. If False the barycenter is not plotted      
    
    contour_level : scalar, optionnal
           DESCRIPTION. A scalar wich represent the line level plotted for the 
           contour of rho    
          
    contour_plot: boolean, optional
          DESCRIPTION. If True, a contour line is plotted to represent the level
          line of rho at the specified contour_level. If False no line level is
          plotted
          
    split : boolean, optional
          DESCRIPTION. If True, several figures are plotted
          on screen, each one above previous. If False, each figure is cleared
          before plotting next one. The default is True
          
    timelapse : float, optional
          DESCRIPTION. Number of seconds before clearing previous figure if
          'split' is True. The default is 6.
          
    colormap : 
                             
    title_band : string, optionnal
          DESCRIPTION Gives a title to the plot of an adhesive band with 
          parameter != None. Unused if parameter ==None
          
    Returns
    -------
    None.
    """      
    
    if compare_plot:
        
        fig2, ax = plt.subplots(1, 2,
                                gridspec_kw={'width_ratios': [5,5]},
                                figsize=(20, 10),
                                num=1,clear=True)   
        # set titles
        
        fig2.suptitle(figtitle, fontsize=12,y=1)
        
        rho1 = rho[0]
        rho2 = rho[1]   
        
        U1 = U[0]
        U2 = U[1]
        
        V1 = V[0]
        V2 = V[1]
        
        cell_bar_x_1 = cell_bar_x[0]        
        cell_bar_x_2 = cell_bar_x[1]
        
        cell_bar_y_1 =cell_bar_y[0]        
        cell_bar_y_2 = cell_bar_y[1]
        
        U_aux1 = np.copy(U1)
        V_aux1 = np.copy(V1)
        
        U_aux2 = np.copy(U2)
        V_aux2 = np.copy(V2)
        
        for i in range(m.nvol):     
            if not i % 20 == 0:
                U_aux1[:m.nvol][i] = 0
                V_aux1[:m.nvol][i] = 0                   
                
                U_aux2[:m.nvol][i] = 0
                V_aux2[:m.nvol][i] = 0   
                
        for i in range(m.nvert):    
                U_aux1[m.nvol: m.nvol + m.nvert][i] = 0
                V_aux1[m.nvol: m.nvol + m.nvert][i] = 0  
                
                U_aux2[m.nvol: m.nvol + m.nvert][i] = 0
                V_aux2[m.nvol: m.nvol + m.nvert][i] = 0         
        
        W1 = np.hypot(U_aux1,V_aux1)   
        ind_sub = np.where(W1 <  0.1 * max(W1) + 1e-12)
        U_aux1[ind_sub] = None
        V_aux1[ind_sub] = None 
        
        W2 = np.hypot(U_aux2,V_aux2)   
        ind_sub = np.where(W2 <  0.1 * max(W2) + 1e-12)
        U_aux2[ind_sub] = None
        V_aux2[ind_sub] = None         
        
        # draw subfigures
        
        #Plot on utau mesh
        
        plt.set_cmap('viridis')
        ddfvm.plotdiscrete_new(m, parameter, 'utau', fig=fig2, axes = ax[0], cmap = colormap)        
        ddfvm.plotdiscrete_new(m, parameter, 'utau', fig=fig2, axes = ax[1], cmap = colormap)
        
        if contour_plot == True:
            
            ddfvm.contourdiscrete(m, rho1, [contour_level], ax=ax[0], 
                                  figtype = 'primal')            
            
            ddfvm.contourdiscrete(m, rho2, [contour_level], ax=ax[1], 
                                  figtype = 'primal')

        if quiver_plot == True:
            ddfvm.quiverdiscrete(m, U_aux1, V_aux1, figtype = 'utau', ax=ax[0],
                                 color = 'black', scale = 40, width = 0.003)            
            
            ddfvm.quiverdiscrete(m, U_aux2, V_aux2, figtype = 'utau', ax=ax[1],
                                 color = 'black', scale = 40, width = 0.003)
            
        
        if barycenter == True:                  
            ax[0].plot([cell_bar_x_1], [cell_bar_y_1], 'x')            
            ax[1].plot([cell_bar_x_2], [cell_bar_y_2], 'x')
            
        if split is False:            
            plt.pause(timelapse)
        
    else:
    
        nb_mesh = 1
        fig2, ax = plt.subplots(nb_mesh, 1,
                                gridspec_kw={'width_ratios': [10]},
                                figsize=(20, 10*nb_mesh),
                                num=1,clear=True)   
        # set titles
        
        fig2.suptitle(figtitle, fontsize=20,y=1)
        ax.set_title(title_band, fontsize=20)
                
        U_aux = np.copy(U)
        V_aux = np.copy(V)
        
        for i in range(m.nvol):     
            if not i % 12 == 0:
                U_aux[:m.nvol][i] = 0
                V_aux[:m.nvol][i] = 0      
                
        for i in range(m.nvert):    
                U_aux[m.nvol: m.nvol + m.nvert][i] = 0
                V_aux[m.nvol: m.nvol + m.nvert][i] = 0             
        
        W = np.hypot(U_aux,V_aux)   
        ind_sub = np.where(W <  0.1 * max(W) + 1e-12)
        U_aux[ind_sub] = None
        V_aux[ind_sub] = None 
        
        # draw subfigures
        
        #Plot on utau mesh
        plt.set_cmap('viridis')
        ddfvm.plotdiscrete_new(m, parameter, 'utau', fig=fig2, cmap = colormap)
        if contour_plot == True:
            ddfvm.contourdiscrete(m, rho, [contour_level], ax=ax, 
                                  figtype = 'primal')
    
        if quiver_plot == True:
            ddfvm.quiverdiscrete(m, U_aux, V_aux, figtype = 'utau', ax=ax,
                                 color = 'black', scale = 40, width = 0.003)     
            
        if barycenter == True:
            ax.plot([cell_bar_x], [cell_bar_y], 'x')
            
        if split is False:            
            plt.pause(timelapse)
                        
        return fig2,ax
            
# Latex Output
            
def latex_output(single, exact_sol, max_min_rho, errorLinfL2, errorL2H1, error_time,
                 mesh_name, numtest, latex_mesh_name, nom_rho, nom_u, nom_v, nom_adh,
                 scale_x, scale_y, imin, imax, dt, Tmax, Nt, D_rho, D_p, D_adh, a_0, 
                 tau_1, tau_2, omega, beta, gamma, alpha, zeta, eps, delta0, mu,
                 sigma, min_rho_tab,max_rho_tab, t0, t1, t2, t3, M):
        
    if single:
        
        filetex =  (rep_results + 'Migration_phasefield_' + str(mesh_name) 
                    + '_test' + str(numtest) +'.tex')
        
    else : 
        filetex =  rep_results + 'Migration_phasefield_set_' + str(mesh_name) + '_test' + str(numtest) +'.tex'
        
    f = open(filetex,"w")
    
    if single:
        
        f.write("\paragraph{Test on %s } ~ \n \medskip \n " %(str(latex_mesh_name))) 
        
    else : 
        
        f.write("\paragraph{Test on the set of %s, test\_%s } ~ \n \medskip \n" %(str(mesh_name), str(numtest)))
            
    f.write("\\begin{itemize} \n")
    
    if exact_sol:
        
        f.write("\item Tests exact solutions : \n")
        f.write("\\begin{itemize} \n")
        f.write("\item %s  \n" %(nom_rho,))
        f.write("\item %s  \n" %(nom_u,))
        f.write("\item %s  \n" %(nom_v,))
        f.write("\item %s  \n" %(nom_adh,))
        f.write("\\end{itemize} \n")
        
    else:
        
        f.write('\item Initial condition\n')
        f.write("\\begin{itemize}\n")
        f.write("\item For $\\rho$ : $\\rho(x,y) =  \\frac{1}{2} \\left(1- th( 100 (x-50)^2 + (y-50)^2 -r ^2) \\right)$ \n")
        f.write("\item For u : $u_0(x,y) = 0$ if $\\rho_{0}(x,y) = 0$ and 1 else \n")
        f.write("\item For v : $v_0(x,y) = 0$ \n")
        f.write("\item For A : $A_0(x,y) = 0$ \n")
        f.write("\\end{itemize} \n")
        
    f.write("\item Discretisation data : \n")
    f.write("\\begin{itemize}\n")
    
    f.write("\item Space discretisation : ")
    
    if single:
        
        f.write("Mesh : %s , \n" %(str(latex_mesh_name),))
        f.write("Mesh size = %2.6f \n" %(M.size,))
        f.write("Box size on x axis = %i \n" %(scale_x))
        f.write("Box size on y axis = %i \n" %(scale_y))
        
    if not single:
        f.write("Meshes from %s to  %s \n" %(str(mesh_name) + '\_' + str(imin), str(mesh_name) + '\_' + str(imax)))
        
    f.write("\item Time discretisation : ")
    f.write("$T_{max} = $ %2.3f,\, $dt = $ %1.2e, \n" %(Tmax,dt))
    f.write('\end{itemize}\n')
    
    f.write('\item Parameters \n')
    f.write("\\begin{itemize}\n")
    f.write("\item Diffusion coefficient : \n")
    f.write("$D_{\\rho }$ = % 2.1f , \, $D_p = $ %2.1f , \, $D_A = $ %2.1f \n" %(D_rho,D_p,D_adh))
    f.write("\item Linear/collective attachment rate and detachment rate of adhesion sites : ")
    f.write("$a_0 = $ %2.2f,\, \n" %(a_0,))
    f.write("\item Actin depolymerisation rate inside/outside the cell :\n")
    f.write("$\\tau_1^{-1} = $ %2.2f, \, $\\tau_2^{-1} = $ %2.2f \n" %(tau_1*omega,tau_2*omega))
    f.write("\item Actin polymerisation rate at the cell membrane : \n")
    f.write("$\\beta= $ %2.2f, \n" %beta)
    f.write("\item Contractility coefficient :\n")
    f.write("$\\gamma= $ %2.2f, \n" %gamma)
    f.write("\item Propulsion coefficient :\n")
    f.write("$\\alpha= $ %2.2f, \n" %alpha)
    f.write("\item Regularisation parameter for actin polymerisation :\n")
    f.write("$\\varepsilon = $ %2.2f, \n" %eps)
    f.write("\item Free energy coefficients (double well form) :\n")
    f.write("$\\zeta = $ %d, \, $\\delta_{0} = $ %2.2f, \, $\\mu = $ %2.2f, \, $\\sigma = $ %2.2f, \n" %(zeta,delta0,mu,sigma))
    f.write('\\end{itemize}\n')
    
    if max_min_rho:
        f.write("\item Maximum principle for $\\rho$ : \n ")
        f.write("\\begin{table}[h!] \n")
        f.write("\\begin{center} \n")
        f.write("\\begin{tabular}{|c|c|c|} \n")
        f.write("\\hline \n")
        f.write("Refinement & min($\\rho$) & max($\\rho$) \\\ \n ")
        f.write("\\hline \n")
        
        for i in range(imin,imax+1):
            f.write(" %s & %f2.5 &  %f2.5  \\\ \n " %(str(i) , min_rho_tab[i -imin] , max_rho_tab[i -imin]))
            f.write("\\hline \n")
        f.write("\\end{tabular} \n")  
        f.write("\\end{center} \n")
        
        if single:
            f.write("\\caption{Max($\\rho$) and min($\\rho$) for %s} \n" %(str(latex_mesh_name),))
            
        if not single:
            f.write("\\caption{Max($\\rho$) and min($\\rho$) for %s to %s} \n" %((str(mesh_name) + '\_' + 
                str(imin), str(mesh_name) + '\_' + str(imax))))
            
        f.write("\\end{table} \n")
            
    f.write('\\end{itemize}\n')
    
    if single:
        
        if error_time:
            f.write('\\begin{figure}[!h] \n')
            nomfile_time ='Error_time_'+ str(mesh_name) +'_test' + str(numtest)
            f.write('\\begin{center}\n')
            f.write('\\includegraphics[scale = 0.6 ]{%s}\n'%(nomfile_time)) 
            f.write("\\end{center} \n")
            f.write("\\caption{$L^2$ Error with respect to time on the %s} \n" %(str(latex_mesh_name),))
            f.write('\\end{figure} \n') 
        
    if not single:
        
        if errorLinfL2 and errorL2H1:
            f.write('\\begin{figure}[!h] \n')
            f.write("\\begin{center} \n")
            nomfile_LinfL2 ='Error_LinfL2_set_'+ str(mesh_name) +'_test' + str(numtest)
            nomfile_L2H1 ='Error_L2H1_set_'+ str(mesh_name) +'_test' + str(numtest)
            f.write('\\begin{minipage}{\\textwidth}\n')
            f.write('\\begin{minipage}{0.48 \\textwidth}\n')
            f.write('\\includegraphics[width = 0.9 \\textwidth]{%s}\n'%(nomfile_LinfL2))
            f.write('\\end{minipage}')
            f.write('\\hspace{0.5cm} \n \\begin{minipage}{0.48\\textwidth} \n')
            f.write('\\includegraphics[width = 0.9 \\textwidth]{%s}\n'%(nomfile_L2H1))
            f.write('\\end{minipage} \n')
            f.write('\\end{minipage} \n')     
            f.write("\\end{center} \n")
            f.write("\\caption{Error $L^{\\infty}_t(L^2_x)$ on the left and $L^{2}_t(H^1_x)$ on the right} \n")
            f.write('\\end{figure} \n') 
                    
        if errorLinfL2 and not errorL2H1:
            f.write('\\begin{figure}[!h] \n')
            f.write('\\begin{center} \n')
            nomfile ='Error_LinfL2_set_'+ str(mesh_name) +'_test' + str(numtest) 
            f.write('\\includegraphics[width=\\textwidth]{%s}\n'%(nomfile))
            f.write('\\end{center} \n')
            f.write('\\end{figure} \n') 
        
        if errorL2H1 and not errorLinfL2:
            f.write('\\begin{figure}[!h] \n')
            f.write('\\begin{center} \n')
            nomfile ='Error_L2H1_set_'+ str(mesh_name) +'_test' + str(numtest) 
            f.write('\includegraphics[width=\\textwidth]{%s}\n'%(nomfile))
            f.write('\\end{center} \n')
            f.write('\\end{figure} \n') 
            
    f.write("\\newpage")
    f.write('\\begin{figure}[!h] \n')
    f.write('\\begin{center} \n')
    
    if exact_sol:
        
        if single:
            nomfile = ('Solution_rho_adh_time_' + str((Nt-1)*dt) 
                        + '_' + str(mesh_name) +'_test' + str(numtest) + '.png')
            
        if not single:
            nomfile ='Solution_set_'+ str(mesh_name) +'_test' + str(numtest) 
            
        f.write('\\includegraphics[width=\\textwidth]{%s}\n'%(nomfile))
        f.write('\\end{center} \n')
        
        if single:
            f.write('\\caption{Numerical solution at time t = %2.3f refinement %s} \n' %(Tmax, str(latex_mesh_name)))
            
        if not single:
            f.write('\\caption{Numerical solution at time t = %2.3f refinement %s\_%d} \n' %(Tmax, str(mesh_name), imax))
            
        f.write('\\end{figure} \n') 
        
    else:
        
        if single:
            
            for k in [0,t0,t1,t2,t3,(Nt-1)*dt]:
                nomfile = ('Solution_rho_adh_time_' + str(k) 
                            + '_' + str(mesh_name) +'_test' + str(numtest) + '.png')
                f.write('\\includegraphics[width=\\textwidth]{%s}\n'%(nomfile))
                f.write('\\end{center} \n')
                f.write('\\caption{Numerical solution rho adh at time t = %2.3f refinement %s} \n' %(k, str(latex_mesh_name)))
                f.write('\\end{figure} \n') 
                
    f.close()   
        
def animation_result(Nt,t_display,ntest,mesh_name):        
        img_array = []        
        for i in range(int((Nt-1)/t_display)):
            filename = ('Results/Test' + str(ntest)  + '/Solution_rho_adh_time_'+ str(i) + '_' 
                        + mesh_name + '_test' + str(ntest) + '.png')
            print(filename)
            img = cv2.imread(filename)
            height, width, layers = img.shape
            size = (width,height)
            img_array.append(img)

        out = cv2.VideoWriter('Results/Test'  + str(ntest) + '/migration_test_' + str(ntest) + '.mp4',cv2.VideoWriter_fourcc(*'DIVX'), 7, size)
     
        for i in range(len(img_array)):
            out.write(img_array[i])
            
        out.release()        
 
    
def animation_result_init(Nt,t_display,ntest,mesh_name):
    img_array = []
    for i in range(int(6 + (Nt-1)/t_display)):
        filename = ('Results/Test' + str(ntest)  + '/Solution_rho_adh_time_'+ str(i) + '_' 
                    + mesh_name + '_test' + str(ntest) + '.png')
        print(filename)
        img = cv2.imread(filename)
        height, width, layers = img.shape
        size = (width,height)
        img_array.append(img)

    out = cv2.VideoWriter('Results/Test'  + str(ntest) + '/migration_test_' + str(ntest) + '.mp4',cv2.VideoWriter_fourcc(*'DIVX'), 7, size)
     
    for i in range(len(img_array)):
        out.write(img_array[i])
    out.release()
    

