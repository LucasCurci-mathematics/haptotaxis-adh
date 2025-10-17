#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 22 10:19:02 2022

@author: lucascurci
"""
import defusedxml.ElementTree as ET

def load_example(filename):
    
    ex = ET.parse(filename)
    comp = ex.getroot()
    cmd  = "outfile = " + comp.attrib['name'] + '_' + comp.attrib['output_file'] + '\n'
    numtest = comp.attrib['output_file'] 
    
    for part in comp:
        if part.tag == "simulation":
            
            for param in part:
                
                if param.tag == "test_time":
                    cmd += "test_time = " + param.attrib['t'] + "\n"
                    test_time = float(param.attrib['t'])
                        
                if param.tag == "test_config":
                    cmd += "trajectory = " + param.attrib['trajectory'] + "\n"
                    trajectory = eval(param.attrib['trajectory'])
                    cmd += "velocity = " + param.attrib['velocity'] + "\n"
                    velocity = eval(param.attrib['velocity'])
                    cmd += "contouring = " + param.attrib['contouring'] + "\n"
                    contouring = eval(param.attrib['contouring'])     
                    cmd += "migration_plot = " + param.attrib['migration_plot'] + "\n"
                    migration_plot = eval(param.attrib['migration_plot'])    
                    cmd += "band_plot = " + param.attrib['band_plot'] + "\n"
                    band_plot = eval(param.attrib['band_plot'])                             
                    cmd += "fast_display_band = " + param.attrib['fast_display_band'] + "\n"
                    fast_display_band = eval(param.attrib['fast_display_band'])                             
                    cmd += "compare_two_plots = " + param.attrib['compare_two_plots'] + "\n"
                    compare_two_plots = eval(param.attrib['compare_two_plots'])                    
                    
                if param.tag == "test_name":
                    cmd += "Test1 = " + param.attrib['Test1'] + "\n"
                    Test1 = str(param.attrib['Test1'])
                    cmd += "Test2 = " + param.attrib['Test2'] + "\n"
                    Test2 = str(param.attrib['Test2'])
                    cmd += "Test3 = " + param.attrib['Test3'] + "\n"
                    Test3 = str(param.attrib['Test3'])
                    cmd += "Test4 = " + param.attrib['Test4'] + "\n"
                    Test4 = str(param.attrib['Test4'])    
                    cmd += "Test5 = " + param.attrib['Test5'] + "\n"
                    Test5 = str(param.attrib['Test5'])                        
                    cmd += "Test6 = " + param.attrib['Test6'] + "\n"
                    Test6 = str(param.attrib['Test6'])                                 
                    cmd += "Test7 = " + param.attrib['Test7'] + "\n"
                    Test7 = str(param.attrib['Test7'])                                                   
                    cmd += "Test8 = " + param.attrib['Test8'] + "\n"
                    Test8 = str(param.attrib['Test8'])                                                                 
                    cmd += "Test9 = " + param.attrib['Test9'] + "\n"
                    Test9 = str(param.attrib['Test9'])                                                                 
                    cmd += "Test10 = " + param.attrib['Test10'] + "\n"
                    Test10 = str(param.attrib['Test10']) 
                    
                if param.tag == "test_color":
                    cmd += "color1 = " + param.attrib['color1'] + "\n"
                    color1 = str(param.attrib['color1'])
                    cmd += "color2 = " + param.attrib['color2'] + "\n"
                    color2 = str(param.attrib['color2'])
                    cmd += "color3 = " + param.attrib['color3'] + "\n"
                    color3 = str(param.attrib['color3'])
                    cmd += "color4 = " + param.attrib['color4'] + "\n"
                    color4 = str(param.attrib['color4'])    
                    cmd += "color5 = " + param.attrib['color5'] + "\n"
                    color5 = str(param.attrib['color5'])    
                    cmd += "color6" + param.attrib['color6'] + "\n"
                    color6 = str(param.attrib['color6'])                         
                    cmd += "color7" + param.attrib['color7'] + "\n"
                    color7 = str(param.attrib['color7'])                                       
                    cmd += "color8" + param.attrib['color8'] + "\n"
                    color8 = str(param.attrib['color8'])                                                          
                    cmd += "color9" + param.attrib['color9'] + "\n"
                    color9 = str(param.attrib['color9'])                                                         
                    cmd += "color10" + param.attrib['color10'] + "\n"
                    color10 = str(param.attrib['color10'])    
                    
                if param.tag == "test_legend":
                    cmd += "legend1 = " + param.attrib['legend1'] + "\n"
                    legend1 = str(param.attrib['legend1'])
                    cmd += "legend2 = " + param.attrib['legend2'] + "\n"
                    legend2 = str(param.attrib['legend2'])
                    cmd += "legend3 = " + param.attrib['legend3'] + "\n"
                    legend3 = str(param.attrib['legend3'])
                    cmd += "legend4 = " + param.attrib['legend4'] + "\n"
                    legend4 = str(param.attrib['legend4'])    
                    cmd += "legend5 = " + param.attrib['legend5'] + "\n"
                    legend5 = str(param.attrib['legend5'])    
                    cmd += "legend6 = " + param.attrib['legend6'] + "\n"
                    legend6 = str(param.attrib['legend6'])                        
                    cmd += "legend7 = " + param.attrib['legend7'] + "\n"
                    legend7 = str(param.attrib['legend7'])                                          
                    cmd += "legend8 = " + param.attrib['legend8'] + "\n"
                    legend8 = str(param.attrib['legend8'])                                                             
                    cmd += "legend9 = " + param.attrib['legend9'] + "\n"
                    legend9 = str(param.attrib['legend9'])                                                             
                    cmd += "legend10 = " + param.attrib['legend10'] + "\n"
                    legend10 = str(param.attrib['legend10'])    
                    
                if param.tag == "test_box":
                    cmd += "box_x = " + param.attrib['box_x'] + "\n"
                    box_x = int(param.attrib['box_x'])
                    cmd += "box_y = " + param.attrib['box_y'] + "\n"
                    box_y = int(param.attrib['box_y'])
                    
                if param.tag == "test_title":
                    cmd += "title = " + param.attrib['title'] + "\n"
                    title = str(param.attrib['title'])
                    
                if param.tag == "test_param":
                    cmd += "test_detachment = " + param.attrib['test_detachment'] + "\n"
                    test_detachment = eval(param.attrib['test_detachment'])
                    cmd += "test_creation = " + param.attrib['test_creation'] + "\n"
                    test_creation = eval(param.attrib['test_creation'])                    
                    cmd += "test_propulsion = " + param.attrib['test_propulsion'] + "\n"
                    test_propulsion = eval(param.attrib['test_propulsion'])                    
                    cmd += "test_pol = " + param.attrib['test_pol'] + "\n"
                    test_pol = eval(param.attrib['test_pol'])                    
                    cmd += "test_contractility = " + param.attrib['test_contractility'] + "\n"
                    test_contractility = eval(param.attrib['test_contractility'])                    
                    cmd += "test_ligand = " + param.attrib['test_ligand'] + "\n"
                    test_ligand = eval(param.attrib['test_ligand'])                                 
                    cmd += "test_angles = " + param.attrib['test_angles'] + "\n"
                    test_angles = eval(param.attrib['test_angles'])
                    cmd += "test_pentes_gradient = " + param.attrib['test_pentes_gradient'] + "\n"
                    test_pentes_gradient = eval(param.attrib['test_pentes_gradient'])                  
                    
                if param.tag == "test_colormap":
                    cmd += "colormap = " + param.attrib['colormap'] + "\n"
                    colormap = str(param.attrib['colormap'])       
                    
                if param.tag == "test_directory":
                    cmd += "rep_result = " + param.attrib['rep_result'] + "\n"
                    rep_result = str(param.attrib['rep_result'])                        
 
    print(cmd)

    return (cmd,numtest,test_time,trajectory,velocity,contouring,migration_plot, 
            band_plot,fast_display_band,compare_two_plots,Test1,Test2,Test3, Test4,
            Test5,Test6,Test7,Test8, Test9, Test10, color1, color2, color3,color4,
            color5,color6,color7, color8, color9, color10, legend1, legend2,legend3,
            legend4, legend5,legend6, legend7, legend8, legend9, legend10, box_x,box_y,
            title,test_detachment, test_creation, test_propulsion,test_pol,
            test_contractility, test_ligand, test_angles, test_pentes_gradient,
            colormap, rep_result)