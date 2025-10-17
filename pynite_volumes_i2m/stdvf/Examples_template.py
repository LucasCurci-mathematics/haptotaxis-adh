#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr 10 16:40:19 2020

@author: fhubert
"""
import numpy as np



def ue(x,ue_choice=0):
    if ue_choice==0:
        return np.sin(np.pi*x[:, 0])*np.sin(np.pi*x[:, 1])
    if ue_choice==1:
        return np.sin(np.pi*x[:, 0]+np.pi/2.0)*np.sin(np.pi*x[:, 1]+np.pi/2.0)
    if ue_choice==2:
        return np.sin(np.pi*x[:, 0])*np.sin(np.pi*x[:, 1])+1
    if ue_choice==3:
        return 1.0+0.0*x[:,0]
    if ue_choice==4:
        return 1.0*x[:,1]
    if ue_choice==5:
        return 1.0*x[:,0]
    
def gradue(x,ue_choice=0):
    dx = 0.0*x[:,0]
    dy = 0.0*x[:,0] 
    if ue_choice==0 or ue_choice==2:
        dx = np.pi*np.cos(np.pi*x[:, 0])*np.sin(np.pi*x[:, 1])
        dy = np.pi*np.sin(np.pi*x[:, 0])*np.cos(np.pi*x[:, 1])
    if ue_choice==1:
        dx = np.pi*np.cos(np.pi*x[:, 0]+np.pi/2.0)*np.sin(np.pi*x[:, 1]+np.pi/2.0)
        dy = np.pi*np.sin(np.pi*x[:, 0]+np.pi/2.0)*np.cos(np.pi*x[:, 1]+np.pi/2.0)
    if ue_choice==4:
        dy=1.0+0*x[:,1]
    if ue_choice==5:
        dx=1.0+0*x[:,1]
    
        
    return np.array([dx,dy]) 

def D2ue(x,ue_choice=0):
    dxx = 0.0*x[:,0]
    dxy = 0.0*x[:,0]
    dyy = 0.0*x[:,0]
    
    if ue_choice==0 or ue_choice==2:
        dxx = - np.pi**2*np.sin(np.pi*x[:, 0])*np.sin(np.pi*x[:, 1])
        dxy =   np.pi**2*np.cos(np.pi*x[:, 0])*np.cos(np.pi*x[:, 1])
        dyy = - np.pi**2*np.sin(np.pi*x[:, 0])*np.sin(np.pi*x[:, 1])
        
    if ue_choice==1:
        dxx = -np.pi**2*ue(x,ue_choice)
        dxy =  np.pi**2*np.cos(np.pi*x[:, 0]+np.pi/2.0)*np.cos(np.pi*x[:, 1]+np.pi/2.0)
        dyy = dxx
    
   
        
    return dxx,dxy,dyy 
  
def q(x,q_choice=0):
    return 0.0+0.0*x[:,0]

def nu(x,nu_choice=0):
    return 1.0+0.0*x[:,0]
    
def source(x,source_choice=0,ue_choice=0,nu_choice=0,q_choice=0):
    if source_choice==-1:
        return -nu(x,nu_choice)*(D2ue(x,ue_choice)[0]+D2ue(x,ue_choice)[2])+q(x,nu_choice)*ue(x,ue_choice)
    if source_choice==0:
          return (2*np.pi**2*nu(x,nu_choice)+q(x,nu_choice))*np.sin(np.pi*x[:, 0])*np.sin(np.pi*x[:, 1])
    if source_choice==1:
          return (2*np.pi**2*nu(x,nu_choice)+q(x,nu_choice))*np.sin(np.pi*x[:, 0]+np.pi/2.0)*np.sin(np.pi*x[:, 1]+np.pi/2.0)
    if source_choice==2:
          return (2*np.pi**2*nu(x,nu_choice)+q(x,nu_choice))*np.sin(np.pi*x[:, 0])*np.sin(np.pi*x[:, 1]) 
    if source_choice==3: 
          return 0.0*x[:,0]
        

def bndcd(E,bndcd_choice,ue_choice):
    
    if bndcd_choice==0: # dirichlet homogene fort partout 
        return {'dirstr':((E.bndvert,),(np.arange(E.nbnd),))} #liste des sommets qui ne seront pas des inconnues, liste des aretes dirichlet
    elif bndcd_choice==1: # dirichlet non homogene fort partout base sur ue 
        return {'dirstr':((E.bndvert,ue(E.vert[E.bndvert],ue_choice)),(np.arange(E.nbnd),ue(E.xs_b,ue_choice)))} 
    elif bndcd_choice==2: # dirichlet non homogene faible partout 
        return {'dirwk':((np.arange(E.nbnd),ue(E.xs_b,ue_choice)),)}
    elif bndcd_choice==3: # conditions neumann non homogenes
        return{'neu':((np.arange(E.nbnd),gradue(E.xs_b,ue_choice)),)}
    elif bndcd_choice==5: # conditions neumann-dirichlet fort mixte homogenes
        return{'neu':((E.bndvert,),(np.arange(E.nbnd),))}
    else:
        return {}
    
     