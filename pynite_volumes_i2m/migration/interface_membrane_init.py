#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 14 23:57:49 2023

@author: lcurci
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 30})

def f(x,epsilon):
    return 0.5 * (1 + np.tanh(x/(2*np.sqrt(2)*epsilon)))

x = np.arange(-150,150,1)
y1 = f(x,1)
y2 = f(x,10)
y3 = f(x,5)
plt.plot(x,y1,lw = 4,label=r'$\tilde{\varepsilon}=1$', color = 'b')
plt.plot(x,y3,lw = 4,label=r'$\tilde{\varepsilon}=5$', color = 'k')
plt.plot(x,y2,lw = 4,label=r'$\tilde{\varepsilon}=10$', color = 'r')
plt.legend(fontsize = '30')
plt.axvline(x=10,lw = 4,color = 'b', linestyle = '--')
plt.axvline(x=-10,lw = 4,color = 'b',linestyle = '--')
plt.axvline(x=50,lw = 4,color = 'k', linestyle = '--')
plt.axvline(x=-50,lw = 4,color = 'k',linestyle = '--')
plt.axvline(x=100,lw = 4,color = 'r',linestyle = '--')
plt.axvline(x=-100,lw = 4,color = 'r',linestyle = '--')
plt.grid()