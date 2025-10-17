# -*- coding: utf-8 -*-
"""
Created on Mon May 20 09:37:14 2019

@author: fhubert
"""

from edgestruct import *
import numpy as np
import matplotlib.pyplot as plt
plt.close('all')

a=0
b=1
c=0
d=1
nx=20
ny=20
pa=0.00001 #duree pause dessin
alpha =0.5 # coef de regularite du maillage
freq=10
choix_channel=5
plot_numvert=0
plot_center=1

def channel_def(choix,x):
    """channel_def(choix,x)
        channel defined by (x,y) such that
        y >fm(x) and y<fp(x)
    """
    if choix==1:
        fp=0.69+0.1*x
        fm=0.29+0.3*x
    if choix==2:
        fp=0.81-0.1*x
        fm=0.29+0.3*x
    if choix==3:
        fp=0.81-0.1*x
        fm=0.19+0.4*x   
    if choix==4:
        fp=0.75+0.1*np.cos(freq*x)
        fm=0.25-0.1*np.cos(freq*x)
    if choix==5:
        fp=0.75+0.1*np.cos(freq*(x-0.4))
        fm=0.25-0.1*np.cos(freq*x)
    if choix==6:
        fp=0.9*(x<0.2)+(0.9-1.0*(x-0.2))*(x>=0.2)*(x<0.5)+(0.9-1.0*0.3)*(x>=0.5)
        fm=0.1*(x<0.2)+(0.1+1.0*(x-0.2))*(x>=0.2)*(x<0.5)+(0.1+1.0*0.3)*(x>=0.5)
    try:
        test=(fp<fm).any()
    except ValueError():
        test=(fp<fm)
    if test:
        raise Exception('problem bad defined domain')
        
    return fm,fp



# mesh transform
filename= '../../mesh_files/pvm/channel'+str(choix_channel)+'_nx='+str(nx)+'_ny='+str(ny)+'.'
m=rectangle(nx,ny)
conc = np.concatenate
arng = np.arange
hx = (b-a)/nx
hy = (d-c)/ny
x=np.arange(0,1,0.01)
ym,yp=channel_def(choix_channel,x)
# vertices
xvg = a+hx*arng(nx+1)
yvg = c+hy*arng(ny+1)

    
plt.figure(2)
plt.plot(x,ym,lw=3)
plt.plot(x,yp,lw=3)
m.getbox()
m.plotmesh_light()
plt.pause(pa)

njp=np.zeros(nx+1,int)
njm=np.zeros(nx+1,int)

phis=np.zeros((nx+1,ny+1))
xvn=np.zeros((nx+1)*(ny+1))
yvn=np.zeros((nx+1)*(ny+1))
psisi=np.zeros((nx+1)*(ny+1),dtype=int)
psisj=np.zeros((nx+1)*(ny+1),dtype=int)
for i in range(nx+1):
    fm,fp=channel_def(choix_channel,xvg[i])
    njm[i]=sum(yvg<fm)
    if yvg[njm[i]]-fm>alpha*hy:
         njm[i]=njm[i]-1
    njp[i]=sum(yvg<fp-alpha*hy)
#    if fp-yvg[njp[i]]>alpha*hy:
#         njp[i]=njp[i]+1
ns=0    
for i in range(nx+1):
    for j in range(njm[i],njp[i]+1):
        ns+=1
        phis[i,j]=ns-1
        psisi[ns-1]=i
        psisj[ns-1]=j
        xvn[ns-1]=a+hx*i
        if (j>njm[i])*(j<njp[i]):
            yvn[ns-1]=c+hy*(j)
            plt.plot(xvn[ns-1],yvn[ns-1],'sc',lw=3)
            plt.pause(pa)
        elif j==njm[i]:
             yvn[ns-1]=channel_def(choix_channel,xvg[i])[0]
             plt.plot(xvn[ns-1],yvn[ns-1],'sc',lw=3)
             plt.pause(pa)
        elif j==njp[i]:
             yvn[ns-1]=channel_def(choix_channel,xvg[i])[1]
             plt.plot(xvn[ns-1],yvn[ns-1],'sc',lw=3)
             plt.pause(pa)
xvert=xvn[:ns]
yvert=yvn[:ns]
# control volumes
nv=0
temp_vol=np.zeros((nx*ny,5),dtype=int)
for i in range(nx):
    if njm[i]==njm[i+1]:
        if njp[i]==njp[i+1]:
            for j in range(njm[i],njp[i]):
                nv+=1
                temp_vol[nv-1,0]=4
                temp_vol[nv-1,1]=phis[i,j]
                temp_vol[nv-1,2]=phis[i+1,j]
                temp_vol[nv-1,3]=phis[i+1,j+1]
                temp_vol[nv-1,4]=phis[i,j+1]
        elif njp[i]<njp[i+1]:
            for j in range(njm[i],njp[i]):
                nv+=1
                temp_vol[nv-1,0]=4
                temp_vol[nv-1,1]=phis[i,j]
                temp_vol[nv-1,2]=phis[i+1,j]
                temp_vol[nv-1,3]=phis[i+1,j+1]
                temp_vol[nv-1,4]=phis[i,j+1]
            for j in range(njp[i],njp[i+1]):
                nv+=1
                temp_vol[nv-1,0]=3
                temp_vol[nv-1,1]=phis[i,njp[i]]
                temp_vol[nv-1,2]=phis[i+1,j]
                temp_vol[nv-1,3]=phis[i+1,j+1]
        elif njp[i]>njp[i+1]:
            for j in range(njm[i],njp[i+1]):
                nv+=1
                temp_vol[nv-1,0]=4
                temp_vol[nv-1,1]=phis[i,j]
                temp_vol[nv-1,2]=phis[i+1,j]
                temp_vol[nv-1,3]=phis[i+1,j+1]
                temp_vol[nv-1,4]=phis[i,j+1]
            for j in range(njp[i+1],njp[i]):
                nv+=1
                temp_vol[nv-1,0]=3
                temp_vol[nv-1,1]=phis[i+1,njp[i+1]]
                temp_vol[nv-1,2]=phis[i,j]
                temp_vol[nv-1,3]=phis[i,j+1]   
                
    if njm[i]>njm[i+1]:
        for j in range(njm[i+1],njm[i]):
             nv+=1
             temp_vol[nv-1,0]=3
             temp_vol[nv-1,1]=phis[i,njm[i]]
             temp_vol[nv-1,2]=phis[i+1,j]
             temp_vol[nv-1,3]=phis[i+1,j+1]
            
        if njp[i]==njp[i+1]:
            for j in range(njm[i],njp[i]):
                nv+=1
                temp_vol[nv-1,0]=4
                temp_vol[nv-1,1]=phis[i,j]
                temp_vol[nv-1,2]=phis[i+1,j]
                temp_vol[nv-1,3]=phis[i+1,j+1]
                temp_vol[nv-1,4]=phis[i,j+1]
        elif njp[i]<njp[i+1]:
            for j in range(njm[i],njp[i]):
                nv+=1
                temp_vol[nv-1,0]=4
                temp_vol[nv-1,1]=phis[i,j]
                temp_vol[nv-1,2]=phis[i+1,j]
                temp_vol[nv-1,3]=phis[i+1,j+1]
                temp_vol[nv-1,4]=phis[i,j+1]
            for j in range(njp[i],njp[i+1]):
                nv+=1
                temp_vol[nv-1,0]=3
                temp_vol[nv-1,1]=phis[i,njp[i]]
                temp_vol[nv-1,2]=phis[i+1,j]
                temp_vol[nv-1,3]=phis[i+1,j+1]
        elif njp[i]>njp[i+1]:
            for j in range(njm[i],njp[i+1]):
                nv+=1
                temp_vol[nv-1,0]=4
                temp_vol[nv-1,1]=phis[i,j]
                temp_vol[nv-1,2]=phis[i+1,j]
                temp_vol[nv-1,3]=phis[i+1,j+1]
                temp_vol[nv-1,4]=phis[i,j+1]
            for j in range(njp[i+1],njp[i]):
                nv+=1
                temp_vol[nv-1,0]=3
                temp_vol[nv-1,1]=phis[i+1,njp[i+1]]
                temp_vol[nv-1,2]=phis[i,j]
                temp_vol[nv-1,3]=phis[i,j+1]   
                
    if njm[i]<njm[i+1]:
        for j in range(njm[i],njm[i+1]):
             nv+=1
             temp_vol[nv-1,0]=3
             temp_vol[nv-1,1]=phis[i+1,njm[i+1]]
             temp_vol[nv-1,2]=phis[i,j]
             temp_vol[nv-1,3]=phis[i,j+1]
             
            
        if njp[i]==njp[i+1]:
            for j in range(njm[i]+1,njp[i]):
                nv+=1
                temp_vol[nv-1,0]=4
                temp_vol[nv-1,1]=phis[i,j]
                temp_vol[nv-1,2]=phis[i+1,j]
                temp_vol[nv-1,3]=phis[i+1,j+1]
                temp_vol[nv-1,4]=phis[i,j+1]
             
        elif njp[i]<njp[i+1]:
            for j in range(njm[i]+1,njp[i]):
                nv+=1
                temp_vol[nv-1,0]=4
                temp_vol[nv-1,1]=phis[i,j]
                temp_vol[nv-1,2]=phis[i+1,j]
                temp_vol[nv-1,3]=phis[i+1,j+1]
                temp_vol[nv-1,4]=phis[i,j+1]
               
            for j in range(njp[i],njp[i+1]):
                nv+=1
                temp_vol[nv-1,0]=3
                temp_vol[nv-1,1]=phis[i,njp[i]]
                temp_vol[nv-1,2]=phis[i+1,j]
                temp_vol[nv-1,3]=phis[i+1,j+1]                          
        elif njp[i]>njp[i+1]:
            for j in range(njm[i]+1,njp[i+1]):
                nv+=1
                temp_vol[nv-1,0]=4
                temp_vol[nv-1,1]=phis[i,j]
                temp_vol[nv-1,2]=phis[i+1,j]
                temp_vol[nv-1,3]=phis[i+1,j+1]
                temp_vol[nv-1,4]=phis[i,j+1]
            for j in range(njp[i+1],njp[i]):
                nv+=1
                temp_vol[nv-1,0]=3
                temp_vol[nv-1,1]=phis[i+1,njp[i+1]]
                temp_vol[nv-1,2]=phis[i,j]
                temp_vol[nv-1,3]=phis[i,j+1]   
# centers barycenter
xvol=np.zeros(nv)
yvol=np.zeros(nv)                
for k in range(nv): 
    xvol[k]=sum(xvert[temp_vol[k,1:temp_vol[k,0]+1]])/temp_vol[k,0]
    yvol[k]=sum(yvert[temp_vol[k,1:temp_vol[k,0]+1]])/temp_vol[k,0]
    

#affichage pour vérification des sommets et des volumes                
def trace_vol(l,x,y):
    s=l[0]
    ll=np.zeros(s+1,dtype=int)
    ll[:s]=l[1:s+1]
    ll[s]=l[1]
    lb=ll.tolist()
    plt.plot(x[lb],y[lb],'r',lw=2)

plt.plot(xvert,yvert,'sb')
if plot_numvert:
    for k in range(ns):
        plt.text(xvert[k],yvert[k],str(k))
for k in range(nv):
  trace_vol(temp_vol[k,:],xvert,yvert)
  plt.pause(pa)
if plot_center:
    for k in range(nv):
        plt.plot(xvol[k],yvol[k],'sr')    
# edges     
temp_edges=np.zeros((4*nv,3))
ne=-1
nsvolmax=max(temp_vol[:,0])
l=np.zeros(nsvolmax+1)
for k in range(nv):
    nvs=temp_vol[k,0]
    l[:nvs]=temp_vol[k,1:1+nvs]
    l[nvs]=temp_vol[k,1]
    for s in range(nvs):
        ne+=1
        temp_edges[ne,0]=min(l[s],l[s+1])
        temp_edges[ne,1]=max(l[s],l[s+1])
        temp_edges[ne,2]=k 
        print(ne,temp_edges[ne,:])
"""        
print('test1')
for i in range(ne):
    print(temp_edges[i,:])
"""    
temp_edges[:ne+1,:]=temp_edges[np.lexsort(([1,1]*temp_edges[:ne+1,[1,0]]).T)]
"""
print('test2')
for i in range(ne):
    print(temp_edges[i,:])
"""
ei_0 = []
ei_1 = []
Ki = []
Li = []
eb_0=[]
eb_1=[]
Kb=[]
s=0
ni=0
nb=0
while s<ne+1:
    if (temp_edges[s,0]==temp_edges[s+1,0] and temp_edges[s,1]==temp_edges[s+1,1]):
        ei_0.append(temp_edges[s,0])
        ei_1.append(temp_edges[s,1])
        Ki.append(temp_edges[s,2])
        Li.append(temp_edges[s+1,2])
        s+=2
        ni+=1
    else:
         eb_0.append(temp_edges[s,0])
         eb_1.append(temp_edges[s,1])
         Kb.append(temp_edges[s,2])
         nb+=1
         s+=1      
"""
for s in range(ni):
    print(ei_0[s],ei_1[s],Ki[s],Li[s])
for s in range(nb):
    print(eb_0[s],eb_1[s],Kb[s])  
  """    
mnew=Mesh(np.array([xvol,yvol]).T,np.array([xvert,yvert]).T,np.array([ei_0,ei_1],dtype=int),np.array([eb_0,eb_1],dtype=int),np.array(Ki,dtype=int),np.array(Li,dtype=int),np.array(Kb,dtype=int))
mnew.getbox()
# affichage verification des aretes
plt.figure(3)
plt.clf()
plt.plot(x,ym,lw=3)
plt.plot(x,yp,lw=3)
#m.plotmesh_light()

mnew.plotmesh_light()

mnew.savemesh(filename,True)