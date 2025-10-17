#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 11 13:32:02 2019

@author: julien

Library of function to convert mesh data from outside sources

"""
import sys
sys.path.append("../stdvf")
import edgestruct as es
import numpy as np
import geometry as geo


class MeshError(Exception):
    pass


class FormatError(MeshError):
    """Exception for errors occurring inside an .msh file not properly
    formatted"""

    def __init__(self, s, level):
        self.file = s
        self.lvl = level

    def __str__(self):
        what_failed = {0: 'Before first line',
                       1: 'First line',
                       2: 'Vertex description',
                       3: 'Vertex number of edge description',
                       4: 'Volume description',
                       5: 'Boundary construction'}
        output = 'An error occurred while loading file: '+self.file+' '
        output += 'in the following part of the file\n'
        output += what_failed[self.lvl]
        return output


class UnstructuredError(MeshError):
    def __init__(self, s):
        self.name = s

    def __str__(self):
        output = 'Cannot treat non triangular meshes yet.'
        return output


def orthocenter(a, b, c):
    """Compute the orthocenter of a triangle given by three vertices"""
    o = a+0.5*(b-a)+(0.5*np.inner(c-b, c-a)/geo.wedge(c-b, b-a)
                     * np.array([b[1]-a[1], -(b[0]-a[0])]))
    return o

def barycenter_tri(a, b, c):
    """Compute the barycenter of a triangle given by three vertices"""
    o = (a+b+c)/3.0
    return o

def barycenter(a, b, c,d):
    """Compute the barycenter of a quadrangle given by three vertices"""
    o = 0.25*(a+b+c+d)
    return o

def convert_msh(infile, outfile=None):
    """convert_msh(infile, outfile=None)
    Read a .msh file to create the associated edge structure which is then
    saved as a .pvm file.

    At the moment, the mesh must consist only of triangles. The function then
    provides the orthocenters of each triangle to serve as a volume center.

    If outfile is not provided then the file will be converted to a file with
    the same name but extension .pvm
    """
    if infile[-4:] != ".msh":
        raise ValueError('This function converts only files with extension'
                         + ' .msh')
    else:
        if outfile is None:
            outfile = infile[-4:]+'.pvm'
    enc_edges = {}

    def treat_edge(s1, s2):
        e = (min(s1, s2), max(s1, s2))
        if e in enc_edges.keys():
            ei_0.append(s1)
            ei_1.append(s2)
            Ki.append(enc_edges[e])
            Li.append(i)
            del enc_edges[e]
        else:
            enc_edges[e] = i
    prog = 0
#    try:
    with open(infile) as f:
        fl = f.readline().strip().split()
        prog += 1
        nv = int(fl[0])
        nvol = int(fl[1])
        nvb = int(fl[2])
        cdic = np.zeros((nvol, 2))
        vdic = np.zeros((nv, 2))
        ei_0 = []
        ei_1 = []
        Ki = []
        Li = []
        eb = np.zeros((2, nvb), dtype='int64')
        Kb = np.zeros(nvb, dtype='int64')
        prog += 1
        for i in range(nv):
            line = f.readline().strip().split()
            vdic[i, :] = np.array([float(line[0]), float(line[1])])
        prog += 1
        for i in range(nvol):
            line = f.readline().strip().split()
            if int(line[0]) != 3:
                raise UnstructuredError(infile)
        prog += 1
        curredge = 0
        for i in range(nvol):
            line = f.readline().strip().split()
            voli = [int(s)-1 for s in line[0:-1]]
            cdic[i, :] = orthocenter(vdic[voli[0]], vdic[voli[1]],
                                     vdic[voli[2]])
            s1 = voli.pop()
            s1_0 = s1
            while voli:
                s2 = voli.pop()
                treat_edge(s1, s2)
                s1 = s2
            treat_edge(s1, s1_0)
        ei = np.array([ei_0, ei_1])
        prog += 1
        curredge = 0
        for t, k in enc_edges.items():
            eb[:, curredge] = np.array([t[0], t[1]])
            Kb[curredge] = k
            curredge += 1
        E = es.Mesh(cdic, vdic, ei, eb, np.array(Ki), np.array(Li), Kb)
        return E.savemesh(outfile, True)
#    except UnstructuredError:
#        print(UnstructuredError(infile))
#    except Exception:
#        raise FormatError(infile, prog)
#-------------
def convert_benchtyp1_to_pvm(s,dir_typ1='../../mesh_files/Bench2D_typ1/',dir_pvm='../../mesh_files/pvm/'):
    """convert_benchtyp1_to_pvm(s)
    Read a .typ1 file to create the associated edge structure.

    As the vf files, the mesh will consist in only  triangles or quadrangle with possibly unconformed edges. The function then
    provides  barycenter to serve as a volume center.
    """
    prog = 0
    snew=dir_typ1+s+'.typ1'
    with open(snew) as f:
        # Vertices
        fl = f.readline().strip().split()
        print(fl)
        fl = f.readline().strip().split() 
        nv=int(fl[0])
        print('Number of vertices', nv)
        vdic = np.zeros((nv, 2))
        for i in range(nv):
            line = f.readline().strip().split()
            vdic[i, :] = np.array([float(line[0]), float(line[1])])
        prog += 1
        # triangles
        fl = f.readline().strip().split()
        print(fl[0])
        # number of  triangles   
        fl = f.readline().strip().split() 
        nt = int(fl[0])
        print('Number of triangles', nt)
        if nt>0:
            tri=np.zeros((nt,3))
            for i in range(nt):
                line = f.readline().strip().split()
                tri[i, :] = np.array([int(line[0]), int(line[1]),int(line[2])])
        prog += 1        
        #rectangle
        fl = f.readline().strip().split() 
        print(fl[0])
        # number of quadrangles
        fl = f.readline().strip().split()  
        nq = int(fl[0])
        print('Number of quadrangles', nq)
        if nq>0:
            quad=np.zeros((nq,4))
            for i in range(nq):
                line = f.readline().strip().split()
                quad[i, :] = np.array([int(line[0]), int(line[1]),int(line[2]),int(line[3])])
        nvol = nt+nq
       
        print('Number of volumes',nvol)
        prog += 1
        # boudary edges
        fl = f.readline().strip().split() 
        print(fl[0])
        # number of boundary edges
        fl = f.readline().strip().split()  
        nab = int(fl[0])
        print('Number of boundary edges', nab)
        for i in range(nab):
            line = f.readline().strip().split()
            
        prog += 1
        # Edges
        fl = f.readline().strip().split() 
        print(fl[0])
        fl = f.readline().strip().split() 
        na=int(fl[0])
        print('Number of edges',na)
        
        #Initialisation 
        ei_0 = np.zeros(na-nab,dtype='int64')
        ei_1 = np.zeros(na-nab,dtype='int64')
        Ki = np.zeros(na-nab,dtype='int64')
        Li = np.zeros(na-nab,dtype='int64')
        eb = np.zeros((2, nab), dtype='int64')
        Kb = np.zeros(nab, dtype='int64')
       
       
        # Lecture des aretes
        je=0
        ji=0
        for i in range(na):
            line = f.readline().strip().split()
            if int(line[3]) >0:
                
               ei_0[ji]=int(line[0])-1 
               ei_1[ji]=int(line[1])-1 
               Ki[ji]=int(line[2])-1
               Li[ji]=int(line[3])-1
               ji+=1
            else:
                
                eb[:,je]=np.array([int(line[0])-1,int(line[1])-1])
                Kb[je]=int(line[2])-1
                je+=1
        ei = np.array([ei_0, ei_1])
        # Construction des centres
        cdic=np.zeros((nvol,2))
        
        if nt>0:
            for i in range(nt):
                cdic[i, :] = barycenter_tri(vdic[int(tri[i,0])-1],vdic[int(tri[i,1])-1],vdic[int(tri[i,2])-1])
                
        if nq>0:
            for i in range(nq):
    
                cdic[i+nt, :] = barycenter(vdic[int(quad[i,0])-1],vdic[int(quad[i,1])-1],vdic[int(quad[i,2])-1],vdic[int(quad[i,3])-1])
        
        
        E= es.Mesh(cdic, vdic, ei, eb, np.array(Ki), np.array(Li), Kb)
        nommail=dir_pvm+s+'.'
        E.savemesh(nommail,True)
        print('End of the conversion typ1 to pvm')

def convert_vf_to_pvm(s,type_center='classic',dir_vf='../../mesh_files/vf/',dir_pvm='../../mesh_files/pvm/'):
    """convert_vf_to_pvm(s)
    Read a .vf file to create the associated edge structure.

    As the vf files, the mesh will consist in only  triangles or quadrangle . The function then
    provides the orthocenters of each triangle in case of triangle mesh or barycenter in case of quadrangle meshes
    to serve as a volume center.
    """
    prog = 0
    s=dir_vf+s+'.vf'
    with open(s) as f:
        fl = f.readline().strip().split()
        print(fl)
        prog += 1
        while len(fl)<3 or fl[2]!='maillage':
           fl = f.readline().strip().split()
        prog += 1  
        fl = f.readline().strip().split() 
        nommail=fl[0]
        print('Nom du maillage',nommail)        
        while len(fl)<3 or fl[2]!='triangles':
           fl = f.readline().strip().split()
        # nombre de triangles   
        fl = f.readline().strip().split() 
        nt = int(fl[0])
        print('Nombre de triangles', nt)
        # nombre de rectangles
        fl = f.readline().strip().split()  
        fl = f.readline().strip().split() 
        nq=int(fl[0])
        print('Nombre de quadrangles', nq)
        nvol = nt+nq
        print('Nombre de volumes',nvol)
        # nombre total d'aretes
        fl = f.readline().strip().split() 
        fl = f.readline().strip().split() 
        na=int(fl[0])
        print('Nombre d aretes',na)
        # nombre d'aretes sur le bord du domaine
        fl = f.readline().strip().split() 
        fl = f.readline().strip().split() 
        nab=int(fl[0])
        print('Nombre d aretes sur le bord du domaine',nab)
        # nombre total de sommets
        fl = f.readline().strip().split() 
        fl = f.readline().strip().split() 
        nv=int(fl[0])
        print('Nombre de sommets', nv)
        prog+=1
        #Initialisation
        cdic = np.zeros((nvol, 2))
        vdic = np.zeros((nv, 2))
        ei_0 = np.zeros(na-nab,dtype='int64')
        ei_1 = np.zeros(na-nab,dtype='int64')
        Ki = np.zeros(na-nab,dtype='int64')
        Li = np.zeros(na-nab,dtype='int64')
        eb = np.zeros((2, nab), dtype='int64')
        Kb = np.zeros(nab, dtype='int64')
        prog += 1
        # lecture des sommets
        fl = f.readline().strip().split() 
        fl = f.readline().strip().split() 
        fl = f.readline().strip().split() 
        # Lecture des sommets
        for i in range(nv):
            line = f.readline().strip().split()
            vdic[i, :] = np.array([float(line[0]), float(line[1])])
        prog += 1
        # Lecture des aretes
        je=0
        ji=0
        line = f.readline().strip().split()
        for i in range(na):
            line = f.readline().strip().split()
            if int(line[3]) >0:
                
               ei_0[ji]=int(line[0])-1 
               ei_1[ji]=int(line[1])-1 
               Ki[ji]=int(line[2])-1
               Li[ji]=int(line[3])-1
               ji+=1
            else:
                
                eb[:,je]=np.array([int(line[0])-1,int(line[1])-1])
                Kb[je]=int(line[2])-1
                je+=1
        ei = np.array([ei_0, ei_1])
        prog += 1
        # Construction des centres
        line = f.readline().strip().split()
        if type_center=='classic':
            if nt>0:
                for i in range(nt):
                    line = f.readline().strip().split()
                    cdic[i, :] = orthocenter(vdic[int(line[0])-1],vdic[int(line[1])-1],vdic[int(line[2])-1])
        elif type_center=='barycenter':
            if nt>0:
                for i in range(nt):
                    line = f.readline().strip().split()
                    cdic[i, :] = barycenter_tri(vdic[int(line[0])-1],vdic[int(line[1])-1],vdic[int(line[2])-1])
        if nq>0:
            line = f.readline().strip().split()
            for i in range(nt,nt+nq):
                line = f.readline().strip().split()
                cdic[i, :] = barycenter(vdic[int(line[0])-1],vdic[int(line[1])-1],vdic[int(line[2])-1],vdic[int(line[3])-1])
                
        
        E= es.Mesh(cdic, vdic, ei, eb, np.array(Ki), np.array(Li), Kb)
        nommail=dir_pvm+nommail+'.'
        E.savemesh(nommail,True)
    
        print('End of the conversion vf to pvm')

def convert_Mesh_to_vf(E,s,dir_vf='../../mesh_files/vf/'):
    """convert_Mesh_to_vf(E,s)
    Read a .pvm file and save in the vf format.

    As the vf files, the mesh will consist in only  triangles or quadrangle . The function then
    provides the orthocenters of each triangle in case of triangle mesh or barycenter in case of quadrangle meshes
    to serve as a volume center.
    """