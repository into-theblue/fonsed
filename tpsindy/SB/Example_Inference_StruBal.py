# -*- coding: UTF-8 -*-
"""
Example of inferring social balance (Structural Balance) dynamics by Two-Phase inference,
with elementary functions matrix and numerical derivatives calculated by matlab.

'data' - time series data;
'A' - adjacency matrix;
'Lambda' - threshold values for beta_1 and beta_2, corresponding to judgement 
and assessment, detailed descriptions please see pseudocodes;
'Dim' - the dimension of governing equations, for S.B. network 
dynamics, Dim = 1.
'Nnodes' - the number of nodes in the target system.
'deltT' - sampling interval.

'selfPolyOrder' - The order of polynomials in self- dynamics elementary functions
library.

'Keep' - the number of elementary functions kept by Phase 1, here we set as 10.
'SampleTimes' - the number of times of structural sampling.
'Batchsize' - the number of nodes in one structural sampling, if target dynamics 
is heterogeneous, we recommend try Batchsize = 1, otherwise Batchsize >= 10.

Created on Wed July 12 18:30:12 2021
@authors: Tingting Gao, Gang Yan

"""

import pandas as pd
import numpy as np
import sys
import matplotlib.pyplot as plt
sys.path.append("../code/utils")
from ElementaryFunctionsPool import *
from ElementaryFunctions_Matrix import *
from NumericalDerivatives import *
from TwoPhaseInference import *

"""Import time series data and adjacency matrix"""

Matrix = pd.read_csv('../results/StruBal_ElementaryFunctions_Matrix.csv')
NumDiv = pd.read_csv('../results/StruBal_dX.csv')
A = pd.read_csv('../data/Networks/BA_Nnodes100_Adj.csv',encoding='utf-8',header=None)
A = A.values
Lambda = pd.read_csv('../data/Threshold/Lambda_StruBal.csv',encoding='utf-8',header=None)

"""Input the system's properties including dimensions: 
dim, number of nodes: Nnodes, and sampling interval: deltT."""

Dim = 1
Nnodes = 100
deltT = 0.001

"""Customize elementary functions"""
selfPolyOrder = 3

""""""
plotstart = 0.5
plotend = 0.7
Keep = 10
SampleTimes = 20
Batchsize = 1

"""Delete inf, Nan"""
#Matrix, NumDiv = preprocess(Matrix,NumDiv,dim)
#Matrix = Matrix.replace([np.inf, -np.inf], np.nan).dropna(axis=1)

print('Two-phase inference approach started.')
"""Inference approach"""
fig = plt.figure(figsize=(16, 9))
for dim in range(Dim):
    locals()['InferredResults'+str(dim+1)], locals()['phase_one_series'+str(dim+1)], \
        locals()['wAIC'+str(dim+1)], locals()['withConstant'+str(dim+1)] = \
            TwoPhaseInference(Matrix, NumDiv, Nnodes, dim, Dim, Keep, SampleTimes, Batchsize, Lambda, plotstart, plotend)
    
    equalZero = (locals()['InferredResults'+str(dim+1)]==0).sum(axis=1)
    for z in range(0,locals()['InferredResults'+str(dim+1)].shape[0]):
        if equalZero[z] >=SampleTimes*0.7:
            locals()['InferredResults'+str(dim+1)].iloc[z,:] = np.nan
    locals()['InferredResults'+str(dim+1)] = locals()['InferredResults'+str(dim+1)].dropna(axis=0,how='all')
    print(locals()['InferredResults'+str(dim+1)])
    locals()['InferredResults'+str(dim+1)].to_csv('../results/'+'InferredStruBalEqu_of_'+str(dim+1)+'-dimension.csv', index=True, header=True)

    """visualization"""
    ax1 = fig.add_subplot(Dim,2,dim*2+1)
    plt.title("Phase 1 result for dimension-%d" % (dim + 1),fontsize=10)
    plt.subplots_adjust(left=None, bottom=None, right=None, top=None, wspace=None, hspace=0.5)
    plt.xticks([])
    plt.yticks([])
    phaseOne_result = locals()['phase_one_series'+str(dim+1)]
    x_cor = range(len(phaseOne_result.values[:,0])) 
    for i in range(len(phaseOne_result.values[0,:])):
        ax1.plot(x_cor,phaseOne_result.values[:,i])

    ax2 = fig.add_subplot(Dim,2,dim*2+2)
    plt.title("Model complexity of dimension-%d" % (dim + 1),fontsize=10)
    plt.subplots_adjust(left=None, bottom=None, right=None, top=None, wspace=None, hspace=0.5)
    Index = np.arange(1,Keep,1)
    index_str = ['10','9','8','7','6','5','4','3','2']
    plt.xticks(fontsize=10)
    plt.xticks(Index,index_str)
    plt.xlabel('Model complexity',fontsize=10)
    plt.ylabel('wAIC',fontsize=10)  
    AIC_curve = locals()['wAIC'+str(dim+1)]
    if locals()['withConstant'+str(dim+1)] == True:
        AIC_curve = np.delete(AIC_curve, 1, axis=0)
    else:
        AIC_curve = np.delete(AIC_curve, 0, axis=0)
    for i in range(0,SampleTimes):
        ax2.plot(Index,AIC_curve[:,i], marker='o')

plt.savefig('../results/SB_for_Fig1_cd.png', dpi=300)
plt.show()

print('  SB-inference finished!')
