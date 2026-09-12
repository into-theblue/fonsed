# -*- coding: UTF-8 -*-
"""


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

data = pd.read_csv('../results/Gene_timeseries.csv',encoding='utf-8',header=None)
data = data.values
A = pd.read_csv('../data/Networks/BA_Nnodes100_Adj.csv',encoding='utf-8',header=None)
A = A.values
Lambda = pd.read_csv('../data/Threshold/Lambda_gene.csv',encoding='utf-8',header=None)

"""Input the system's properties including dimensions: 
dim, number of nodes: Nnodes, and sampling interval: deltT."""

Dim = 1
Nnodes = 100
deltT = 0.01

"""Customize elementary functions"""
selfPolyOrder = 3

""""""
plotstart = 0.5
plotend = 0.9
Keep = 10
SampleTimes = 20
Batchsize = 10

"""Calculate numerical derivatives of time series 
with five points fomula, and centralize time series."""
NumDiv = NumericalDeriv(data,Dim,Nnodes,deltT)
data = data[2:-2,:]

"""Build elementary functions libraries"""
Matrix = ElementaryFunctions_Matrix(data, Dim, Nnodes, A, selfPolyOrder, coupledPolyOrder = 1, PolynomialIndex = True, TrigonometricIndex = True, \
    ExponentialIndex = True, FractionalIndex = False, ActivationIndex = False, RescalingIndex = False, CoupledPolynomialIndex = True, \
        CoupledTrigonometricIndex = True, CoupledExponentialIndex = False, CoupledFractionalIndex = False, \
            CoupledActivationIndex = True, CoupledRescalingIndex = False)

"""Delete inf, Nan"""
#Matrix, NumDiv = preprocess(Matrix,NumDiv,dim)
Matrix = Matrix.replace([np.inf, -np.inf], np.nan).dropna(axis=1)
Matrix = Matrix.drop(['regx1jgamma2'],axis=1)
print('Two-phase inference approach started.')
"""Inference approach"""
fig = plt.figure(figsize=(16, 9))
for dim in range(Dim):
    locals()['InferredResults'+str(dim+1)], locals()['phase_one_series'+str(dim+1)], \
        locals()['wAIC'+str(dim+1)], locals()['withConstant'+str(dim+1)] \
            = TwoPhaseInference(Matrix, NumDiv, Nnodes, dim, Dim, Keep, SampleTimes, Batchsize, Lambda, plotstart, plotend)
    locals()['InferredResults'+str(dim+1)].to_csv('../results/Gene_alternativeEqu.csv', index=True, header=True)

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

plt.savefig('../results/Gene_alternativeEqu_result.png', dpi=300)
plt.show()

print('  Gene regulation alternative equation inference finished!')
