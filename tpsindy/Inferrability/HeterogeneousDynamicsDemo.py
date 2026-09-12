# -*- coding: UTF-8 -*-
"""
This demo demonstrates the inferrability with heterogeneous dynamics.

'data' - time series data;
'A' - adjacency matrix;
'Lambda' - threshold values for beta_1 and beta_2, corresponding to judgement 
and assessment, detailed descriptions please see pseudocodes;
'Dim' - the dimension of governing equations, for Kuramoto network 
dynamics, Dim = 1.
'Nnodes' - the number of nodes in the target system.
'deltT' - sampling interval.

'selfPolyOrder' - The order of polynomials in self- dynamics elementary functions
library.

'Keep' - the number of elementary functions kept by Phase 1, here we set as 10.
'SampleTimes' - the number of times of structural sampling.
'Batchsize' - the number of nodes in one structural sampling, if target dynamics 
is heterogeneous, we recommend try Batchsize = 1, otherwise Batchsize >= 10.

Created on Wed July 13 00:35:40 2021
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
A = pd.read_csv('../data/Networks/BA_Nnodes100_Adj.csv',encoding='utf-8',header=None)
A = A.values
Lambda = pd.read_csv('../data/Threshold/Lambda_Kura.csv',encoding='utf-8',header=None)
True_Kuramoto = pd.read_csv('../data/GroundTruths/True_Kuramoto.csv',index_col=0)
for fil in range(10):
    data = pd.read_csv('../results/KuramotoSigma_0'+str(fil+1)+ '.csv',encoding='utf-8',header=None)
    data = data.values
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
    Batchsize = 1

    """Calculate numerical derivatives of time series 
    with five points fomula, and centralize time series."""
    NumDiv = NumericalDeriv(data,Dim,Nnodes,deltT)
    data = data[2:-2,:]

    """Build elementary functions libraries"""
    Matrix = ElementaryFunctions_Matrix(data, Dim, Nnodes, A, selfPolyOrder, coupledPolyOrder = 1, PolynomialIndex = True, TrigonometricIndex = True, \
        ExponentialIndex = True, FractionalIndex = False, ActivationIndex = False, RescalingIndex = False, CoupledPolynomialIndex = True, \
            CoupledTrigonometricIndex = True, CoupledExponentialIndex = True, CoupledFractionalIndex = False, \
                CoupledActivationIndex = False, CoupledRescalingIndex = False)

    """Delete inf, Nan"""
    #Matrix, NumDiv = preprocess(Matrix,NumDiv,dim)
    Matrix = Matrix.replace([np.inf, -np.inf], np.nan).dropna(axis=1)

    print('Two-phase inference approach started.')
    """Inference approach"""
    #fig = plt.figure(figsize=(16, 9))
    for dim in range(Dim):
        locals()['InferredResults'+str(dim+1)], locals()['phase_one_series'+str(dim+1)], \
            locals()['wAIC'+str(dim+1)], locals()['withConstant'+str(dim+1)] \
                = TwoPhaseInference(Matrix, NumDiv, Nnodes, dim, Dim, Keep, SampleTimes, Batchsize, Lambda, plotstart, plotend)

        #locals()['InferredResults'+str(dim+1)].to_csv('/Users/lana_g/Desktop/Code_ocean/InferredFunctions_Coefficients/'+'Inferred_KuraEqu_sigma0'+str(fil+1)+'.csv', index=True, header=True)
        locals()['Finalresults'+str(fil+1)] = pd.concat([True_Kuramoto,locals()['InferredResults'+str(dim+1)]],axis = 1)
        locals()['Finalresults'+str(fil+1)] = locals()['Finalresults'+str(fil+1)].fillna(0)
        print(locals()['Finalresults'+str(fil+1)])
        locals()['Finalresults'+str(fil+1)].to_csv('../results/'+'Inferred_KuraEqu_sigma0'+str(fil+1)+'.csv', index=0)
        """
        #visualization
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
        """
    print('  Heterogeneous Kuramoto hetero-iter='+str(fil)+' inference test finished!')
    #plt.savefig('../results/Kuramoto_sigma0'+str(fil+1)+'inference.png', dpi=300)
    #plt.show()
    
