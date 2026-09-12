# -*- coding: UTF-8 -*-
"""
Empirical (epidemic) system inference by Two-Phase inference,
with elementary functions matrix and numerical derivatives calculated by matlab.


'A' - adjacency matrix;
'Lambda' - threshold values for beta_1 and beta_2, corresponding to judgement 
and assessment, detailed descriptions please see pseudocodes;
'Dim' - the dimension of governing equations, for real epidemic data, Dim = 1.
'Nnodes' - the number of nodes in the target system.
'deltT' - sampling interval.

'selfPolyOrder' - The order of polynomials in self- dynamics elementary functions
library.

'Keep' - the number of elementary functions kept by Phase 1, here we set as 10. 
'SampleTimes' - the number of times of structural sampling.
'Batchsize' - the number of nodes in one structural sampling, if target dynamics 
is heterogeneous, we recommend try Batchsize = 1, otherwise Batchsize >= 10.

Created on Sun Oct 23 11:10:13 2021
@authors: Tingting Gao, Gang Yan*

"""

import pandas as pd
import numpy as np
import sys
import matplotlib.pyplot as plt

import pandas as pd
import numpy as np 

from sklearn.linear_model import LinearRegression 


sys.path.append("../code/utils")

from TwoPhaseInference import *

"""Import time series data and adjacency matrix"""

Matrix = pd.read_csv('../data/RealEpidemicData/infected_lib.csv')
NumDiv = pd.read_csv('../data/RealEpidemicData/infected_dx.csv')
A = pd.read_csv('../data/RealEpidemicData/Flights_adj.csv',encoding='utf-8',header=None)
A = A.values
Lambda = pd.read_csv('../data/Threshold/Lambda_RealEpidemic.csv',encoding='utf-8',header=None)

"""Input the system's properties including dimensions: 
dim, number of nodes: Nnodes, and sampling interval: deltT."""

Dim = 1
Nnodes = 10
deltT = 1

"""Customize elementary functions"""
selfPolyOrder = 3

""""""
plotstart = 0.2
plotend = 0.8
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
    #locals()['InferredResults'+str(dim+1)].to_csv('/Users/lana_g/Desktop/Code_ocean/InferredFunctions_Coefficients/'+'InferredHREqu_of_'+str(dim+1)+'-dimension.csv', index=True, header=True)
    print(locals()['InferredResults'+str(dim+1)].index)




"""Linear fit"""

X_all = pd.read_csv('../data/RealEpidemicData/linear_fit_H1N1_lib.csv')
y_all = pd.read_csv('../data/RealEpidemicData/linear_fit_H1N1_dx.csv')
Num_of_nodes_2 = 21
X_mat = X_all.values 
y_mat = y_all.values

num = len(X_mat[0])
num2 = len(y_mat[0])
L = int(len(X_mat)/Num_of_nodes_2)
times = Num_of_nodes_2
Coef = np.zeros(shape=(2,times))
for i in range(0,times):
    X = X_all.iloc[i*L:(i+1)*L,:]
    y = y_all.iloc[i*L:(i+1)*L,:]
    v1 = X[locals()['InferredResults'+str(dim+1)].index[1]]
    v2 = X[locals()['InferredResults'+str(dim+1)].index[0]]

    y1 = y['X']
    Xin = pd.concat([v1,v2],axis=1)
    model = LinearRegression(fit_intercept=False)
    model.fit(Xin,y1)
    a = model.coef_
    a = (pd.DataFrame(a)).values
    Coef[0,i] = a[0]
    Coef[1,i] = a[1]

    r_sq1 = model.score(Xin, y1)
    print('coefficient of determination(𝑅²) :', r_sq1)
Coef = pd.DataFrame(Coef)
print(Coef)
Coef.to_csv("../results/Inferred_coefficients_H1N1.csv", index=0)
