import pandas as pd
import numpy as np 
from sklearn.preprocessing import normalize 
from sklearn.linear_model import LassoLarsCV 
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error 
from math import log 
import random
import warnings
warnings.filterwarnings("ignore")


def calculate_aic(n,mse,num_params):
    aic = n * log(mse) + 2 * num_params 
    return aic

def library_matching(df1,df2):
    new_data = pd.DataFrame()
    for ii in range(len(df1._stat_axis.values.tolist())):
        if df1._stat_axis.values.tolist()[ii] != 'constant':
            #index_name = df2.columns.values.tolist()[df2.columns.values.tolist().index(df1._stat_axis.values.tolist()[ii])]
            index_name = df1._stat_axis.values.tolist()[ii]
            tmp = df2[index_name]
            new_data = pd.concat([new_data,tmp],axis=1)
    return new_data

def terms_sort_Lars(X_lib,Y_goal,intercept):
    reg = LassoLarsCV(cv=5, fit_intercept=intercept,  n_jobs=-1, max_iter=1000, normalize=False).fit(X_lib,Y_goal)
    coef = pd.Series(reg.coef_, index=X_lib.columns)
    if intercept == True:
        coef['constant'] = reg.intercept_
        num_params = len(coef)
    else:
        num_params = len(coef)    
    P = X_lib
    Score = reg.score(X_lib,Y_goal)
    yhat = reg.predict(P)
    mse = mean_squared_error(Y_goal, yhat)
    aic = calculate_aic(len(Y_goal), mse, num_params)
    #print('label of function: %.3f' % time)
    sort = coef.sort_values()
    return Score, mse, aic, sort

def terms_sort_Lasso(X_lib,Y_goal,intercept):
    reg = LassoCV(cv=5, fit_intercept=intercept, n_jobs=-1, max_iter=1000, normalize=False).fit(X_lib,Y_goal)
    coef = pd.Series(reg.coef_, index=X_lib.columns)
    if intercept == True:
        coef['constant'] = reg.intercept_
        num_params = len(coef)
    else:
        num_params = len(coef)    
    P = X_lib
    Score = reg.score(X_lib,Y_goal)
    yhat = reg.predict(P)
    mse = mean_squared_error(Y_goal, yhat)
    aic = calculate_aic(len(Y_goal), mse, num_params)
    #print('label of function: %.3f' % time)
    sort = coef.sort_values()
    return Score, mse, aic, sort

def random_batch_generation(X,y,Number,batch_number):
    Xlen = X.iloc[:,0].size/Number
    List = range(0,Number)
    sample_list = random.sample(List,batch_number)
    X_sample = pd.DataFrame()
    y_sample = pd.DataFrame()
    for i in range(0,batch_number):
        start = int(sample_list[i]*Xlen)
        end = int((sample_list[i]+1)*Xlen)
        tmp1 = X.iloc[start:end,:]
        tmp2 = y.iloc[start:end,:]
        X_sample = X_sample.append(tmp1)
        y_sample = y_sample.append(tmp2)
    return X_sample, y_sample, sample_list

keep = int(10) 
times = int(20) 
weight = 10
Num = 100
batchsize = 10 
X_all = pd.read_csv('../data/Robustness/noisy40db20spurious_Rossler_ElementaryFunctionsMatrix.csv')
y_all = pd.read_csv('../data/Robustness/noisy40db20spurious_Rossler_dX.csv')
Coef_AIC = pd.read_csv('../data/GroundTruths/True_Rosslerx.csv', index_col=0)

Xlen = X_all.iloc[:,0].size/Num
T_len = int(Xlen)
X = X_all.iloc[T_len*0:T_len*50,:]
y = y_all.iloc[T_len*0:T_len*50,:]

X_mat = X.values 
y_mat = y.values
x_norml1 = []
y_norml1 = []
num = len(X_mat[0])
num2 = len(y_mat[0])
L = len(X_mat)


for i in range(0,num):
    x_norml1.append(sum(abs(X_mat[:,i])))

for i in range(0,num2):
    y_norml1.append(sum(abs(y_mat[:,i])))

X = pd.DataFrame(X)
y = pd.DataFrame(y)

X[X.columns] = normalize(X[X.columns], norm='l1', axis=0)*L
y[y.columns] = normalize(y[y.columns], norm='l1', axis=0)*L

X_col = X.columns 
Xin = X.iloc[:,:]
out = np.array(y)
y1 = (out[:,0])

reg1 = LassoCV(cv=5, fit_intercept=True, n_jobs=-1, max_iter=10000, normalize=False).fit(Xin, y1)
print(reg1.score(Xin,y1))
print('Best threshold: %.3f' % reg1.alpha_)
for i in range(len(reg1.coef_)):
    reg1.coef_[i] = reg1.coef_[i]*y_norml1[0]/x_norml1[i]

coef1 = pd.Series(reg1.coef_, index = X_col)
imp_ = pd.concat([coef1.sort_values().head(int(keep/2)),
                coef1.sort_values().tail(int(keep/2))]) # absolute value
imp_no_cons = imp_ + (1e-10)
print(imp_no_cons)

coef1['constant'] = reg1.intercept_*y_norml1[0]/L+1e5
imp_coef1 = pd.concat([coef1.sort_values().head(int(keep/2)),
                    coef1.sort_values().tail(int(keep/2))])
imp_cons = imp_coef1 + (1e-10)
imp_cons['constant'] = imp_cons['constant']-1e5
print(imp_cons)

# Constant test
coef1['constant'] = reg1.intercept_*y_norml1[0]/L+1e5
imp_coef1_1 = pd.concat([coef1.sort_values().head(int(keep/2)),
                    coef1.sort_values().tail(int(keep/2-1))])
imp_cons_1 = imp_coef1_1 + (1e-10)
imp_cons_1['constant'] = imp_cons_1['constant']-1e5

X = X_all.copy()
y = y_all.copy()

X_test = X.iloc[T_len*0:T_len*50,:]
y_test = y.iloc[T_len*0:T_len*50,:]

X_ori = X_test
y_ori = y_test
new_data1 = library_matching(imp_cons,X_ori)
d1 = y_ori['dx']
new_data2 = library_matching(imp_cons_1,X_ori)
Score_constant, mse_constant, aic_constant, sort_con = terms_sort_Lasso(new_data1,d1,True)
Score_no_con, mse_no_con, aic_no_con, sort_no_con = terms_sort_Lasso(new_data1,d1,False)
Score_1, mse_1, aic_1, sort_1 = terms_sort_Lasso(new_data2,d1,True)
con1 = aic_constant/aic_constant
no_con = aic_no_con/aic_constant
con2 = aic_1/aic_constant
if aic_constant<=0 and aic_no_con>=0:
    intercept = True
elif aic_constant<=0 and aic_no_con<0:
    if con1-no_con>0.5 and abs(con1-con2)<=0.1: 
        intercept = True 
        print("This equation may contain a constant term.")
    else:
        intercept = False
        print("This equation may not contain a constant term.")
elif aic_constant>0 and aic_no_con<0:
    intercept = False
    print("This equation may not contain a constant term.")
elif aic_constant>0 and aic_no_con>=0:
    if no_con-con1>0.5 and abs(con1-con2)<=0.1: 
        intercept = True 
        print("This equation may contain a constant term.")
    else:
        intercept = False
        print("This equation may not contain a constant term.")


################## Phase 1 result #############################
if intercept == True:
    Phase1Result = pd.concat([Coef_AIC,imp_cons],axis=1)
else:
    Phase1Result = pd.concat([Coef_AIC,imp_no_cons],axis=1)

Phase1Result.to_csv("../results/Ablation_onlyPhase1.csv",index=0)
###############################################################



###########################################
# Ablation study - AIC instead of wAIC
###########################################

Score_final = np.zeros(shape=(keep,times))
mse_final = np.zeros(shape=(keep,times))
aic_final = np.zeros(shape=(keep,times))
norm_aic_final = np.zeros(shape=(keep-2,times))
Coef_AIC_new = pd.DataFrame()
for ii in range(0,times):
    X_batch, y_batch, List = random_batch_generation(X,y,Num,batchsize)

    X_ori = X_batch
    y_ori = y_batch
    d1 = y_ori['dx']
    new_data1 = library_matching(imp_cons,X_ori)
    Score_constant, mse_constant, aic_constant, sort_con = terms_sort_Lasso(new_data1,d1,True)
    Score_no_con, mse_no_con, aic_no_con, sort_no_con = terms_sort_Lasso(new_data1,d1,False) 
    aic_final[0,ii] = aic_constant
    aic_final[1,ii] = aic_no_con
    Score_final[0,ii] = Score_constant
    Score_final[1,ii] = Score_no_con
    mse_final[0,ii] = mse_constant
    mse_final[1,ii] = mse_no_con
    
    
    if intercept == True:
        new_data = library_matching(imp_cons,X_ori)
        print(new_data.columns)
        Score = np.zeros(shape=(int(keep)-1,1))
        mse = np.zeros(shape=(int(keep)-1,1))
        AIC = np.zeros(shape=(int(keep)-1,1))
        AIC_ori = np.zeros(shape=(int(keep)-1,1))
        for i in range(0,int(keep)-1):
            part = new_data.drop(new_data.columns[[i]],axis=1,inplace=False)
            Score_,mse_,aic_,sort_=terms_sort_Lasso(part,d1,intercept)
            Score[i] = Score_
            mse[i] = mse_
            AIC[i] = aic_
            AIC_ori[i] = aic_
        d_idx = np.argsort(AIC,axis=0)

    else:
        new_data = library_matching(imp_no_cons,X_ori)
        print(new_data.columns)
        Score = np.zeros(shape=(int(keep),1))
        mse = np.zeros(shape=(int(keep),1))
        AIC = np.zeros(shape=(int(keep),1))
        AIC_ori = np.zeros(shape=(int(keep),1))
        for i in range(0,int(keep)):
            part = new_data.drop(new_data.columns[[i]], axis=1, inplace=False)
            Score_, mse_, aic_, sort_ = terms_sort_Lasso(part,d1,intercept)
            Score[i] = Score_
            mse[i] = mse_
            AIC[i] = aic_
            AIC_ori[i] = aic_
        d_idx = np.argsort(AIC,axis=0)
    name_idx = []
    functions_AIC = locals()
    End = int(keep-2)
    for i in range (0,End):
        #print(i)
        name_idx.append(new_data.columns.values.tolist()[int(d_idx[i,0])])
        new_data_drop=new_data.drop(name_idx,axis=1,inplace=False)
        Score_d, mse_d, aic_d, sort_d = terms_sort_Lasso(new_data_drop,d1,intercept)
        Score_final[i+2,ii] = Score_d
        mse_final[i+2,ii] = mse_d
        aic_final[i+2,ii] = aic_d
        functions_AIC['s'+str(i)]=sort_d
    

    Max = max(aic_final[:,ii])
    Min = min(aic_final[:,ii])
    orinorm_aic = aic_final[:,ii]/(Max-Min)

    stop = 0
    for i in range(2,keep-1):
        if aic_final[i+1,ii]-aic_final[i,ii]<=0:
            stop = stop+1
        elif aic_final[i+1,ii]-aic_final[i,ii]>=0 and orinorm_aic[i+1]-orinorm_aic[i]<=0.5:   
            stop = stop+1
        else: 
            #stop = stop
            break
    
    test_sort = functions_AIC['s'+str(stop)]
    Coef_AIC = pd.concat([Coef_AIC,test_sort],axis = 1)

Coef_AIC = Coef_AIC.fillna(0)
print(Coef_AIC)
Coef_AIC.to_csv("../results/Ablation_AIC.csv", index=0)

print(" Ablation_AIC and phase2 finished!")




