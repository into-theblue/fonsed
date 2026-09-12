% Copyright 2020, All Rights Reserved
% Code by Tingting Gao and  Gang Yan*
% For paper, "Autonomous inference of complex network dynamics"
% by Tingting Gao, Gang Yan*

% This code runs simulations of FitzHugh-Nagumo nueronal dynamics
% with different coupling strength, indicating inferrability of
% synchronized network.
clc, clf, clear, close all
tic

%% Parameters setting and import initial positions file and adjacency matrix file.
% coupling strength
k = [1:1:20];
%import adjacency matrix
A = csvread('../data/Networks/BA_Nnodes100_Adj.csv'); 
%counting edges
b1 = (A~=0);
Num = sum(b1(:));
%number of nodes
n1 = length(A);

dim = 2;
n=dim*n1;
%% Simulation
x0=csvread('../data/GroundTruths/initialPosition_FHN.csv');
tspan=(0.01:0.01:100);
T = length(tspan);
for kk = 1:length(k)
    options = odeset('RelTol',1e-12,'AbsTol',1e-12*ones(1,n));
    [t,x]=ode45(@(t,x) fitznaglc_original(t,x,A,n1,k(kk)),tspan,x0);
    csvwrite(['../results/FHN_timeseries_coupstren' num2str(k(kk)) '.csv'], x);
end
toc
disp('  Generating FHN time series with different coupling strength finished!');