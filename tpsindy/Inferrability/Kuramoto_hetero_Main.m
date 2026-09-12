% Copyright 2020, All Rights Reserved
% Code by Tingting Gao and  Gang Yan*
% For paper, "Autonomous inference of complex network dynamics"
% by Tingting Gao, Gang Yan*

% This code runs simulations of Kuramoto nueronal dynamics 
%with different sigma.

clc, clf, clear, close all
tic
%%  Parameters setting and import initial positions file and adjacency matrix file.
adj1  = csvread('../data/Networks/BA_Nnodes100_Adj.csv'); 

b1 = (adj1==1);
Num = sum(b1(:));

average_degree = Num/length(adj1);
lambda = 0.015;

N = length(adj1);

x0 = csvread('../data/GroundTruths/initialPosition_Kuramoto.csv');
tspan=(0.01:0.01:100);
T = length(tspan);
for ss = 1:10
    omega = csvread(['../data/GroundTruths/sigma0' num2str(ss) '.txt']);
%% Simulation
    options = odeset('RelTol',1e-12,'AbsTol',1e-12*ones(1,N));
    [t,x]=ode45(@(t,x) kuramotofun(t,x,adj1,N,omega,lambda),tspan,x0);
    csvwrite(['../results/KuramotoSigma_0' num2str(ss) '.csv'], x);
end
toc
disp('  Generating Kuramoto time series with different sigma finished!');