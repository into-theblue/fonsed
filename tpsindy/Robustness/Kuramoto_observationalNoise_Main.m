% Copyright 2020, All Rights Reserved
% Code by Tingting Gao and  Gang Yan*
% For paper, "Autonomous inference of complex network dynamics"
% by Tingting Gao, Gang Yan*

% This code runs simulations of noisy Kuramoto nueronal dynamics 
%with different Signoal-to-Noise (SNR) ratio.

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

SNR = [70,60,50,40,30,20,10];

for ss = 1:length(SNR)
    omega = csvread('../data/GroundTruths/Norm100_U001_Freq.txt');
%% Simulation
    options = odeset('RelTol',1e-12,'AbsTol',1e-12*ones(1,N));
    [t,x]=ode45(@(t,x) kuramotofun(t,x,adj1,N,omega,lambda),tspan,x0);
    for i = 1:N
        x_noise(:,i) = awgn(x(:,i),SNR(ss));
    end
    
    for i = 1:N
    Ps2 = sum((x(:,i)-mean(x(:,i))).^2);
    Pn2 = sum((x(:,i)-x_noise(:,i)).^2);
    SNR_measure(i) = 10*log10(Ps2/Pn2);
    end
    
    x = x_noise;
    csvwrite(['../results/KuramotoSNR' num2str(SNR(ss)) 'dB.csv'], x);
end
toc
disp('  Generating noisy Kuramoto dynamics finished!');