% Copyright 2020, All Rights Reserved
% Code by Tingting Gao and  Gang Yan*
% For paper, "Autonomous inference of complex network dynamics"
% by Tingting Gao, Gang Yan*

% This code runs simulations of Kuramoto nueronal dynamics, and construct
% a comprehensive library matrix for self- and interaction dynamics. The simulated time-series
% data and the library matrix are saved as two csv files. 
clc, clf, clear, close all
tic
%%  Parameters setting and import initial positions file and adjacency matrix file.
omega = csvread('../code/Kura/Norm100_U001_Freq.txt');
adj1  = csvread('../data/Networks/BA_Nnodes100_Adj.csv');

b1 = (adj1==1);
Num = sum(b1(:));

average_degree = Num/length(adj1);
lambda = 0.015;

N = length(adj1);
%% Simulation
x0 = csvread('../data/GroundTruths/initialPosition_Kuramoto.csv');
tspan=(0.01:0.01:100);
T = length(tspan);
options = odeset('RelTol',1e-12,'AbsTol',1e-12*ones(1,N));
[t,x]=ode45(@(t,x) kuramotofun(t,x,adj1,N,omega,lambda),tspan,x0);
csvwrite('../results/Kura_timeseries.csv',x);
%% derivative
delt = tspan(2)-tspan(1);
dy = zeros(length(x(3:T-2,1)),N);
j = 1;
for t = 3:T-2
    for i = 1:N
    dy(j,i)=(8*(x(t+1,i)-x(t-1,i))+x(t-2,i)-x(t+2,i))/(12*delt);
    end
    j = j+1;
end
xnew = x(3:T-2,:);
%% Build library and map data to construct elementray functions matrix
Adj = abs(adj1);
SIS = 0;
[yout,ystring] = LibraryOne(xnew,dy,Adj,3,0);
columns = ystring;
data = table(yout(:,1),yout(:,2),yout(:,3),yout(:,4),yout(:,5),yout(:,6),yout(:,7),yout(:,8),yout(:,9),yout(:,10),...
    yout(:,11),yout(:,12),yout(:,13),yout(:,14),yout(:,15),yout(:,16),yout(:,17),yout(:,18),yout(:,19),yout(:,20),...
    yout(:,21),yout(:,22),yout(:,23),'VariableNames', columns);

Tt = size(xnew,1);
col = {'dx'};
dydt = zeros(N*Tt,1);
for i = 1:N
   dydt((i-1)*Tt+1:i*Tt,:) = dy(:,i);
end
data2 = table(dydt,'VariableNames', col);
writetable(data, '../results/Kura_ElementaryFunctions_Matrix.csv');
writetable(data2, '../results/Kura_dX.csv');
toc

disp('   Kura-preprocess finished!')