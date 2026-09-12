% Copyright 2020, All Rights Reserved
% Code by Tingting Gao and  Gang Yan*
% For paper, "Autonomous inference of complex network dynamics"
% by Tingting Gao, Gang Yan*

% This code runs simulations of FitzHugh-Nagumo nueronal dynamics, and construct
% a comprehensive library matrix for self- and interaction dynamics. The simulated time-series
% data and the library matrix are saved as two csv files. 
clc, clf, clear, close all
tic

%% Parameters setting and import initial positions file and adjacency matrix file.
% coupling strength
k = 1;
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

options = odeset('RelTol',1e-12,'AbsTol',1e-12*ones(1,n));
[t,x]=ode45(@(t,x) fitznaglc_original(t,x,A,n1,k),tspan,x0);
csvwrite('../results/FHN_timeseries.csv',x);
%% derivative
delt = tspan(2)-tspan(1);
j = 1;
dy = zeros(size(x(3:T-2,:),1),n);
for t = 3:T-2
    for i = 1:n1
    dy(j,2*i-1)=(8*(x(t+1,2*i-1)-x(t-1,2*i-1))+x(t-2,2*i-1)-x(t+2,2*i-1))/(12*delt);
    dy(j,2*i)=(8*(x(t+1,2*i)-x(t-1,2*i))+x(t-2,2*i)-x(t+2,2*i))/(12*delt);
    end
    j = j+1;
end
xnew = x(3:T-2,:);
%% Build library and map data to construct elementray functions matrix
I = zeros(size(xnew,1),n1);
ii = 1;

for i = 3:T-2
    for j = 1:n1
        I(ii,j) = tspan(i);
    end
    ii = ii+1;
end

Adj = abs(A);
poly = 3;
usesin = 0;
seconddiffX = 0;
seconddiffY = 0;

dim = 1;

[yout,ystring] = LibraryTwo(xnew,dy,Adj,poly,usesin,seconddiffX,seconddiffY,dim,I);
[r,c]=size(yout);
index = 1:r;
all(yout');
yout = yout(index(all(yout')),:);
columns = ystring;
[m,~] = find(isnan(yout));
yout(m,:) = [];
data = table(yout(:,1),yout(:,2),yout(:,3),yout(:,4),yout(:,5),...
    yout(:,6),yout(:,7),yout(:,8),yout(:,9),yout(:,10),...
    yout(:,11),yout(:,12),yout(:,13),yout(:,14),yout(:,15),...
    yout(:,16),yout(:,17),yout(:,18),yout(:,19),yout(:,20),...
    yout(:,21),yout(:,22),yout(:,23),yout(:,24),yout(:,25),yout(:,26),'VariableNames', columns);

Tt = size(xnew,1);
col = {'dx','dy'};
dxdt = zeros(n1*Tt,1);
dydt = zeros(n1*Tt,1);
for i = 1:n1
   dxdt((i-1)*Tt+1:i*Tt,1) = dy(:,2*i-1);
   dydt((i-1)*Tt+1:i*Tt,1) = dy(:,2*i);
end
dxdt(m,:) = [];
dydt(m,:) = [];
data2 = table(dxdt,dydt,'VariableNames', col);
writetable(data, '../results/FHN_ElementaryFunctions_Matrix.csv');
writetable(data2, '../results/FHN_dX.csv');
toc

disp('  FHN-preprocess finished!');