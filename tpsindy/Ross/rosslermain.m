% Copyright 2020, All Rights Reserved
% Code by Tingting Gao and  Gang Yan*
% For paper, "Autonomous inference of complex network dynamics"
% by Tingting Gao, Gang Yan*

% This code runs simulations of Rossler nueronal dynamics, and construct
% a comprehensive library matrix for self- and interaction dynamics. The simulated time-series
% data and the library matrix are saved as two csv files. 
clc, clf, clear, close all
tic
%coupling strength
epsilon = 0.2;
A = csvread('../data/Networks/BA_Nnodes100_Adj.csv'); 
omega = csvread('../code/Ross/Norm100_U001_Freq.txt');
b1 = (A==1);
Num = sum(b1(:));
n1 = length(A);
n = 3*n1;

%% Simulation
x0=csvread('../data/GroundTruths/initialPosition_Rossler.csv');
tspan=(.01:.01:100);
T = length(tspan);
options = odeset('RelTol',1e-12,'AbsTol',1e-12*ones(1,n));
[t,x]=ode45(@(t,x) rossler(t,x,A,n1,omega,epsilon),tspan,x0);
csvwrite('../results/Rossler_timeseries.csv',x);
%% derivative
delt = tspan(2)-tspan(1);
dy = zeros(size(x(3:T-2,:),1),n);
j = 1;
for t = 3:T-2
    for i = 1:n1
    dy(j,3*i-2)=(8*(x(t+1,3*i-2)-x(t-1,3*i-2))+x(t-2,3*i-2)-x(t+2,3*i-2))/(12*delt);
    dy(j,3*i-1)=(8*(x(t+1,3*i-1)-x(t-1,3*i-1))+x(t-2,3*i-1)-x(t+2,3*i-1))/(12*delt);
    dy(j,3*i)=(8*(x(t+1,3*i)-x(t-1,3*i))+x(t-2,3*i)-x(t+2,3*i))/(12*delt);
    end
    j = j+1;
end
xnew = x(3:T-2,:);

%% Build library and map data to construct elementray functions matrix
Adj = abs(A);
polynomial = 3;
usesin = 1;
seconddiffX = 0;
seconddiffY = 0;
seconddiffZ = 0;
dim = 1;
[yout,ystring] = LibraryThree(xnew,dy,Adj,polynomial,usesin,seconddiffX,seconddiffY,seconddiffZ,dim,0,size(xnew,1));
columns = ystring;
data = table(yout(:,1),yout(:,2),yout(:,3),yout(:,4),yout(:,5),...
    yout(:,6),yout(:,7),yout(:,8),yout(:,9),yout(:,10),...
    yout(:,11),yout(:,12),yout(:,13),yout(:,14),yout(:,15),...
    yout(:,16),yout(:,17),yout(:,18),yout(:,19),yout(:,20),...
    yout(:,21),yout(:,22),yout(:,23),yout(:,24),yout(:,25),...
    yout(:,26),yout(:,27),yout(:,28),yout(:,29),yout(:,30),...
    yout(:,31),yout(:,32),yout(:,33),yout(:,34),yout(:,35),...
    yout(:,36),yout(:,37),yout(:,38),yout(:,39),yout(:,40),...
    yout(:,41),yout(:,42),yout(:,43),yout(:,44),yout(:,45),...
    yout(:,46),yout(:,47),yout(:,48),yout(:,49),yout(:,50),...
    yout(:,51),yout(:,52),yout(:,53),yout(:,54),yout(:,55),yout(:,56),yout(:,57),yout(:,58),'VariableNames', columns);

%writetable(data, 'rossler_libx.csv');
% 
Tt = size(xnew,1);
col = {'dx','dy','dz'};
dxdt = zeros(n1*Tt,1);
dydt = zeros(n1*Tt,1);
dzdt = zeros(n1*Tt,1);
for i = 1:n1
   dxdt((i-1)*Tt+1:i*Tt,1) = dy(:,3*i-2);
   dydt((i-1)*Tt+1:i*Tt,1) = dy(:,3*i-1);
   dzdt((i-1)*Tt+1:i*Tt,1) = dy(:,3*i);
end
data_dx = table(dxdt,dydt,dzdt,'VariableNames', col);

writetable(data,'../results/Rossler_ElementaryFunctions_Matrix.csv');
writetable(data_dx,'../results/Rossler_dX.csv');
toc
disp('   Ross-preprocess finished!')