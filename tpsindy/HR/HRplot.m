clear;clc;close all
%% Error matrices and histograms
boundary = 0.03
% HR 1-dimension
[figbar_x,figmatrix_x,data_x] = Fig1PlotFun('../data/GroundTruths/True_HRx.csv',...
    {'../data/RawDataOfInferred/HR/InferredHREqu_of_1-dimension_ER.csv','../results/InferredHREqu_of_1-dimension.csv',...
    '../data/RawDataOfInferred/HR/InferredHREqu_of_1-dimension_Celegans.csv'},boundary);
% HR 2-dimension
[figbar_y,figmatrix_y,data_y] = Fig1PlotFun('../data/GroundTruths/True_HRy.csv',...
    {'../data/RawDataOfInferred/HR/InferredHREqu_of_2-dimension_ER.csv','../results/InferredHREqu_of_2-dimension.csv',...
    '../data/RawDataOfInferred/HR/InferredHREqu_of_2-dimension_Celegans.csv'},boundary);
% HR 3-dimension
[figbar_z,figmatrix_z,data_z] = Fig1PlotFun('../data/GroundTruths/True_HRz.csv',...
    {'../data/RawDataOfInferred/HR/InferredHREqu_of_3-dimension_ER.csv','../results/InferredHREqu_of_3-dimension.csv',...
    '../data/RawDataOfInferred/HR/InferredHREqu_of_3-dimension_Celegans.csv'},boundary);

saveas(figbar_x, '../results/HR-inferredBar-dim-1', 'png')
saveas(figmatrix_x, '../results/HR-inferredErrorMatrix-dim-1', 'png')
saveas(figbar_y, '../results/HR-inferredBar-dim-2', 'png')
saveas(figmatrix_y, '../results/HR-inferredErrorMatrix-dim-2', 'png')
saveas(figbar_z, '../results/HR-inferredBar-dim-3', 'png')
saveas(figmatrix_z, '../results/HR-inferredErrorMatrix-dim-3', 'png')

%% Inferred trajectories comparing with true trajectories
% coupling strength
gc = 0.15;
%import adjacency matrix
A = csvread('../data/Networks/BA_Nnodes100_Adj.csv'); 
%counting edges
b1 = (A~=0);
Num = sum(b1(:));
%number of nodes
n1 = length(A);
a = data_x(1,3);b = data_x(2,3); c = data_x(3,3); d = data_x(4,3); 
e = data_x(5,3); f= data_x(6,3); g = data_x(7,3);
h = data_y(1,3); k = data_y(2,3); l = data_y(3,3);
m = data_z(1,3); o = data_z(2,3); p = data_z(3,3);
dim = 3;
n=dim*n1;
% Simulation
x0=csvread('../data/GroundTruths/initialPosition_HR.csv');
tspan=(0.01:0.01:500);
T = length(tspan);

options = odeset('RelTol',1e-12,'AbsTol',1e-12*ones(1,n));
[t,x]=ode45(@(t,x) hindmarshrose(x,A,n1,gc),tspan,x0);
[t,xi]=ode45(@(t,xi) hindmarshrose_inferred(xi,A,n1,a,b,c,d,e,f,g,h,k,l,m,o,p),tspan,x0);

figure;
set(gcf,'position',[10 10 800 200])
subplot(1,2,1)
plot3(x(:,1),x(:,2),x(:,3),'linewidth',1)
xlabel('x1')
ylabel('x2')
zlabel('x3')
legend({'True';})
subplot(1,2,2)
plot3(xi(:,1),xi(:,2),xi(:,3),'linewidth',1.2,'Color',[0.01,0.66,0.62])
xlabel('xi,1')
ylabel('xi,2')
zlabel('xi,3')
legend({'Inferred';})
title('HR node 1 phase space trajectory')
saveas(gcf, '../results/HR-phase-trajectories', 'png')

disp('  HR-drawFigs finished!')