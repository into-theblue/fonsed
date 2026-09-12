clear;clc;close all
%% Error matrices and histograms
boundary = 0.3;
% HR 1-dimension
[figbar_x,figmatrix_x,data_x] = Fig1PlotFun('../data/GroundTruths/True_Rosslerx.csv',...
    {'../data/RawDataOfInferred/Ross/InferredRosslerEqu_of_1-dimension_ER.csv','../results/InferredRosslerEqu_of_1-dimension.csv',...
    '../data/RawDataOfInferred/Ross/InferredRosslerEqu_of_1-dimension_NE.csv'},boundary);
% HR 2-dimension
[figbar_y,figmatrix_y,data_y] = Fig1PlotFun('../data/GroundTruths/True_Rosslery.csv',...
    {'../data/RawDataOfInferred/Ross/InferredRosslerEqu_of_2-dimension_ER.csv','../results/InferredRosslerEqu_of_2-dimension.csv',...
    '../data/RawDataOfInferred/Ross/InferredRosslerEqu_of_2-dimension_NE.csv'},boundary);
% HR 3-dimension
[figbar_z,figmatrix_z,data_z] = Fig1PlotFun('../data/GroundTruths/True_Rosslerz.csv',...
    {'../data/RawDataOfInferred/Ross/InferredRosslerEqu_of_3-dimension_ER.csv','../results/InferredRosslerEqu_of_3-dimension.csv',...
    '../data/RawDataOfInferred/Ross/InferredRosslerEqu_of_3-dimension_NE.csv'},boundary);

saveas(figbar_x, '../results/Rossler-inferredBar-dim-1', 'png')
saveas(figmatrix_x, '../results/Rossler-inferredErrorMatrix-dim-1', 'png')
saveas(figbar_y, '../results/Rossler-inferredBar-dim-2', 'png')
saveas(figmatrix_y, '../results/Rossler-inferredErrorMatrix-dim-2', 'png')
saveas(figbar_z, '../results/Rossler-inferredBar-dim-3', 'png')
saveas(figmatrix_z, '../results/Rossler-inferredErrorMatrix-dim-3', 'png')
%% Inferred trajectories comparing with true trajectories
%coupling strength
epsilon = 0.2;
A = csvread('../data/Networks/BA_Nnodes100_Adj.csv');
omega = csvread('../code/Ross/Norm100_U001_Freq.txt');
b1 = (A==1);
Num = sum(b1(:));
n1 = length(A);
n = 3*n1;
a = data_x(1,3); b = data_x(2,3); c = data_x(3,3);
d = data_y(1,3); e = data_y(2,3);
f = data_z(1,3); g = data_z(2,3); h = data_x(3,3);
%% Simulation
x0=csvread('../data/GroundTruths/initialPosition_Rossler.csv');
tspan=(.01:.01:100);
T = length(tspan);
options = odeset('RelTol',1e-12,'AbsTol',1e-12*ones(1,n));
[t,x]=ode45(@(t,x) rossler(t,x,A,n1,omega,epsilon),tspan,x0);
[t,xi]=ode45(@(t,xi) rossler_inferred(t,xi,A,n1,omega,a,b,c,d,e,f,g,h),tspan,x0);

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
title('Rossler node 1 phase space trajectory')
saveas(gcf, '../results/Rossler-phase-trajectories', 'png')

disp('  Ross-drawFigs finished!')
