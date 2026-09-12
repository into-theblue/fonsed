clear;clc;close all
%% Error matrices and histograms
boundary = 0.05;
% HR 1-dimension
[figbar_x,figmatrix_x,data_x] = Fig1PlotFun('../data/GroundTruths/True_Kuramoto.csv',...
    {'../data/RawDataOfInferred/Kura/Inferred_KuraEqu_of_1-dimension_ER.csv','../results/Inferred_KuraEqu_of_1-dimension.csv',...
    '../data/RawDataOfInferred/Kura/Inferred_KuraEqu_of_1-dimension_US.csv'},boundary);
saveas(figbar_x, '../results/Kuramoto-inferredBar-dim-1', 'png')
saveas(figmatrix_x, '../results/Kuramoto-inferredErrorMatrix-dim-1', 'png')
%%  Parameters setting and import initial positions file and adjacency matrix file.
omega = csvread('../code/Kura/Norm100_U001_Freq.txt');
adj1  = csvread('../data/Networks/BA_Nnodes100_Adj.csv');

b1 = (adj1==1);
Num = sum(b1(:));

average_degree = Num/length(adj1);
lambda = 0.015;

N = length(adj1);
a = data_x(1,2);
b = data_x(2,2);
%% Simulation
x0 = csvread('../data/GroundTruths/initialPosition_Kuramoto.csv');
tspan=(0.01:0.01:1000);
T = length(tspan);
options = odeset('RelTol',1e-12,'AbsTol',1e-12*ones(1,N));
[t,x]=ode45(@(t,x) kuramotofun(t,x,adj1,N,omega,lambda),tspan,x0);
[t,xi]=ode45(@(t,xi) kuramotofun_inferred(t,xi,adj1,N,a,b),tspan,x0);

x_ave = mean(x,2);
xi_ave = mean(xi,2);
figure;
plot(sin(x_ave(67000:69000,:)),'Linewidth',1.5)
hold on
plot(sin(xi(67000:69000,1)),'Color',[0.01,0.66,0.62],'Linewidth',1.5)
for i = 1:5
plot(sin(x(67000:69000,i)),'color',[0.5,0.5,0.5],'Linewidth',0.1)
hold on
end
xlabel('t')
ylabel('sin(x)')
title('Kuramoto time series trajectories')
saveas(gcf, '../results/Kuramoto-inferredVSTrue_timeseries', 'png')

disp('  Kura-drawFigs finished!')