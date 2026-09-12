clear;clc;close all
%% Error matrices and histograms
boundary = 0.03;
% FHN 1-dimension
[figbar_x,figmatrix_x,data_x] = Fig1PlotFun('../data/GroundTruths/True_FHNx.csv',...
    {'../data/RawDataOfInferred/FHN/InferredFHNEqu_of_1-dimension_ER.csv','../results/InferredFHNEqu_of_1-dimension.csv',...
    '../data/RawDataOfInferred/FHN/InferredFHNEqu_of_1-dimension_Drosophila.csv'},boundary);

saveas(figbar_x, '../results/FHN-inferredBar-dim-1', 'png')
saveas(figmatrix_x, '../results/FHN-inferredErrorMatrix-dim-1', 'png')

% FHN 2-dimension
[figbar_y,figmatrix_y,data_y] = Fig1PlotFun('../data/GroundTruths/True_FHNy.csv',...
    {'../data/RawDataOfInferred/FHN/InferredFHNEqu_of_2-dimension_ER.csv','../results/InferredFHNEqu_of_2-dimension.csv',...
    '../data/RawDataOfInferred/FHN/InferredFHNEqu_of_2-dimension_Drosophila.csv'},boundary);

saveas(figbar_y, '../results/FHN-inferredBar-dim-2', 'png')
saveas(figmatrix_y, '../results/FHN-inferredErrorMatrix-dim-2', 'png')

%% Inferred trajectories comparing with true trajectories
% coupling strength
k = 1;
%import adjacency matrix
A = csvread('../data/Networks/BA_Nnodes100_Adj.csv'); 
%counting edges
b1 = (A~=0);
Num = sum(b1(:));
%number of nodes
n1 = length(A);
a = data_x(1,3);b = data_x(2,3); c = data_x(3,3); d = data_x(4,3);
e = data_y(1,3); f= data_y(2,3); g = data_y(3,3);
dim = 2;
n=dim*n1;
% Simulation
x0=csvread('../data/GroundTruths/initialPosition_FHN.csv');
tspan=(0.01:0.01:100);
T = length(tspan);

options = odeset('RelTol',1e-12,'AbsTol',1e-12*ones(1,n));
[t,x]=ode45(@(t,x) fitznaglc_original(t,x,A,n1,k),tspan,x0);
[t,xi]=ode45(@(t,xi) fitznaglc_inferred(t,xi,A,n1,a,b,c,d,e,f,g),tspan,x0);

figure;
plot(x(:,1),'linewidth',1)
hold on
plot(xi(:,1),'--','linewidth',1.5,'Color',[0.01,0.66,0.62])
xlabel('t')
ylabel('xi,1')
legend({'True';'Inferred';})
title('FHN node 1 time series trajectory')
saveas(gcf, '../results/FHN-timeseries', 'png')
% derivative
delt = tspan(2)-tspan(1);
dy = zeros(size(x(3:T-2,:),1),n);
j = 1;
for t = 3:T-2
    for i = 1:n1
    dy(j,2*i-1)=(8*(x(t+1,2*i-1)-x(t-1,2*i-1))+x(t-2,2*i-1)-x(t+2,2*i-1))/(12*delt);
    dy(j,2*i)=(8*(x(t+1,2*i)-x(t-1,2*i))+x(t-2,2*i)-x(t+2,2*i))/(12*delt);
    end
    j = j+1;
end
xnew = x(3:T-2,:);

dyi = zeros(size(xi(3:T-2,:),1),n);
j = 1;
for t = 3:T-2
    for i = 1:n1
    dyi(j,2*i-1)=(8*(xi(t+1,2*i-1)-xi(t-1,2*i-1))+xi(t-2,2*i-1)-xi(t+2,2*i-1))/(12*delt);
    dyi(j,2*i)=(8*(xi(t+1,2*i)-xi(t-1,2*i))+xi(t-2,2*i)-xi(t+2,2*i))/(12*delt);
    end
    j = j+1;
end
xinew = xi(3:T-2,:);

figure;
plot(xnew(:,1),dy(:,1),'linewidth',1)
hold on
plot(xinew(:,1),dyi(:,1),'--','linewidth',1.5,'Color',[0.01,0.66,0.62])
xlabel('xi,1')
ylabel('dxi,1/dt')
legend({'True';'Inferred';})
title('FHN node 1 phase space trajectory')
saveas(gcf, '../results/FHN-phase-trajectories', 'png')

disp('  FHN-drawFigs finished!')
