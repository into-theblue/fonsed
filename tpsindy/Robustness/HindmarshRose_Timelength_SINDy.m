% Copyright 2020, All Rights Reserved
% Code by Tingting Gao and  Gang Yan*
% For paper, "Autonomous inference of complex network dynamics"
% by Tingting Gao, Gang Yan*

% This code runs simulations of Hindmarsh-Rose nueronal dynamics
% with different timelength, and discover equations by SINDy.

clc, clf, clear, close all
tic
%% Parameters setting and import initial positions file and adjacency matrix file.
gc=0.15; %coupling strength
%import adjacency matrix
A = csvread('../data/Networks/BA_Nnodes100_Adj.csv'); 
coef_true_sindy = csvread('../data/GroundTruths/True_HRx_SINDy.csv');
%counting edges
b1 = (A~=0);
Num = sum(b1(:));
%number of nodes
n1 = length(A);

dim = 3;
n=dim*n1;
%% Simulation
timelength = (50:25:350);
for tt = 1:length(timelength)
    x0= rand(1,n);
    %x0 = csvread('initialPosition_HR.csv');
    tspan=(0.01:0.01:timelength(tt));
    T = length(tspan);
    options = odeset('RelTol',1e-12,'AbsTol',1e-12*ones(1,n));
    [~,x]=ode45(@(t,x) hindmarshrose(x,A,n1,gc),tspan,x0);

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
    abs_A = abs(A);
    polynomial = 3;
    usesin = 1;
    seconddiffX = 0;
    seconddiffY = 0;
    seconddiffZ = 0;
    dim = 1;
    [yout,ystring] = LibraryThree(xnew,dy,abs_A,polynomial,usesin,seconddiffX,seconddiffY,seconddiffZ,dim,0,size(xnew,1));
    columns = ystring;
    Tt = size(xnew,1);
    kin = sum(A,2);
    k_zero = 0;
    for i = 1:length(kin)
        if kin(i)==0
            yout((i-1)*Tt+1:i*Tt,:) = zeros(Tt,size(yout,2));
            k_zero = k_zero+1;
        end
    end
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
        yout(:,51),yout(:,52),yout(:,53),yout(:,54),yout(:,55),...
        yout(:,56),yout(:,57),yout(:,58),'VariableNames', columns);

    col = {'dx','dy','dz'};
    dxdt = zeros(n1*Tt,1);
    dydt = zeros(n1*Tt,1);
    dzdt = zeros(n1*Tt,1);
    for i = 1:n1
       dxdt((i-1)*Tt+1:i*Tt,1) = dy(:,3*i-2);
       dydt((i-1)*Tt+1:i*Tt,1) = dy(:,3*i-1);
       dzdt((i-1)*Tt+1:i*Tt,1) = dy(:,3*i);
    end

    k_zero = 0;
    for i = 1:length(kin)
        if kin(i)==0
            dxdt((i-1)*Tt+1:i*Tt,:) = zeros(Tt,size(dxdt,2));
            dydt((i-1)*Tt+1:i*Tt,:) = zeros(Tt,size(dydt,2));
            dzdt((i-1)*Tt+1:i*Tt,:) = zeros(Tt,size(dzdt,2));
            k_zero = k_zero+1;
        end
    end

    data_dx = table(dxdt,dydt,dzdt,'VariableNames', col);
    
    constant = ones(length(yout),1);
    yout = [constant, yout];
    dX = [dxdt,dydt,dzdt];
    lambda = 0.003;
    
    Xi_tmp = sparsifyDynamics(yout,dX,lambda,3);
    
    coef = [coef_true_sindy,Xi_tmp(:,1)];
    
    terms_num = size(coef,1);
    real_terms = sum(coef(:,1)~=0);
    coef_ = coef(:,2:size(coef,2));
    infer_num = size(coef_,2);
    error = zeros(infer_num,1);
    for j = 1:infer_num
        count = 0;
        tmp = 0;
        for jj = 1:terms_num
            if coef_(jj,j) == 0 && coef(jj,1) == 0
                count = count + 1;
                tmp = tmp+0;
            else
            tmp = tmp + abs(coef_(jj,j)-coef(jj,1))/(abs(coef_(jj,j))+abs(coef(jj,1)));
            end
        end
        error(j) = tmp/(terms_num-count);
    end
    Xi_all(:,tt) = Xi_tmp(:,1);
    Error(tt) = error;
end
result_our_method = csvread('../data/Robustness/TimelengthError.csv');
result_ARNI = csvread('../data/Robustness/timelengthError_ARNI.csv');
xticks = timelength;

figure;
plot(xticks, Error,'-','LineWidth',1)
hold on
plot(xticks, result_ARNI(:,1),'-','LineWidth',1)
plot(xticks, result_our_method(:,5),'-','LineWidth',1)
legend('SINDy','ARNI','Our method')
ylim([-0.2 1])
xlabel('Timepoints(100)') 
ylabel('sMAPE')
saveas(gcf,'../results/HR_Timelength_methods_comparison','png')
disp(' Comparison of methods with different time length finished!')
toc