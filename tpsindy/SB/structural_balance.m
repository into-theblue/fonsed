% Copyright 2020, All Rights Reserved
% Code by Tingting Gao and  Gang Yan*
% For paper, "Autonomous inference of complex network dynamics"
% by Tingting Gao, Gang Yan*

% This code runs simulations of social balance (Structural balance) dynamics, and construct
% a comprehensive library matrix for self- and interaction dynamics. The simulated time-series
% data and the library matrix are saved as two csv files. 
clc, clf, clear, close all
tic
%% Simulation
A = csvread('../data/Networks/BA_Nnodes100_Adj.csv'); 

b1 = (A==1);
Num = sum(b1(:))/2;
n = length(A);
tmp = csvread('../data/GroundTruths/Structuralbalance_initial.csv');
A0 = tmp.*A;

deltT = 0.001;
tspan=(.001:.001:0.72);
T = length(tspan);

 Matrix_revolution = cell(T,1);

%============runge kutta
for i = 1:T
    k1 = deltT .* A0*A0;
    k2 = deltT .* (A0+k1/2)*(A0+k1/2);
    k3 = deltT .* (A0+k2/2)*(A0+k2/2);
    k4 = deltT .* (A0+k3)*(A0+k3);
    At = A0 + k1/6 + k3/3 + k3/3 + k4/6;
    Matrix_revolution{i} = At;
    A0 = At;
end  

Xij = zeros(T,n*n);
for i = 1:n
    for j = 1:n
        for k = 1:T
            tmp2 = Matrix_revolution{k};
            Xij(k,(i-1)*n+j) = tmp2(i,j);
        end
    end
end

figure(1)
for i = 1:20
    if Xij(T,i)>=0
        plot(Xij(:,i),'LineWidth',1,'Color',[69/255 91/255 138/255]);
    else
        plot(Xij(:,i),'LineWidth',1,'Color',[122/255 191/255 114/255]);
    end
    hold on
end

x = Xij;

%% Derivative
deltT = 0.001;
dxdt = zeros(length(x(3:T-2,1)),n*n);
j = 1;
for t = 3:T-2
    for i = 1:n*n
    dxdt(j,i)=(8*(x(t+1,i)-x(t-1,i))+x(t-2,i)-x(t+2,i))/(12*deltT);
    end
    j = j+1;
end
Xij_new = x(3:T-2,:);
Tt = size(Xij_new,1);
%% Build library and map data to construct elementray functions matrix
[yout,ystring] = Library_M(Matrix_revolution,n,Tt);
columns = ystring;
data = table(yout(:,1),yout(:,2),yout(:,3),yout(:,4),yout(:,5),...
    yout(:,6),yout(:,7),yout(:,8),yout(:,9),yout(:,10),yout(:,11),yout(:,12),yout(:,13),'VariableNames', columns);


col = {'dx'};
dydt = zeros(n^2*Tt,1);
for i = 1:n*n
   dydt((i-1)*Tt+1:i*Tt,:) = dxdt(:,i);
end
data2 = table(dydt,'VariableNames', col);

writetable(data, '../results/StruBal_ElementaryFunctions_Matrix.csv');
writetable(data2, '../results/StruBal_dX.csv');
toc

disp('   SB-preprocess finished!')