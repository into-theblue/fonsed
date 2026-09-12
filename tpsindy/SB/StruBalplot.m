clear;clc;close all
%% Error matrices and histograms
boundary = 0.03;
% HR 1-dimension
[figbar_x,figmatrix_x,data_x] = Fig1PlotFun('../data/GroundTruths/True_Strubalance.csv',...
    {'../data/RawDataOfInferred/SB/InferredStruBalEqu_of_1-dimension_ER.csv','../results/InferredStruBalEqu_of_1-dimension.csv',...
    '../data/RawDataOfInferred/SB/InferredStruBalEqu_of_1-dimension_Adv.csv'},boundary);
saveas(figbar_x, '../results/StruBalance-inferredBar-dim-1', 'png')
saveas(figmatrix_x, '../results/StruBalance-inferredErrorMatrix-dim-1', 'png')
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

Xij_i = Xij.*data_x(1,3);
figure;
for i = 1:20
    if Xij(T,i)>=0
        plot(Xij(:,i),'LineWidth',1,'Color',[69/255 91/255 138/255]);
        hold on
        plot(Xij_i(:,i),'--','LineWidth',1,'Color',[60/255 40/255 100/255]);
    else
        plot(Xij(:,i),'LineWidth',1,'Color',[122/255 191/255 114/255]);
        hold on
        plot(Xij_i(:,i),'--','LineWidth',1,'Color',[110/255 140/255 100/255]);
    end
    hold on
end
saveas(gcf, '../results/StructuralBalance-evolution', 'png')

disp('  SB-drawFigs finished!')