% Copyright 2020, All Rights Reserved
% Code by Tingting Gao and  Gang Yan*
% For paper, "Autonomous inference of complex network dynamics"
% by Tingting Gao, Gang Yan*

% This code calculates sMAPE of ablation of noisy and spurious Rossler
% network dynamics, and plots Fig 5 a and b in Main text.
clc, clf, clear, close all
tic
value = zeros(1,6);
%% fully method
SMAPE_full = zeros(1,2);
coef = csvread('../results/FullyMethod_results.csv');
coef = coef(2:size(coef,1),:);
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
SMAPE_full(1,1) = mean(error);
value(1) = SMAPE_full(1,1);
SMAPE_full(1,2) = std(error,0);

%% Topological sampling ablated
SMAPE_sampling = zeros(1,2);
coef = csvread('../results/Ablation_nosampling.csv');
coef = coef(2:size(coef,1),:);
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
SMAPE_sampling(1,1) = mean(error);
value(2) = SMAPE_sampling(1,1);
SMAPE_sampling(1,2) = std(error,0);

%% AIC
SMAPE_AIC = zeros(1,2);
coef = csvread('../results/Ablation_AIC.csv');
coef = coef(2:size(coef,1),:);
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
SMAPE_AIC(1,1) = mean(error);
value(3) = SMAPE_AIC(1,1);
SMAPE_AIC(1,2) = std(error,0);

%% Phase 2 ablated
SMAPE_no2 = zeros(1,2);
coef = csvread('../results/Ablation_onlyPhase1.csv');
coef = coef(2:size(coef,1),:);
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
SMAPE_no2(1,1) = mean(error);
value(4) = SMAPE_no2(1,1);
SMAPE_no2(1,2) = std(error,0);

%% Phase 1ablated
SMAPE_no1 = zeros(1,2);
coef = csvread('../results/Ablation_onlyPhase2.csv');
coef = coef(2:size(coef,1),:);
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
SMAPE_no1(1,1) = mean(error);
value(5) = SMAPE_no1(1,1);
SMAPE_no1(1,2) = std(error,0);
%% No normalization
SMAPE_nonorm = zeros(1,2);
coef = csvread('../results/Ablation_noNormalization.csv');
coef = coef(2:size(coef,1),:);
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
SMAPE_nonorm(1,1) = mean(error);
value(6) = SMAPE_nonorm(1,1);
SMAPE_nonorm(1,2) = std(error,0);



figure;
x = [1 2 3 4 5 6];
b = bar(x,value);
b.FaceColor = 'flat';
b.CData(1,:) = [238/256 198/256 228/256];
b.CData(2,:) = [246/256 202/256 167/256];
b.CData(3,:) = [253/256 242/256 167/256];
b.CData(4,:) = [232/256 246/256 197/256];
b.CData(5,:) = [186/256 226/256 204/256];
b.CData(6,:) = [203/256 212/256 232/256];
set(gca,'XTickLabel',{'Full','NoSampling','AIC','OnlyPhase1','OnlyPhase2','NoNorm'})
ylabel('sMAPE')
title('Ablation study of Rossler noisy/spurious dynamics')
saveas(gcf, '../results/Ablationstudy_Rossler_noisy_spurious_dynamics', 'png')


%% Use raw data to plot Fig5 a and b
raw_HR_noisy = csvread('../data/Robustness/Ablation_raw_HR_noisy.csv');
raw_Rossler_noisy = csvread('../data/Robustness/Ablation_raw_Rossler_noisy.csv');
figure;
left=700;
bottom=200;
width=1400;
height=300;
set(gcf,'position',[left,bottom,width,height]);
subplot(1,2,1)
b1 = bar(x,raw_HR_noisy(1,:))                
hold on
er = errorbar(x,raw_HR_noisy(1,:),raw_HR_noisy(2,:));
b1.FaceColor = 'flat';
b1.CData(1,:) = [238/256 198/256 228/256];
b1.CData(2,:) = [246/256 202/256 167/256];
b1.CData(3,:) = [253/256 242/256 167/256];
b1.CData(4,:) = [232/256 246/256 197/256];
b1.CData(5,:) = [186/256 226/256 204/256];
b1.CData(6,:) = [203/256 212/256 232/256];
er.Color = [0 0 0];                            
er.LineStyle = 'none';  
hold off
set(gca,'XTickLabel',{'Full','NoSampling','AIC','OnlyPhase1','OnlyPhase2','NoNorm'})
ylabel('sMAPE')
title('AblationHR: observational noise 60dB, missing links 40%')

subplot(1,2,2)
b2 = bar(x,raw_Rossler_noisy(1,:))
b2.FaceColor = 'flat';
b2.CData(1,:) = [238/256 198/256 228/256];
b2.CData(2,:) = [246/256 202/256 167/256];
b2.CData(3,:) = [253/256 242/256 167/256];
b2.CData(4,:) = [232/256 246/256 197/256];
b2.CData(5,:) = [186/256 226/256 204/256];
b2.CData(6,:) = [203/256 212/256 232/256];
hold on
er = errorbar(x,raw_Rossler_noisy(1,:),raw_Rossler_noisy(2,:));    
er.Color = [0 0 0];  
er.LineStyle = 'none';  
hold off
set(gca,'XTickLabel',{'Full','NoSampling','AIC','OnlyPhase1','OnlyPhase2','NoNorm'})
ylabel('sMAPE')
title('AblationRossler: observational noise 40dB, spurious links 20%')
saveas(gcf, '../results/Ablation_results', 'png')

disp('  Ablation study finished!');
