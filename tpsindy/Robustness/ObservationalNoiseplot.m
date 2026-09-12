% Copyright 2020, All Rights Reserved
% Code by Tingting Gao and  Gang Yan*
% For paper, "Autonomous inference of complex network dynamics"
% by Tingting Gao, Gang Yan*

% This code calculates sMAPE of noisy Kuramoto dynamics and plot a sMAPE
% curve as an example of robustness test.
clc, clf, clear, close all
tic
%% 
number_files = 7;
SMAPE = zeros(number_files,2);
per = zeros(number_files,1);
count = 0;
SNR = [70,60,50,40,30,20,10];
for i=1:number_files
    coef = csvread(['../results/Inferred_KuraEqu_' num2str(SNR(i)) 'dB.csv']);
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
    SMAPE(i,1) = mean(error);
    SMAPE(i,2) = std(error,0);
    per(i) = (length(coef)-1-count)/length(coef);
end
xticks = (1:1:7);
figure;
errorbar(xticks,SMAPE(:,1),SMAPE(:,2),'-d','LineWidth',1,'MarkerFaceColor','k')
xlabel('Observational noise [SNR]')
ylabel('sMAPE')
set(gca,'XTickLabel',{'70','60','50','40','30','20','10'})
title('Robustness test on noisy data')
saveas(gcf, '../results/robustness_Kuramoto_noisy_data', 'png')
disp('  Robustness test of Kuramoto dynamics with observational noise finished!');
