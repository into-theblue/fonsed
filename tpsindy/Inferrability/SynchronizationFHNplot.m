% Copyright 2020, All Rights Reserved
% Code by Tingting Gao and  Gang Yan*
% For paper, "Autonomous inference of complex network dynamics"
% by Tingting Gao, Gang Yan*

% This code is for calculating sMAPE of FHN dynamics with
% different coupling strength, and plot results of Fig4 a in main text.
clc, clf, clear, close all
tic
number_files = 10;
SMAPE = zeros(number_files,2);
per = zeros(number_files,1);
count = 0;
ii = 1;
for i=1:2:19
    coef = csvread(['../results/Inferred_FHNx_coupstren' num2str(i) '.csv']);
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
    SMAPE(ii,1) = mean(error);
    SMAPE(ii,2) = std(error,0);
    ii = ii+1;
    per(i) = (length(coef)-1-count)/length(coef);
end
xticks = [1:2:19];
orderP = csvread('../data/GroundTruths/orderParameter_FHN.csv');


fig = figure;
left=700;
bottom=200;
width=500;
height=500;
set(gcf,'position',[left,bottom,width,height]);
left_color = [53/256 103/256 141/256];
right_color = [0 0 0];
set(fig,'defaultAxesColorOrder',[left_color; right_color]);
yyaxis right
plot(xticks,orderP,'-', 'LineWidth',2);   
ylabel('<R>')
axis([1 19 0.4 1.1]);
set(gca,'YTick',[0.4 0.6 0.8 1.0]);

yyaxis left
errorbar(xticks,SMAPE(:,1),SMAPE(:,2),'-d','LineWidth',2,'MarkerFaceColor',[53/256 103/256 141/256])
ylabel('sMAPE')
xlabel('coupling strength')
title('order parameter vs. coupling strength')
legend('Inference inaccuracy','<R>');
axis([1 19 -0.1 1.1]);
saveas(gcf, '../results/Inferrability_vs_synchronization', 'png')

disp('  FHN network dynamics Synchronization test finished!');