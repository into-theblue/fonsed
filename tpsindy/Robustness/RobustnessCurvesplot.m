% Copyright 2020, All Rights Reserved
% Code by Tingting Gao and  Gang Yan*
% For paper, "Autonomous inference of complex network dynamics"
% by Tingting Gao, Gang Yan*

% This code plots Fig 5 c-l in main text.
clc, clf, clear, close all
%% sampling error curve
error1 = csvread('../data/Robustness/SamplingError.csv');
x1 = log10(error1(:,1));
error1 = error1(:,2:11);
Legend=cell(5,1);
Legend{1}=' S.B.' ;
Legend{2}='Kuramoto';
Legend{3} = 'Rossler';
Legend{4} = 'FHN';
Legend{5} = 'HR';
figure;
left=700;
bottom=200;
width=1400;
height=400;
set(gcf,'position',[left,bottom,width,height]);
subplot(1,5,1)
ylim([-0.2 1])
for i = 1:5
    H1 = shadedErrorBar(x1,error1(:,i*2-1),error1(:,i*2),'lineprops','k','patchSaturation',0.1);
    eval(['h' num2str(i*2-1) '= H1'])
    hold on
    H2 = plot(x1,error1(:,i*2-1),'-','LineWidth',2);
    eval(['h' num2str(i*2) '= H2'])
    hold on
end

set(gca, 'XTick', [0 1 2]); 
set(gca, 'XTickLabel' ,{'100','10','1'}) ;
legend([h2 h4 h6 h8 h10],Legend{1},Legend{2},Legend{3},Legend{4},Legend{5});
%legend(Legend,'Location','Best');
legend([h2 h4 h6 h8 h10],Legend{1},Legend{2},Legend{3},Legend{4},Legend{5},'Location','Best');
xlabel('Sampling[%]')
ylabel('sMAPE')
%%
error2 = csvread('../data/Robustness/DynamicalNoiseError.csv');
x1 = (1:1:size(error2,1));

subplot(1,5,2)
xlabel('eta')
x1 = (0.00:0.05:0.40);
ylim([-0.2 1])
%set(gca,'XTickLabel',{'0.00','0.05','0.10','0.15','0.20','0.25','0.30','0.35','0.40'})
for i = 1:5
    shadedErrorBar(x1,error2(:,i*2-1),error2(:,i*2),'lineprops','k','patchSaturation',0.1);
    hold on
    plot(x1,error2(:,i*2-1),'-','LineWidth',2)
    hold on
end
%%
error3 = csvread('../data/Robustness/ObservationalNoiseError.csv');
x1 = (1:1:size(error3,1));

subplot(1,5,3)
xlabel('Observational noise [SNR]')
set(gca,'XTickLabel',{'70','60','50','40','30','20','10'})
ylim([-0.2 1])
for i = 1:5
    shadedErrorBar(x1,error3(:,i*2-1),error3(:,i*2),'lineprops','k','patchSaturation',0.1);
    hold on
    plot(x1,error3(:,i*2-1),'-','LineWidth',2)
    hold on
end
%% 
error4 = csvread('../data/Robustness/SpuriousLinksError.csv');
x1 = (1:1:size(error4,1));

subplot(1,5,4)
x1 = (0:5:45);
xlabel('Spurious links [%]')
ylim([-0.2 1])
for i = 1:5
    shadedErrorBar(x1,error4(:,i*2-1),error4(:,i*2),'lineprops','k','patchSaturation',0.1);
    hold on
    plot(x1,error4(:,i*2-1),'-','LineWidth',2)
    hold on
end
%%
error5 = csvread('../data/Robustness/MissingLinksError.csv');
x1 = (1:1:size(error5,1));

subplot(1,5,5)
x1 = (0:5:45);
xlabel('Missing links [%]')
ylim([-0.2 1])
for i = 1:5
    shadedErrorBar(x1,error5(:,i*2-1),error5(:,i*2),'lineprops','k','patchSaturation',0.1);
    hold on
    plot(x1,error5(:,i*2-1),'-','LineWidth',2)
    hold on
end
saveas(gcf, '../results/Robustness', 'png')

disp('  Robustness study finished!');
