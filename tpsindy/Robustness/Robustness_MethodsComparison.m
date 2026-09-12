clc, clf, clear, close all
%% sampling error curve
error1 = csvread('../data/Robustness/TimelengthError.csv');
x1 = (50:25:350);

Legend=cell(3,1);
Legend{1}='SINDy' ;
Legend{2}='ARNI';
Legend{3}='Our method';

figure;
left=700;
bottom=200;
width=1400;
height=400;
set(gcf,'position',[left,bottom,width,height]);
subplot(1,5,1)
ylim([-0.2 1])
for i = 1:3
    H1 = shadedErrorBar(x1,error1(:,i*2-1),error1(:,i*2),'lineprops','k');
    eval(['h' num2str(i*2-1) '= H1'])
    hold on
    H2 = plot(x1,error1(:,i*2-1),'-','LineWidth',1)
    eval(['h' num2str(i*2) '= H2'])
    hold on
end

legend([h2 h4 h6],Legend{1},Legend{2},Legend{3},'Location','Best');
%legend(Legend,'Location','Best');
xlabel('Timepoints(100)')
ylabel('sMAPE')
%%
error2 = csvread('../data/Robustness/ObservationalNoiseError_Com.csv');
x1 = (1:1:size(error2,1));

subplot(1,5,2)
xlabel('Observational noise [SNR]')
set(gca,'XTickLabel',{'70','60','50','40','30','20'})
ylim([-0.2 1])
%set(gca,'XTickLabel',{'0.00','0.05','0.10','0.15','0.20','0.25','0.30','0.35','0.40'})
for i = 1:3
    shadedErrorBar(x1,error2(:,i*2-1),error2(:,i*2),'lineprops','k');
    hold on
    plot(x1,error2(:,i*2-1),'-','LineWidth',1)
    hold on
end
%%
error3 = csvread('../data/Robustness/CorrelatedNoiseError.csv');
x1 = (1:1:size(error3,1));

subplot(1,5,3)
xlabel('correlated noise eta_2')
x1 = (0.01:0.01:0.12)
ylim([-0.2 1])
for i = 1:3
    shadedErrorBar(x1,error3(:,i*2-1),error3(:,i*2),'lineprops','k');
    hold on
    plot(x1,error3(:,i*2-1),'-','LineWidth',1)
    hold on
end
%% 
error4 = csvread('../data/Robustness/MissinglinksError_com.csv');
x1 = (1:1:size(error4,1));

subplot(1,5,4)
x1 = (5:5:40);
xlabel('Missing links [%]')
ylim([-0.2 1])
for i = 1:3
    shadedErrorBar(x1,error4(:,i*2-1),error4(:,i*2),'lineprops','k');
    hold on
    plot(x1,error4(:,i*2-1),'-','LineWidth',1)
    hold on
end
%%
error5 = csvread('../data/Robustness/DifferentNetworkSizeError.csv');
x1 = (1:1:size(error5,1));

subplot(1,5,5)
x1 = (20:20:100);
xlabel('Number of nodes [%]')
ylim([-0.2 1])
for i = 1:3
    shadedErrorBar(x1,error5(:,i*2-1),error5(:,i*2),'lineprops','k');
    hold on
    plot(x1,error5(:,i*2-1),'-','LineWidth',1)
    hold on
end
saveas(gcf, '../results/Robustness_methods_Comparison', 'png')
disp (' Comparison of methods finished!')