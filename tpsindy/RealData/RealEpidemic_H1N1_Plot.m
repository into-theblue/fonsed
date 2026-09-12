% Copyright 2020, All Rights Reserved
% Code by Tingting Gao and  Gang Yan*
% For paper, "Autonomous inference of complex network dynamics"
% by Tingting Gao, Gang Yan*

% This code is for preprocessing real epidemic data (H1N1),
% including elementary functions construction, and plot the results
% comparison between real and inferred infected number.

%%
clc, clf, clear, close all
tic
x = csvread('../data/RealEpidemicData/infected_numbers_H1N1.csv');
%x = readmatrix('infected_numbers_covid.csv'); infected_numbers_sars.csv
A = csvread('../data/RealEpidemicData/Flights_adj.csv');
populations = csvread('../data/RealEpidemicData/populations.csv');
countries = readmatrix('../data/RealEpidemicData/Country_Population_final.csv','OutputType','string');
countries = countries(:,2);
x_values = x(:,2:end);

no_infected = find(mean(x_values,1)==0);
populations(no_infected) = [];
x_values(:,no_infected) = [];
A(:,no_infected) = [];
A(no_infected,:) = [];
countries(no_infected) = [];


x = [x(:,1),x_values];

timepoints = x(:,1);
fully_timepoints = (0:1:x(end,1));
missing_timepoints = setdiff(fully_timepoints, timepoints);
% interp missing nodes
interp_points = zeros(length(missing_timepoints),size(x_values,2));
for ii = 1:size(x_values,2)
    for i = 1:length(missing_timepoints)
        interp_points(i,ii) = ceil(interp1(timepoints,x_values(:,ii),missing_timepoints(i),'linear'));
    end
end
interp_points = [missing_timepoints',interp_points];
x = [x;interp_points];
x = sortrows(x,1);

x_values = x(:,2:end); % without time columns

self_air = diag(A);
%city_size = populations/sum(populations);%self_air.*
city_size = self_air./sum(self_air).*populations;
norm_x = x_values.*repmat(city_size',size(x_values,1),1);
Aij = A-diag(diag(A));
travel_person = populations.*(8.91e6/sum(populations));
%travel_person = mapminmax(travel_person', 0, 1)';
norm_xj = x_values./repmat(travel_person',size(x_values,1),1);
city_activity = 8.91e6/sum(populations);
Aij_act = Aij*city_activity;
polynomial = 5;
lib = [];
for i = 1:size(x_values,2)
    [library,ystring] = epidemic_terms(x_values,norm_x,i,Aij_act,polynomial);
    lib{i} = library;
end

%align data
infected = [];
for i = 1:size(x_values,2)
    start_time = find(x_values(:,i)>0, 1, 'first');
    infected{i} = x_values(start_time:end,i);
    lib{i} = lib{i}(start_time:end,:);
end

Ind = [];
data = [];
library = [];
lib1 = [];
j = 1;

Period = 45;%35,45
for i = 1:length(infected)
    if length(infected{i})>=Period && infected{i}(Period)>=100
        index = i;
        data(:,j) = infected{i}(1:Period,:);
        library = [library;lib{i}(1:(Period-1),:)];
        lib1 = [lib1;lib{i}(1:Period,:)];
        Ind = [Ind,i];
        j = j+1;
    end
end
all = (1:1:length(A));
cut_off = setdiff(all,Ind);
populations(cut_off) = [];
A(:,cut_off) = [];
A(cut_off,:) = [];
countries(cut_off) = [];
Aij_act(:,cut_off) = [];
Aij_act(cut_off,:) = [];

jj = 1;
edges_list = [];
for i = 1:length(Aij_act)
    for j = 1:length(Aij_act)
        if i~=j &&  Aij_act(j,i)~=0
            edges_list(jj,1) = i-1;
            edges_list(jj,2) = j-1;
            edges_list(jj,3) = Aij_act(j,i);
            jj = jj+1;
        end
    end
end


didt = data(2:end,:)-data(1:end-1,:);
datai = data(1:end-1,:);


[m,~] = find(isnan(library));
[m2,~] = find(isinf(library));
m = [m;m2];
m = unique(m);
library(m,:) = [];
columns = ystring;

data1 = [];
for ii = 1:size(library,2)
    tmp = table(library(:,ii), 'VariableNames', columns(ii));
    data1 = [data1,tmp];
end


col = {'dx'};
for i = 1:size(datai,2)
   dydt((i-1)*size(datai,1)+1:i*size(datai,1),:) = didt(:,i);
end
dydt(m,:) = [];

data2 = table(dydt,'VariableNames', col);

for i = 1:size(data,2)
    y1(:,i) = data(:,i)-data(1,i);
end
y1 = y1(2:end,:);

col = {'X'};
for i = 1:size(y1,2)
   y((i-1)*size(datai,1)+1:i*size(datai,1),:) = y1(:,i);
end

data4 = table(y,'VariableNames', col);


for i = 1:size(data,2)
    for t = 1:size(data,1)-1
    lib_new((i-1)*size(y1,1)+t,1) = sum(lib1((i-1)*size(data,1)+1:(i-1)*size(data,1)+t,1));
    lib_new((i-1)*size(y1,1)+t,2) = sum(lib1((i-1)*size(data,1)+1:(i-1)*size(data,1)+t,35));
    end
end

columns2 = {'x','sigxjminusxi'};
data3 = table(lib_new(:,1),lib_new(:,2),'VariableNames', columns2);

%% draw
coef = csvread('../results/Inferred_coefficients_H1N1.csv');
coef = coef(2:3,:);

x = [];
x(1,:) = data(1,:);
for i = 1:length(coef)
    t = 1;
    for t = 1:size(data,1)-1
    x(t+1,i) = x(1,i)+coef(1,i)*lib_new((i-1)*size(y1,1)+t,1)+coef(2,i)*lib_new((i-1)*size(y1,1)+t,2);
    end
end

figure;
left=700;
bottom=200;
width=500;
height=1000;
set(gcf,'position',[left,bottom,width,height]);
for i = 1:length(coef)
    subplot(7,3,i)
    plot(x(:,i),'-','linewidth',2)
    hold on
    plot(data(:,i),'--','linewidth',2,'Color',[0.737,0.561,0.561]);
    title(countries(i));
    xlabel('t [day]') 
    ylabel('Infected number') 
end
saveas(gcf, '../results/H1N1_inferred_vs_real', 'png')
disp('  H1N1 real data inference finished!');