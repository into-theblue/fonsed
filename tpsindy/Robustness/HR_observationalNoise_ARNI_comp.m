%Example of using ARNI (brought by Jose Casadiego et al) to discover terms

% Part of code (from line 89 to 148)is the acompanying material to "Model-free inference of direct interactions 
% from nonlinear collective dynamics". Author: Jose Casadiego, Date:May 2017.
clc, clf, clear, close all
tic

%% Hindmarsh-Rose model
%parameters
a=1;
b=3;
c=1;
d=5;
s=4;
r=0.005;
p0=-1.60;
gc=0.15;
Iext=3.24;
Vsyn1=2.0;
Vsyn2=-1.5;
Hsyn=1.0;
Noise = 0.01;
A = csvread('../data/Networks/BA_Nnodes100_Adj.csv'); 

b1 = (A~=0);
Num = sum(b1(:));

n1 = length(A);
N=3*n1;

coef_true = csvread('../data/GroundTruths/True_HRx_SINDy.csv');
SMAPE = [];
%% create dataset
SNR = [70,60,50,40,30,20];
for r_t = 1:length(SNR)
    y0= -1+rand(1,N).*2;
    tspan=(0:0.01:500);
    T = length(tspan)-1;
    options = odeset('RelTol',1e-12,'AbsTol',1e-12*ones(1,N));
    [~,x]=ode45(@(t,x) hindmarshrose(x,A,n1,gc),tspan,y0);

    SNRtmp = SNR(r_t);
    for i = 1:N
        x_noise(:,i) = awgn(x(:,i),SNRtmp,'measured');
    end
    x = x_noise;
    
    x = x';

    Xtemp=[];
    DX=[];

    Ytemp=zeros(N,T);
    DY=zeros(N,T);

    for n=1:N
        for m=1:T
            Ytemp(n,m)=(x(n,m)+x(n,m+1))*0.5;
            DY(n,m)=(-x(n,m)+x(n,m+1))*1/(0.01);
        end
    end
    Xtemp=[Xtemp,Ytemp];
    DX=[DX,DY];


    Xtemp = Xtemp'; 
    polynomial = 3;
    usesin = 1;
    seconddiffX = 0;
    seconddiffY = 0;
    seconddiffZ = 0;
    dim = 1;
    [yout,ystring] = LibraryThree(Xtemp,DX',A,polynomial,usesin,seconddiffX,seconddiffY,seconddiffZ,dim,0,size(Xtemp,1));
    columns = ystring;
    yout = yout';
    constant = ones(1,size(yout,2));
    yout = [constant;yout];

    existence = zeros(1,59);
    Exist = [1,3,4,5,11,41,44];
    existence(Exist) = 1;
    final_list = {};
    final_coef = {};

    for count = 1:5
        sample = randi([1,n1],1,10);
        DX_node = [];
        Y = [];
        for NODE = 1:10
            DX_node = [DX_node,DX(3*sample(NODE)-2,:)];
            Y = [Y,yout(:,sample(NODE)*T-(T-1):sample(NODE)*T)];
        end
        disp('Performing ARNI (modified to identify terms in equations)...');
        Nt = size(yout,1);
        nolist=1:Nt;
        list=[];
        cost=[];
        b=1;
        vec=zeros(1,Nt);
        th=0.001;
        Coeff = {};
        kk = 1;
        while (~isempty(nolist)) && (b==1)
            % Composition of inferred subspaces
            Z=[];
            for n=1:length(list)
                Z=[Z;Y(list(n),:)];
            end

            % Projection on remaining composite spaces
            P=zeros(length(nolist),2);
            cost_err=zeros(length(nolist),1);
            for n=1:length(nolist)
                % Composition of a possible space
                R=[Z;Y(nolist(n),:)];
                % Error of projection on possible composite space
                P(n,1)=std(DX_node-DX_node*pinv(R)*R);
                P(n,2)=nolist(n);
                % Fitting cost of possible composite space
                cost_err(n,1)=1/T *norm(DX_node-DX_node*pinv(R)*R);
                tmp_coef = DX_node*pinv(R);
                R=[];
            end

            if std(P(:,1))<th
                [MIN,block]=min(P(:,1));
                list=[list,P(block,2)];
                Coeff{kk} = tmp_coef;
                b=0;
                break
            else
                % Selection of composite space which minimizes
                % projection error
                [MIN,block]=min(P(:,1));
                list=[list,P(block,2)];
                nolist(nolist==P(block,2))=[];
                vec(1,P(block,2))=MIN;
                cost=[cost,cost_err(block,1)];
                Coeff{kk} = tmp_coef;
                kk = kk+1;
            end
        end

        % Evaluation of results via AUC score
        [FPR,TPR,~,AUC]=perfcurve(existence,abs(vec),1);
        %disp('Reconstruction has finished!');
        disp('Quality of reconstruction:');
        disp(AUC);
        final_list{count} = list;
        final_coef{count} = Coeff{kk};
    end


    terms = [1:length(existence)]';

    term_coef = zeros(length(terms),length(final_list)+1);
    term_coef(:,1) = terms;

    for i = 1:length(final_list)
        tmp = [];
        tmp(:,1) = final_list{i}';
        tmp(:,2) = final_coef{i}';
        for j = 1:size(tmp,1)
            for k = 1:size(term_coef,1)
                if tmp(j,1) == term_coef(k,1)
                    term_coef(k,i+1) = tmp(j,2);
                end
            end
        end
    end


    Term_coef_ori = term_coef;

    term_coef(abs(term_coef)<=0.01) = 0;
    Xi = term_coef;
    coef_arni = Xi(:,2:end);
    coef = [coef_true,coef_arni];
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
    SMAPE(r_t,1) = mean(error);
    SMAPE(r_t,2) = std(error,0);
    %csvwrite(['ARNI_snr' num2str(SNRtmp) '_coef.csv'],Xi);
end
result_our_method = csvread('../data/Robustness/Observationalnoise_twophase.csv');
result_sindy = csvread('../data/Robustness/Observationalnoise_sindy.csv');

xticks = 20:10:70;
figure;
plot(xticks, result_sindy, '-', 'LineWidth', 1)
hold on
plot(xticks, SMAPE(:,1), '-', 'LineWidth', 1)
plot(xticks, result_our_method, '-', 'LineWidth', 1)
xlabel('Observational noise [SNR]')
set(gca,'XTickLabel',{'70','60','50','40','30','20'})
ylim([-0.2 1])
ylabel('sMAPE')
legend('SINDy','ARNI','Our method')
saveas(gcf,'../results/HR_obserationalnoise_methods_comparison','png')
disp('Comparison of methods with different observational noise finished')
toc
