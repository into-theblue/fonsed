% Copyright 2020, All Rights Reserved
% Code by Tingting Gao and  Gang Yan*
% For paper, "Autonomous inference of complex network dynamics"
% by Tingting Gao, Gang Yan*

% This code contains the basic components for generating noisy and
% incomplete data, this code can't be run directly, but can be added in
% different dynamics main code.

% A is complete network's adjacency matrix.
% x is clean time series data.
% n1 is number of nodes;
% dim is the dimension of governing equations.
% n = n1*dim;
% apx, apy, apz .. are amplitude of true dyanmics.
%% Observational noise generation
x_ori = x;
SNR = 20; % 
for i = 1:n
    x_noise(:,i) = awgn(x(:,i),SNR, 'measured');
end

%% Missing & spurious links generation
% directed
Num = sum(abs(A)==1);
s1 = 0;
adj = A;
while s1<Num*0.4 %missing & spurious links percentage
I = randperm(n1,1);
J = randperm(n1,1);
if abs(adj(I,J)) == 1
    adj(I,J) = 0;
    s1 = s1+1;
end

% if abs(adj(I,J)) == 0
%     adj(I,J) = 1;
%     s1 = s1+1;
% end
end
b2 = (abs(adj)==1);
Num2 = sum(b2(:));

% % undirected
% Num = sum(abs(A)==1);
% s1 = 0;
% adj = A;
% while s1<Num*0.4 %missing & spurious links percentage
% I = randperm(n1,1);
% J = randperm(n1,1);
% if abs(adj(I,J)) == 1
%     adj(I,J) = 0;
%     adj(J,I) = 0;
%     s1 = s1+2;
% end
% 
% % if abs(adj(I,J)) == 0
% %     adj(I,J) = 1;
% %     adj(J,I) = 1;
% %     s1 = s1+2;
% % end
% end
% b2 = (abs(adj)==1);
% Num2 = sum(b2(:));

%% under-sampling
inter = 0.5;
Time_end = 500;
Time_length = 500/0.01;
bot = 10^(inter*12/3);
sampling = 1/bot;
delt = Time_end/(sampling*Time_length);
Time = floor(delt/0.01);
j = 1;
for i = 0:floor((T-1)/Time)
    xnew(j,:)=x(Time*i+1,:);
    j = j+1;
end

%% HR dynamical noise data generation
% h = 0.01;
% tfinal = 500;
% T=ceil(tfinal/h);
% fx=@(t,x,y,z,coup,omegax) y-a*x^3+b*x^2-z+Iext+coup+omegax;
% fy=@(t,x,y,z,omegay) c-d*x^2-y+omegay;
% fz=@(t,x,y,z,omegaz) r*(s*(x-p0)-z)+omegaz;
% t(1) = 0.01;
% x(1,:) = csvread('HR_initial_y0.csv');%-1+rand(1,n).*2;
% y0 = x(1,:);

% %apx,apy,apz are amplitudes of x, y and z.

% omega = normrnd(0,sqrt(h),T,n);% sigma = sqrt(h)
% for i = 1:n1
%     omega(:,3*i-2) = omega(:,3*i-2)*apx;
%     omega(:,3*i-1) = omega(:,3*i-1)*apy;
%     omega(:,3*i) = omega(:,3*i)*apz;
% end
% %omega = zeros(T,n);
% 
% % ####################start########################
% for ii = 1:T
%     k1x = zeros(1,n1); k2x = zeros(1,n1); k3x = zeros(1,n1); k4x = zeros(1,n1);
%     k1y = zeros(1,n1); k2y = zeros(1,n1); k3y = zeros(1,n1); k4y = zeros(1,n1);
%     k1z = zeros(1,n1); k2z = zeros(1,n1); k3z = zeros(1,n1); k4z = zeros(1,n1);
%     %Update time
%     t(ii+1) = t(ii)+h;
%     %update x y z
% for i=1:n1
%     tmp = 0;
%     for j=1:n1
%         if A(i,j)>=0
%         tmp = tmp +gc*(Vsyn1-x(ii,3*i-2))*A(i,j)*(1/(1+exp(k*(x(ii,3*j-2)-1))));
%         else
%             tmp = tmp +gc*(Vsyn2-x(ii,3*i-2))*abs(A(i,j))*(1/(1+exp(k*(x(ii,3*j-2)-1))));
%         end
%     end
%     k1x(i) = fx(t(ii) ,x(ii,3*i-2),x(ii,3*i-1),x(ii,3*i),tmp,omega(ii,3*i-2));
%     k1y(i) = fy(t(ii) ,x(ii,3*i-2),x(ii,3*i-1),x(ii,3*i),omega(ii,3*i-1));
%     k1z(i) = fz(t(ii) ,x(ii,3*i-2),x(ii,3*i-1),x(ii,3*i),omega(ii,3*i));
% end
% for i = 1:n1
%     tmp = 0;
%     for j=1:n1
%         if A(i,j)>=0
%         tmp = tmp +gc*(Vsyn1-(x(ii,3*i-2)+k1x(i)*h/2))*A(i,j)*(1/(1+exp(k*((x(ii,3*j-2)+k1x(j)*h/2)-1))));
%         else
%             tmp = tmp +gc*(Vsyn2-(x(ii,3*i-2)+k1x(i)*h/2))*abs(A(i,j))*(1/(1+exp(k*((x(ii,3*j-2)+k1x(j)*h/2)-1))));
%         end
%     end
%     k2x(i) = fx(t(ii)+h/2 ,x(ii,3*i-2)+k1x(i)*h/2,x(ii,3*i-1)+k1y(i)*h/2,x(ii,3*i)+k1z(i)*h/2,tmp,omega(ii,3*i-2));
%     k2y(i) = fy(t(ii)+h/2 ,x(ii,3*i-2)+k1x(i)*h/2,x(ii,3*i-1)+k1y(i)*h/2,x(ii,3*i)+k1z(i)*h/2,omega(ii,3*i-1));
%     k2z(i) = fz(t(ii)+h/2 ,x(ii,3*i-2)+k1x(i)*h/2,x(ii,3*i-1)+k1y(i)*h/2,x(ii,3*i)+k1z(i)*h/2,omega(ii,3*i));
% end
% for i = 1:n1
%     tmp = 0;
%     for j=1:n1
%         if A(i,j)>=0
%         tmp = tmp +gc*(Vsyn1-(x(ii,3*i-2)+k2x(i)*h/2))*A(i,j)*(1/(1+exp(k*((x(ii,3*j-2)+k2x(j)*h/2)-1))));
%         else
%             tmp = tmp +gc*(Vsyn2-(x(ii,3*i-2)+k2x(i)*h/2))*abs(A(i,j))*(1/(1+exp(k*((x(ii,3*j-2)+k2x(j)*h/2)-1))));
%         end
%     end
%     k3x(i) = fx(t(ii)+h/2 ,x(ii,3*i-2)+k2x(i)*h/2,x(ii,3*i-1)+k2y(i)*h/2,x(ii,3*i)+k2z(i)*h/2,tmp,omega(ii,3*i-2));
%     k3y(i) = fy(t(ii)+h/2 ,x(ii,3*i-2)+k2x(i)*h/2,x(ii,3*i-1)+k2y(i)*h/2,x(ii,3*i)+k2z(i)*h/2,omega(ii,3*i-1));
%     k3z(i) = fz(t(ii)+h/2 ,x(ii,3*i-2)+k2x(i)*h/2,x(ii,3*i-1)+k2y(i)*h/2,x(ii,3*i)+k2z(i)*h/2,omega(ii,3*i));
% end
% for i = 1:n1
%     tmp = 0;
%     for j=1:n1
%         if A(i,j)>=0
%         tmp = tmp +gc*(Vsyn1-(x(ii,3*i-2)+k3x(i)*h))*A(i,j)*(1/(1+exp(k*((x(ii,3*j-2)+k3x(j)*h)-1))));
%         else
%             tmp = tmp +gc*(Vsyn2-(x(ii,3*i-2)+k3x(i)*h))*abs(A(i,j))*(1/(1+exp(k*((x(ii,3*j-2)+k3x(j)*h)-1))));
%         end
%     end
%     k4x(i) = fx(t(ii)+h ,x(ii,3*i-2)+k3x(i)*h,x(ii,3*i-1)+k3y(i)*h,x(ii,3*i)+k3z(i)*h,tmp,omega(ii,3*i-2));
%     k4y(i) = fy(t(ii)+h ,x(ii,3*i-2)+k3x(i)*h,x(ii,3*i-1)+k3y(i)*h,x(ii,3*i)+k3z(i)*h,omega(ii,3*i-1));
%     k4z(i) = fz(t(ii)+h ,x(ii,3*i-2)+k3x(i)*h,x(ii,3*i-1)+k3y(i)*h,x(ii,3*i)+k3z(i)*h,omega(ii,3*i));
% end
% for i = 1:n1
% x(ii+1,3*i-2) = x(ii,3*i-2)+h/6*(k1x(i) + 2*k2x(i) + 2*k3x(i) +k4x(i));
% x(ii+1,3*i-1) = x(ii,3*i-1)+h/6*(k1y(i) + 2*k2y(i) + 2*k3y(i) +k4y(i));
% x(ii+1,3*i) = x(ii,3*i)+h/6*(k1z(i) + 2*k2z(i) + 2*k3z(i) +k4z(i));
% end
% end

%% FHN dynamical noisy data generation
% options = odeset('RelTol',1e-12,'AbsTol',1e-4*ones(1,n));
% [~,x] = ode45(@(t,x) fitznaglc_noise(t,x,A,n1,k,apx,apy),tspan,y0);

% =========================function : fitznaglc_noise====================
% function dydt = fitznaglc_noise(t,x,A,n,k,apx,apy)
% 
% % based on celegans-chaos book
% dydt = zeros(2*n,1);
% a = 0.28;%0.28
% b = 0.5;%0.5
% c = 0.04;%0.04
% h = 1;
% count = 0;
% for i = 1:n
%     tmp = 0;
%     count = sum(A(i,:));
%     for j = 1:n
%         tmp = tmp + A(i,j)*(x(2*j-1)-x(2*i-1));
%     end
%     if count ~=0
%         dydt(2*i-1) = x(2*i-1) - x(2*i-1)^3 - x(2*i) - (k/count)*tmp+apx*randn(1);
%         dydt(2*i) = a + b*x(2*i-1) - c*x(2*i)+apy*randn(1);
%     else
%         dydt(2*i-1) = x(2*i-1) - x(2*i-1)^3 - x(2*i)+apx*randn(1);
%         dydt(2*i) = a + b*x(2*i-1) - c*x(2*i) +apy*randn(1);
%     end
% end
% end

%% Rossler dynamical noisy data generation
% h = 0.01;
% tfinal = 15;
% T=ceil(tfinal/h);
% fx=@(t,x,y,z,coup,omegax,Omega) -Omega*y-z+coup+omegax;
% fy=@(t,x,y,z,omegay,Omega) Omega*x+a*y+omegay;
% fz=@(t,x,y,z,omegaz,Omega) b+z*(x-c)+omegaz;
% t(1) = 0.01;
% x(1,:) = y0;
% 
% omega = normrnd(0,sqrt(h),T,n);
% for i = 1:n1
%     omega(:,3*i-2) = omega(:,3*i-2)*apx;
%     omega(:,3*i-1) = omega(:,3*i-1)*apy;
%     omega(:,3*i) = omega(:,3*i)*apz;
% end
% 
% % ####################start########################
% for ii = 1:T
%     k1x = zeros(1,n1); k2x = zeros(1,n1); k3x = zeros(1,n1); k4x = zeros(1,n1);
%     k1y = zeros(1,n1); k2y = zeros(1,n1); k3y = zeros(1,n1); k4y = zeros(1,n1);
%     k1z = zeros(1,n1); k2z = zeros(1,n1); k3z = zeros(1,n1); k4z = zeros(1,n1);
%     %Update time
%     t(ii+1) = t(ii)+h;
%     %update x y z
% for i=1:n1
%     tmp = 0;
%     for j = 1:n1
%         tmp = tmp + A(i,j)*(x(ii,3*j-2)-x(ii,3*i-2));
%     end
%     coup = epsilon*tmp;
%     k1x(i) = fx(t(ii) ,x(ii,3*i-2),x(ii,3*i-1),x(ii,3*i),coup,omega(ii,3*i-2),Omega(i));
%     k1y(i) = fy(t(ii) ,x(ii,3*i-2),x(ii,3*i-1),x(ii,3*i),omega(ii,3*i-1),Omega(i));
%     k1z(i) = fz(t(ii) ,x(ii,3*i-2),x(ii,3*i-1),x(ii,3*i),omega(ii,3*i),Omega(i));
% end
% for i=1:n1
%     tmp = 0;
%     for j = 1:n1
%         tmp = tmp + A(i,j)*((x(ii,3*j-2)+k1x(i)*h/2)-(x(ii,3*i-2)+k1x(i)*h/2));
%     end
%     coup = epsilon*tmp;
%     k2x(i) = fx(t(ii) ,x(ii,3*i-2)+k1x(i)*h/2,x(ii,3*i-1)+k1y(i)*h/2,x(ii,3*i)+k1z(i)*h/2,coup,omega(ii,3*i-2),Omega(i));
%     k2y(i) = fy(t(ii) ,x(ii,3*i-2)+k1x(i)*h/2,x(ii,3*i-1)+k1y(i)*h/2,x(ii,3*i)+k1z(i)*h/2,omega(ii,3*i-1),Omega(i));
%     k2z(i) = fz(t(ii) ,x(ii,3*i-2)+k1x(i)*h/2,x(ii,3*i-1)+k1y(i)*h/2,x(ii,3*i)+k1z(i)*h/2,omega(ii,3*i),Omega(i));
% end
% for i=1:n1
%     tmp = 0;
%     for j = 1:n1
%         tmp = tmp + A(i,j)*((x(ii,3*j-2)+k2x(i)*h/2)-(x(ii,3*i-2)+k2x(i)*h/2));
%     end
%     coup = epsilon*tmp;
%     k3x(i) = fx(t(ii) ,x(ii,3*i-2)+k2x(i)*h/2,x(ii,3*i-1)+k2y(i)*h/2,x(ii,3*i)+k2z(i)*h/2,coup,omega(ii,3*i-2),Omega(i));
%     k3y(i) = fy(t(ii) ,x(ii,3*i-2)+k2x(i)*h/2,x(ii,3*i-1)+k2y(i)*h/2,x(ii,3*i)+k2z(i)*h/2,omega(ii,3*i-1),Omega(i));
%     k3z(i) = fz(t(ii) ,x(ii,3*i-2)+k2x(i)*h/2,x(ii,3*i-1)+k2y(i)*h/2,x(ii,3*i)+k2z(i)*h/2,omega(ii,3*i),Omega(i));
% end
% 
% for i=1:n1
%     tmp = 0;
%     for j = 1:n1
%         tmp = tmp + A(i,j)*((x(ii,3*j-2)+k3x(i)*h)-(x(ii,3*i-2)+k3x(i)*h));
%     end
%     coup = epsilon*tmp;
%     k4x(i) = fx(t(ii) ,x(ii,3*i-2)+k3x(i)*h,x(ii,3*i-1)+k3y(i)*h,x(ii,3*i)+k3z(i)*h,coup,omega(ii,3*i-2),Omega(i));
%     k4y(i) = fy(t(ii) ,x(ii,3*i-2)+k3x(i)*h,x(ii,3*i-1)+k3y(i)*h,x(ii,3*i)+k3z(i)*h,omega(ii,3*i-1),Omega(i));
%     k4z(i) = fz(t(ii) ,x(ii,3*i-2)+k3x(i)*h,x(ii,3*i-1)+k3y(i)*h,x(ii,3*i)+k3z(i)*h,omega(ii,3*i),Omega(i));
% end
% for i = 1:n1
% x(ii+1,3*i-2) = x(ii,3*i-2)+h/6*(k1x(i) + 2*k2x(i) + 2*k3x(i) +k4x(i));
% x(ii+1,3*i-1) = x(ii,3*i-1)+h/6*(k1y(i) + 2*k2y(i) + 2*k3y(i) +k4y(i));
% x(ii+1,3*i) = x(ii,3*i)+h/6*(k1z(i) + 2*k2z(i) + 2*k3z(i) +k4z(i));
% end
% end

%% Kuramoto dynamical noisy data generation
% h = 0.01;
% tfinal = 100;
% T=ceil(tfinal/h);
% omega = normrnd(0,sqrt(h),T,n1)*apx;

% fx=@(t,x,coup,omegax,Omega) Omega+coup+omegax;
% t(1) = 0.01;
% x(1,:) = y0;
% for ii = 1:T
%     k1x = zeros(1,n1); k2x = zeros(1,n1); k3x = zeros(1,n1); k4x = zeros(1,n1);
%     %Update time
%     t(ii+1) = t(ii)+h;
%     %update x y z
% for i=1:n1
%     tmp = 0;
%     for j = 1:n1
%         tmp = tmp + A(i,j)*sin(x(ii,j)-x(ii,i));
%     end
%     coup = lambda*tmp;
%     k1x(i) = fx(t(ii) ,x(ii,i),coup,omega(ii,i),Omega(i));
% end
% for i=1:n1
%     tmp = 0;
%     for j = 1:n1
%         tmp = tmp + A(i,j)*sin((x(ii,j)+k1x(j)*h/2)-(x(ii,i)+k1x(i)*h/2));
%     end
%     coup = lambda*tmp;
%     k2x(i) = fx(t(ii) ,x(ii,i)+k1x(i)*h/2,coup,omega(ii,i),Omega(i));
% end
% for i=1:n1
%     tmp = 0;
%     for j = 1:n1
%         tmp = tmp + A(i,j)*sin((x(ii,j)+k2x(j)*h/2)-(x(ii,i)+k2x(i)*h/2));
%     end
%     coup = lambda*tmp;
%     k3x(i) = fx(t(ii) ,x(ii,i)+k2x(i)*h/2,coup,omega(ii,i),Omega(i));
% end
% for i=1:n1
%     tmp = 0;
%     for j = 1:n1
%         tmp = tmp + A(i,j)*sin((x(ii,j)+k3x(j)*h)-(x(ii,i)+k3x(i)*h));
%     end
%     coup = lambda*tmp;
%     k1x(i) = fx(t(ii) ,x(ii,i)+k3x(i)*h,coup,omega(ii,i),Omega(i));
% end
% for i = 1:n1
% x(ii+1,i) = x(ii,i)+h/6*(k1x(i) + 2*k2x(i) + 2*k3x(i) +k4x(i));
% end
% end

%% Structural balance dynamical noisy data generation
% deltT = 0.01;
% tspan=(.01:.01:0.4);
% T = length(tspan);
% Matrix_revolution = cell(T,1);
% t(1) = 0.01;
% fx=@(t,X,omega) X*X+omega;
% %============runge kutta
% for ii = 1:T
%     t(ii+1) = t(ii)+deltT;
%     omega = (50*2).*normrnd(0,sqrt(deltT),n,n);
%     k1 = fx(t(ii),A0,omega);
%     k2 = fx(t(ii)+deltT/2,A0+k1*deltT/2,omega);
%     k3 = fx(t(ii)+deltT/2,A0+k2*deltT/2,omega);
%     k4 = fx(t(ii)+deltT,A0+k3*deltT,omega);
%     At = A0 + (k1/6 + k3/3 + k3/3 + k4/6)*deltT;
%     Matrix_revolution{ii} = At;
%     A0 = At;
% end  
% Xij = zeros(T,n*n);
% for i = 1:n
%     for j = 1:n
%         for k = 1:T
%             tmp2 = Matrix_revolution{k};
%             Xij(k,(i-1)*n+j) = tmp2(i,j);
%         end
%     end
% end