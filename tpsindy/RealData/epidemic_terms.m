function [yout,ystring] = epidemic_terms(yin,norm_yin,unit,A,polynomial)
T = size(yin,1);
n = size(yin,2);
ind = 1;

%self-dynamics
if (polynomial>=1)
    yout(1:T,ind) = yin(:,unit);
    ystring{ind} = 'x';
    ind = ind+1;
end

if (polynomial>=2)
    yout(1:T,ind) = yin(:,unit).^2;
    ystring{ind} = 'x2';
    ind = ind+1;
end

if(polynomial>=3)
    yout(1:T,ind) = yin(:,unit).^3;
    ystring{ind} = 'x3';
    ind = ind+1;
end

if(polynomial>=4)
    yout(1:T,ind) = yin(:,unit).^4;
    ystring{ind} = 'x4';
    ind = ind+1;
end

if (polynomial>=5)
    yout(1:T,ind) = yin(:,unit).^5;
    ystring{ind} = 'x5';
    ind = ind+1;
end

yout(1:T,ind) = norm_yin(:,unit);
ystring{ind} = 'bx';
ind = ind+1;

yout(1:T,ind) = norm_yin(:,unit).*yin(:,unit);
ystring{ind} = 'bx2';
ind = ind+1;

yout(1:T,ind) = norm_yin(:,unit).*yin(:,unit).^2;
ystring{ind} = 'bx3';
ind = ind+1;

% yout(1:T,ind) = sin(yin(:,unit));
% ystring{ind} = 'sinx';
% ind = ind+1;
% 
% yout(1:T,ind) = cos(yin(:,unit));
% ystring{ind} = 'cosx';
% ind = ind+1;
% 
% yout(1:T,ind) = sin(norm_yin(:,unit));
% ystring{ind} = 'sinbx';
% ind = ind+1;

yout(1:T,ind) = (yin(:,unit).^(1/2))./(1+yin(:,unit).^(1/2));
ystring{ind} = 'Hill1Div2';
ind = ind+1;

yout(1:T,ind) = (yin(:,unit).^(1/3))./(1+yin(:,unit).^(1/3));
ystring{ind} = 'Hill1Div3';
ind = ind+1;

yout(1:T,ind) = (yin(:,unit).^(1/4))./(1+yin(:,unit).^(1/4));
ystring{ind} = 'Hill1Div4';
ind = ind+1;

yout(1:T,ind) = (yin(:,unit).^(1/5))./(1+yin(:,unit).^(1/5));
ystring{ind} = 'Hill1Div5';
ind = ind+1;

yout(1:T,ind) = yin(:,unit)./(1+yin(:,unit));
ystring{ind} = 'Hill1';
ind = ind+1;

yout(1:T,ind) = (yin(:,unit).^(2))./(1+yin(:,unit).^(2));
ystring{ind} = 'Hill2';
ind = ind+1;

yout(1:T,ind) = (yin(:,unit).^(3))./(1+yin(:,unit).^(3));
ystring{ind} = 'Hill3';
ind = ind+1;

%coupling functions
% xj~kind
tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + yin(:,j).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'xj';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + yin(:,j).^2.*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'xj2';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + yin(:,j).^3.*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'xj3';
ind = ind+1;

% tmp = zeros(T,1);
% for j = 1:n
%     existence = yin(:,j)>0;
%     tmp = tmp + sin(yin(:,j)).*A(unit,j).*existence; 
% end
% yout(1:T,ind) = tmp;
% ystring{ind} = 'sinxj';
% ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + (yin(:,j).^(1/2)./(1+yin(:,j).^(1/2))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'Hillxj1Div2';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + (yin(:,j).^(1/3)./(1+yin(:,j).^(1/3))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'Hillxj1Div3';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + (yin(:,j).^(1/4)./(1+yin(:,j).^(1/4))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'Hillxj1Div4';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + (yin(:,j).^(1/5)./(1+yin(:,j).^(1/5))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'Hillxj1Div5';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + (yin(:,j)./(1+yin(:,j))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'Hillxj1';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + (yin(:,j).^(2)./(1+yin(:,j).^(2))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'Hillxj2';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + (yin(:,j).^(3)./(1+yin(:,j).^(3))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'Hillxj3';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + 1./(1+exp(-yin(:,j))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'sigxj';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + 1./(1+exp(-10*yin(:,j))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'sig10xj';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + 1./(1+exp(-10*(yin(:,j)-1))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'sig10xj1';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + 1./(1+exp(-(yin(:,j)-1))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'sigxj1';
ind = ind+1;


tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + yin(:,unit)./(1+exp(-yin(:,j))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'xisigxj';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + yin(:,unit)./(1+exp(-10*yin(:,j))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'xisig10xj';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + yin(:,unit)./(1+exp(-10*(yin(:,j)-1))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'xisig10xj1';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + yin(:,unit)./(1+exp(-(yin(:,j)-1))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'xisigxj1';
ind = ind+1;

% xj-xi~kind
tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + (yin(:,j)-yin(:,unit)).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'xjminusxi';
ind = ind+1;

% tmp = zeros(T,1);
% for j = 1:n
%     existence = yin(:,j)>0;
%     tmp = tmp + sin((yin(:,j)-yin(:,unit))).*A(unit,j).*existence; 
% end
% yout(1:T,ind) = tmp;
% ystring{ind} = 'sinxjminusxi';
% ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + 1./(1+exp(-(yin(:,j)-yin(:,unit)))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'sigxjminusxi';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + 1./(1+exp(-10*(yin(:,j)-yin(:,unit)))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'sig10xjminusxi';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + 1./(1+exp(-10*(yin(:,j)-yin(:,unit)-1))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'sig10xjminusxi1';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + 1./(1+exp(-(yin(:,j)-yin(:,unit)-1))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'sigxjminusxi1';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + yin(:,unit)./(1+exp(-(yin(:,j)-yin(:,unit)))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'xisigxjminusxi';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + yin(:,unit)./(1+exp(-10*(yin(:,j)-yin(:,unit)))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'xisig10xjminusxi';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + yin(:,unit)./(1+exp(-10*(yin(:,j)-yin(:,unit)-1))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'xisig10xjminusxi1';
ind = ind+1;

tmp = zeros(T,1);
for j = 1:n
    existence = yin(:,j)>0;
    tmp = tmp + yin(:,unit)./(1+exp(-(yin(:,j)-yin(:,unit)-1))).*A(unit,j).*existence; 
end
yout(1:T,ind) = tmp;
ystring{ind} = 'xisigxjminusxi1';
ind = ind+1;


end

