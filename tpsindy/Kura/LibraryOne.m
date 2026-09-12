function [yout,ystring] = LibraryOne(yin,dy,A,polynomial,seconddiff)
% yin is state variable
% dim is the model's dimension
T = size(yin,1);
n = size(yin,2);
ind = 1;

if(polynomial>=1)
    for i = 1:n
    yout((i-1)*T+1:i*T,ind) = yin(:,i);
    end
ystring{ind} = 'x';
ind = ind+1;
end


if(polynomial>=2)
    for i = 1:n
    yout((i-1)*T+1:i*T,ind) = yin(:,i).^2;
    end
ystring{ind} = 'x2';
ind = ind+1;
end

if(polynomial>=3)
    for i = 1:n
    yout((i-1)*T+1:i*T,ind) = yin(:,i).^3;
    end
ystring{ind} = 'x3';
ind = ind+1;
end

if(polynomial>=4)
    for i = 1:n
    yout((i-1)*T+1:i*T,ind) = yin(:,i).^4;
    end
ystring{ind} = 'x4';
ind = ind+1;
end

if(polynomial>=5)
    for i = 1:n
    yout((i-1)*T+1:i*T,ind) = yin(:,i).^5;
    end
ystring{ind} = 'x5';
ind = ind+1;
end

for i = 1:n
    yout((i-1)*T+1:i*T,ind) = sin(yin(:,i));
end
ystring{ind} = 'sinX';
ind = ind+1;

for i = 1:n
    yout((i-1)*T+1:i*T,ind) = cos(yin(:,i));
end
ystring{ind} = 'cosX';
ind = ind+1;

for i = 1:n
    yout((i-1)*T+1:i*T,ind) = tan(yin(:,i));
end
ystring{ind} = 'tanX';
ind = ind+1;

for i = 1:n
    yout((i-1)*T+1:i*T,ind) = exp(yin(:,i));
end
ystring{ind} = 'expX';
ind = ind+1;

% for i = 1:n
%     yout((i-1)*T+1:i*T,ind) = 1./yin(:,i);
% end
% ystring{ind} = 'fracx';
% ind = ind+1;
% 
% for i = 1:n
%     yout((i-1)*T+1:i*T,ind) = 1./(yin(:,i).^2);
% end
% ystring{ind} = 'fracx2';
% ind = ind+1;

if(seconddiff == 1)
    for i = 1:n
    yout((i-1)*T+1:i*T,ind) = dy(:,i);
    end
ystring{ind} = 'dX';
ind = ind+1;
end

%% coupling part
% xj - xi
for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp + (yin(:,j)-yin(:,i)).*A(i,j); 
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'XjMinusXi';
ind = ind+1;

for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp + ((yin(:,j)-yin(:,i))).^2.*A(i,j); 
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'XjMinusXi2';
ind = ind+1;

for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp + sin(yin(:,j)-yin(:,i)).*A(i,j); 
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'sinXjMinusXi';
ind = ind+1;

% for i = 1:n
%     tmp = zeros(T,1);
%     for j = 1:n
%         tmp = tmp + exp(yin(:,j)-yin(:,i)).*A(i,j); 
%     end
%     yout((i-1)*T+1:i*T,ind) = tmp;
% end
% ystring{ind} = 'expXjMinusXi';
% ind = ind+1;

for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp + (1./(1+exp(-(yin(:,j)-yin(:,i))))).*A(i,j); 
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'sigmoidXjminusXi';
ind = ind+1;

for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp + (exp(yin(:,j)-yin(:,i))-exp(-(yin(:,j)-yin(:,i))))./(exp(yin(:,j)-yin(:,i))+exp(-(yin(:,j)-yin(:,i)))).*A(i,j); 
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'tanhXjMinusXi';
ind = ind+1;
% xixj
for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp + (yin(:,j).*yin(:,i)).*A(i,j); 
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'XjXi';
ind = ind+1;

for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp + ((yin(:,j).*yin(:,i))).^2.*A(i,j); 
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'XjXi2';
ind = ind+1;

for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp + sin((yin(:,j).*yin(:,i))).*A(i,j); 
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'sinXjXi';
ind = ind+1;

% for i = 1:n
%     tmp = zeros(T,1);
%     for j = 1:n
%         tmp = tmp + exp((yin(:,j).*yin(:,i))).*A(i,j); 
%     end
%     yout((i-1)*T+1:i*T,ind) = tmp;
% end
% ystring{ind} = 'expXjXi';
% ind = ind+1;

for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp + (1./(1+exp(-(yin(:,j).*yin(:,i))))).*A(i,j); 
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'sigmoidXjXi';
ind = ind+1;

% for i = 1:n
%     tmp = zeros(T,1);
%     for j = 1:n
%         tmp = tmp + (exp((yin(:,j).*yin(:,i)))-exp(-((yin(:,j).*yin(:,i)))))./(exp((yin(:,j).*yin(:,i)))+exp(-((yin(:,j).*yin(:,i))))).*A(i,j); 
%     end
%     yout((i-1)*T+1:i*T,ind) = tmp;
% end
% ystring{ind} = 'tanhXjXi';
% ind = ind+1;

% xj
for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp + yin(:,j).*A(i,j); 
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'Xj';
ind = ind+1;


for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp + (yin(:,j).^2).*A(i,j); 
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'Xj2';
ind = ind+1;

% for i = 1:n
%     tmp = zeros(T,1);
%     for j = 1:n
%         tmp = tmp + (1./yin(:,j)).*A(i,j); 
%     end
%     yout((i-1)*T+1:i*T,ind) = tmp;
% end
% ystring{ind} = 'fracXj';
% ind = ind+1;

% for i = 1:n
%     tmp = zeros(T,1);
%     for j = 1:n
%         tmp = tmp + (1./yin(:,j).^2).*A(i,j); 
%     end
%     yout((i-1)*T+1:i*T,ind) = tmp;
% end
% ystring{ind} = 'fracXj2';
% ind = ind+1;

for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp + sin(yin(:,j)).*A(i,j); 
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'sinXj';
ind = ind+1;

for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp + exp(yin(:,j)).*A(i,j); 
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'expXj';
ind = ind+1;

for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp + (1./(1+exp(-yin(:,j)))).*A(i,j); 
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'sigmoidXj';
ind = ind+1;

for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp + (exp(yin(:,j))-exp(-(yin(:,j))))./(exp(yin(:,j))+exp(-(yin(:,j)))).*A(i,j); 
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'tanhXj';
ind = ind+1;

for i = 1:n
    tmp = zeros(T,1);
    for j = 1:n
        tmp = tmp+(yin(:,j).^2)./((yin(:,j).^2)+1).*A(i,j);
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
end
ystring{ind} = 'exact';
ind = ind+1;
end
