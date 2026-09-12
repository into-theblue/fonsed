function [yout,ystring] = LibraryTwo(yin,dy,A,polynomial,usesin,seconddiffX,seconddiffY,dim,Iext)

T = size(yin,1);
n = size(yin,2)/2;
ind = 1;
%omega = 2*pi*0.1271;
if (polynomial>=1)
    for i = 1:n
    yout((i-1)*T+1:i*T,ind) = yin(:,2*i-1);
    yout((i-1)*T+1:i*T,ind+1) = yin(:,2*i);
    end
ystring{ind} = 'x';
ystring{ind+1} = 'y';
ind = ind+2;
end

if (polynomial>=2)
    for i = 1:n
    yout((i-1)*T+1:i*T,ind) = yin(:,2*i-1).^2;
    yout((i-1)*T+1:i*T,ind+1) = yin(:,2*i).^2;
    yout((i-1)*T+1:i*T,ind+2) = yin(:,2*i-1).*yin(:,2*i);
    end
ystring{ind} = 'x2';
ystring{ind+1} = 'y2';
ystring{ind+2} = 'xy';
ind = ind+3;
end

if (polynomial>=3)
    for i = 1:n
    yout((i-1)*T+1:i*T,ind) = yin(:,2*i-1).^3;
    yout((i-1)*T+1:i*T,ind+1) = yin(:,2*i).^3;
    yout((i-1)*T+1:i*T,ind+2) = (yin(:,2*i-1).^2).*yin(:,2*i);
    yout((i-1)*T+1:i*T,ind+3) = (yin(:,2*i).^2).*yin(:,2*i-1);
    end
ystring{ind} = 'x3';
ystring{ind+1} = 'y3';
ystring{ind+2} = 'xxy';
ystring{ind+3} = 'xyy';
ind = ind+4;
end

if (polynomial>=4)
    for i = 1:n
    yout((i-1)*T+1:i*T,ind) = yin(:,2*i-1).^4;
    yout((i-1)*T+1:i*T,ind+1) = yin(:,2*i).^4;
    yout((i-1)*T+1:i*T,ind+2) = (yin(:,2*i-1).^2).*(yin(:,2*i).^2);
    yout((i-1)*T+1:i*T,ind+3) = (yin(:,2*i-1).^3).*yin(:,2*i);
    yout((i-1)*T+1:i*T,ind+4) = (yin(:,2*i).^3).*yin(:,2*i-1);
    end
ystring{ind} = 'x4';
ystring{ind+1} = 'y4';
ystring{ind+2} = 'xxyy';
ystring{ind+3} = 'xxxy';
ystring{ind+4} = 'xyyy';
ind = ind+5;
end

if(usesin == 1)
for i = 1:n
    yout((i-1)*T+1:i*T,ind) = sin(yin(:,2*i-1));
    yout((i-1)*T+1:i*T,ind+1) = sin(yin(:,2*i)); 
end
ystring{ind} = 'sinx';
ystring{ind+1} = 'siny';
ind = ind+2;
end

for i = 1:n
    yout((i-1)*T+1:i*T,ind) = exp(yin(:,2*i-1));
    yout((i-1)*T+1:i*T,ind+1) = exp(yin(:,2*i)); 
end
ystring{ind} = 'expx';
ystring{ind+1} = 'expy';
ind = ind+2;

if(seconddiffX == 1)
   for i = 1:n
   yout((i-1)*T+1:i*T,ind) = dy(:,2*i-1);
   end
ystring{ind} = 'dX';
ind = ind+1;
end

if(seconddiffY == 1)
   for i = 1:n
   yout((i-1)*T+1:i*T,ind+1) = dy(:,2*i);
   end
ystring{ind} = 'dY';
ind = ind+1;
end

%% coupling part
if (dim == 1)
for i = 1:n
    count = sum(A(i,:));
    tmp = zeros(T,1);
    tmp1 = zeros(T,1);
    tmp2 = zeros(T,1);
    tmp3 = zeros(T,1);
    tmp4 = zeros(T,1);
    tmp5 = zeros(T,1);
    tmp6 = zeros(T,1);
    tmp7 = zeros(T,1);
    tmp8 = zeros(T,1);
    tmp9 = zeros(T,1);
    tmp10 = zeros(T,1);
    tmp11 = zeros(T,1);
    for j = 1:n
        tmp = tmp + (yin(:,2*j-1)-yin(:,2*i-1)).*A(i,j); 
        tmp1 = tmp1 + sin(yin(:,2*j-1)-yin(:,2*i-1)).*A(i,j);
        tmp2 = tmp2 + exp(yin(:,2*j-1)-yin(:,2*i-1)).*A(i,j); 
        tmp3 = tmp3 + (1./(1+exp(-(yin(:,2*j-1)-yin(:,2*i-1))))).*A(i,j);
        tmp4 = tmp4 + (exp(yin(:,2*j-1)-yin(:,2*i-1))-exp(-(yin(:,2*j-1)-yin(:,2*i-1))))./(exp(yin(:,2*j-1)-yin(:,2*i-1))+exp(-(yin(:,2*j-1)-yin(:,2*i-1)))).*A(i,j);
        tmp5 = tmp5 + yin(:,2*j-1)*A(i,j);
        tmp6 = tmp6 + (yin(:,2*j-1)-yin(:,2*i-1)).*A(i,j)./count; 
        tmp7 = tmp7 + sin(yin(:,2*j-1)-yin(:,2*i-1)).*A(i,j)./count;
        tmp8 = tmp8 + exp(yin(:,2*j-1)-yin(:,2*i-1)).*A(i,j)./count; 
        tmp9 = tmp9 + (1./(1+exp(-(yin(:,2*j-1)-yin(:,2*i-1))))).*A(i,j)./count;
        tmp10 = tmp10 + (exp(yin(:,2*j-1)-yin(:,2*i-1))-exp(-(yin(:,2*j-1)-yin(:,2*i-1))))./(exp(yin(:,2*j-1)-yin(:,2*i-1))+exp(-(yin(:,2*j-1)-yin(:,2*i-1)))).*A(i,j)./count;
        tmp11 = tmp11 + yin(:,2*j-1).*A(i,j)./count;
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
    yout((i-1)*T+1:i*T,ind+1) = tmp1;
    yout((i-1)*T+1:i*T,ind+2) = tmp2;
    yout((i-1)*T+1:i*T,ind+3) = tmp3;
    yout((i-1)*T+1:i*T,ind+4) = tmp4;
    yout((i-1)*T+1:i*T,ind+5) = sin(Iext(:,i));
    yout((i-1)*T+1:i*T,ind+6) = cos(Iext(:,i));
    yout((i-1)*T+1:i*T,ind+7) = tan(Iext(:,i));
    yout((i-1)*T+1:i*T,ind+8) = tmp5;
    yout((i-1)*T+1:i*T,ind+9) = tmp6;
    yout((i-1)*T+1:i*T,ind+10) = tmp7;
    yout((i-1)*T+1:i*T,ind+11) = tmp8;
    yout((i-1)*T+1:i*T,ind+12) = tmp9;
    yout((i-1)*T+1:i*T,ind+13) = tmp10;
    yout((i-1)*T+1:i*T,ind+14) = tmp11;
end
ystring{ind} = 'xjMINUSxi';
ystring{ind+1} = 'sinxjMINUSxi';
ystring{ind+2} = 'expxjMINUSxi';
ystring{ind+3} = 'sigmoidxjMINUSxi';
ystring{ind+4} = 'tanhxjMINUSxi';
ystring{ind+5} = 'sinIext';
ystring{ind+6} = 'cosIext';
ystring{ind+7} = 'tanIext';
ystring{ind+8} = 'xj';
ystring{ind+9} = 'xjMINUSxiDivN';
ystring{ind+10} = 'sinxjMINUSxiDivN';
ystring{ind+11} = 'expxjMINUSxiDivN';
ystring{ind+12} = 'sigmoidxjMINUSxiDivN';
ystring{ind+13} = 'tanhxjMINUSxiDivN';
ystring{ind+14} = 'xjDivN';
ind = ind+15;
end

if (dim == 2)
for i = 1:n
    tmp = zeros(T,1);
    tmp1 = zeros(T,1);
    tmp2 = zeros(T,1);
    tmp3 = zeros(T,1);
    tmp4 = zeros(T,1);
    for j = 1:n
        tmp = tmp + (yin(:,2*j)-yin(:,2*i)).*A(i,j); 
        tmp1 = tmp1 + sin(yin(:,2*j)-yin(:,2*i)).*A(i,j);
        tmp2 = tmp2 + exp(yin(:,2*j)-yin(:,2*i)).*A(i,j); 
        tmp3 = tmp3 + (1./(1+exp(-(yin(:,2*j)-yin(:,2*i))))).*A(i,j);
        tmp4 = tmp4 + (exp(yin(:,2*j)-yin(:,2*i))-exp(-(yin(:,2*j)-yin(:,2*i))))./(exp(yin(:,2*j)-yin(:,2*i))+exp(-(yin(:,2*j)-yin(:,2*i)))).*A(i,j);
    end
    yout((i-1)*T+1:i*T,ind) = tmp;
    yout((i-1)*T+1:i*T,ind+1) = tmp1;
    yout((i-1)*T+1:i*T,ind+2) = tmp2;
    yout((i-1)*T+1:i*T,ind+3) = tmp3;
    yout((i-1)*T+1:i*T,ind+4) = tmp4;
end
ystring{ind} = 'yjMINUSyi';
ystring{ind+1} = 'sinyjMINUSyi';
ystring{ind+2} = 'expyjMINUSyi';
ystring{ind+3} = 'sigmoidyjMINUSyi';
ystring{ind+4} = 'tanhyjMINUSyi';
ind = ind+5;
end

end

