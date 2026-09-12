function [yout,ystring] = Library_M(Matrix_revolution,n,T)
ind = 1;
for i = 1:n
    for j = 1:n
        for k = 1:T
            tmp2 = Matrix_revolution{k};
            tmp2 = tmp2*tmp2;
            Xij(k,(i-1)*n+j) = tmp2(i,j);
        end
    end
end
for i = 1:n*n
   yout((i-1)*T+1:i*T,ind) = Xij(:,i);
end
ystring{ind} = 'X';
ind = ind+1;

for i = 1:n
    for j = 1:n
        for k = 1:T
            tmp2 = Matrix_revolution{k};
            Xij(k,(i-1)*n+j) = tmp2(i,j);
        end
    end
end
for i = 1:n*n
   yout((i-1)*T+1:i*T,ind) = Xij(:,i);
end
ystring{ind} = 'Xij';
ind = ind+1;

for i = 1:n
    for j = 1:n
        for k = 1:T
            tmp2 = Matrix_revolution{k};
            tmp2 = tmp2*tmp2;
            Xij(k,(i-1)*n+j) = tmp2(i,j).^2;
        end
    end
end
for i = 1:n*n
   yout((i-1)*T+1:i*T,ind) = Xij(:,i);
end
ystring{ind} = 'X3';
ind = ind+1;


for i = 1:n
    for j = 1:n
        for k = 1:T
            tmp2 = Matrix_revolution{k};
            Xij(k,(i-1)*n+j) = tmp2(i,j).^2;
        end
    end
end
for i = 1:n*n
   yout((i-1)*T+1:i*T,ind) = Xij(:,i);
end
ystring{ind} = 'Xij2';
ind = ind+1;

for i = 1:n
    for j = 1:n
        for k = 1:T
            tmp2 = Matrix_revolution{k};
            Xij(k,(i-1)*n+j) = tmp2(i,j).^3;
        end
    end
end
for i = 1:n*n
   yout((i-1)*T+1:i*T,ind) = Xij(:,i);
end
ystring{ind} = 'Xij3';
ind = ind+1;

for i = 1:n
    for j = 1:n
        for k = 1:T
            tmp2 = Matrix_revolution{k};
            %tmp2 = tmp2*tmp2*tmp2*tmp2;
            Xij(k,(i-1)*n+j) = tmp2(i,j).^4;
        end
    end
end
for i = 1:n*n
   yout((i-1)*T+1:i*T,ind) = Xij(:,i);
end
ystring{ind} = 'Xij4';
ind = ind+1;

for i = 1:n
    for j = 1:n
        for k = 1:T
            tmp2 = Matrix_revolution{k};
%             tmp2 = tmp2*tmp2;
%             tmp2 = tmp2*tmp2*tmp2;
            Xij(k,(i-1)*n+j) = tmp2(i,j).^5;
        end
    end
end
for i = 1:n*n
   yout((i-1)*T+1:i*T,ind) = Xij(:,i);
end
ystring{ind} = 'Xij5';
ind = ind+1;

for i = 1:n
    for j = 1:n
        for k = 1:T
            tmp2 = Matrix_revolution{k};
            Xij(k,(i-1)*n+j) = sin(tmp2(i,j));
        end
    end
end
for i = 1:n*n
   yout((i-1)*T+1:i*T,ind) = Xij(:,i);
end
ystring{ind} = 'sinXij';
ind = ind+1;

for i = 1:n
    for j = 1:n
        for k = 1:T
            tmp2 = Matrix_revolution{k};
            Xij(k,(i-1)*n+j) = cos(tmp2(i,j));
        end
    end
end
for i = 1:n*n
   yout((i-1)*T+1:i*T,ind) = Xij(:,i);
end
ystring{ind} = 'cosXij';
ind = ind+1;

for i = 1:n
    for j = 1:n
        for k = 1:T
            tmp2 = Matrix_revolution{k};
            tmp2 = tmp2*tmp2;
            Xij(k,(i-1)*n+j) = sin(tmp2(i,j));
        end
    end
end
for i = 1:n*n
   yout((i-1)*T+1:i*T,ind) = Xij(:,i);
end
ystring{ind} = 'sinX';
ind = ind+1;

for i = 1:n
    for j = 1:n
        for k = 1:T
            tmp2 = Matrix_revolution{k};
            Xij(k,(i-1)*n+j) = exp(tmp2(i,j));
        end
    end
end
for i = 1:n*n
   yout((i-1)*T+1:i*T,ind) = Xij(:,i);
end
ystring{ind} = 'expXij';
ind = ind+1;

% for i = 1:n
%     for j = 1:n
%         for k = 1:T
%             tmp2 = Matrix_revolution{k};
%             Xij(k,(i-1)*n+j) = 1/tmp2(i,j);
%         end
%     end
% end
% for i = 1:n*n
%    yout((i-1)*T+1:i*T,ind) = Xij(:,i);
% end
% ystring{ind} = 'dividedXij';
% ind = ind+1;



for i = 1:n
    for j = 1:n
        for k = 1:T
            tmp = Matrix_revolution{k};
            Xij(k,(i-1)*n+j) = (1/(1+exp(-tmp(i,j))));
        end
    end
end
for i = 1:n*n
   yout((i-1)*T+1:i*T,ind) = Xij(:,i);
end
ystring{ind} = 'sigmoidXij';
ind = ind+1;



for i = 1:n
    for j = 1:n
        for k = 1:T
            tmp = Matrix_revolution{k};
            Xij(k,(i-1)*n+j) = (exp(tmp(i,j))-exp(-tmp(i,j)))/(exp(tmp(i,j))+exp(-tmp(i,j)));
        end
    end
end
for i = 1:n*n
   yout((i-1)*T+1:i*T,ind) = Xij(:,i);
end
ystring{ind} = 'tanhXij';
%ind = ind+1;
end

