function dydt = genereg(t,x,A,N)
a = 1/20;
b = -0.2;
% infer_1 = mean(P(1,:));
% infer_2 = mean(P(2,:));
dydt = zeros(N,1);
for i = 1:N
    tmp = 0;
    for j = 1:N
        tmp = tmp + a*A(i,j)*(x(j)^2/(x(j)^2+1));
    end
    dydt(i) = b*x(i) + tmp;
end

% inferred dynamics
% for i = 1:N
%     tmp = 0;
%     for j = 1:N
%         tmp = tmp + A(i,j)*(exp(x(j))-exp(-(x(j))))./(exp(x(j))+exp(-(x(j)))); 
%     end
%     dydt(i) = infer_1 + infer_2*tmp;
% end
end

