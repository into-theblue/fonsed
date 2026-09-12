function dydt = kuramotofun_inferred(t,x,A,N,a,b)
% the raw data of the inferred equation are given by
% results/Inferred_KuraEqu_of_1-dimension.
% The following equation can be updated according to that raw result

dydt = zeros(N,1);
for i = 1:N
    tmp = 0;
    for j = 1:N
        tmp = tmp+A(i,j)*sin(x(j)-x(i));
    end
    dydt(i) = a + b*tmp;
end
end

