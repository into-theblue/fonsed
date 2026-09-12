function dydt = kuramotofun(t,x,A,N,omega,lambda)
% the true equation for kuramoto network dynamics
dydt = zeros(N,1);
for i = 1:N
    tmp = 0;
    for j = 1:N
        tmp = tmp+A(i,j)*sin(x(j)-x(i));
    end
    dydt(i) = omega(i) + lambda*tmp;
end
end
