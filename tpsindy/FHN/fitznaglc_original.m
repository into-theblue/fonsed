function dydt = fitznaglc_original(t,x,A,n,k)
% the true equation for FHN network dynamics
dydt = zeros(2*n,1);
a = 0.28;
b = 0.5;
c = 0.04;
count = 0;
for i = 1:n
    tmp = 0;
    count = sum(A(i,:)~=0);
    for j = 1:n
        tmp = tmp + A(i,j)*(x(2*j-1)-x(2*i-1));
    end
    if count ~=0
        dydt(2*i-1) = x(2*i-1) - x(2*i-1)^3 - x(2*i) - (k/count)*tmp;
        dydt(2*i) = a + b*x(2*i-1) - c*x(2*i);
    else
        dydt(2*i-1) = x(2*i-1) - x(2*i-1)^3 - x(2*i);
        dydt(2*i) = a + b*x(2*i-1) - c*x(2*i);
    end
end


