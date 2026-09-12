function dydt = fitznaglc_inferred(t,x,A,n,a,b,c,d,e,f,g)
% the raw data of the inferred equation are given by results/InferredFHNEqu_of_1-dimension
% and results/InferredFHNEqu_of_2-dimension. The following equation can be
% updated according to that raw result
dydt = zeros(2*n,1);

count = 0;
for i = 1:n
    tmp = 0;
    count = sum(A(i,:)~=0);
    for j = 1:n
        tmp = tmp + A(i,j)*(x(2*j-1)-x(2*i-1));
    end
    if count ~=0
        dydt(2*i-1) = a*x(2*i-1) + c*x(2*i-1)^3 +b*x(2*i) + (d/count)*tmp;
        dydt(2*i) = e + f*x(2*i-1) + g*x(2*i);
    else
        dydt(2*i-1) = a*x(2*i-1) + c*x(2*i-1)^3 + b*x(2*i);
        dydt(2*i) = e + f*x(2*i-1) + g*x(2*i);
    end
end

