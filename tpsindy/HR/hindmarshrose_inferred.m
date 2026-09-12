function dydt = hindmarshrose_inferred(x,A,n,a,b,c,d,e,f,g,h,k,l,m,o,p)
% the raw data of the inferred equation are given by
% results/InferredHREqu_of_1-dimension,
% results/InferredHREqu_of_2-dimension, and results/InferredHREqu_of_2-dimension. The following equation can be
% updated according to that raw result
dydt = zeros(3*n,1);

for i=1:n
    tmp = 0;
    for j=1:n
        if A(i,j)>=0
        tmp = tmp +(f+g*x(3*i-2))*A(i,j)*(1/(1+exp(k*(x(3*j-2)-1))));
        else
            tmp = tmp +(f+g*x(3*i-2))*abs(A(i,j))*(1/(1+exp(k*(x(3*j-2)-1))));
        end
    end
    dydt(3*i-2)=d*x(3*i-1)+b*x(3*i-2)^3+c*x(3*i-2)^2+e*x(3*i)+a+tmp;
    dydt(3*i-1)=h+k*x(3*i-2)^2+l*x(3*i-1);
    dydt(3*i)=m+o*x(3*i-2)+p*x(3*i);
end
end

