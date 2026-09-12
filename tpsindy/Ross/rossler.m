function dydt = rossler(t,x,A,n,omega,epsilon)
%the true equation for coupled Rossler network dynamics
dydt = zeros(3*n,1);
%epsilon = 2;
a = 0.2;%0.2
b = 0.2;
c = 5.7;
for i=1:n
    tmp = 0;
    for j=1:n
       tmp = tmp + A(i,j)*(x(3*j-2)-x(3*i-2));
    end
    dydt(3*i-2)=-omega(i)*x(3*i-1)-x(3*i)+epsilon*tmp;
    dydt(3*i-1)=omega(i)*x(3*i-2)+a*x(3*i-1);
    dydt(3*i)=b + x(3*i)*(x(3*i-2)-c); 
end
end


