function dydt = hindmarshrose_infer(t,x,A,n)
dydt = zeros(3*n,1);
%parameters
a=1;%1;
b=3;%3;
c=1;%1
d=5;%5
s=4;%4
r=0.004;%0.004
p0=-1.5;
Iext=3.24;%3.315;
Vsyn1=2;%2
Vsyn2=-1.5;%-1.5
k = -10; %-10
%[m,~]=find(omega_t(:,1)==t);
%omega = 10.*normrnd(0,sqrt(dt),1,3*n);
for i=1:n
    tmp = 0;
    for j=1:n
        if A(i,j)>=0
        tmp = tmp +(0.299-0.147*x(3*i-2))*A(i,j)*(1/(1+exp(k*(x(3*j-2)-1))));
        else
            tmp = tmp +(0.299-0.147*x(3*i-2))*abs(A(i,j))*(1/(1+exp(k*(x(3*j-2)-1))));
        end
    end
    dydt(3*i-2)=0.994*x(3*i-1)-0.992*x(3*i-2)^3+2.976*x(3*i-2)^2-0.992*x(3*i)+3.234+tmp;
    dydt(3*i-1)=1-4.99*x(3*i-2)^2-0.998*x(3*i-1);
    dydt(3*i)=r*(s*(x(3*i-2)-p0)-x(3*i));%r*s*x(3*i-2)+0.006-0.004*x(3*i);
end
% for i=1:n
%     tmp = 0;
%     for j=1:n
%         tmp = tmp + 0.81543*(exp(x(3*j-2)-x(3*i-2))-exp(-(x(3*j-2)-x(3*i-2))))./(exp(x(3*j-2)-x(3*i-2))+exp(-(x(3*j-2)-x(3*i-2))))*A(i,j);
%     end
%     dydt(3*i-2)=x(3*i-1)-a*x(3*i-2)^3+b*x(3*i-2)^2-x(3*i)+Iext+tmp;
%     dydt(3*i-1)=c-d*x(3*i-2)^2-x(3*i-1);
%     dydt(3*i)=r*(s*(x(3*i-2)-p0)-x(3*i)); 
% end
end


