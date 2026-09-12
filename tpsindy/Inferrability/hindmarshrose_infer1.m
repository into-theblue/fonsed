function dydt = hindmarshrose_infer1(t,x,A,n,P1,P2,P3)
dydt = zeros(3*n,1);

for i=1:n
    tmp = 0;
    tmp1 = 0;
    for j=1:n
        %tmp = tmp + P1(3)*A(i,j)*(exp(x(3*j-2)-x(3*i-2))-exp(-(x(3*j-2)-x(3*i-2))))./(exp(x(3*j-2)-x(3*i-2))+exp(-(x(3*j-2)-x(3*i-2))));
        tmp = tmp + P1(2)*A(i,j)*(1/(1+exp(-x(3*j-2))));
        tmp1 = tmp1 + P1(4)*A(i,j)*sin(x(3*j-2));
    end
    %dydt(3*i-2)=P1(6)*x(3*i-1)+P1(5)*x(3*i-2)^3+P1(4)*x(3*i-2)^2+P1(7)*x(3*i)+P1(2)*sin(x(3*i-2))+P1(1)+tmp;
    dydt(3*i-2)=P1(1)+tmp+P1(3)*sin(x(3*i-2))+tmp1+P1(5)*x(3*i-2)^2+P1(6)*x(3*i-2)^3+P1(7)*x(3*i-1)+P1(8)*x(3*i);
    dydt(3*i-1)=P2(1)+P2(2)*x(3*i-2)^2+P2(3)*x(3*i-1);
    dydt(3*i)=P3(1)+P3(2)*x(3*i-2)+P3(3)*x(3*i);
end
end



