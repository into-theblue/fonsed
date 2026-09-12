function dydt = rossler_inferred(t,x,A,n,omega,a,b,c,d,e,f,g,h)
% the raw data of the inferred equation are given by
% results/InferredRosslerEqu_of_1-dimension.csv,
% results/InferredRosslerEqu_of_2-dimension.csv, and results/InferredRosslerEqu_of_3-dimension.csv. 
% The following equation can be updated according to that raw result
dydt = zeros(3*n,1);

for i=1:n
    tmp = 0;
    for j=1:n
       tmp = tmp + A(i,j)*(x(3*j-2)-x(3*i-2));
    end
    dydt(3*i-2)=a*x(3*i-1)+b*x(3*i)+c*tmp;
    dydt(3*i-1)=d*x(3*i-2)+e*x(3*i-1);
    dydt(3*i)=f+g*x(3*i)+h*x(3*i)*x(3*i-2); 
end
end


