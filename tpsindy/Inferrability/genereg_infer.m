function dydt = genereg_infer(t,x,A,N)
% 
% infer_1 = mean(P(1,:));
% infer_2 = mean(P(2,:));
% infer_3 = mean(P(3,:));
% infer_4 = mean(P(4,:));


dydt = zeros(N,1);

for i = 1:N
    tmp = 0;
    tmp2 = 0;
    tmp3 = 0;
    for j = 1:N
        %tmp = tmp + A(i,j)*(exp(x(j))-exp(-(x(j))))./(exp(x(j))+exp(-(x(j))));
        %tmp2 = tmp2+A(i,j)*(1/(1+exp(-(x(j)-x(i)))));
        %tmp3 = tmp3+A(i,j)*x(j);
        
        tmp = tmp + A(i,j)*x(j)*x(i)/(x(j)*x(i)+1);
        tmp2 = tmp2+A(i,j)*x(j).^5/(x(j).^5+1);
        tmp3 = tmp3 + A(i,j)*sin(x(j));
        
    end
    
    %dydt(i) = -0.131*x(i)+0.0067*tmp3+0.445*tmp2-0.186*tmp;
    dydt(i) = -0.0185-0.11*sin(x(i))-0.09*x(i).^2+0.01*tmp+0.012*tmp2+0.017*tmp3;
end

end

