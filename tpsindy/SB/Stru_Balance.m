function dXdt = Stru_Balance(t,At,n)
% the raw data of the inferred equation are given by
% results/InferredStruBalEqu_of_1-dimension. The following equation can be
% updated according to that raw result
dXdt = zeros(n,n);
for i = 1:n
    tmp = 0;
    for j = 1:n
        for k = 1:n
            dXdt(i,j) = tmp + At(i,k)*At(k,j);
        end
    end
end
end

