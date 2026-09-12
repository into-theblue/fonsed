% Copyright 2015, All Rights Reserved
% Code by Steven L. Brunton
% For Paper, "Discovering Governing Equations from Data: 
%        Sparse Identification of Nonlinear Dynamical Systems"
% by S. L. Brunton, J. L. Proctor, and J. N. Kutz

function Xi = sparsifyDynamics(Theta,dXdt,lambda,n)
Xi = Theta\dXdt;
for k=1:50
    smallinds = (abs(Xi)<lambda);  
    Xi(smallinds)=0;                
    for ind = 1:n                
        biginds = ~smallinds(:,ind);
        % Regress dynamics onto remaining terms to find sparse Xi
        Xi(biginds,ind) = Theta(:,biginds)\dXdt(:,ind) 
    end
end