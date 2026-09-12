function [output] = matrix_revolution(matrix,dt,epoch)
%the true equation for social balance network dynamics
for ii = 1:epoch
    dmatrix = matrix*matrix;
    matrix = matrix+dmatrix*dt;
end
output = matrix;
end

