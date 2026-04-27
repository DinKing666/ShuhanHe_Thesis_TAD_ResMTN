function output = Taylor_expan(x, power)
% 适配气象特征维度的泰勒多项式展开（ResMTN核心）
    [row, col] = size(x);
    output = ones(1, col); % 常数项
    
    % 仅保留2阶展开（适配130维特征，避免维度爆炸）
    power = min(power, 2); 
    
    for i = 1:power
        indice = generate_combinations(row, i);
        output = [output; calculate_product(indice, x)];
    end
    
    % 嵌套函数：生成组合索引
    function combinations = generate_combinations(n, m)
        combinations = zeros(m, nchoosek(n+m-1, m));
        counter = 1;
        generate_combinations_helper(zeros(1, m), 1, 1);
        
        function generate_combinations_helper(current_vector, start, depth)
            if depth > m
                combinations(:, counter) = current_vector;
                counter = counter + 1;
                return;
            end
            
            for i = start:n
                current_vector(depth) = i;
                generate_combinations_helper(current_vector, i, depth + 1);
            end
        end
    end
    
    % 嵌套函数：计算特征乘积
    function X = calculate_product(combinations, x)
        [m, numComb] = size(combinations);
        numCols = size(x, 2);
        x_expanded = reshape(x(combinations, :), [m, numComb, numCols]);
        X = squeeze(prod(x_expanded, 1));
    end
end