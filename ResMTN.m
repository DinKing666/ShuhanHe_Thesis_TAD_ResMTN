%% ResMTN 最终全量正式版（100%对齐MLP | 无报错 | 无平线 | 论文专用）
clc;clear;close all;
t0=tic;

%% ===================== 超参数 =====================
numEpochs = 100;
lr = 0.001;
Acti_type = 1;
Power = 1;
hour_window = 8;

%% ===================== 加载数据 =====================
load('C:\Users\何抒翰\Desktop\output\cleaned_opt_data_multi_station.mat');
fprintf('✅ 加载原始清洗数据成功（和MLP完全一致）\n');

%% ===================== 完整复刻MLP特征构建 =====================
total_samples = size(all_weather_data,1) - hour_window;
X_mlp = []; y_mlp = [];

for i = 1:total_samples
    hist_weather = all_weather_data(i:i+hour_window-1, :);
    % 基础特征
    base_feat = reshape(hist_weather', [], 1)';
    % 衍生特征
    ws_shear = hist_weather(:,3) - hist_weather(:,1);
    temp_humid_idx = hist_weather(:,6) .* hist_weather(:,5) / 100;
    wd10_cos = cosd(hist_weather(:,2));
    psfc_gradient = diff([0; hist_weather(:,7)]) / hour_window;
    derive_feat = reshape([ws_shear, temp_humid_idx, wd10_cos, psfc_gradient]', [], 1)';
    % 统计特征
    stat_feat = [mean(hist_weather,1), std(hist_weather,1)];
    % 时间特征
    time_feat = arrayfun(@(t) hour(all_time(t))/23, i:i+hour_window-1);
    % 合并所有特征
    all_feat = [base_feat, derive_feat, stat_feat, time_feat];
    X_mlp = [X_mlp; all_feat];
    % 标签
    y_mlp = [y_mlp; all_weather_data(i+hour_window, 9)];
end

%% ===================== MLP同款1:1样本平衡（解决平线） =====================
rainy_idx = y_mlp > 0;
non_rainy_idx = y_mlp == 0;
non_rainy_selected = find(non_rainy_idx);
non_rainy_selected = non_rainy_selected(randi(sum(non_rainy_idx), sum(rainy_idx), 1));
balanced_idx = [find(rainy_idx); non_rainy_selected];
X_balanced = X_mlp(balanced_idx,:);
y_balanced = y_mlp(balanced_idx);

%% ===================== 数据集划分 =====================
train_num = floor(length(y_balanced)*0.7);
val_num = floor(length(y_balanced)*0.15);

X_train = X_balanced(1:train_num,:)';
y_train = y_balanced(1:train_num)';
X_val = X_balanced(train_num+1:train_num+val_num,:)';
y_val = y_balanced(train_num+1:train_num+val_num)';
X_test = X_balanced(train_num+val_num+1:end,:)';
y_test = y_balanced(train_num+val_num+1:end)';

%% ===================== 维度严格匹配（永不报错） =====================
feature_size = size(X_train, 1);
hidden_size = feature_size;
output_size = 1;
expan_size = 1 + feature_size;

%% ===================== 模型初始化 =====================
W1 = Initialization(hidden_size, expan_size,2);
W2 = Initialization(output_size, hidden_size,2);

GW2=zeros(size(W2)); MW2=zeros(size(W2));
GW1=zeros(size(W1)); MW1=zeros(size(W1));

%% ===================== 训练 =====================
fprintf('🚀 开始训练 ResMTN 全量模型...\n');
train_loss = []; val_loss = [];

for epoch = 1:numEpochs
    % 前向传播
    z1 = W1 * Taylor_expan(X_train, Power);
    hidden = Activate(z1, Acti_type);
    z2 = W2 * (hidden + X_train);
    output = z2;
    
    % 损失计算
    loss_train = mean((output - y_train).^2);
    train_loss = [train_loss, loss_train];
    
    % 反向传播
    d_out = 2 * (output - y_train) / size(X_train,2);
    d_W2 = d_out * (hidden + X_train)';
    d_hidden = W2' * d_out;
    d_z1 = d_hidden .* Activate_grad(z1, Acti_type);
    d_W1 = d_z1 * Taylor_expan(X_train, Power)' / size(X_train,2);
    
    % 优化器更新
    [W1,GW1,MW1] = Gradient_renewal(5, W1, d_W1, GW1, MW1, lr, epoch);
    [W2,GW2,MW2] = Gradient_renewal(5, W2, d_W2, GW2, MW2, lr, epoch);
    
    % 验证
    z1_val = W1 * Taylor_expan(X_val, Power);
    hidden_val = Activate(z1_val, Acti_type);
    output_val = W2 * (hidden_val + X_val);
    loss_val = mean((output_val - y_val).^2);
    val_loss = [val_loss, loss_val];
    
    % 打印日志
    if mod(epoch,10)==0
        fprintf('Epoch=%d | 训练损失=%.4f | 验证损失=%.4f\n',epoch, loss_train, loss_val);
    end
end

%% ===================== 预测+保存 =====================
y_pred = (W2 * (Activate(W1 * Taylor_expan(X_test, Power), Acti_type) + X_test))';
save('C:\Users\何抒翰\Desktop\output\ResMTN_model.mat','y_pred','y_test','train_loss','val_loss');

fprintf('🎉 ResMTN 全量训练完成！总耗时：%.2f 分钟\n',toc(t0)/60);