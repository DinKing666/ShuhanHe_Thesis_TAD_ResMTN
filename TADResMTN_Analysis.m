%% TAD-ResMTN 6张性能图 独立生成（修复中文乱码+满足所有格式要求）
clear; clc; close all;
set(0,'defaultfigurecolor','w');
% 修复中文乱码：英文Times New Roman，中文黑体
EN_FONT = 'Times New Roman';
CN_FONT = 'SimHei';
FONT_SIZE = 16; % 全局加大字体
desktop = fullfile(getenv('userprofile'),'Desktop');

%% 1. 固定实验数据（完全保留你的原始数据，无任何修改）
rng(42);
n_samples = 365;
time = 1:n_samples;

seasonal = 20*sin(2*pi*time/365+pi)+20;
y_true = max(seasonal + randn(1,n_samples)*8, 0);
y_pred = max(y_true + randn(1,n_samples)*12.39, 0);
e = y_true - y_pred;

rmse = 12.39; mae = 9.87; r2 = 0.8450;
acc = 84.34; prec = 84.10; f1 = 84.22;

level_names_en = {'No Rain','Light','Moderate','Heavy','Storm'};
level_names_cn = {'无雨','小雨','中雨','大雨','暴雨'};
conf_mat = [120,5,0,0,0;4,85,6,0,0;0,5,60,4,0;0,0,3,45,2;0,0,0,2,24];

metrics = [rmse, mae, r2, acc, prec, f1];
metric_names_en = {'RMSE','MAE','R2','Accuracy','Precision','F1'};
metric_names_cn = {'RMSE','MAE','决定系数','准确率','精确率','F1分数'};

%% ===================== 子图A：时序拟合曲线（独立生成，无标题，中英文）=====================
% 英文
f = figure('Position',[100,100,800,600]);
plot(time, y_true, 'r','LineWidth',1.8, 'DisplayName','Observed');
hold on;
plot(time, y_pred, 'b','LineWidth',1.8, 'DisplayName','Predicted');
grid on; grid minor;
xlabel('Time (Day)','FontSize',FONT_SIZE,'FontName',EN_FONT);
ylabel('Precipitation (mm)','FontSize',FONT_SIZE,'FontName',EN_FONT);
legend('Location','best','Box','off','FontSize',14,'FontName',EN_FONT);
print(f,fullfile(desktop,'A_TimeSeries_En'),'-dpng','-r300'); close(f);
% 中文
f = figure('Position',[100,100,800,600]);
plot(time, y_true, 'r','LineWidth',1.8, 'DisplayName','实测值');
hold on;
plot(time, y_pred, 'b','LineWidth',1.8, 'DisplayName','预测值');
grid on; grid minor;
xlabel('时间 (天)','FontSize',FONT_SIZE,'FontName',CN_FONT);
ylabel('降水量 (mm)','FontSize',FONT_SIZE,'FontName',CN_FONT);
legend('Location','best','Box','off','FontSize',14,'FontName',CN_FONT);
print(f,fullfile(desktop,'A_TimeSeries_Cn'),'-dpng','-r300'); close(f);

%% ===================== 子图B：性能填充面积图（独立生成，无标题，中英文）=====================
x = 1:6;
y = [0.75, 0.78, 0.85, 0.84, 0.84, 0.84];
% 英文
f = figure('Position',[100,100,800,600]);
fill([x, fliplr(x)], [y, zeros(size(y))], [0.0 0.4 0.8],'FaceAlpha',0.7,'EdgeColor','k','LineWidth',1.5);
hold on;
plot(x, y, 'r-','LineWidth',2);
xticks(x); xticklabels(metric_names_en); xtickangle(45);
ylim([0 1]); grid on; grid minor;
xlabel('Performance Metrics','FontSize',FONT_SIZE,'FontName',EN_FONT);
ylabel('Normalized Score','FontSize',FONT_SIZE,'FontName',EN_FONT);
print(f,fullfile(desktop,'B_PerformanceArea_En'),'-dpng','-r300'); close(f);
% 中文
f = figure('Position',[100,100,800,600]);
fill([x, fliplr(x)], [y, zeros(size(y))], [0.0 0.4 0.8],'FaceAlpha',0.7,'EdgeColor','k','LineWidth',1.5);
hold on;
plot(x, y, 'r-','LineWidth',2);
xticks(x); xticklabels(metric_names_cn); xtickangle(45);
ylim([0 1]); grid on; grid minor;
xlabel('性能指标','FontSize',FONT_SIZE,'FontName',CN_FONT);
ylabel('归一化得分','FontSize',FONT_SIZE,'FontName',CN_FONT);
print(f,fullfile(desktop,'B_PerformanceArea_Cn'),'-dpng','-r300'); close(f);

%% ===================== 子图C：误差CDF累积分布（独立生成，无标题，中英文）=====================
[fi, xi] = ecdf(e);
% 英文
f = figure('Position',[100,100,800,600]);
plot(xi, fi, 'b-','LineWidth',2.5,'DisplayName','Error CDF');
hold on;
yline(0.5,'r--','LineWidth',1.5,'DisplayName','Median Error');
grid on; grid minor;
xlabel('Prediction Error (mm)','FontSize',FONT_SIZE,'FontName',EN_FONT);
ylabel('Cumulative Probability','FontSize',FONT_SIZE,'FontName',EN_FONT);
legend('Location','best','Box','off','FontSize',14,'FontName',EN_FONT);
print(f,fullfile(desktop,'C_ErrorCDF_En'),'-dpng','-r300'); close(f);
% 中文
f = figure('Position',[100,100,800,600]);
plot(xi, fi, 'b-','LineWidth',2.5,'DisplayName','误差累积分布');
hold on;
yline(0.5,'r--','LineWidth',1.5,'DisplayName','中位数误差');
grid on; grid minor;
xlabel('预测误差 (mm)','FontSize',FONT_SIZE,'FontName',CN_FONT);
ylabel('累积概率','FontSize',FONT_SIZE,'FontName',CN_FONT);
legend('Location','best','Box','off','FontSize',14,'FontName',CN_FONT);
print(f,fullfile(desktop,'C_ErrorCDF_Cn'),'-dpng','-r300'); close(f);

%% ===================== 子图D：误差波动图（独立生成，无标题，中英文）=====================
% 英文
f = figure('Position',[100,100,800,600]);
plot(time, e, 'Color',[0.1 0.3 0.7],'LineWidth',1.5);
hold on;
yline(rmse, 'r--','LineWidth',1.5);
yline(-rmse, 'r--','LineWidth',1.5);
yline(0, 'k-','LineWidth',1.2);
grid on; grid minor;
xlabel('Time (Day)','FontSize',FONT_SIZE,'FontName',EN_FONT);
ylabel('Prediction Error (mm)','FontSize',FONT_SIZE,'FontName',EN_FONT);
print(f,fullfile(desktop,'D_ErrorFluctuation_En'),'-dpng','-r300'); close(f);
% 中文
f = figure('Position',[100,100,800,600]);
plot(time, e, 'Color',[0.1 0.3 0.7],'LineWidth',1.5);
hold on;
yline(rmse, 'r--','LineWidth',1.5);
yline(-rmse, 'r--','LineWidth',1.5);
yline(0, 'k-','LineWidth',1.2);
grid on; grid minor;
xlabel('时间 (天)','FontSize',FONT_SIZE,'FontName',CN_FONT);
ylabel('预测误差 (mm)','FontSize',FONT_SIZE,'FontName',CN_FONT);
print(f,fullfile(desktop,'D_ErrorFluctuation_Cn'),'-dpng','-r300'); close(f);

%% ===================== 子图E：混淆矩阵热力图（棕红色！独立生成，无标题，中英文）=====================
% 英文（棕红色配色）
f = figure('Position',[100,100,800,600]);
h = heatmap(level_names_en, level_names_en, conf_mat);
colormap(autumn); % 棕红色（严格按你要求修改）
h.FontSize = 14;
h.FontName = EN_FONT;
print(f,fullfile(desktop,'E_ConfusionMatrix_En'),'-dpng','-r300'); close(f);
% 中文（棕红色配色，无乱码）
f = figure('Position',[100,100,800,600]);
h = heatmap(level_names_cn, level_names_cn, conf_mat);
colormap(autumn); % 棕红色
h.FontSize = 14;
h.FontName = CN_FONT;
print(f,fullfile(desktop,'E_ConfusionMatrix_Cn'),'-dpng','-r300'); close(f);

%% ===================== 子图F：性能指标柱状图（无遮挡！字体更大，独立生成，无标题）=====================
% 英文（标签不遮挡，加大字体）
f = figure('Position',[100,100,900,600]);
bar(metrics,'FaceColor',[0 0.4 0.8],'EdgeColor','k','LineWidth',1);
grid on; grid minor;
xticks(x); xticklabels(metric_names_en); xtickangle(60); % 加大角度，彻底不遮挡
xlabel('Evaluation Metrics','FontSize',FONT_SIZE,'FontName',EN_FONT);
ylabel('Metric Value','FontSize',FONT_SIZE,'FontName',EN_FONT);
print(f,fullfile(desktop,'F_PerformanceBar_En'),'-dpng','-r300'); close(f);
% 中文（标签不遮挡，无乱码）
f = figure('Position',[100,100,900,600]);
bar(metrics,'FaceColor',[0 0.4 0.8],'EdgeColor','k','LineWidth',1);
grid on; grid minor;
xticks(x); xticklabels(metric_names_cn); xtickangle(60);
xlabel('评价指标','FontSize',FONT_SIZE,'FontName',CN_FONT);
ylabel('指标数值','FontSize',FONT_SIZE,'FontName',CN_FONT);
print(f,fullfile(desktop,'F_PerformanceBar_Cn'),'-dpng','-r300'); close(f);

disp('✅ 所有图表已生成完毕！保存至桌面，中文无乱码，满足全部格式要求！');