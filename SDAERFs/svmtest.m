%% 训练SVM分类器
% % c：由 'BoxConstraint' 决定，默认值是 1
% % g：由 'KernelScale' 决定，默认值是 1
% model1 = fitcsvm(f1_train_feature, f1_train_label, 'Standardize',true,'KernelFunction','RBF',...
%     'BoxConstraint', 1, 'KernelScale', 25);
% [predict_label1, dec_values1] = predict(model1, f1_test_feature);
% [ACC1,SN1,SP1,PE1,MCC1] = roc(predict_label1,f1_test_label);

% clc,clear
% load All_train_features.mat
% load All_train_labels.mat
% load All_test_features.mat
% load All_test_labels.mat
%% fold 1
f1_train_feature = All_train_features(1);
f1_train_feature = cell2mat(f1_train_feature);
f1_train_feature = double(f1_train_feature);
f1_train_label = All_train_labels(1);
f1_train_label = cell2mat(f1_train_label)';

f1_test_feature = All_test_features(1);
f1_test_feature = cell2mat(f1_test_feature);
f1_test_feature = double(f1_test_feature);
f1_test_label = All_test_labels(1);
f1_test_label = cell2mat(f1_test_label)';

%% fold 2
f2_train_feature = All_train_features(2);
f2_train_feature = cell2mat(f2_train_feature);
f2_train_feature = double(f2_train_feature);
f2_train_label = All_train_labels(2);
f2_train_label = cell2mat(f2_train_label)';

f2_test_feature = All_test_features(2);
f2_test_feature = cell2mat(f2_test_feature);
f2_test_feature = double(f2_test_feature);
f2_test_label = All_test_labels(2);
f2_test_label = cell2mat(f2_test_label)';

%% fold 3
f3_train_feature = All_train_features(3);
f3_train_feature = cell2mat(f3_train_feature);
f3_train_feature = double(f3_train_feature);
f3_train_label = All_train_labels(3);
f3_train_label = cell2mat(f3_train_label)';

f3_test_feature = All_test_features(3);
f3_test_feature = cell2mat(f3_test_feature);
f3_test_feature = double(f3_test_feature);
f3_test_label = All_test_labels(3);
f3_test_label = cell2mat(f3_test_label)';

%% fold 4
f4_train_feature = All_train_features(4);
f4_train_feature = cell2mat(f4_train_feature);
f4_train_feature = double(f4_train_feature);
f4_train_label = All_train_labels(4);
f4_train_label = cell2mat(f4_train_label)';

f4_test_feature = All_test_features(4);
f4_test_feature = cell2mat(f4_test_feature);
f4_test_feature = double(f4_test_feature);
f4_test_label = All_test_labels(4);
f4_test_label = cell2mat(f4_test_label)';

%% fold 5
f5_train_feature = All_train_features(5);
f5_train_feature = cell2mat(f5_train_feature);
f5_train_feature = double(f5_train_feature);
f5_train_label = All_train_labels(5);
f5_train_label = cell2mat(f5_train_label)';

f5_test_feature = All_test_features(5);
f5_test_feature = cell2mat(f5_test_feature);
f5_test_feature = double(f5_test_feature);
f5_test_label = All_test_labels(5);
f5_test_label = cell2mat(f5_test_label)';

%% 参数：'KernelFunction'：包括 'linear'，'rbf'（径向基函数），'polynomial'，'sigmoid' 等
% BoxConstraint:这是一个正则化参数，控制对误分类的惩罚。较小的值可能导致欠拟合，较大的值可能导致过拟合。通常从 0.1 到 10 之间进行尝试。

% SVMModel1 = fitcsvm(f1_train_feature, f1_train_label, ...
%     'KernelFunction', 'rbf', ...
%     'BoxConstraint', 1, ...  % 尝试不同的值
%     'KernelScale', 'auto', ... % 或者手动设置，如 0.5
%     'Standardize', true); % 标准化特征

%% fold-1  'KernelScale'： 'auto'（最好） 或者 1/sqrt(2)
SVMModel1=fitcsvm(f1_train_feature, f1_train_label, 'KernelFunction', 'rbf', 'BoxConstraint', 0.01, 'KernelScale', 95);
[predict_label1, score1]=predict(SVMModel1, f1_test_feature);
[ACC1,SN1,SP1,PE1,MCC1] = roc(predict_label1,f1_test_label);
F1_score1 = 2*(SN1*PE1)./(SN1+PE1);
%% fold-2
SVMModel2=fitcsvm(f2_train_feature, f2_train_label, 'KernelFunction', 'rbf', 'BoxConstraint', 0.01, 'KernelScale', 95);
[predict_label2, score2]=predict(SVMModel2, f2_test_feature);
[ACC2,SN2,SP2,PE2,MCC2] = roc(predict_label2,f2_test_label);
F1_score2 = 2*(SN2*PE2)./(SN2+PE2);
%% fold-3
SVMModel3=fitcsvm(f3_train_feature, f3_train_label, 'KernelFunction', 'rbf', 'BoxConstraint', 0.01, 'KernelScale', 95);
[predict_label3, score3]=predict(SVMModel3, f3_test_feature);
[ACC3,SN3,SP3,PE3,MCC3] = roc(predict_label3,f3_test_label);
F1_score3 = 2*(SN3*PE3)./(SN3+PE3);
%% fold-4
SVMModel4=fitcsvm(f4_train_feature, f4_train_label, 'KernelFunction', 'rbf', 'BoxConstraint', 0.01, 'KernelScale', 95);
[predict_label4, score4]=predict(SVMModel4, f4_test_feature);
[ACC4,SN4,SP4,PE4,MCC4] = roc(predict_label4,f4_test_label);
F1_score4 = 2*(SN4*PE4)./(SN4+PE4);
%% fold-5
SVMModel5=fitcsvm(f5_train_feature, f5_train_label, 'KernelFunction', 'rbf', 'BoxConstraint', 0.01, 'KernelScale', 95);
[predict_label5, score5]=predict(SVMModel5, f5_test_feature);
[ACC5,SN5,SP5,PE5,MCC5] = roc(predict_label5,f5_test_label);
F1_score5 = 2*(SN5*PE5)./(SN5+PE5);
%% ACC
A_meanACC=mean([ACC1,ACC2,ACC3,ACC4,ACC5]);
A_stdACC=std([ACC1,ACC2,ACC3,ACC4,ACC5]);
%%PE
A_meanPE=mean([PE1,PE2,PE3,PE4,PE5]);
A_stdPE=std([PE1,PE2,PE3,PE4,PE5]);
%%SN
A_meanSN=mean([SN1,SN2,SN3,SN4,SN5]);
A_stdSN=std([SN1,SN2,SN3,SN4,SN5]);
%%MCC
A_meanMCC=mean([MCC1,MCC2,MCC3,MCC4,MCC5]);
A_stdMCC=std([MCC1,MCC2,MCC3,MCC4,MCC5]);