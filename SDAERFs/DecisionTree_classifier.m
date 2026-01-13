%% fold 1 ********************************************
% clc,clear
% load testdata;
%% RF-CCF N=50
% [ACC1,SN1,PE1,MCC1] = roc(YpredRF,f1_test_label); %  RF=89.29 
% [ACC2,SN2,PE2,MCC2] = roc(YpredCCF,f1_test_label); %  CCF=93.57
%% RF-CCF N=100
% [ACC1,SN1,PE1,MCC1] = roc(YpredRF,f1_test_label); %  RF=91.43 
% [ACC2,SN2,PE2,MCC2] = roc(YpredCCF,f1_test_label); %  CCF=95.00
%% sigmoid
% [ACC1,SN1,SP1,PE1,MCC1] = roc(y_pred,f1_test_label); %  CCF=95.00
% [ACC1,SN1,SP1,PE1,MCC1] = roc(pred_labels(1,:),All_test_labels(1,:)); %  CCF=93.45

clc,clear
load All_train_features.mat
load All_train_labels.mat
load All_test_features.mat
load All_test_labels.mat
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


% %% fold 1 ********************************************
% % 创建决策树分类器
% ctree = ClassificationTree.fit(f1_train_feature,f1_train_label); 
% % 查看决策树视图
% view(ctree)
% view(ctree,'mode','graph');
% tr_acc = 1-resubLoss(ctree)         %查看决策树在训练集的错误率： 0.9780
% 
% % 用for循环找最优参数，并可视化观察
% leafs = logspace(1,2,10);
% N = numel(leafs);
% err = zeros(N,1);
% for n = 1:N
%     t = ClassificationTree.fit(f1_train_feature,f1_train_label,'crossval','on','minleaf',leafs(n));
%     err(n) = kfoldLoss(t);
% end
% plot(leafs,err);
% xlabel('叶子节点含有的最小样本数');
% ylabel('交叉验证误差');
% title('叶子节点含有的最小样本数对决策树性能的影响')

%% ACC=86,不用fitctree，用ClassificationTree.fit函数把
% ctree = fitctree(f1_train_feature,f1_train_label); % 生成决策树：分类树
% % view(ctree1,'Mode','graph') % % 查看决策树
% [predict_label1,score1] = predict(ctree,f1_test_feature); %变量X的所有列求平均值，生成新的测试样本数据，判断其分类C.检验决策树性
% [ACC1,SN1,SP1,PE1,MCC1] = roc(predict_label1,f1_test_label);
% F1_score1 = 2*(SN1*PE1)./(SN1+PE1);


%% fold 1 ********************************************
% 创建决策树分类器
%%  设置minleaf为10，产生优化决策树
ctree1 = ClassificationTree.fit(f1_train_feature,f1_train_label,'minleaf',3264);
% view(ctree1,'mode','graph');
% tr_acc1 =1-resubLoss(ctree1);   %在训练集的准确率0.9538
%计算ctree1在test集中的准确率：0.9211
[predict_label1,score1] =  predict(ctree1,f1_test_feature);
[ACC1,SN1,SP1,PE1,MCC1,F1_score1] = roc(predict_label1,f1_test_label);
%% fold 2 ********************************************
ctree2 = ClassificationTree.fit(f2_train_feature, f2_train_label,'minleaf',3264); % 生成决策树：分类树
[predict_label2,score2] = predict(ctree2, f2_test_feature);
[ACC2,SN2,SP2,PE2,MCC2,F1_score2] = roc(predict_label2,f2_test_label);
%% fold 3 ********************************************
ctree3 = ClassificationTree.fit(f3_train_feature, f3_train_label,'minleaf',3264);
[predict_label3,score3] = predict(ctree3, f3_test_feature);
[ACC3,SN3,SP3,PE3,MCC3,F1_score3] = roc(predict_label3,f3_test_label);
%% fold 4 ********************************************
ctree4 = ClassificationTree.fit(f4_train_feature, f4_train_label,'minleaf',3264);
[predict_label4,score4] = predict(ctree4, f4_test_feature);
[ACC4,SN4,SP4,PE4,MCC4,F1_score4] = roc(predict_label4,f4_test_label);
%% fold 5 ********************************************
ctree5 = ClassificationTree.fit(f5_train_feature, f5_train_label,'minleaf',3264);
[predict_label5,score5] = predict(ctree5, f5_test_feature);
[ACC5,SN5,SP5,PE5,MCC5,F1_score5] = roc(predict_label5,f5_test_label);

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