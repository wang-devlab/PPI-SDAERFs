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



%% 01直接输入原始数据
trnX1 = f1_train_feature;
trnY1 = f1_train_label;
tstX1 = f1_test_feature;
tstY1 = f1_test_label;
trnX2 = f2_train_feature;
trnY2 = f2_train_label;
tstX2 = f2_test_feature;
tstY2 = f2_test_label;
trnX3 = f3_train_feature;
trnY3 = f3_train_label;
tstX3 = f3_test_feature;
tstY3 = f3_test_label;
trnX4 = f4_train_feature;
trnY4 = f4_train_label;
tstX4 = f4_test_feature;
tstY4 = f4_test_label;
trnX5 = f5_train_feature;
trnY5 = f5_train_label;
tstX5 = f5_test_feature;
tstY5 = f5_test_label;

%% 
fernPrm=struct('S',20,'M',50,'thrr',[0 1],'bayes',1); %probs两列值，比较，谁的概率大预测标签就打给谁，第1列是标签1，第2列是标签2

[ferns1,hsPr1]=fernsClfTrain(trnX1,trnY1,fernPrm);
[hs1,probs1] = fernsClfApply(tstX1,ferns1 );
[ACC1,SN1,SP1,PE1,MCC1,F1_score1] = roc(hs1,tstY1);
 %% 02直接输入原始数据
[ferns2,hsPr2]=fernsClfTrain(trnX2,trnY2,fernPrm);
[hs2,probs2] = fernsClfApply(tstX2,ferns2 );
[ACC2,SN2,SP2,PE2,MCC2,F1_score2] = roc(hs2,tstY2);
% %% 03直接输入原始数据
[ferns3,hsPr3]=fernsClfTrain(trnX3,trnY3,fernPrm);
[hs3,probs3] = fernsClfApply(tstX3,ferns3 );
[ACC3,SN3,SP3,PE3,MCC3,F1_score3] = roc(hs3,tstY3);
% %% 04直接输入原始数据
[ferns4,hsPr4]=fernsClfTrain(trnX4,trnY4,fernPrm);
[hs4,probs4] = fernsClfApply(tstX4,ferns4 );
[ACC4,SN4,SP4,PE4,MCC4,F1_score4] = roc(hs4,tstY4);
% %% 05直接输入原始数据
[ferns5,hsPr5]=fernsClfTrain(trnX5,trnY5,fernPrm);
[hs5,probs5] = fernsClfApply(tstX5,ferns5 );
[ACC5,SN5,SP5,PE5,MCC5,F1_score5] = roc(hs5,tstY5);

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