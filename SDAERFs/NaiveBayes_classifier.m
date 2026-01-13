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



%% Train a naive Bayes classifier.
%% fold 1 ********************************************
Nb1=fitcnb(f1_train_feature, f1_train_label, 'DistributionNames', 'mvmn', 'prior','uniform');
[predict_label1,score1]=Nb1.predict(f1_test_feature);
[ACC1,SN1,SP1,PE1,MCC1] = roc(predict_label1,f1_test_label);  
F1_score1 = 2*(SN1*PE1)./(SN1+PE1);
%% fold 2 ********************************************
Nb2=fitcnb(f2_train_feature, f2_train_label, 'DistributionNames', 'mvmn', 'prior','uniform');
[predict_label2,score2]=Nb2.predict(f2_test_feature);
[ACC2,SN2,SP2,PE2,MCC2] = roc(predict_label2,f2_test_label);
F1_score2 = 2*(SN2*PE2)./(SN2+PE2);
%% fold 3 ********************************************
Nb3=fitcnb(f3_train_feature, f3_train_label, 'DistributionNames', 'mvmn', 'prior','uniform');
[predict_label3,score3]=Nb3.predict(f3_test_feature);
[ACC3,SN3,SP3,PE3,MCC3] = roc(predict_label3,f3_test_label);
F1_score3 = 2*(SN3*PE3)./(SN3+PE3);
%% fold 4 ********************************************
Nb4=fitcnb(f4_train_feature, f4_train_label, 'DistributionNames', 'mvmn', 'prior','uniform');
[predict_label4,score4]=Nb4.predict(f4_test_feature);
[ACC4,SN4,SP4,PE4,MCC4] = roc(predict_label4,f4_test_label);
F1_score4 = 2*(SN4*PE4)./(SN4+PE4);
%% fold 5 ********************************************
Nb5=fitcnb(f5_train_feature, f5_train_label, 'DistributionNames', 'mvmn', 'prior','uniform');
[predict_label5,score5]=Nb5.predict(f5_test_feature);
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