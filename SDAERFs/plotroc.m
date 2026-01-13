% % % [X1,Y1,THRE,AUC1,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f1_test_label,y_pred_probs(:,1),'1');
% % %% 获取5折的训练和测试特征和标签
% %% fold 1
% f1_train_feature(:,:) = All_train_features(1,:,:);
% f1_train_label = All_train_labels(1,:)';
% f1_test_feature(:,:) = All_test_features(1,:,:);
% f1_test_label = All_test_labels(1,:)';
% %% fold 2
% f2_train_feature(:,:) = All_train_features(2,:,:);
% f2_train_label = All_train_labels(2,:)';
% f2_test_feature(:,:) = All_test_features(2,:,:);
% f2_test_label = All_test_labels(2,:)';
% %% fold 3
% f3_train_feature(:,:) = All_train_features(3,:,:);
% f3_train_label = All_train_labels(3,:)';
% f3_test_feature(:,:) = All_test_features(3,:,:);
% f3_test_label = All_test_labels(3,:)';
% %% fold 4
% f4_train_feature(:,:) = All_train_features(4,:,:);
% f4_train_label = All_train_labels(4,:)';
% f4_test_feature(:,:) = All_test_features(4,:,:);
% f4_test_label = All_test_labels(4,:)';
% %% fold 5
% f5_train_feature(:,:) = All_train_features(5,:,:);
% f5_train_label = All_train_labels(5,:)';
% f5_test_feature(:,:) = All_test_features(5,:,:);
% f5_test_label = All_test_labels(5,:)';

% clc,clear
% load All_train_features.mat;
% load All_train_labels.mat;
% load All_test_features.mat;
% load All_test_labels.mat;
% load AllResults.mat;

% %% 1 我的评价指标
% [ACC1,SN1,SP1,PE1,MCC1] = roc(AllResults.pred_labels(1,:),All_test_labels(1,:)); %  
% [ACC2,SN2,SP2,PE2,MCC2] = roc(AllResults.pred_labels(2,:),All_test_labels(2,:)); %  
% [ACC3,SN3,SP3,PE3,MCC3] = roc(AllResults.pred_labels(3,:),All_test_labels(3,:)); 
% [ACC4,SN4,SP4,PE4,MCC4] = roc(AllResults.pred_labels(4,:),All_test_labels(4,:)); 
% [ACC5,SN5,SP5,PE5,MCC5] = roc(AllResults.pred_labels(5,:),All_test_labels(5,:)); 
%% 2 plot ROC 我的
% [X1,Y1,THRE,AUC1,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(All_test_labels(1,:),AllResults.probas(1,:),'1');
% [X2,Y2,THRE,AUC2,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(All_test_labels(2,:),AllResults.probas(2,:),'1');
% [X3,Y3,THRE,AUC3,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(All_test_labels(3,:),AllResults.probas(3,:),'1');
% [X4,Y4,THRE,AUC4,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(All_test_labels(4,:),AllResults.probas(4,:),'1');
% [X5,Y5,THRE,AUC5,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(All_test_labels(5,:),AllResults.probas(5,:),'1');
%% plot ROC 先前的-RFs
% [X1,Y1,THRE,AUC1,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f1_test_label(:,1),probs1(:,1),'1');
% [X2,Y2,THRE,AUC2,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f2_test_label(:,1),probs2(:,1),'1');
% [X3,Y3,THRE,AUC3,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f3_test_label(:,1),probs3(:,1),'1');
% [X4,Y4,THRE,AUC4,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f4_test_label(:,1),probs4(:,1),'1');
% [X5,Y5,THRE,AUC5,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f5_test_label(:,1),probs5(:,1),'1');

[X1,Y1,THRE,AUC1,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f1_test_label(:,1),score1(:,1),'1');
[X2,Y2,THRE,AUC2,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f2_test_label(:,1),score2(:,1),'1');
[X3,Y3,THRE,AUC3,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f3_test_label(:,1),score3(:,1),'1');
[X4,Y4,THRE,AUC4,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f4_test_label(:,1),score4(:,1),'1');
[X5,Y5,THRE,AUC5,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f5_test_label(:,1),score5(:,1),'1');

% %% SVM
% [X1,Y1,THRE,AUC1,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f1_test_label,dec_values1(:,1),'1');
% [X2,Y2,THRE,AUC2,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f2_test_label,dec_values2(:,1),'1');
% [X3,Y3,THRE,AUC3,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f3_test_label,dec_values3(:,1),'1');
% [X4,Y4,THRE,AUC4,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f4_test_label,dec_values4(:,1),'1');
% [X5,Y5,THRE,AUC5,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(f5_test_label,dec_values5(:,1),'1');

% 计算平均ROC曲线(ly的平均曲线)
% 合并所有折的测试标签和预测概率
all_test_labels = [f1_test_label(:,1); f2_test_label(:,1); f3_test_label(:,1); f4_test_label(:,1); f5_test_label(:,1)];
% all_pred_probs = [probs1; probs2; probs3; probs4; probs5];
all_pred_probs = [score1; score2; score3; score4; score5];
[X_mean,Y_mean,THRE_mean,AUC_mean,OPTROCPT,SUBY,SUBYNAMES] = perfcurve(all_test_labels, all_pred_probs(:,1),'1');

hold on
    plot(X1,Y1,'b','LineWidth',1.5);

    plot(X2,Y2,'c','LineWidth',1.5);
    plot(X3,Y3,'m','LineWidth',1.5);    
    plot(X4,Y4,'y','LineWidth',1.5);    
    plot(X5,Y5,'g','LineWidth',1.5);
    
% 绘制平均ROC曲线
plot(X_mean,Y_mean,'r--','LineWidth',2.24,'DisplayName','Mean ROC');
    
    grid on;
    xlabel('1-Specificity');
    ylabel('Sensitivity');
    title('ROC Curves with 5-Fold Cross-Validation');
    box on;
   
 % 添加图例
 ll=legend('1st fold','2nd fold','3rd fold','4th fold','5th fold','Mean ROC');
 meanAUC=mean([AUC1,AUC2,AUC3,AUC4,AUC5]);
   
grid off;

 text(0.23,0.05,num2str(meanAUC,'Average AUC = %.4f'),'Fontsize',18)
 
set(get(gca,'XLabel'),'FontSize',18);
set(get(gca,'YLabel'),'FontSize',18);
set(gca,'FontSize',10);
set(ll,'FontSize',10);

% 显示平均AUC值
meanAUC = mean([AUC1, AUC2, AUC3, AUC4, AUC5]);
text(0.23,0.05,sprintf('Average AUC = %.4f',meanAUC),'Fontsize',18);

%%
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


% %AUC
A_meanAUC=mean([AUC1,AUC2,AUC3,AUC4,AUC5]);
A_stdAUC=std([AUC1,AUC2,AUC3,AUC4,AUC5]);
%%SP
A_meanSP=mean([SP1,SP2,SP3,SP4,SP5]);
A_stdSP=std([SP1,SP2,SP3,SP4,SP5]);
%% F1 score
% F1_score =2 * (PE*SN)/(PE+SN);
A_meanF1_probs=mean([F1_score1,F1_score2,F1_score3,F1_score4,F1_score5]);
A_stdF1_probs=std([F1_score1,F1_score2,F1_score3,F1_score4,F1_score5]);
