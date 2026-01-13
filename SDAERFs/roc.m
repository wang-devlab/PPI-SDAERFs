%% 原来TstY标签中的少数正的类1必须变为0

function [ACC,SN,SP,PE,MCC,F1_score] = roc( predict_label,test_data_label )
%ROC Summary of this function goes here
%   Detailed explanation goes here
l=length(predict_label);
TruePositive = 0;
TrueNegative = 0;
FalsePositive = 0;
FalseNegative = 0;
for k=1:l
    if test_data_label(k)==1 & predict_label(k)==1  %真阳性
        TruePositive = TruePositive +1;
    end
    if test_data_label(k)==2 & predict_label(k)==2 %真阴性

        TrueNegative = TrueNegative +1;
    end 
    if test_data_label(k)==2 & predict_label(k)==1  %假阳性
        FalsePositive = FalsePositive +1;
    end

    if test_data_label(k)==1 & predict_label(k)==2  %假阴性
        FalseNegative = FalseNegative +1;
    end
end
TruePositive
TrueNegative
FalsePositive
FalseNegative
ACC = (TruePositive+TrueNegative)./(TruePositive+TrueNegative+FalsePositive+FalseNegative);
SN = TruePositive./(TruePositive+FalseNegative);
SP = TrueNegative./(FalsePositive+TrueNegative);%SP
PE=TruePositive./(TruePositive+FalsePositive);
MCC= (TruePositive*TrueNegative-FalsePositive*FalseNegative)./sqrt(  (TruePositive+FalseNegative)...
    *(TrueNegative+FalsePositive)*(TruePositive+FalsePositive)*(TrueNegative+FalseNegative));
F1_score = 2*(SN*PE)./(SN+PE);
end

