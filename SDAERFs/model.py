import numpy as np
# from keras import layers, models
import scipy.io as scio
from utils import prepare_data, preprocess_labels

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
# from catboost import CatBoostClassifier

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis



from SDAE import stacked_denoising_autoencoder_node_embedding

# from keras import regularizers
# from keras.callbacks import EarlyStopping

# from fernclassifiersmaster.fc.ferns import FernClassifier

# 填充矩阵
def Pssm_padded(Pssm, max_rows):
    padded_x_train = []
    for matrix in Pssm:
        # 确保是二维矩阵
        if matrix.ndim != 2:
            raise ValueError("每个输入矩阵必须是二维的。")

        if matrix.shape[0] < max_rows:
            # 用零填充到 max_rows
            padded_matrix = np.pad(matrix, ((0, max_rows - matrix.shape[0]), (0, 0)), mode='constant')
        else:
            # 截断到 max_rows
            padded_matrix = matrix[:max_rows, :]

        padded_x_train.append(padded_matrix)

    # 将填充后的矩阵转换为 NumPy 数组并展平
    padded_x_train = np.array([matrix.flatten() for matrix in padded_x_train]) # 5594x400 （对着）

    # # 如果它是一个列表，则需要先转换为 NumPy 数组
    # padded_x_train = np.array(padded_x_train)
    # # NewP_A_Pssm = padded_x_train.reshape(padded_x_train.shape[0], -1)  # 5594个，每一个是1x400的矩阵
    #
    # # 将每个20x20的矩阵摊平为1x400的矩阵
    # NewP_A_Pssm = [matrix.flatten() for matrix in padded_x_train]  # 每个矩阵摊平为1x400

    return padded_x_train

# 填充矩阵 矩阵转置x矩阵 20x20
def Pssm_transposed_padded(Pssm):
    padded_x_train = []
    for matrix in Pssm:
        # 计算矩阵的转置
        transposed_matrix = matrix.T
        # 矩阵的转置与其自身相乘
        result = np.matmul(transposed_matrix, matrix)


        padded_x_train.append(result)

    # 将填充后的矩阵转换为 NumPy 数组并展平
    padded_x_train = np.array([matrix.flatten() for matrix in padded_x_train]) # 5594x400 （对着）

    # # 如果它是一个列表，则需要先转换为 NumPy 数组
    # padded_x_train = np.array(padded_x_train)
    # # NewP_A_Pssm = padded_x_train.reshape(padded_x_train.shape[0], -1)  # 5594个，每一个是1x400的矩阵
    #
    # # 将每个20x20的矩阵摊平为1x400的矩阵
    # NewP_A_Pssm = [matrix.flatten() for matrix in padded_x_train]  # 每个矩阵摊平为1x400

    return padded_x_train # 5594x400 （对着）


'''2. 特征提取：PSSM已经统一矩阵（5594x400），然后对里面的每个1x400的PSSM进行PCA降维 '''
def extract_PCAfeatures_from_Pssm(Pssm):
    # 应用PCA，降维到 128 维
    pca = PCA(n_components=128, random_state=2025)
    features = pca.fit_transform(Pssm)  # 对每一个1x400的PSSM进行特征提取，提取特征为 1x128
    return features # 5594 x 128

def extract_TSNEfeatures_from_Pssm(Pssm):
    # 应用t-SNE，降维到3维
    tsne = TSNE(n_components=3, random_state=42)
    features = tsne.fit_transform(Pssm)  # 对每一个1x400的PSSM进行特征提取，提取特征为 1x128
    return features # 5594x64

def extract_LDAfeatures_from_Pssm(Pssm):
    lda = LinearDiscriminantAnalysis(n_components=2)  # 降维到2维
    features = lda.fit_transform(Pssm)  # 转换训练数据
    # features = tsne.fit_transform(Pssm)  # 对每一个1x400的PSSM进行特征提取，提取特征为 1x128
    return features # 5594x64


# 参数：encoding_dim = 8，  8 4 2
# def miRNA_auto_encoder(x_train):
#     encoding_dim = 8
#     # 构建模型
#     input_dim = 400  # 输入层的维度 所有PSSM 摊平 20x20
#     input_img = layers.Input(shape=(input_dim,))  # 输入层
#     # 建立神经网络
#     # 编码层  在编码器层添加L2正则化
#     encoded = layers.Dense(1, activation='relu',
#                            kernel_regularizer=regularizers.l2(0.1))(input_img)
#     encoded = layers.Dropout(0.9)(encoded)  # 50%的dropout
#     # encoded = layers.Dense(128, activation='relu')(encoded)
#     encoded = layers.Dense(64, activation='relu')(encoded)
#
#     miRNA_encoder_output = layers.Dense(encoding_dim)(encoded)  # 输出维度可以适当降低
#
#     # 解码层
#     decoded = layers.Dense(64, activation='relu')(miRNA_encoder_output)
#     # decoded = layers.Dense(128, activation='relu')(decoded)
#     decoded = layers.Dense(1, activation='relu')(decoded)
#
#     decoded = layers.Dense(input_dim, activation='relu')(decoded)  # 输出层
#
#
#
#     # 编码层
#     # encoded = layers.Dense(128, activation='relu')(input_img)
#     # encoded = layers.Dense(64, activation='relu')(encoded)
#     # encoded = layers.Dense(100, activation='relu')(encoded)
#
#     # miRNA_encoder_output = layers.Dense(16)(encoded)  # 输出编码特征
#
#     # 解码层
#     # decoded = layers.Dense(4, activation='relu')(miRNA_encoder_output)
#     # decoded = layers.Dense(128, activation='relu')(decoded)
#     # decoded = layers.Dense(256, activation='relu')(decoded)
#     # decoded = layers.Dense(input_dim, activation='tanh')(decoded)  # 输出层
#
#     # 构建自编码模型
#     autoencoder = models.Model(inputs=input_img, outputs=decoded)
#     encoder = models.Model(inputs=input_img, outputs=miRNA_encoder_output)
#
#     # 编译模型
#     # autoencoder.compile(optimizer='adam', loss='mse')
#     autoencoder.compile(optimizer='adam', loss='binary_crossentropy')
#
#     # 训练模型
#     early_stopping = EarlyStopping(monitor='loss', patience=1)
#     autoencoder.fit(x_train, x_train, epochs=10, batch_size=32, shuffle=True, callbacks=[early_stopping])
#
#     # autoencoder.fit(padded_x_train, padded_x_train, epochs=1, batch_size=100, shuffle=True)
#
#     # 预测编码后的特征
#     miRNA_encoded_imgs = encoder.predict(x_train)
#
#     return miRNA_encoder_output, miRNA_encoded_imgs


def transfer_label_from_prob(proba):
    label = [1 if val >= 0.5 else -1 for val in proba]
    return label






def AEMDA():
    # mtrain, dtrain, label = prepare_data() #先划分数据集
    P_A_Pssm, P_B_Pssm, N_A_Pssm, N_B_Pssm  = prepare_data() #先划分数据集
    # P_A_LBPdesc, P_B_LBPdesc, N_A_LBPdesc, N_B_LBPdesc = prepare_data()

    # PSSM转置与其自身相乘 20x20
    NewP_A_Pssm= Pssm_transposed_padded(P_A_Pssm) # 5594个，每一个是5594x400的矩阵
    NewP_B_Pssm = Pssm_transposed_padded(P_B_Pssm)
    NewN_A_Pssm = Pssm_transposed_padded(N_A_Pssm)
    NewN_B_Pssm = Pssm_transposed_padded(N_B_Pssm)

    # 2： 与新PSSM 不使用SDAE特征嵌入
    # P_A_features = NewP_A_Pssm
    # P_B_features = NewP_B_Pssm
    # N_A_features = NewN_A_Pssm
    # N_B_features = NewN_B_Pssm

    ## Staked DAE特征提取
    # P_A_features, P_A_loss_value = stacked_denoising_autoencoder_node_embedding(
    #     NewP_A_Pssm, output_dim=128, encoder_params=[1024, 512], learning_rate=0.001, batch_size=32, epochs=10,
    #     noise_factor=0.1)
    #
    # P_B_features, P_B_loss_value = stacked_denoising_autoencoder_node_embedding(
    #     NewP_B_Pssm, output_dim=128, encoder_params=[1024, 512], learning_rate=0.001, batch_size=32, epochs=10,
    #     noise_factor=0.1)
    #
    # N_A_features, N_A_loss_value = stacked_denoising_autoencoder_node_embedding(
    #     NewN_A_Pssm, output_dim=128, encoder_params=[1024, 512], learning_rate=0.001, batch_size=32, epochs=10,
    #     noise_factor=0.1)
    #
    # N_B_features, N_B_loss_value = stacked_denoising_autoencoder_node_embedding(
    #     NewN_B_Pssm, output_dim=128, encoder_params=[1024, 512], learning_rate=0.001, batch_size=32, epochs=10,
    #     noise_factor=0.1)


    # 3-与新PSSM的pCA和SVD和UMAP降为比较（2个数据集都做）
    P_A_features = extract_PCAfeatures_from_Pssm(NewP_A_Pssm)
    P_B_features = extract_PCAfeatures_from_Pssm(NewP_B_Pssm)
    N_A_features = extract_PCAfeatures_from_Pssm(NewN_A_Pssm)
    N_B_features = extract_PCAfeatures_from_Pssm(NewN_B_Pssm)

    # P_A_features = extract_TSNEfeatures_from_Pssm(NewP_A_Pssm)
    # P_B_features = extract_TSNEfeatures_from_Pssm(NewP_B_Pssm)
    # N_A_features = extract_TSNEfeatures_from_Pssm(NewN_A_Pssm)
    # N_B_features = extract_TSNEfeatures_from_Pssm(NewN_B_Pssm)


    X = np.vstack((np.hstack((P_A_features, P_B_features)),
                   np.hstack((N_A_features, N_B_features))))

    # 计算 P_A_features 的长度
    Plength = len(P_A_features)
    Nlength = len(N_A_features)
    # 生成长度为 length 的标签列表，前半部分为 1，后半部分为 -1
    # labels = [1] * length + [-1] * length  # 生成标签
    labels = [1] * Plength + [2] * Nlength  # 生成标签  2为负样本
    y = np.array(labels, dtype=int)

    # 将 y 转换为列向量并与 X 拼接，y 的形状为 (num_samples, 1)
    samples = np.column_stack((X, y))
    # 输出合并后的 X_with_labels
    # print(samples)
    # 打乱数据
    np.random.shuffle(samples)  # 直接就地修改 samples 数组
    # 分离特征和标签
    New_X = samples[:, :-1]  # 获取所有行，去掉最后一列（标签）
    New_y = samples[:, -1]  # 获取所有行，取最后一列（标签）


    '''3. 总特征+标签：5CV 并 预测 '''

    num_cross_val = 5  # 5-fold

    # all_labels = []
    # all_prob = []

    # 初始化一个空的列表，用于存储每一折的预测概率
    all_train_features = []
    all_test_features = []
    all_train_labels = []
    all_test_labels = []
    all_pred_probs = []
    pred_labels = []


    # X_data = X
    X_data = New_X
    y = New_y

    print(X_data.shape, X_data.shape[0], X_data.shape[1])

    for fold in range(num_cross_val):
        train = np.array([x for i, x in enumerate(X_data) if i % num_cross_val != fold])
        test = np.array([x for i, x in enumerate(X_data) if i % num_cross_val == fold])

        train_label = np.array([x for i, x in enumerate(y) if i % num_cross_val != fold])
        test_label = np.array([x for i, x in enumerate(y) if i % num_cross_val == fold])

        # real_labels = [] # 和 test_label 一样，是的，一模一样！
        # for val in test_label:
        #     if val == 1:
        #         real_labels.append(1)
        #     else:
        #         real_labels.append(0)

        # train_label_new = [] # 应该和train_label 一样，是的，一模一样！
        # for val in train_label:
        #     if val == 1:
        #         train_label_new.append(1)
        #     else:
        #         train_label_new.append(0)

        # LR
        # clf = LogisticRegression()
        #RF
        # clf = RandomForestClassifier(n_estimators=1)
        # CatBoost
        # ‘iterations’: 1000,
        # ‘learning_rate’:0.03,
        # ‘l2_leaf_reg’:3,
        # ‘bagging_temperature’:1,
        # ‘subsample’:0.66,
        # ‘random_strength’:1,
        # ‘depth’:6,
        # ‘rsm’:1,
        # ‘one_hot_max_size’:2
        # ‘leaf_estimation_method’:’Gradient’,
        # ‘fold_len_multiplier’:2,
        # ‘border_count’:128,

        # learning_rate：越大，ACC越好（0.1最好）iterations：越大，ACC越好
        # clf = CatBoostClassifier(iterations=100, learning_rate=0.1, l2_leaf_reg=3, bagging_temperature=1,
        #                          subsample=0.66, random_strength=1, depth=6, rsm=1, one_hot_max_size=2,
        #                          leaf_estimation_method='Gradient', fold_len_multiplier=2, border_count=128
        #                          )

        # 初始化随机森林分类器
        rf_clf = RandomForestClassifier(n_estimators=5, random_state=42)

        rf_clf.fit(train, train_label)
        y_pred_prob = rf_clf.predict_proba(test)[:, 1] # 取类别 1 的概率
        y_pred_label = transfer_label_from_prob(y_pred_prob)
        print(fold)
        # 保存当前折的预测概率
        all_train_features.append(train)
        all_test_features.append(test)
        all_train_labels.append(train_label)
        all_test_labels.append(test_label)
        all_pred_probs.append(y_pred_prob)
        pred_labels.append(y_pred_label)

    scio.savemat('All_train_features.mat', mdict={'All_train_features': all_train_features})
    scio.savemat('All_test_features.mat', mdict={'All_test_features': all_test_features})
    scio.savemat('All_train_labels.mat', mdict={'All_train_labels': all_train_labels})
    scio.savemat('All_test_labels.mat', mdict={'All_test_labels': all_test_labels})

    scio.savemat('NewP_A_Pssm.mat', mdict={'NewP_A_Pssm': NewP_A_Pssm})
    scio.savemat('NewP_B_Pssm.mat', mdict={'NewP_B_Pssm': NewP_B_Pssm})
    scio.savemat('NewN_A_Pssm.mat', mdict={'NewN_A_Pssm': NewN_A_Pssm})
    scio.savemat('NewN_B_Pssm.mat', mdict={'NewN_B_Pssm': NewN_B_Pssm})



    return all_train_features, all_test_features, all_train_labels, all_test_labels, all_pred_probs, pred_labels




