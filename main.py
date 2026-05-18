# coding:UTF-8
import torch # 機械学習ライブラリ
import numpy as np # 数値計算を行うライブラリ
import torch.nn as nn # ニューラルネットワークを構築するためのライブラリ
import scipy.io as scio # 微積を含めた高度な計算を行うライブラリ
import h5py
from torch.utils.data import DataLoader, Dataset # データセットの読み込みや前処理を行うライブラリ
from matplotlib import pyplot as plt # グラフを描画するライブラリ
import random # 乱数を生成するrandom関数を使えるようにするライブラリ
import pywt # 周波数解析を行う関数を使えるようにするライブラリ
import mmd # Maximum Mean Discrepancyという2つの分布間の差異を測る指標を使えるようにする？ライブラリ
# import tSNE_4 # 高次元データを低次元にして可視化するためのライブラリ
from Modified_EEGNetwork import DG_Network
from loader import make_feature_label
from DWTAug_ML import DWTAug
from HHTAug import HHTAug
import Dist_Loss
import os
import glob # ファイル検索用に追加
import gc
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch.autograd as autograd
autograd.set_detect_anomaly(True)


class argparse():
    pass


args = argparse()
args.learning_rate = 0.0005
args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
args.batch_size = 32
args.classes = 2 #ユーザ入力受け付け
args.channels = 15 #ユーザ入力受け付け
args.valid_sec_start = 4.0 #ユーザ入力受け付け
args.valid_sec_end = 8.0 #ユーザ入力受け付け
args.channel_first = 1 #ユーザ入力受け付け
args.channel_last = 15 #ユーザ入力受け付け
args.seed = 24
args.epochs = 500
args.momentum = 0.9
args.weight_decay = 0.05
args.save_path = "......"
#################################################
args.lammda = 0.01
args.beta = 0.05
args.gamma = 0.05
##################################################
np.random.seed(args.seed) # 乱数の固定化
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# 创建数据集Dataset
class MyDataset_train(Dataset):
    def __init__(self, Feature, Label, Label_): # コンストラクタを定義
        self.Feature = Feature
        self.Label = Label
        self.Label_ = Label_

    def __getitem__(self, index): # index番目のデータを取り出してNumpy配列からPyTorch Tensorに変換
        feature = torch.from_numpy(self.Feature[index])
        label = torch.tensor(self.Label[index])
        label_ = torch.tensor(self.Label_[index])
        return feature, label, label_

    def __len__(self):
        return len(self.Feature)


class MyDataset_test(Dataset):
    def __init__(self, Feature, Label):
        self.Feature = Feature
        self.Label = Label

    def __getitem__(self, index):
        feature = torch.from_numpy(self.Feature[index])
        label = torch.tensor(self.Label[index])
        return feature, label

    def __len__(self):
        return len(self.Feature)


# --------------------------------------------------------------------------
# LOSO用に変更した学習データ読み込み関数
# ターゲット被験者(target_sub)を除いた全被験者を2グループに分けてSource1,2とし、
# それらをHHTAugで混ぜてSource3を作る
# --------------------------------------------------------------------------
def load_trainmat_LOSO(target_sub, all_subjects, data_dir_template):
    # ターゲット以外の被験者リストを作成
    train_subs = [s for s in all_subjects if s != target_sub]
    
    # 残りの被験者を半分に分割
    mid = len(train_subs) // 2
    group1_subs = train_subs[:mid]
    group2_subs = train_subs[mid:]
    
    # ==========================================
    # Group 1 の読み込み (Source 1)
    # ==========================================
    feat_list1, label_list1 = [], []
    
    for sub in group1_subs:
        path = data_dir_template.format(sub)
        feature1, label1, fs1, order_by_label1, class_counts1, classes1 = make_feature_label(path, args.valid_sec_start, args.valid_sec_end, args.channel_first, args.channel_last)
        feat_list1.append(feature1)
        label_list1.append(label1)
        
    Feature1 = np.concatenate(feat_list1, axis=0)
    Label1 = np.concatenate(label_list1, axis=0)
    
    """
    classes = np.unique(Label1)
    feat_new = []
    label_new = []
    for c in classes:
        idx = np.where(Label1 == c)[0][:50]
        feat_new.append(Feature1[idx])
        label_new.append(Label1[idx])
    Feature1 = np.concatenate(feat_new, axis=0)
    Label1   = np.concatenate(label_new, axis=0)
    """
    
    # ==========================================
    # Group 2 の読み込み (Source 2)
    # ==========================================
    feat_list2, label_list2 = [], []
    
    for sub in group2_subs:
        path = data_dir_template.format(sub)
        feature2, label2, fs2, order_by_label2, class_counts2, classes2 = make_feature_label(path, args.valid_sec_start, args.valid_sec_end, args.channel_first, args.channel_last)
        feat_list2.append(feature2)
        label_list2.append(label2)
        
    Feature2 = np.concatenate(feat_list2, axis=0)
    Label2 = np.concatenate(label_list2, axis=0)
    
    """
    classes = np.unique(Label2)
    feat_new = []
    label_new = []
    for c in classes:
        idx = np.where(Label2 == c)[0][:50]
        feat_new.append(Feature2[idx])
        label_new.append(Label2[idx])
    Feature2 = np.concatenate(feat_new, axis=0)
    Label2   = np.concatenate(label_new, axis=0)
    """
    
    # ==========================================
    # Source 3: HHTAug で拡張データを生成
    # ==========================================
    Feature3, Label3 = DWTAug(Feature1, Feature2, Label1, Label2, align=True)

    # Source 1 Dataset
    label1_ = np.zeros(Feature1.shape[0]) + 1
    source_domain1 = [Feature1, Label1, label1_]

    # Source 2 Dataset
    label2_ = np.zeros(Feature2.shape[0]) + 2
    source_domain2 = [Feature2, Label2, label2_]
    
    # Source 3 Dataset
    label3_ = np.zeros(Feature3.shape[0]) + 3
    source_domain3 = [Feature3, Label3, label3_]
    
    return source_domain1, source_domain2, source_domain3, fs1


def load_testmat(sub):
    # テストデータとしてターゲット被験者の T セッションのみを使用
    path = "/home/kaito/Downloads/GitHub/EEG-DG/program/data/002-2014/S0{}T.mat".format(sub)
    
    Feature, Label, fs, order_by_label, class_counts, classes = make_feature_label(path, args.valid_sec_start, args.valid_sec_end, args.channel_first, args.channel_last)
        
    target_domain = [Feature, Label]

    return target_domain


def train(train_loader1, train_loader2, train_loader3, test_loader, model, optimizer):
    len_train_loader1 = len(train_loader1)
    len_train_loader2 = len(train_loader2)
    len_train_loader3 = len(train_loader3)

    Train_Acc = [] 
    Domain_Acc = [] 
    Train_Loss = [] 
    CLC_Loss = [] 
    MMD_Loss = [] 
    MCD_Loss = [] 
    DOM_Loss = [] 
    Test_Acc = [] 
    Test_Loss = [] 
    Loss = [] 
    best_acc = 0 

    for i in range(args.epochs): 
        correct = 0 
        correct_ = 0 
        train_loss = [] 
        clc_loss = []
        dom_loss = []
        mmd_loss = []
        mcd_loss = []
        model.train() 

        feat_train = [] # modelの出力のFeatを保存する
        lab_train = [] 
        lab_domain = []

        iter_train1, iter_train2, iter_train3 = iter(train_loader1), iter(train_loader2), iter(train_loader3) # train_loaderをイテレータ化
        n_batch = min(len_train_loader1, len_train_loader2, len_train_loader3) # バッチサイズの統一
        
        for _ in range(n_batch):
            data_train1, label_train1, label_domain1 = next(iter_train1)
            data_train2, label_train2, label_domain2 = next(iter_train2)
            data_train3, label_train3, label_domain3 = next(iter_train3)

            # for t_SNE
            label_train_ = np.concatenate((label_train1, label_train2, label_train3), axis=0)
            label_domain_ = np.concatenate((label_domain1, label_domain2, label_domain3), axis=0)
            lab_train.extend(label_train_)
            lab_domain.extend(label_domain_)

            data_train1, label_train1 = data_train1.to(args.device), label_train1.to(args.device) - 1
            label_domain1 = label_domain1.to(args.device) - 1
            label_train1, label_domain1 = label_train1.long(), label_domain1.long()

            data_train2, label_train2 = data_train2.to(args.device), label_train2.to(args.device) - 1
            label_domain2 = label_domain2.to(args.device) - 1
            label_train2, label_domain2 = label_train2.long(), label_domain2.long()
            
            data_train3, label_train3 = data_train3.to(args.device), label_train3.to(args.device) - 1
            label_domain3 = label_domain3.to(args.device) - 1
            label_train3, label_domain3 = label_train3.long(), label_domain3.long()

            label_train = torch.cat((label_train1, label_train2, label_train3), dim=0)
            label_domain = torch.cat((label_domain1, label_domain2, label_domain3), dim=0)

            out, dom, Feat_s, Feat = model(data_train1, data_train2, data_train3)   # Feat for reducing the mmd loss  , Feat , alpha
            feat_train.extend(Feat)

            # classification loss and domian loss
            """
            outには各トライアルでの各クラスである確率をもつテンソル（[0.70, 0.10, 0.15, 0.05]が沢山続く）
            正解クラスが0ならloss_clc（CrossEntropyは）-log（0.70）を取る（インデックス0の確率）
            正解クラスの確率が高ければlossは小さくなり低ければlossは大きくなる
            
            dom_lossも同様
            """
            clc_loss_ = loss_clc(out, label_train)
            clc_loss.append(clc_loss_.item())
            dom_loss_ = loss_domain(dom, label_domain)
            dom_loss.append(dom_loss_.item())

            # predict labels
            label_pred = torch.max(out, 1)[1]
            correct += (label_pred == label_train).sum().item()
            dom_pred = torch.max(dom, 1)[1]
            correct_ += (dom_pred == label_domain).sum().item()

            # domain adaptation for invariant feature learning
            Feat_s_ = torch.mean(torch.stack((Feat_s[0], Feat_s[1], Feat_s[2]), dim=0), dim=0)
            mmd_loss1 = loss_mmd(Feat_s[0], Feat_s_)
            mmd_loss2 = loss_mmd(Feat_s[1], Feat_s_)
            mmd_loss3 = loss_mmd(Feat_s[2], Feat_s_)
            mmd_loss_ = (mmd_loss1 + mmd_loss2 + mmd_loss3) / 3
            mmd_loss.append(mmd_loss_.item())
            
            # conditional distribution loss
            N = label_train.size(0) // 3  # 24→8
            label_train1 = label_train[0:N]        # Source1 の8個
            label_train2 = label_train[N:2*N]      # Source2 の8個
            label_train3 = label_train[2*N:3*N]    # Source3 の8個

            # --- 3 Source の MCD（pairwise 平均） ---
            mcd_12 = loss_mcd(Feat_s[0], label_train1, Feat_s[1], label_train2, 0.1)
            mcd_23 = loss_mcd(Feat_s[1], label_train2, Feat_s[2], label_train3, 0.1)
            mcd_13 = loss_mcd(Feat_s[0], label_train1, Feat_s[2], label_train3, 0.1)

            mcd_loss_ = (mcd_12 + mcd_23 + mcd_13) / 3
            mcd_loss.append(mcd_loss_.item())

            # sum of losses
            loss = clc_loss_ + args.lammda * mmd_loss_ + args.gamma * mcd_loss_ + args.beta * dom_loss_
            # print(loss)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss.append(loss.item())

        scheduler.step()

        train_acc = (correct / (len(train_loader1.dataset) + len(train_loader2.dataset) + len(train_loader3.dataset))) * 100
        domain_acc = (correct_ / (len(train_loader1.dataset) + len(train_loader2.dataset) + len(train_loader1.dataset))) * 100
        test_acc, test_loss, feat_test, lab_test = test(model, test_loader)

        Train_Loss.append(np.average(train_loss))
        CLC_Loss.append(np.average(clc_loss))
        MMD_Loss.append(np.average(mmd_loss))
        MCD_Loss.append(np.average(mcd_loss))
        DOM_Loss.append(np.average(dom_loss))
        # MTC_Loss.append(np.average(mtc_loss))
        Train_Acc.append(train_acc)
        Domain_Acc.append(domain_acc)
        Test_Loss.append(test_loss)
        Test_Acc.append(test_acc)

        Loss = [CLC_Loss, MMD_Loss, MCD_Loss, DOM_Loss]   #, MTC_Loss

        if best_acc < test_acc:
            best_acc = test_acc
            feat_tsne = [feat_train, lab_train, lab_domain, feat_test, lab_test]

        if i % 10 == 0 or i == args.epochs - 1:
            print("Epoch {}, Train loss:{:.2f}, Train acc:{:.2f}, Test loss:{:.2f}, Test acc:{:.2f}".format(i,
                  np.mean(train_loss), train_acc, test_loss, test_acc))

    return Train_Loss, Loss, Train_Acc, Domain_Acc, Test_Loss, Test_Acc, feat_tsne, best_acc


def test(model, test_loader):
    model.eval()
    test_loss = []
    correct = 0

    feat_test = []
    lab_test = []

    with torch.no_grad():
        for data_test, label_test in test_loader:
            lab_test.extend(label_test)

            data_test, label_test = data_test.to(args.device), label_test.to(args.device) - 1
            label_test = label_test.long()
            output, _, feat_test_ = model.predict(data_test)  # , alpha
            feat_test.extend(feat_test_)

            # print(output.shape)
            loss = loss_clc(output, label_test)
            test_loss.append(loss.item())

            label_pred = torch.max(output, 1)[1]
            correct += (label_pred == label_test).sum().item()

    acc = (correct / len(test_loader.dataset)) * 100

    return acc, np.mean(test_loss), feat_test, lab_test


if __name__ == '__main__':
    print("Parameters: epochs = {}, learning_rate = {}, weight_decay= {} , batch_size = {}".format(
        args.epochs, args.learning_rate, args.weight_decay, args.batch_size))
    print("mmd_loss = {}, dom_loss = {}, mcd_loss = {}".format(args.lammda, args.beta, args.gamma))
    
    # -----------------------------------------------------------
    # データフォルダ内のファイル数から被験者リストを自動生成
    # -----------------------------------------------------------
    data_dir_base = "/home/kaito/Downloads/GitHub/EEG-DG/program/data/002-2014"
    data_path_template = os.path.join(data_dir_base, "S0{}T.mat")
    
    search_pattern = os.path.join(data_dir_base, "S0*T.mat")
    files = glob.glob(search_pattern)
    
    subject_list = []
    for f in files:
        filename = os.path.basename(f)
        try:
            sub_str = filename.split('S0')[1].split('T')[0]
            subject_list.append(int(sub_str))
        except:
            pass
    subject_list = sorted(subject_list)
    print(f"Detected Subjects: {subject_list}")

    Ave_Acc = []
    
    # 自動検出した被験者リストでLOSOループ
    for sub in subject_list: 
        print(f"=== Leave-One-Subject-Out (Target: {sub}) ===")

        # load data (LOSO仕様)
        # ターゲットsub以外のデータをSource1, 2に分け、HHTAugでSource3を作成
        source_domain1, source_domain2, source_domain3, fs = load_trainmat_LOSO(sub, subject_list, data_path_template)        
        target_domain = load_testmat(sub)
        
        print("############################################") 
        print("Source1 (Half of others):", source_domain1[0].shape)
        print("Source2 (Half of others):", source_domain2[0].shape)
        print("Source3 (HHTAug Mixed):  ", source_domain3[0].shape)
        print("Target (Subject {} T):   ".format(sub), target_domain[0].shape)
        print("############################################")

        # (trials, 1, channels, sampling_points)の形にする
        train_data1 = np.expand_dims(source_domain1[0], axis=1)
        train_data2 = np.expand_dims(source_domain2[0], axis=1)
        train_data3 = np.expand_dims(source_domain3[0], axis=1)
        test_data = np.expand_dims(target_domain[0], axis=1)

        # standardize
        all_train_data = np.concatenate((train_data1, train_data2, train_data3), axis=0)
        train_mean = np.mean(all_train_data)
        train_std = np.std(all_train_data)
        
        train_data1 = (train_data1 - train_mean) / train_std
        train_data2 = (train_data2 - train_mean) / train_std
        train_data3 = (train_data3 - train_mean) / train_std
        test_data = (test_data - train_mean) / train_std

        # MyDataset_trainに渡してtensor化
        train_data1_ = MyDataset_train(train_data1, source_domain1[1], source_domain1[2])
        train_data2_ = MyDataset_train(train_data2, source_domain2[1], source_domain2[2])
        train_data3_ = MyDataset_train(train_data3, source_domain3[1], source_domain3[2])
        test_data_ = MyDataset_test(test_data, target_domain[1])

        train_loader1 = DataLoader(train_data1_, batch_size=args.batch_size, shuffle=True, drop_last=True)
        train_loader2 = DataLoader(train_data2_, batch_size=args.batch_size, shuffle=True, drop_last=True)
        train_loader3 = DataLoader(train_data3_, batch_size=args.batch_size, shuffle=True, drop_last=True)
        test_loader = DataLoader(test_data_, batch_size=16, shuffle=True, drop_last=True)

        my_model = DG_Network(args.classes, args.channels, args.valid_sec_start, args.valid_sec_end, fs).to(args.device)  
        
        loss_clc = nn.CrossEntropyLoss()
        loss_domain = nn.CrossEntropyLoss()
        loss_mmd = mmd.MMD_loss()
        loss_mcd = Dist_Loss.Dist_Loss()
        optimizer = torch.optim.AdamW(my_model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.95)

        Train_Loss, Loss, Train_Acc, Domain_Acc, Test_Loss, Test_Acc, feat_tsne, best_acc= train(train_loader1, train_loader2, train_loader3, test_loader, my_model, optimizer)  #
        print("Subject {}, best Acc: {:.2f}%".format(sub, best_acc))

        Ave_Acc.append(best_acc)
    
    # numpy配列に変換して計算しやすくする
    final_accs = np.array(Ave_Acc)

    mean_acc = np.mean(final_accs)     # 平均
    median_acc = np.median(final_accs) # 中央値
    var_acc = np.var(final_accs)       # 分散 (不偏分散にしたい場合は ddof=1 を指定)
    std_acc = np.std(final_accs)       # 標準偏差 (参考)
    
    print("\n" + "="*40)
    print("Final LOSO Individual Best Accuracies:")
    print(Ave_Acc)  # これが各Subjectの最高精度のリスト
    print("="*40)
    print("\n" + "="*40+"\n")
    print("Final LOSO Results over all {} subjects:".format(len(subject_list)))
    print("="*40)
    print("Mean Accuracy:   {:.2f}%".format(mean_acc))
    print("Median Accuracy: {:.2f}%".format(median_acc))
    print("Variance:        {:.4f}".format(var_acc))
    print("Std Dev:         {:.4f}".format(std_acc))
    print("="*40)
