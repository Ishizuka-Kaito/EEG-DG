# coding=utf-8
import torch
import torch.nn as nn
from torch.autograd import Function
import numpy as np
from functions import ReverseLayerF


class DG_Network(nn.Module):
    def __init__(self, classes, channels, v_start, v_end, fs, F1=4, D=2, domains=3): 
        super(DG_Network, self).__init__()
        self.dropout = 0.25  # default:0.25

        self.block1_1 = nn.Sequential(  
            nn.ZeroPad2d((3, 4, 0, 0)),
            nn.Conv2d(1, F1, kernel_size=(1, 8), bias=False),  
            nn.BatchNorm2d(F1)
        )

        self.block1_2 = nn.Sequential(  
            nn.ZeroPad2d((7, 8, 0, 0)),
            nn.Conv2d(1, F1, kernel_size=(1, 16), bias=False), 
            nn.BatchNorm2d(F1)
        )

        self.block1_3 = nn.Sequential(  
            nn.ZeroPad2d((15, 16, 0, 0)),
            nn.Conv2d(1, F1, kernel_size=(1, 32), bias=False), 
            nn.BatchNorm2d(F1)
        )

        self.block1_4 = nn.Sequential( 
            nn.ZeroPad2d((31, 32, 0, 0)),
            nn.Conv2d(1, F1, kernel_size=(1, 64), bias=False), 
            nn.BatchNorm2d(F1)
        )

        self.block2 = nn.Sequential(  
            # DepthwiseConv2D
            nn.Conv2d(F1 * 4, F1 * 4 * D, kernel_size=(channels, 1), groups=F1 * 4, bias=False),
            # groups=F1 for depthWiseConv 
            nn.BatchNorm2d(F1 * 4 * D),
            # nn.ELU(inplace=True),
            nn.ReLU(inplace=True),
            nn.AvgPool2d((1, 4)),  
            nn.Dropout(self.dropout),
        )

        self.block3_1 = nn.Sequential(  
            # SeparableConv2D
            nn.ZeroPad2d((0, 1, 0, 0)),
            nn.Conv2d(F1 * 4 * D, F1 * 4 * D, kernel_size=(1, 2), groups=F1 * 4 * D, bias=False),
            # groups=F1 for depthWiseConv 
            nn.BatchNorm2d(F1 * 4 * D),
            # nn.ELU(inplace=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(F1 * 4 * D, F1 * 4 * D, kernel_size=(1, 1), groups=1, bias=False),  # point-wise cnn  
            nn.BatchNorm2d(F1 * 4 * D),
        )

        self.block3_2 = nn.Sequential(
            # SeparableConv2D
            nn.ZeroPad2d((1, 2, 0, 0)),
            nn.Conv2d(F1 * 4 * D, F1 * 4 * D, kernel_size=(1, 4), groups=F1 * 4 * D, bias=False),
            # groups=F1 for depthWiseConv  
            nn.BatchNorm2d(F1 * 4 * D),
            # nn.ELU(inplace=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(F1 * 4 * D, F1 * 4 * D, kernel_size=(1, 1), groups=1, bias=False),  # point-wise cnn   
            nn.BatchNorm2d(F1 * 4 * D),
        )

        self.block3_3 = nn.Sequential(
            # SeparableConv2D
            nn.ZeroPad2d((3, 4, 0, 0)),
            nn.Conv2d(F1 * 4 * D, F1 * 4 * D, kernel_size=(1, 8), groups=F1 * 4 * D, bias=False),
            # groups=F1 for depthWiseConv 
            nn.BatchNorm2d(F1 * 4 * D),
            # nn.ELU(inplace=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(F1 * 4 * D, F1 * 4 * D, kernel_size=(1, 1), groups=1, bias=False),  # point-wise cnn 
            nn.BatchNorm2d(F1 * 4 * D),
        )

        self.block3_4 = nn.Sequential(
            # SeparableConv2D
            nn.ZeroPad2d((7, 8, 0, 0)),
            nn.Conv2d(F1 * 4 * D, F1 * 4 * D, kernel_size=(1, 16), groups=F1 * 4 * D, bias=False),
            # groups=F1 for depthWiseConv 
            nn.BatchNorm2d(F1 * 4 * D),
            # nn.ELU(inplace=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(F1 * 4 * D, F1 * 4 * D, kernel_size=(1, 1), groups=1, bias=False),  # point-wise cnn  
            nn.BatchNorm2d(F1 * 4 * D),
        )

        self.block4 = nn.Sequential(
            # nn.ELU(inplace=True),
            nn.ReLU(inplace=True),
            nn.AvgPool2d((1, 8)), 
            nn.Dropout(self.dropout)
        )
        
        T = int(round((v_end - v_start) * fs))
        L = T // 32
        dim = (16 * F1 * D) * L
        
        # 3968 = F1*4*D*4*31
        self.special_features1 = nn.Sequential( 
            nn.Linear(dim, 400),
            # nn.Dropout(self.dropout)
        )

        self.special_features2 = nn.Sequential( 
            nn.Linear(dim, 400),
            # nn.Dropout(self.dropout)
        )

        self.special_features3 = nn.Sequential(  
            nn.Linear(dim, 400),
            # nn.Dropout(self.dropout)
        )

        self.domain_classifier = nn.Sequential(
            nn.Linear(dim, domains),
        )

        self.classifier = nn.Sequential(
            nn.Linear(400, classes),
            nn.Dropout(self.dropout)
        )

    def forward(self, data_train1, data_train2, data_train3): 
        data1 = data_train1.to(torch.float32)
        data2 = data_train2.to(torch.float32)
        data3 = data_train3.to(torch.float32)
        data = torch.cat((data1, data2, data3), dim=0)

        # --- general features ---
        feat_1 = self.block1_1(data)   
        feat_2 = self.block1_2(data)
        feat_3 = self.block1_3(data)
        feat_4 = self.block1_4(data)
        feat = torch.cat((feat_1, feat_2, feat_3, feat_4), dim=1)  

        # --- shared CNN part ---
        feature = self.block2(feat)              

        feature_1 = self.block3_1(feature)
        feature_2 = self.block3_2(feature)
        feature_3 = self.block3_3(feature)
        feature_4 = self.block3_4(feature)
        features = torch.cat((feature_1, feature_2, feature_3, feature_4), dim=1) 

        features = self.block4(features)   
        features = torch.flatten(features, 1)

        # --- domain-special branches ---
        # featuresには各Sourceの情報があって、それを3種類の線形層に通しているから1トライアルに対し3つの特徴量が抽出できる
        feat1 = self.special_features1(features)  
        feat2 = self.special_features2(features)
        feat3 = self.special_features3(features)
        N = feat1.size(0) // 3
        s1 = slice(0, N)        # source1
        s2 = slice(N, 2*N)      # source2
        s3 = slice(2*N, 3*N)    # source3
        # dim=1で結合するとトライアルが増えたようになってしまうためであり、特徴量で結合すれば情報が増えるだけだから問題ない
        feat_src1 = torch.cat((feat1[s1], feat2[s1], feat3[s1]), dim=1)  # [3N, D], すべて source1
        feat_src2 = torch.cat((feat1[s2], feat2[s2], feat3[s2]), dim=1)  # [3N, D], すべて source2
        feat_src3 = torch.cat((feat1[s3], feat2[s3], feat3[s3]), dim=1)  # [3N, D], すべて source3
        Feat_s = [feat_src1, feat_src2, feat_src3]

        # --- domain classifier ---
        # dom_logits: CrossEntropy 用の logits
        dom_logits = self.domain_classifier(features)
        # weight: gating 用の確率
        weight = nn.functional.softmax(dom_logits, dim=1)

        # --- gating & classifier ---
        feat123 = torch.stack((feat1, feat2, feat3), dim=1)  # [N, 3, 400]
        weighted = weight.unsqueeze(1)                       # [N, 1, 3]
        weighted_feature = torch.bmm(weighted, feat123)      # [N, 1, 400]
        weighted_feature = torch.flatten(weighted_feature, 1)

        # cls_logits: CrossEntropy 用の logits
        cls_logits = self.classifier(weighted_feature)

        # out: logits を返す（loss_clc でそのまま CrossEntropy）
        return cls_logits, dom_logits, Feat_s, weighted_feature


    def predict(self, data):
        data = data.to(torch.float32)

        feat_1 = self.block1_1(data)  
        feat_2 = self.block1_2(data)
        feat_3 = self.block1_3(data)
        feat_4 = self.block1_4(data)
        feat = torch.cat((feat_1, feat_2, feat_3, feat_4), dim=1)

        # shared CNN part
        feature = self.block2(feat)          
        feature_1 = self.block3_1(feature)
        feature_2 = self.block3_2(feature)
        feature_3 = self.block3_3(feature)
        feature_4 = self.block3_4(feature)

        features = torch.cat((feature_1, feature_2, feature_3, feature_4), dim=1) 
        features = self.block4(features)      
        features = torch.flatten(features, 1) 

        # domain-special branches
        feat1 = self.special_features1(features)  
        feat2 = self.special_features2(features)
        feat3 = self.special_features3(features)

        # domain classifier
        dom_logits = self.domain_classifier(features)
        weight = nn.functional.softmax(dom_logits, dim=1)

        # gating & classifier
        feat123 = torch.stack((feat1, feat2, feat3), dim=1) 
        weighted = weight.unsqueeze(1)                   # [N, 1, 3]
        weighted_feature = torch.bmm(weighted, feat123)  # [N, 1, 400]
        weighted_feature = torch.flatten(weighted_feature, 1)

        cls_logits = self.classifier(weighted_feature)

        # out: logits（test() 内の CrossEntropy にそのまま渡す）
        return cls_logits, dom_logits, weighted_feature
