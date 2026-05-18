'''
=================================================
coding:utf-8
@Time:      2024/10/17 10:45
@File:      DWTAug-ML.py
@Author:    Ziwei Wang
@Function: Key code of Multilevel DWTAug
=================================================
'''


import numpy as np
import pywt
from alg_utils import EA

# Xs: The training data from each source subject
# X_tar_t: The training data from target subject
# X_tar_e: The test data of target subject
# X_tar_e is solely used for testing and remains unaugmented.
# Xs and X_tar_t have the same shape and the same category

def DWTAug(Xs, X_tar_t, ys, yt, align):
    # Euclidean alignment
    if align:
        Xs = EA(Xs)
        X_tar_t = EA(X_tar_t)

    # Define wavelet function (optional)
    wavename = 'db4'

    Xs_aug_list = []
    Xt_aug_list = []
    ys_aug_list = []
    yt_aug_list = []

    classes = np.unique(ys)

    for c in classes:
        # --- クラス c の試行を抽出 ---
        Xs_c = Xs[ys == c]   # (ns_c, C, T)
        Xt_c = X_tar_t[yt == c]   # (nt_c, C, T)
        n = min(len(Xs_c), len(Xt_c))  # 同数そろえる

        Xs_c = Xs_c[:n]
        Xt_c = Xt_c[:n]

        # --- trial × channel ごとに DWT分解 + A/D入れ替え ---
        Xs_aug_c = np.zeros_like(Xs_c)
        Xt_aug_c = np.zeros_like(Xt_c)

        for i in range(n):
            for ch in range(Xs.shape[1]):
                # 分解
                Sc = pywt.wavedec(Xs_c[i, ch], wavename, level=4)
                Tc = pywt.wavedec(Xt_c[i, ch], wavename, level=4)

                # A/D 入れ替え（論文通り）
                # Xs_aug = Source A + Target D
                ScA, ScD = Sc[0], Sc[1:]
                TcA, TcD = Tc[0], Tc[1:]

                Xs_aug_c[i, ch] = pywt.waverec([ScA] + TcD, wavename)

                # Xt_aug = Target A + Source D
                Xt_aug_c[i, ch] = pywt.waverec([TcA] + ScD, wavename)

        Xs_aug_list.append(Xs_aug_c)
        Xt_aug_list.append(Xt_aug_c)
        ys_aug_list.append(np.full(n, c))
        yt_aug_list.append(np.full(n, c))

    # --- クラスごとにまとめる ---
    Xs_aug = np.concatenate(Xs_aug_list, axis=0)
    Xt_aug = np.concatenate(Xt_aug_list, axis=0)
    ys_aug = np.concatenate(ys_aug_list, axis=0)
    yt_aug = np.concatenate(yt_aug_list, axis=0)
    
    N = Xs.shape[0]
    half = N // 2

    # ランダム抽出
    idx_s = np.random.choice(len(Xs_aug), half, replace=False)
    idx_t = np.random.choice(len(Xt_aug), half, replace=False)

    Xs_half  = Xs_aug[idx_s]
    Xt_half  = Xt_aug[idx_t]
    ys_half  = ys_aug[idx_s]
    yt_half  = yt_aug[idx_t]

    # 結合して元のトライアル数に揃える
    X_final = np.concatenate([Xs_half, Xt_half], axis=0)
    y_final = np.concatenate([ys_half, yt_half], axis=0)

    return X_final, y_final