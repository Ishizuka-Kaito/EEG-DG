# HHTAug.py — メモリ安全版（trial-by-trial）
# 上書き保存して既存 HHTAug を置き換えてください

import numpy as np
import gc
from alg_utils import EA, HHTFilter

def HHTAug(Xs, X_tar_t, ys, yt, align=False, verbose=False):
    """
    メモリを節約するためにトライアル単位で HHT（EMD）を実行する HHTAug 実装。

    入力:
      Xs       : np.ndarray, shape (Ns, C, T)   — source 全体
      X_tar_t  : np.ndarray, shape (Nt, C, T)   — target 少量ラベル（学習用）
      ys       : np.ndarray, shape (Ns,)        — source ラベル
      yt       : np.ndarray, shape (Nt,)        — target ラベル
      align    : bool                           — True なら EA を事前に適用
      verbose  : bool                           — True なら進捗表示

    出力:
      X_final, y_final — 拡張後データ（shape: (Ns, C, T), (Ns,)）
    """
    if align:
        Xs = EA(Xs)
        X_tar_t = EA(X_tar_t)

    classes = np.unique(ys)

    Xs_aug_list = []
    Xt_aug_list = []
    ys_aug_list = []
    yt_aug_list = []

    # チャンネル数は元配列から取得
    if Xs.size == 0 or X_tar_t.size == 0:
        return np.empty((0,)), np.empty((0,))

    num_ch = Xs.shape[1]

    for c in classes:
        # class c の trial を取り出す
        Xs_c = Xs[ys == c]        # (ns_c, C, T)
        Xt_c = X_tar_t[yt == c]   # (nt_c, C, T)

        ns = len(Xs_c)
        nt = len(Xt_c)
        if ns == 0 or nt == 0:
            continue

        n = min(ns, nt)
        Xs_c = Xs_c[:n]
        Xt_c = Xt_c[:n]

        # 出力用バッファ（試行ごとに埋める）
        Xs_aug_c = np.zeros_like(Xs_c, dtype=np.float32)
        Xt_aug_c = np.zeros_like(Xt_c, dtype=np.float32)

        for i in range(n):
            # 各トライアル単位で処理（各チャンネル）
            for ch in range(num_ch):
                src_signal = Xs_c[i, ch]
                tar_signal = Xt_c[i, ch]

                # EMD/HHT を呼ぶ（失敗したら元波形でフォールバック）
                imfs_src = HHTFilter(src_signal)
                imfs_tar = HHTFilter(tar_signal)

                # IMF 個数を揃える
                m = min(len(imfs_src), len(imfs_tar))
                imfs_src = imfs_src[:m]
                imfs_tar = imfs_tar[:m]

                # 低周波側/high周波側の分割（既存実装に準拠）
                src_high = imfs_src[-1]
                tar_high = imfs_tar[-1]
                src_low = imfs_src[:-1]
                tar_low = imfs_tar[:-1]

                # 再構成（src_low + tar_high など）
                Xs_recon = np.sum(np.vstack([*src_low, tar_high]), axis=0)
                Xt_recon = np.sum(np.vstack([*tar_low, src_high]), axis=0)

                Xs_aug_c[i, ch] = Xs_recon
                Xt_aug_c[i, ch] = Xt_recon

                # 中間変数は速やかに破棄
                del imfs_src, imfs_tar, src_high, tar_high
                if 'src_low' in locals(): del src_low
                if 'tar_low' in locals(): del tar_low

            # 各トライアル処理後に少しずつガベージコレクト
            if (i % 8) == 0:
                gc.collect()

            if verbose and (i % 50) == 0:
                print(f"class {c}: processed trial {i+1}/{n}")

        # クラス別結果を蓄積（ここでの結合は各クラス内の試行数のみ）
        Xs_aug_list.append(Xs_aug_c)
        Xt_aug_list.append(Xt_aug_c)
        ys_aug_list.append(np.full(n, c, dtype=ys.dtype))
        yt_aug_list.append(np.full(n, c, dtype=yt.dtype))

        # クラス処理後にも解放と GC
        gc.collect()

    # クラスごとの連結（必要最小限のタイミングで）
    if len(Xs_aug_list) == 0:
        return np.empty((0,)), np.empty((0,))

    Xs_aug = np.concatenate(Xs_aug_list, axis=0)
    Xt_aug = np.concatenate(Xt_aug_list, axis=0)
    ys_aug = np.concatenate(ys_aug_list, axis=0)
    yt_aug = np.concatenate(yt_aug_list, axis=0)

    # 元実装に合わせてランダム抽出し元サイズに揃える
    N = Xs.shape[0]
    half = N // 2
    # 安全のため長さチェック
    if len(Xs_aug) < half or len(Xt_aug) < half:
        # 量が足りない場合は元データのシャッフルサブセットで補う
        idx_s = np.random.choice(Xs.shape[0], half, replace=False)
        idx_t = np.random.choice(X_tar_t.shape[0], half, replace=False)
        Xs_half = Xs[idx_s]
        Xt_half = X_tar_t[idx_t]
        ys_half = ys[idx_s]
        yt_half = yt[idx_t]
    else:
        idx_s = np.random.choice(len(Xs_aug), half, replace=False)
        idx_t = np.random.choice(len(Xt_aug), half, replace=False)
        Xs_half = Xs_aug[idx_s]
        Xt_half = Xt_aug[idx_t]
        ys_half = ys_aug[idx_s]
        yt_half = yt_aug[idx_t]

    X_final = np.concatenate([Xs_half, Xt_half], axis=0)
    y_final = np.concatenate([ys_half, yt_half], axis=0)

    # 最後に軽く GC
    gc.collect()
    return X_final.astype(np.float32), y_final