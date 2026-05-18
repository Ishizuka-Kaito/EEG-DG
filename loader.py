import numpy as np
import scipy.io as scio
import scipy.signal
from scipy.signal import butter, filtfilt

def list_valid_sessions(mat_path):
    """
    .matファイル内の有効セッションのインデックスを取得する。
    trialとyのいずれも要素数が0でないセッションを有効とみなす。
    また、クラス数classesも返す

    Parameter
    ----------
    mat_path : str
        読み込む.matファイルのパス

    Return
    -------
    valid_indices : list[int]
        有効セッションのインデックス（0始まり）
        有効セッションがない場合は空リスト
    """
    mat = scio.loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    root = mat["data"]

    valid_indices = []
    for i, sess in enumerate(np.atleast_1d(root)):
        if np.size(sess.trial) == 0 or np.size(sess.y) == 0:
            continue
        valid_indices.append(i)
    classes = int(len(np.atleast_1d(sess.classes)))

    return valid_indices, classes

def read_mat(mat_path, sess_idx):
    """
    指定した .mat ファイルから sess_idx 番目のセッションを読み込む。
    ここで sess_idx は Python の 0 始まりインデックスを想定する。

    Parameters
    ----------
    mat_path : str
        読み込む .mat ファイルのパス
    sess_idx : int
        data.data{sess_idx+1} に相当するインデックス（0始まり）

    Returns
    -------
    X : np.ndarray
        [time, ch] の連続EEGデータ
    trial : np.ndarray
        [n_trial] 各トライアルの開始サンプル番号
    y : np.ndarray
        [n_trial] 各トライアルのラベル
    fs : int
        サンプリング周波数 [Hz]
    """
    mat = scio.loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    root = mat["data"]

    # セッション数チェック
    if sess_idx < 0 or sess_idx >= len(np.atleast_1d(root)):
        raise IndexError(f"sess_idx {sess_idx} out of range (0–{len(np.atleast_1d(root))-1})")

    d = np.atleast_1d(root)[sess_idx]  # data.data{sess_idx+1} に対応

    X = np.asarray(d.X)
    trial = np.asarray(d.trial)
    y = np.asarray(d.y)
    fs = int(d.fs)

    return X, trial, y, fs

def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    """
    data: [Time, Channel] の2次元配列を想定
    axis=0 (時間方向) に対してフィルタをかける
    """
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = filtfilt(b, a, data, axis=0) # filtfiltは位相ズレが起きないゼロ位相フィルタ
    return y

def extract(X, trial, v_start, v_end, fs, ch_first, ch_last):
    """
    各トライアルの窓を切り出して3次元テンソルにする
    Parameters
    ----------
    X : np.ndarray
        [時間点, チャンネル] の連続EEG
    trial : np.ndarray
        [n_trial] 各トライアルの開始サンプル番号（1始まり）
    fs : int
        サンプリング周波数 [Hz]
    v_start : float
        切り出す窓の開始点 [秒]
     v_end : float
        切り出す窓の終了点 [秒]
    ch_first : int
        チャンネルの最初の番号
    ch_last : int
        チャンネルの最後の番号
    Return
    -------
    Feature : np.ndarray
        shape = [n_trial, ch, N] （N = round(valid_sec * fs)）
    """
    lowcut = 8.0
    highcut = 30.0
    X = butter_bandpass_filter(X, lowcut, highcut, fs, order=5)
    
    v_start = int(round(v_start * fs)) 
    v_end = int(round(v_end * fs))
    feat = []

    #インデックス0始まりだから、ch_first-1からch_lastまで切り出す
    X = X[:, ch_first-1:ch_last]

    #trialにある開始点からvalid点分だけXの時間点を切り出す
    for s in trial:
        start = s - 1 #trial=[6, ...]とあったらXのインデックスは5を指定すべきだよね？
        seg = X[start + v_start : start + v_end, :] #startからstart+valid点を切り出す
        #記法としてはXの行列の[行, 列]のstart行からstart+valid行まで切り出すということ 数え方は0行から
        seg = seg.T #チャンネルと時間点を転置して(channels, 時間点)になってる
        feat.append(seg)
    Feature = np.stack(feat, axis=0).astype(np.float32) #[trial, channels, X]になってる

    return Feature

def order(Label, classes):
    """
    入力:
        Label   : shape (T,), 値は {1..classes} の連番
        classes : クラス数（例: BCI2a→4）
    出力:
        order_by_label : shape (T,), int
            Label を昇順(1→...→C)に並べ替える置換ベクトル（安定: 同一ラベル内は入力順を保持）
        class_counts   : shape (classes,), int
            [n1, n2, ..., nC] 各ラベルの件数
    """
    Label = Label.astype(np.int64, copy=False)

    # 件数カウント（index0は未使用、1..Cを使う）
    binc = np.bincount(Label)
    class_counts = binc[1:classes + 1].astype(np.int64)  # shape: (C,)

    # 計数ソートの開始位置（各クラスの開始インデックス）
    starts = np.empty(classes, dtype=np.int64)
    np.cumsum(class_counts[:-1], out=starts[1:])  # 累積（先頭を後で0に）
    starts[0] = 0

    # 安定（入力順保持）の計数ソートで置換ベクトルを作る
    order_by_label = np.empty(Label.shape[0], dtype=np.int64)
    ptr = starts.copy()
    for i, c in enumerate(Label):
        j = ptr[c - 1]     # cは1..C → indexは0..C-1
        order_by_label[j] = i
        ptr[c - 1] += 1

    return order_by_label, class_counts

def make_feature_label(mat_path, v_start, v_end, ch_first, ch_last):
    """
    read_mat → extract を順に呼び、有効だったセッションの(Feature, Label) をすべて結合して返す
    その後、orderを呼びラベルの情報（order_by_label, class_counts）を取得
    Return:
      Feature: float32 [trial, チャンネル, N]
      Label  : yの値   [trial]
    """
    valid_indices, classes = list_valid_sessions(mat_path)
    if len(valid_indices) == 0:
        raise ValueError(f"No valid sessions in: {mat_path}")

    features = []
    labels = []
    for idx in valid_indices:
        X, trial, y, fs = read_mat(mat_path, idx)  # idxは0始まり（list_valid_sessionsの戻り値をそのまま渡す）
        Feat_i = extract(X, trial, v_start, v_end, fs, ch_first, ch_last)
        features.append(Feat_i)
        labels.append(y)

    Feature = np.concatenate(features, axis=0)
    Label = np.concatenate(labels, axis=0)
    
    """
    if use_classes is not None:
        mask = np.isin(Label, use_classes)
        Feature = Feature[mask]
        Label   = Label[mask]

        # classes もフィルタ後のみに更新（重要）
        classes = sorted(list(use_classes))
    """
    
    order_by_label, class_counts = order(Label, classes)
    
    return Feature, Label, fs, order_by_label, class_counts, classes