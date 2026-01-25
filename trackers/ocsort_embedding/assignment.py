from scipy.optimize import linear_sum_assignment
import numpy as np
import torch
import torch.nn.functional as F
import sys
INFTY_COST = 999


def metric_gaussian_motion(alpha, sigma):

    return alpha.astype(np.float32)


def iou_batch(bboxes1, bboxes2):

    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)

    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    wh = w * h
    o = wh / (
        (bboxes1[..., 2] - bboxes1[..., 0]) *
        (bboxes1[..., 3] - bboxes1[..., 1])
        + (bboxes2[..., 2] - bboxes2[..., 0]) *
        (bboxes2[..., 3] - bboxes2[..., 1])
        - wh
    )
    return o


def softmax_by_row(arr):
    exp_arr = np.exp(arr - np.max(arr, axis=1, keepdims=True))#对输入数组 arr 按行求最大值。axis=1 表示沿着行的方向进行操作，因此返回的是每行的最大值。将每行的最大值减去原始数组 arr，这样做是为了数值稳定性。通过减去每行的最大值，可以避免指数运算中出现数值过大而导致的溢出或错误。对上述结果进行指数运算，得到每行元素的指数值
    softmax_result = exp_arr / np.sum(exp_arr, axis=1, keepdims=True)#对上一步计算得到的每行指数值进行求和，axis=1 表示沿着行的方向求和，得到的结果是每行的指数值之和,将每行的指数值除以该行的指数值之和，得到每行的 softmax 值。
    return softmax_result


def calculate_aspect_ratios(det, trk):
    def aspect_ratio(bbox):
        width = bbox[:, 2] - bbox[:, 0]
        height = bbox[:, 3] - bbox[:, 1]
        return width / height

    det_aspect_ratios = aspect_ratio(det)
    trk_aspect_ratios = aspect_ratio(trk)

    abs_diff_aspect_ratios = np.abs(
        trk_aspect_ratios[:, np.newaxis] - det_aspect_ratios)
#扩展为一个列向量，以便与 det_aspect_ratios 的每个值逐一相减。np.abs(...) 对相减后的结果取绝对值，得到每个跟踪边界框与检测边界框宽高比差的绝对值。
    return abs_diff_aspect_ratios


def set_non_min_to_one_by_row(arr, val=1):

    min_values = np.min(arr, axis=1, keepdims=True)

    mask = arr > min_values

    arr[mask] = val

    return arr#这段代码的作用是将二维数组 arr 中每行的最小值之外的所有元素替换为指定的值 val（默认为1）。


def appearance_associate(dets_embs,
                         trk_embs,
                         dets, tracks,
                         track_indices, detection_indices, tracks_info,
                         gate, iou_threshold, metric, rotate=False):

    if (len(dets_embs) == 0) or len(trk_embs) == 0:
        return (np.empty((0, 2), dtype=int), np.empty((0, 5), dtype=int), np.arange(len(dets_embs)))

    cost_matrix, sim_matrix = cal_cost_matrix(dets_embs, trk_embs, metric)

    if rotate:
        abs_diff_aspect_ratios = calculate_aspect_ratios(dets, tracks)

        abs_diff_aspect_ratios = set_non_min_to_one_by_row(
            abs_diff_aspect_ratios)
        abs_diff_aspect_ratios[abs_diff_aspect_ratios > 0.03] = 1
        abs_diff_aspect_ratios[abs_diff_aspect_ratios <= 0.03] = gate-0.0001

    if rotate:
        cost_matrix[cost_matrix ==
                    INFTY_COST] = abs_diff_aspect_ratios[cost_matrix == INFTY_COST]

    row_indices, col_indices = linear_sum_assignment(cost_matrix)
#row_indices 是一个数组，包含了每个行索引对应的最佳匹配列索引。col_indices 是一个数组，包含了每个列索引对应的最佳匹配行索引。
    pre_matches = []
    for row, col in zip(row_indices, col_indices):
        track_idx = track_indices[row]
        detection_idx = detection_indices[col]

        if cost_matrix[row, col] <= gate:
            pre_matches.append(
                (track_idx, detection_idx, tracks_info[track_idx]))

    pre_matches = np.array(pre_matches)

    if pre_matches.shape[0]:
        unmatched_tracks = list(set(track_indices) -
                                set(list(pre_matches[:, 0])))
        unmatched_detections = list(set(detection_indices) -
                                    set(list(pre_matches[:, 1])))

        pre_matches = np.hstack(
            (pre_matches, np.ones(pre_matches.shape[0]).reshape(-1, 1)))#在末尾添加了一列全为 1 的数组，这可能是为了标记已经成功预匹配的对。
    else:
        unmatched_tracks = track_indices
        unmatched_detections = detection_indices

    return (pre_matches, unmatched_tracks, unmatched_detections),  abs(sim_matrix.T)#转置后的 sim_matrix 的绝对值。


def min_cost_matching(
        motion_pre_assign, appearance_pre_assign,
        alpha_gate=0.9, two_round_off=None):

    pre_matches, unmatched_tracks, unmatched_detections = \
        pre_match_process(motion_pre_assign, appearance_pre_assign)
    if pre_matches.shape[0]:

        matches, conflicts = split_TD_conflict(pre_matches)

        matches_, unmatched_tracks_, unmatched_detections_ = two_round_match(
            conflicts, alpha_gate)

        matches += matches_
        unmatched_tracks += unmatched_tracks_
        unmatched_detections += unmatched_detections_
    else:
        matches = np.empty((0, 2), dtype=int)

    matches = sorted(matches, key=lambda m: m[0])

    return np.array(matches), np.array(unmatched_tracks), np.array(unmatched_detections)


# def cal_cost_matrix(dets_embs : list, trk_embs : list, metric):
#
#     if metric:
#         cost_matrix, sim_matrix = _nn_res_recons_cosine_distance(
#             trk_embs, dets_embs, data_is_normalized=False)
#     else:
#         cost_matrix, sim_matrix = _cosine_distance(trk_embs, dets_embs)
#
#     return cost_matrix, sim_matrix

def cal_cost_matrix(dets_embs: list, trk_embs: list, metric):
    # 确保 dets_embs 和 trk_embs 是 NumPy 数组
    if isinstance(dets_embs, torch.Tensor):
        dets_embs = dets_embs.detach().cpu().numpy()  # 转换为 NumPy 数组

    if isinstance(trk_embs, torch.Tensor):
        trk_embs = trk_embs.detach().cpu().numpy()  # 转换为 NumPy 数组

    if metric:
        cost_matrix, sim_matrix = _nn_res_recons_cosine_distance(
            trk_embs, dets_embs, data_is_normalized=False)
    else:
        cost_matrix, sim_matrix = _cosine_distance(trk_embs, dets_embs)

    return cost_matrix, sim_matrix


# def _cosine_distance(a, b, data_is_normalized=False):
#     """Compute pair-wise cosine distance between points in `a` and `b`.
#
#     Parameters
#     ----------
#     a : array_like
#         An NxM matrix of N samples of dimensionality M.
#     b : array_like
#         An LxM matrix of L samples of dimensionality M.
#     data_is_normalized : Optional[bool]
#         If True, assumes rows in a and b are unit length vectors.
#         Otherwise, a and b are explicitly normalized to lenght 1.
#
#     Returns
#     -------
#     ndarray
#         Returns a matrix of size len(a), len(b) such that eleement (i, j)
#         contains the squared distance between `a[i]` and `b[j]`.
#
#     """
#     if not data_is_normalized:
#         a = np.asarray(a) / np.linalg.norm(a, axis=1, keepdims=True)
#         b = np.asarray(b) / np.linalg.norm(b, axis=1, keepdims=True)#这里使用 numpy.linalg.norm 函数计算 a 和 b 中每个样本的范数（向量的长度），然后将每个向量除以其对应的范数，从而确保每个向量是单位长度的。这一步是为了在计算余弦相似度时，确保向量的长度不影响最终的相似度值
#     sim = np.dot(a, b.T)#点积计算
#     return 1.-sim, sim
def _cosine_distance(a, b, data_is_normalized=False):
    """Compute pair-wise cosine distance between points in `a` and `b`.

    Parameters
    ----------
    a : array_like
        An NxM matrix of N samples of dimensionality M.
    b : array_like
        An LxM matrix of L samples of dimensionality M.
    data_is_normalized : Optional[bool]
        If True, assumes rows in a and b are unit length vectors.
        Otherwise, a and b are explicitly normalized to length 1.

    Returns
    -------
    ndarray
        Returns a matrix of size len(a), len(b) such that element (i, j)
        contains the squared distance between `a[i]` and `b[j]`.

    """
    # 确保 a 和 b 是 NumPy 数组
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()  # 将 PyTorch 张量转换为 NumPy 数组

    if isinstance(b, torch.Tensor):
        b = b.detach().cpu().numpy()  # 将 PyTorch 张量转换为 NumPy 数组

    if not data_is_normalized:
        # 归一化 a 和 b
        a = a / np.linalg.norm(a, axis=1, keepdims=True)
        b = b / np.linalg.norm(b, axis=1, keepdims=True)

    # 计算点积
    sim = np.dot(a, b.T)
    return 1. - sim, sim


def reconsdot_distance(x, y, tmp=100):
    x = torch.from_numpy(np.asarray(x)).half().cuda()
    y = torch.from_numpy(np.asarray(y)).cuda()

    track_features = F.normalize(x, dim=1)
    det_features = F.normalize(y, dim=1)

    ndet, ndim, nsd = det_features.shape
    ntrk, _, nst = track_features.shape

    fdet = det_features.permute(0, 2, 1).reshape(-1, ndim).cuda()
    ftrk = track_features.permute(0, 2, 1).reshape(-1, ndim).cuda()

    aff = torch.mm(ftrk, fdet.transpose(0, 1))
    aff_td = F.softmax(tmp*aff, dim=1)
    aff_dt = F.softmax(tmp*aff, dim=0).transpose(0, 1)

    recons_ftrk = torch.einsum('tds,dsm->tdm', aff_td.view(ntrk*nst, ndet, nsd),
                               fdet.view(ndet, nsd, ndim))
    recons_fdet = torch.einsum('dts,tsm->dtm', aff_dt.view(ndet*nsd, ntrk, nst),
                               ftrk.view(ntrk, nst, ndim))

    recons_ftrk = recons_ftrk.permute(0, 2, 1).reshape(ntrk, nst*ndim, ndet)

    recons_ftrk_norm = F.normalize(recons_ftrk, dim=1)
    recons_fdet = recons_fdet.permute(0, 2, 1).reshape(ndet, nsd*ndim, ntrk)

    recons_fdet_norm = F.normalize(recons_fdet, dim=1)

    dot_td = torch.einsum('tad,ta->td', recons_ftrk_norm,
                          F.normalize(ftrk.reshape(ntrk, nst*ndim), dim=1))
    dot_dt = torch.einsum('dat,da->dt', recons_fdet_norm,
                          F.normalize(fdet.reshape(ndet, nsd*ndim), dim=1))

    cost_matrix = 1 - 0.5 * (dot_td + dot_dt.transpose(0, 1))
    cost_matrix = cost_matrix.detach().cpu().numpy()

    return cost_matrix


def _nn_res_recons_cosine_distance(x, y, tmp=100, data_is_normalized=False):
    if not data_is_normalized:
        x = np.asarray(x) / np.linalg.norm(x, axis=1, keepdims=True)#计算了 x 中每个向量的模，然后用每个向量除以其模，以实现归一化。
        y = np.asarray(y) / np.linalg.norm(y, axis=1, keepdims=True)

    ftrk = torch.from_numpy(np.asarray(x)).half().cuda()
    fdet = torch.from_numpy(np.asarray(y)).half().cuda()#将归一化后的向量 x 和 y 转换为 PyTorch 的 half() 类型（半精度浮点数），并移到 GPU 上处理。
    aff = torch.mm(ftrk, fdet.transpose(0, 1))#是通过矩阵乘法计算的 ftrk 和 fdet 的相似度得分矩阵。
    aff_td = F.softmax(tmp*aff, dim=1)
    aff_dt = F.softmax(tmp*aff, dim=0).transpose(0, 1)

    res_recons_ftrk = torch.mm(aff_td, fdet)#执行矩阵乘法操作。这意味着 aff_td 的每行与 fdet 的每列进行乘法运算，并将结果相加，得到一个形状为 [N, D] 的张量。
    res_recons_fdet = torch.mm(aff_dt, ftrk)

    sim = (torch.mm(ftrk, fdet.transpose(0, 1)) + torch.mm(res_recons_ftrk,
                                                           res_recons_fdet.transpose(0, 1))) / 2
    distances = 1-sim

    distances = distances.detach().cpu().numpy()
    sim = sim.detach().cpu().numpy()#将计算得到的距离 `distances` 和相似度 `sim` 分别转换为 NumPy 数组，并返回作为函数的输出。

    return distances, sim


def split_TD_conflict(pre_matches):

    T_vals, T_indexes, T_counts = better_np_unique(pre_matches[:, 0])
    D_vals, D_indexes, D_counts = better_np_unique(pre_matches[:, 1])

    matches, matches_ind = [], []

    single_idxs = np.where(T_counts == 1)[0]
    for i in single_idxs:
        T_ind = int(T_indexes[i])
        dv = pre_matches[T_ind, 1]
        c = D_counts[np.argwhere(D_vals == dv)]
        if c == 1:

            matches.append(pre_matches[T_ind, :])

            matches_ind.append(T_ind)

    two_idxs = np.where(T_counts == 2)[0]
    for i in two_idxs:
        T_ind0 = int(T_indexes[i][0])
        T_ind1 = int(T_indexes[i][1])
        dv0 = pre_matches[T_ind0, 1]
        dv1 = pre_matches[T_ind1, 1]
        if dv0 == dv1:

            matches.append(pre_matches[T_ind0, :])

            matches_ind.append(T_ind0)
            matches_ind.append(T_ind1)

    conflicts_ind = list(
        set(np.arange(pre_matches.shape[0])) - set(matches_ind))
    conflict_matches = pre_matches[conflicts_ind, :]

    return list(map(tuple, matches)), conflict_matches#这个函数的主要功能是根据一些特定的条件（T 值出现次数和对应的 D 值），将输入的匹配对分成匹配和冲突两部分，并返回它们的列表。


def pre_match_process(motion_results, appearance_results):

    if motion_results[0].shape[0]:
        if appearance_results[0].shape[0]:
            pre_matches = np.vstack((np.insert(motion_results[0], 4, 0, axis=1), np.insert(
                appearance_results[0], 4, 1, axis=1)))
        else:
            pre_matches = np.insert(motion_results[0], 4, 0, axis=1)

        unmatched_tracks = list(set(motion_results[1]).intersection(
            set(appearance_results[1])))
        unmatched_detections = list(set(motion_results[2]).intersection(
            set(appearance_results[2])))
    else:

        pre_matches = appearance_results[0]

        if len(pre_matches) == 0:
            pass
        else:
            pre_matches = np.insert(pre_matches, 4, 1, axis=1)

        unmatched_tracks = appearance_results[1]
        unmatched_detections = appearance_results[2]

    return pre_matches, unmatched_tracks, unmatched_detections


def better_np_unique(arr):

    sort_indexes = np.argsort(arr)
    arr = np.asarray(arr)[sort_indexes]
    vals, first_indexes, _, counts = np.unique(arr,
                                               return_index=True, return_inverse=True, return_counts=True)
    indexes = np.split(sort_indexes, first_indexes[1:])
    for x in indexes:
        x.sort()
    return vals, indexes, counts


def two_round_match(conflicts, alpha_gate):

    if conflicts.shape[0] == 0:
        return [], [], []

    first_round = conflicts[conflicts[:, 2] >= alpha_gate, :]
    matches_a = first_round[first_round[:, 3] == 1, :]
    if len(matches_a) != 0:
        matches_a[:, 4] = 2
    second_round = conflicts[conflicts[:, 2] < alpha_gate, :]
    second_round = second_round[second_round[:, 3] == 0, :]
    if len(second_round) != 0:
        second_round[:, 4] = 3
    second_round = select_pairs(second_round, 0, matches_a[:, 0])

    second_round = select_pairs(second_round, 1, matches_a[:, 1])

    matches_b = second_round[:, :]

    matches_ = np.vstack((matches_a, matches_b))
    matches_ = matches_.astype(np.int_)
    unmatched_tracks_ = list(set(conflicts[:, 0]) - set(matches_[:, 0]))
    unmatched_tracks_ = [int(i) for i in unmatched_tracks_]
    unmatched_detections_ = list(set(conflicts[:, 1]) - set(matches_[:, 1]))
    unmatched_detections_ = [int(i) for i in unmatched_detections_]

    return list(map(tuple, matches_)), unmatched_tracks_, unmatched_detections_#这个函数通过两轮匹配的方式处理输入的冲突数据，根据给定的阈值 alpha_gate 将冲突分成两组并进行匹配。它最终返回匹配的结果以及未匹配的轨迹和检测列表。


def filter_pairs(cost_matrix, gate):
    cost_matrix[cost_matrix > gate] = INFTY_COST

    return cost_matrix


def select_pairs(matches, col_id, pairs):

    for t in pairs:
        ind = np.argwhere(matches[:, col_id] == t)
        if len(ind):
            matches[ind[0], 3] = -1
    matches = matches[matches[:, 3] == 0, :]

    return matches
