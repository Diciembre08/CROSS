import numpy as np

EPS_NORM = 1e-12


def l2_normalize(x, eps=EPS_NORM):
    return x / max(float(np.linalg.norm(x)), eps)


def compute_all_evidence_vectorized(frames_list, M_teacher, canonical_corrs):
    evidence_list = []
    U = len(frames_list)

    utt_means = []
    utt_l2 = []
    for frames in frames_list:
        m = frames.mean(axis=0)
        utt_means.append(m)
        utt_l2.append(l2_normalize(m))

    for u_idx, frames in enumerate(frames_list):
        T_u = frames.shape[0]
        if T_u <= 1:
            evidence_list.append(np.zeros(T_u))
            continue

        m_pu = utt_means[u_idx]
        q_pu = utt_l2[u_idx]

        m_pu_minus = (T_u * m_pu[None, :] - frames) / (T_u - 1)
        norms = np.maximum(np.linalg.norm(m_pu_minus, axis=1), EPS_NORM)
        q_pu_minus = m_pu_minus / norms[:, None]

        delta_x = (q_pu[None, :] - q_pu_minus) / U
        delta_c = delta_x @ M_teacher
        weighted = canonical_corrs[None, :] * delta_c
        evidence_list.append(np.sqrt(np.sum(weighted ** 2, axis=1)))

    return evidence_list
