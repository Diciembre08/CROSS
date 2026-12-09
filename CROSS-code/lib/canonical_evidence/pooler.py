import numpy as np

from .evidence import l2_normalize


class CanonicalEvidencePooler:
    def __init__(self, top_fraction=0.25, beta=0.50):
        self.top_fraction = top_fraction
        self.beta = beta

    def pool_utterance(self, frames, evidence):
        T = frames.shape[0]
        mean_vec = frames.mean(axis=0)
        n_top = max(1, int(np.ceil(self.top_fraction * T)))
        order = np.lexsort((np.arange(T), -evidence))
        evidence_vec = frames[order[:n_top]].mean(axis=0)
        if self.beta == 0.0:
            return mean_vec
        return (1 - self.beta) * mean_vec + self.beta * evidence_vec

    def pool_patient(self, frames_list, evidence_list):
        utt_vecs = [
            l2_normalize(self.pool_utterance(f, e))
            for f, e in zip(frames_list, evidence_list)
        ]
        return np.mean(np.stack(utt_vecs, axis=0), axis=0)
