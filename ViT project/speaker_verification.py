import copy
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import torch
from numpy import dot
from numpy.linalg import norm
import charts
from sklearn.metrics import roc_curve


class Speaker:
    def __init__(self, spk_id):
        self.spk_id = spk_id
        self.tp = 0
        self.fn = 0
        self.tn = 0
        self.fp = 0
        self.cos_pos = []
        self.cos_neg = []

    def update(self, tp, fn, tn, fp, pos_cos, false_cos):
        self.tp += tp
        self.fn += fn
        self.tn += tn
        self.fp += fp
        self.cos_pos += list(pos_cos)
        self.cos_neg += list(false_cos)


class SpeakerVerification:

    def __init__(self, model):
        self.model = model
        self.acceptance_threshold = 0.5

    def compute_eer(self, cosine_similarity_matrix, lab_cat):
        all_cos = []
        all_labs = []
        for i in range(cosine_similarity_matrix.shape[0]):
            index_true = lab_cat[i]
            all_index_true = np.where(lab_cat == index_true)[0]
            labs = np.zeros((cosine_similarity_matrix.shape[0]))
            labs[all_index_true] = 1
            all_labs.append(labs)
            cos = cosine_similarity_matrix[i, :]
            all_cos.append(cos)

        embs_cat = np.concatenate(tuple(all_cos), axis=0)
        lab_cat = np.concatenate(tuple(all_labs), axis=0)

        fpr, tpr, threshold = roc_curve(lab_cat, embs_cat, pos_label=1)
        fnr = 1 - tpr
        eer_threshold = float(threshold[np.nanargmin(np.absolute((fnr - fpr)))])
        EER_fpr = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
        EER_fnr = fnr[np.nanargmin(np.absolute((fnr - fpr)))]
        avg_err = (EER_fpr + EER_fnr) / 2

        print(f"EER threshold: {round(eer_threshold, 4)}")
        print(f"EER: {round(EER_fpr, 4)} - {round(EER_fnr, 4)} AVG: {round(avg_err, 4)}")
        self.acceptance_threshold = eer_threshold

        return avg_err

    def evaluate(self, loader):

        self.model.eval()
        self.model.return_embeddings = True

        embeddings = []
        label_spks = []

        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch, y_batch = X_batch.to("cuda"), y_batch.to("cuda")
                batch_embeddings = self.model(X_batch)
                embeddings.append(batch_embeddings)
                label_spks.append(y_batch)

        embs_cat = torch.cat(embeddings, dim=0).detach().cpu().numpy()
        lab_cat = torch.cat(label_spks, dim=0).detach().cpu().numpy()

        cosine_similarity_matrix = cosine_similarity(embs_cat, embs_cat)
        eer = self.compute_eer(cosine_similarity_matrix, lab_cat)
        charts.plot_cos_sim_matrix(cosine_similarity_matrix)
        spk_cos = self.spk_cos(cosine_similarity_matrix, lab_cat)

        self.overall_stats(spk_cos)

        self.model.return_embeddings = False

        return eer


    def overall_stats(self, spk_cos: dict[Speaker]):
        tp = 0
        fn = 0
        tn = 0
        fp = 0
        cos_pos = []
        cos_neg = []
        for spk in spk_cos.values():
            tp += spk.tp
            fn += spk.fn
            tn += spk.tn
            fp += spk.fp
            cos_pos += spk.cos_pos
            cos_neg += spk.cos_neg

        total_samples = (tp + tn + fp + fn)
        accuracy = (tp + tn) / total_samples
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        avg_pos_cos = np.mean(np.asarray(cos_pos))
        avg_cos_neg = np.mean(np.asarray(cos_neg))

        #fpr, tpr, threshold = roc_curve(y, y_pred, pos_label=1)
        #fnr = 1 - tpr
        #eer_threshold = threshold[np.nanargmin(np.absolute((fnr - fpr)))]

        print(f'Accuracy: {round(accuracy, 4)}\nPrecsion: {round(precision, 4)}'
              f'\nRecall: {round(recall, 4)}\nTrue positive: {round(tp / total_samples, 4)}'
              f'\nTrue negative: {round(tn / total_samples, 4)}\nFalse positive: {round(fp / total_samples, 4)}'
              f'\nFalse negtaive: {round(fn / total_samples, 4)}\nAvg cos positive: {round(avg_pos_cos, 4)}'
              f'\nAvg cos negative: {round(avg_cos_neg, 4)}')



    def spk_cos(self, cosine_similarity_matrix, lab_cat):
        spk_cos = {}
        for i in range(cosine_similarity_matrix.shape[0]):
            index_true = lab_cat[i]
            if index_true not in spk_cos:
                spk_cos[index_true] = Speaker(index_true)
            all_index_true = np.where(lab_cat == index_true)[0]
            true_cos = cosine_similarity_matrix[i, all_index_true]
            index_same = np.where(true_cos > 0.9999)[0]
            true_cos = np.delete(true_cos, index_same)
            true_positive = np.where(true_cos >= self.acceptance_threshold)[0].shape[0]
            false_negative = np.where(true_cos < self.acceptance_threshold)[0].shape[0]

            all_index_false = np.where(lab_cat != index_true)
            false_cos = cosine_similarity_matrix[i, all_index_false][0]

            false_positive = np.where(false_cos >= self.acceptance_threshold)[0].shape[0]
            true_negative = np.where(false_cos < self.acceptance_threshold)[0].shape[0]
            spk_cos[index_true].update(true_positive, false_negative, true_negative, false_positive, true_cos, false_cos)

        return spk_cos
