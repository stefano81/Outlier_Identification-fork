
import json
import os
import pandas as pd
from prov4ml.utils.prov_getters import *
from detection.wlf import compute_wlf
from detection.mahalanobis import compute_mahalanobis
from detection.lof import compute_LOF
from identification.common import get_epochs, get_sample_ground_truth
from identification.common import get_metrics_from_config, get_filtered_metric, get_filtered_metric_full
from configs.run_configs import RunConfig
from configs.paths import CACHE_PATH
from sklearn.metrics import precision_recall_fscore_support
from sklearn import preprocessing

# Identification-stage detector settings. Fixed values inherited from the
# original experiments; principled calibration on clean runs is planned.
WLF_ALPHA = 0.8
MAHA_CONFIDENCE = 0.2
LOF_CONTAMINATION = 0.4


def value_counts(batches_of_indices, thr=2):
    if len(batches_of_indices) == 0:
        return pd.Series([])
    vc = pd.Series(batches_of_indices).value_counts()
    return vc[vc >= thr]


def get_common_outliers(configs : RunConfig, id_exp=None):
    if id_exp is None:
        id_exp = len(os.listdir(f"{CACHE_PATH}/prov/"))-1

    file_path = f"{CACHE_PATH}/prov/IBM_outliers_{id_exp}/provgraph_IBM_outliers.json"

    data = json.load(open(file_path))
    comb = get_metrics_from_config(configs, data)
    cols = range(len(comb.columns ))
    comb.columns = cols
    scaler = preprocessing.StandardScaler()
    comb = scaler.fit_transform(comb)
    comb = pd.DataFrame(comb, columns=cols)

    outlier_values = get_filtered_metric(configs, data, "Outlier").to_numpy()
    indices = get_filtered_metric_full(configs, data, "Indices").reset_index()
    sample_gt = get_sample_ground_truth(indices, outlier_values)

    print("WLF FOR VALUE_COUNTING")
    outliers = compute_wlf(comb.values, configs, alpha=WLF_ALPHA)
    outliers = pd.Series(outliers)
    calculate_value_counting(configs, outliers, indices, sample_gt)

    print("MAHA FOR VALUE_COUNTING")
    outliers = compute_mahalanobis(comb.values, configs, confidence=MAHA_CONFIDENCE)
    outliers = pd.Series(outliers)
    calculate_value_counting(configs, outliers, indices, sample_gt)

    print("LOF FOR VALUE_COUNTING")
    outliers, _ = compute_LOF(comb.values, configs, contamination=LOF_CONTAMINATION)
    outliers = pd.Series(outliers)
    calculate_value_counting(configs, outliers, indices, sample_gt)


def calculate_value_counting(configs : RunConfig, outliers_pred, indices, sample_gt):
    possible_indices = []
    for e in get_epochs(configs):
        outliers_e = outliers_pred[indices["epoch"] == e]
        indices_e = indices[indices["epoch"] == e]
        for o in range(len(outliers_e)):
            if outliers_e.iloc[o] == 1:
                possible_indices += eval(indices_e["value"].iloc[o])

    thr = len(get_epochs(configs)) // 3

    possible_indices = value_counts(possible_indices, thr=thr).index.to_list()
    pred = [1 if i in possible_indices else 0 for i in range(len(sample_gt))]

    print("SAMPLE-LEVEL P/R/F1:\t", precision_recall_fscore_support(sample_gt, pred, average="binary", zero_division=0))
