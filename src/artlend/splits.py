"""Walk-forward splits by calendar period. Never split at random: a model
trained on 2010 sales must not be scored on 2005 sales."""
import numpy as np


def walk_forward(period, first_test, last_test=None, n_cal=1, min_train=None):
    """Yield (test_period, train_idx, cal_idx, test_idx) with an expanding
    training window.

    For test period t: calibrate on the n_cal periods before t and train on
    everything earlier. `period` is an integer array (e.g. sale year).
    """
    period = np.asarray(period)
    last_test = int(period.max()) if last_test is None else last_test
    for t in range(first_test, last_test + 1):
        test = np.flatnonzero(period == t)
        cal = np.flatnonzero((period >= t - n_cal) & (period < t))
        train = np.flatnonzero(period < t - n_cal)
        if len(test) == 0 or len(cal) == 0 or len(train) == 0:
            continue
        if min_train is not None and len(train) < min_train:
            continue
        yield t, train, cal, test
