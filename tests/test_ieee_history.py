import numpy as np
import pandas as pd

from ieee_history import prior_activity


def test_history_excludes_same_second_other_entities_and_unknown_keys():
    times = np.array([1, 1, 2, 3, 601, 602, 603, 604], dtype="int32")
    key = pd.Series([1, 1, 2, 2, 1, 1, -1, -1], dtype="int32")
    frame = pd.DataFrame({"TransactionAmt": [5, 10, 20, 30, 40, 40, 1, 1]})
    for c in ["C1", "C14", "C11", "C13"]:
        frame[c] = np.arange(len(key))
    for c in ["P_emaildomain", "DeviceInfo", "card2", "addr1"]:
        frame[c] = pd.Categorical(["A", "A", "B", "C", "MISSING", "A", "A", "B"])
    result = prior_activity(frame, times, key, "x_")
    assert result.x_count_600.tolist() == [0, 0, 0, 1, 2, 1, -1, -1]
    assert result.x_previous_gap.tolist() == [-1, -1, -1, 1, 600, 1, -1, -1]
    assert result.x_repeat_amount.iloc[5] == 1
    assert result.x_DeviceInfo_changed.iloc[3] == 1
    assert result.x_DeviceInfo_changed.iloc[5] == -1
    prefix = prior_activity(frame.iloc[:5], times[:5], key.iloc[:5], "x_")
    pd.testing.assert_frame_equal(prefix, result.iloc[:5])


def test_first_event_has_no_gap_even_if_another_entity_has_a_later_purchase():
    from ieee_history import previous_gap

    keys = np.array([0, 1, 1, 0])
    seconds = np.array([1, 5, 5, 900000])
    order = np.array([0, 3, 1, 2])
    left = np.array([0, 1, 2, 2])
    assert previous_gap(keys, seconds, order, left).tolist() == [-1, -1, -1, 899999]
