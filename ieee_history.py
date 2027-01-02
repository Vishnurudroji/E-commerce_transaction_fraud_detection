"""Streaming features for the existing IEEE-CIS experiment."""

import numpy as np
import pandas as pd


def prior_activity(frame, seconds, key, prefix):
    """Compare against purchases strictly before this second, never against labels."""
    valid = key.to_numpy() >= 0
    order = np.lexsort((seconds, key.to_numpy()))
    keys = key.to_numpy()[order]
    clock = keys.astype("int64") * (int(seconds.max()) + 604801) + seconds[order]
    left = np.searchsorted(clock, clock)
    prev = np.maximum(left - 1, 0)
    ok = (left > 0) & (keys == keys[prev]) & valid[order]
    amounts = frame.TransactionAmt.to_numpy()[order]
    out = {}

    def save(name, value, mask=ok):
        values = np.full(len(order), -1, dtype="float32")
        values[order[mask]] = value[mask]
        out[prefix + name] = values

    for window in (600, 604800):
        start = np.searchsorted(clock, clock - window)
        save("count_" + str(window), left - start, valid[order])
    save("amount_delta", np.abs(amounts - amounts[prev]))
    save("repeat_amount", amounts == amounts[prev])
    save("previous_gap", clock - clock[prev])
    # Changes in anonymized counts and device fields can flag sudden behaviour shifts.
    for name in ("C1", "C14", "C11", "C13"):
        value = frame[name].to_numpy()[order]
        save(name + "_delta", value - value[prev])
    for name in ("P_emaildomain", "DeviceInfo", "card2", "addr1"):
        values = frame[name].cat.codes.to_numpy()[order]
        missing = frame[name].cat.categories.get_loc("MISSING")
        save(
            name + "_changed",
            values != values[prev],
            ok & (values != missing) & (values[prev] != missing),
        )
    return pd.DataFrame(out, index=frame.index)


def previous_gap(keys, seconds, order, left):
    """Do not carry a last purchase from another entity into a first purchase."""
    prev = np.maximum(left - 1, 0)
    ordered = keys[order]
    ok = (ordered >= 0) & (left > 0) & (ordered == ordered[prev])
    result = np.full(len(order), -1, dtype="int32")
    result[order[ok]] = seconds[order[ok]] - seconds[order[prev[ok]]]
    return result
