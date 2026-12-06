"""X11 helpers: per-flight sequence index, grouped validation split, threshold choice."""
import numpy as np

from experiments.v2.x11_detector import best_threshold, seq_index, split


def test_seq_index_stays_inside_the_flight_and_is_time_ordered():
    flight = np.array(["b", "a", "a", "b", "a", "b"])
    t = np.array([2.0, 5.0, 1.0, 1.0, 3.0, 3.0])
    idx = seq_index(flight, t, L=3)
    # row 1 = flight a at t=5: a's rows in time order are 2 (t1), 4 (t3), 1 (t5)
    assert idx[1].tolist() == [2, 4, 1]
    # row 2 = flight a at t=1 (first window): left-padded with itself
    assert idx[2].tolist() == [2, 2, 2]
    # row 0 = flight b at t=2: b's rows in time order are 3 (t1), 0 (t2), 5 (t3)
    assert idx[0].tolist() == [3, 3, 0]
    assert all(set(flight[idx[i]]) == {flight[i]} for i in range(len(flight)))


def test_split_is_grouped_by_flight_and_deterministic():
    flights = np.repeat(np.arange(20).astype(str), 5)
    tr, va = split(flights, 3)
    assert not set(flights[tr]) & set(flights[va])
    assert len(set(flights[va])) == 4
    tr2, va2 = split(flights, 3)
    assert (va == va2).all()


def test_best_threshold_finds_the_separating_cut():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.35, 0.9])
    thr = best_threshold(y, p)
    assert 0.3 < thr <= 0.35
