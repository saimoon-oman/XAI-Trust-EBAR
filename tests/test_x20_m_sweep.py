"""X20: each M is its own approved configuration with one seed (new seed rule)."""
from audit import ebar
from experiments.v2.x20_m_sweep import MS, m_configs

T0 = 1_780_000_000_000


def test_m_configs_distinct_and_deterministic():
    cfg0 = ebar.explainer_config(M=32, h_bg="ab" * 32, lib_hash="t", valid_from_ms=T0, valid_to_ms=T0 + 10**8,
                                 seed_rule=ebar.SEED_RULE_V2)
    a, b = m_configs(cfg0), m_configs(cfg0)
    assert [m for m, *_ in a] == list(MS)
    assert a == b
    assert len({cid for _, _, cid, _ in a}) == len(MS)
    assert all(c["M"] == m and c["hBg"] == cfg0["hBg"] and c["seedRule"] == ebar.SEED_RULE_V2 for m, c, _, _ in a)
    assert a[0][2] == ebar.cfg_id(cfg0)                     # M = 32 is the E1 configuration itself
