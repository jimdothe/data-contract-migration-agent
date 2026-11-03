"""Token-scheduler mechanics, not generated benchmark questions or model outputs."""

import copy

import pytest

from dcma.nlq.token_accounting import ObservedTokenEstimator


def test_first_request_is_a_conservative_full_byte_reservation():
    estimator = ObservedTokenEstimator()
    messages = [{"role": "user", "content": "a" * 3000}]
    assert estimator.estimate(messages) > 3000
    assert estimator.mode == "full_utf8_bound"


def test_observed_prefix_does_not_recharge_historical_bytes_as_tokens():
    estimator = ObservedTokenEstimator()
    prefix = [{"role": "user", "content": "x" * 24000}]
    estimator.observe(prefix, 6000)
    messages = prefix + [{"role": "assistant", "content": "metadata fixture"}]
    measured_reservation = estimator.estimate(messages)
    assert 6000 < measured_reservation < 7000
    assert estimator.mode == "observed_prefix_utf8_suffix_bound"
    # A run that has used 35k/60k tokens retains room for this measured prefix.
    assert 60000 - 35000 - measured_reservation >= 2400


@pytest.mark.parametrize("mutation", ["edit", "remove", "reorder", "metadata"])
def test_changed_history_falls_back_to_full_byte_bound(mutation):
    messages = [
        {"role": "system", "content": "a" * 5000},
        {"role": "user", "content": "b" * 5000},
    ]
    estimator = ObservedTokenEstimator()
    estimator.observe(messages, 100)
    changed = copy.deepcopy(messages)
    if mutation == "edit":
        changed[0]["content"] += "changed"
    elif mutation == "remove":
        changed.pop()
    elif mutation == "reorder":
        changed.reverse()
    else:
        changed[0]["other"] = "changed"
    assert estimator.estimate(changed) > 5000
    assert estimator.mode == "full_utf8_bound"


def test_anchor_is_an_immutable_snapshot_not_a_reference_to_messages():
    estimator = ObservedTokenEstimator()
    messages = [{"role": "user", "content": "x" * 5000}]
    estimator.observe(messages, 100)
    messages[0]["content"] = "y" * 6000
    assert estimator.estimate(messages) > 6000
    assert estimator.mode == "full_utf8_bound"


def test_unicode_suffix_uses_utf8_bytes_not_character_length():
    prefix = [{"role": "system", "content": "fixture"}]
    estimator = ObservedTokenEstimator()
    estimator.observe(prefix, 100)
    assert estimator.estimate(prefix + [{"role": "user", "content": "測" * 1000}]) > 3100


@pytest.mark.parametrize("value", [True, -1, 1.5, None])
def test_invalid_observation_resets_anchor(value):
    estimator = ObservedTokenEstimator()
    messages = [{"role": "user", "content": "x" * 5000}]
    estimator.observe(messages, 100)
    with pytest.raises(ValueError):
        estimator.observe(messages, value)
    assert estimator.estimate(messages) > 5000


def test_cache_hits_are_not_subtracted_from_total_prompt_tokens():
    estimator = ObservedTokenEstimator()
    messages = [{"role": "user", "content": "fixture"}]
    estimator.observe(messages, 1000)
    assert estimator.estimate(messages) >= 1000


def test_key_order_does_not_change_the_snapshot_but_content_changes_do():
    estimator = ObservedTokenEstimator()
    estimator.observe([{"role": "user", "content": "fixture"}], 10)
    estimator.estimate([{"content": "fixture", "role": "user"}])
    assert estimator.mode == "observed_prefix_utf8_suffix_bound"


def test_no_nonfinite_or_nonobject_messages_are_accepted():
    estimator = ObservedTokenEstimator()
    with pytest.raises(TypeError):
        estimator.estimate(["not an object"])
    with pytest.raises(ValueError):
        estimator.estimate([{"role": "user", "content": float("nan")}])
