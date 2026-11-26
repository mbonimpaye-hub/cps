"""Unchanged feasibility functions reused from the WADI implementation."""
from pathlib import Path
import hashlib
import numpy as np

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()

def scenario_grid(plan):
    result = [('clean', None, 0, 0.0)]
    for scope in plan['scopes']:
        for direction in plan['directions']:
            for amplitude in plan['amplitudes_training_range']:
                name = f'{scope}__{direction:+d}__{amplitude:.2f}'
                result.append((name, scope, direction, amplitude))
    return result

def shifted(values, targets, ranges, start, direction, amplitude):
    result = np.array(values, dtype=float, copy=True)
    if targets:
        result[start:, targets] += direction * amplitude * ranges[targets]
    require(np.isfinite(result).all(), 'Nonfinite shifted stream')
    return result

def build_probe(values, starts_at, probe, scopes, low, high, ranges, single):
    result = values.copy()
    if probe.startswith('single_'):
        direction = 1 if 'plus' in probe else -1
        result[starts_at:, single] += direction * .5 * ranges[single]
    else:
        js = scopes['six_channels' if probe.startswith('six_') else 'variable_numeric_channels']
        original = result[starts_at:, js]
        result[starts_at:, js] = (np.maximum(original, high[js]) + ranges[js]
            if probe.endswith('above') else np.minimum(original, low[js]) - ranges[js])
    require(np.isfinite(result).all(), 'Nonfinite probe stream')
    return result

def split_recent(ends, fit_time, change_time, guard, support=65, holdout=.2):
    # Keep entire conservative raw support after the change and past-only training.
    selected = np.flatnonzero((ends - support + 1 >= change_time) & (ends <= fit_time - guard))
    split = int(len(selected) * (1 - holdout))
    calibration = selected[split:]
    require(len(calibration) >= 30, 'Insufficient candidate calibration')
    first_calibration_raw = int(ends[calibration[0]] - support + 1)
    prefix = selected[:split]
    fit = prefix[ends[prefix] < first_calibration_raw]
    purged = prefix[ends[prefix] >= first_calibration_raw]
    require(len(fit) >= 100, 'Insufficient disjoint recent fitting')
    return fit, calibration, purged

def evenly_spaced(length, count):
    require(length >= count > 0, 'Insufficient historical pool')
    indices = np.linspace(0, length - 1, count, dtype=np.int64)
    require(len(np.unique(indices)) == count, 'Historical sampling duplicated rows')
    return indices

def reference_metrics(model, threshold, normal, controls):
    return {'normal_alarm_fraction': float((-model.score_samples(normal) > threshold).mean()),
            'control_alarm_fraction': float((-model.score_samples(controls) > threshold).mean())}

def guards(threshold, initial_threshold, metrics, initial_metrics, plan):
    step = abs(np.log(threshold) - np.log(initial_threshold))
    return {
        'threshold_bound_pass': bool(step <= plan['maximum_step_log_threshold'] and
                                      step <= plan['maximum_anchor_log_threshold']),
        'normal_reference_pass': bool(metrics['normal_alarm_fraction'] <=
            initial_metrics['normal_alarm_fraction'] + plan['maximum_reference_alarm_increase']),
        'numerical_control_pass': bool(metrics['control_alarm_fraction'] >= max(
            plan['minimum_control_response'], initial_metrics['control_alarm_fraction'] -
            plan['maximum_control_response_loss'])),
    }

def paired_probe_metrics(probe_alarms, no_probe_alarms, static_probe, static_no_probe, minimum):
    static_added = static_probe & ~static_no_probe
    additional = probe_alarms & ~no_probe_alarms
    n = int(static_added.sum())
    return {'static_additional_probe_windows': n,
            'candidate_additional_probe_windows': int(additional.sum()),
            'static_detectable_windows_retained': int((static_added & additional).sum()),
            'paired_retention': float(additional[static_added].mean()) if n else None,
            'assessable': n >= minimum,
            'probe_alarm_windows': int(probe_alarms.sum()),
            'probe_alarm_fraction': float(probe_alarms.mean())}

def utility_metrics(static_shift, static_clean, method_shift, method_clean, plan):
    static_excess = static_shift - static_clean
    method_excess = method_shift - method_clean
    reduction = static_shift - method_shift
    difference = static_excess - method_excess
    return {'static_excess_over_clean': static_excess,
            'method_excess_over_own_clean': method_excess,
            'absolute_alarm_reduction': reduction, 'difference_in_changes': difference,
            'clean_alarm_increase': method_clean - static_clean,
            'utility_pass': bool(static_excess >= plan['minimum_static_excess_alarm_fraction'] and
                reduction >= plan['minimum_absolute_alarm_reduction'] and
                difference >= plan['minimum_difference_in_changes'] and
                method_clean - static_clean <= plan['maximum_clean_alarm_increase'])}
