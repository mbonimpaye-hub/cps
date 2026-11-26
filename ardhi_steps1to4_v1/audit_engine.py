"""Causal, in-memory adaptation lifecycle. No dataset or evaluation labels imported."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from collections import deque
from enum import Enum
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Callable


class State(str, Enum):
    ACTIVE = 'active'
    SHADOW = 'shadow'
    PROBATION = 'probation'


@dataclass(frozen=True)
class Observation:
    """Inclusive raw support [start, end]; times are integer source-clock ticks."""
    sample_id: str
    start: int
    end: int
    features: tuple[float, ...]

    def __post_init__(self):
        if not self.sample_id or type(self.start) is not int or type(self.end) is not int:
            raise ValueError('Require an ID and integer timestamps')
        if self.start > self.end:
            raise ValueError('Invalid raw support')
        object.__setattr__(self, 'features', tuple(self.features))
        if not self.features or not all(math.isfinite(v) for v in self.features):
            raise ValueError('Features must be finite and nonempty')


@dataclass(frozen=True)
class Admission:
    decision: str
    evidence_available: bool = True
    reason: str = ''

    def __post_init__(self):
        if self.decision not in ('admit', 'quarantine', 'reject'):
            raise ValueError('Invalid admission decision')


@dataclass(frozen=True)
class Snapshot:
    """Immutable serialized detector plus threshold; model bytes belong to trusted code."""
    artifact: bytes
    threshold: float

    def __post_init__(self):
        if not isinstance(self.artifact, bytes):
            raise ValueError('Model artifact must be immutable bytes')
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError('Require finite positive threshold')

    @property
    def digest(self):
        return sha256(self.artifact + float(self.threshold).hex().encode()).hexdigest()


@dataclass(frozen=True)
class Reference:
    features: tuple[float, ...]
    expected_alarm: bool

    def __post_init__(self):
        object.__setattr__(self, 'features', tuple(self.features))
        if not self.features or not all(math.isfinite(v) for v in self.features):
            raise ValueError('Reference features must be finite')
        if type(self.expected_alarm) is not bool:
            raise ValueError('Reference expectation must be boolean')


@dataclass(frozen=True)
class Config:
    history_ticks: int = 14400
    training_guard_ticks: int = 60
    min_training_windows: int = 100
    max_training_windows: int = 1440
    shadow_ticks: int = 3600
    probation_ticks: int = 3600
    min_shadow_windows: int = 100
    min_probation_windows: int = 100
    cooldown_ticks: int = 3600
    max_step_log_threshold: float = 0.10
    max_anchor_log_threshold: float = 0.25
    max_reference_alarm_increase: float = 0.005
    max_control_recall_loss: float = 0.0
    minimum_control_recall: float = 1.0
    max_shadow_alarm_increase: float = 0.005
    max_shadow_disagreement: float = 0.10
    min_shadow_alarm_reduction: float = 0.001
    max_probation_alarm_increase: float = 0.01
    max_probation_disagreement: float = 0.10

    def __post_init__(self):
        for name in ('history_ticks', 'min_training_windows', 'max_training_windows',
                     'shadow_ticks', 'probation_ticks', 'min_shadow_windows',
                     'min_probation_windows'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'Invalid {name}')
        for name in ('training_guard_ticks', 'cooldown_ticks'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f'Invalid {name}')
        if self.min_training_windows > self.max_training_windows:
            raise ValueError('Training minimum exceeds maximum')
        for name in ('max_step_log_threshold', 'max_anchor_log_threshold'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'Invalid {name}')
        for name in ('max_reference_alarm_increase', 'max_control_recall_loss',
                     'minimum_control_recall', 'max_shadow_alarm_increase',
                     'max_shadow_disagreement', 'min_shadow_alarm_reduction',
                     'max_probation_alarm_increase', 'max_probation_disagreement'):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'Invalid {name}')


@dataclass
class Candidate:
    version: int
    parent: Snapshot
    snapshot: Snapshot
    created_at: int
    training: tuple[Observation, ...]
    reference_metrics: dict
    pairs: list[tuple[bool, bool]] = field(default_factory=list)
    promoted_at: int | None = None
    evidence_valid: bool = True


def pair_metrics(pairs):
    n = len(pairs)
    if not n:
        return {'windows': 0}
    return {'windows': n,
            'parent_alarm_fraction': sum(a for a, b in pairs) / n,
            'candidate_alarm_fraction': sum(b for a, b in pairs) / n,
            'disagreement': sum(a != b for a, b in pairs) / n}


class Governance:
    """Trusted scorer/trainer callbacks; admit decisions may depend on compromised data.

    observe() scores with the active version FIRST. Transitions affect subsequent
    calls. propose() may be called only after observation at the current watermark.
    Windows used for this candidate's shadow cannot train that candidate.
    """
    def __init__(self, initial: Snapshot, scorer: Callable, references=(), config=None):
        self.config = config or Config()
        self._active = initial
        self._anchor = initial
        self._scorer = scorer
        self._references = tuple(references)
        self._state = State.ACTIVE
        self._candidate = None
        self._watermark = None
        self._dimension = None
        self._seen = set()
        self._buffer = deque()
        self._consumed = set()
        self._blocked_until = -math.inf
        self._next_update_at = -math.inf
        self._next_version = 1
        self._active_version = 0
        self._parent_version = None
        self._events = []
        self._versions = {0: initial}
        self._emit('initialized', snapshot=initial.digest)

    @property
    def active(self):
        return self._active

    @property
    def state(self):
        return self._state

    @property
    def events(self):
        return tuple(json.loads(json.dumps(self._events)))

    def _emit(self, event, **fields):
        self._events.append({'sequence': len(self._events), 'time': self._watermark,
                             'event': event, 'active_version': self._active_version,
                             **fields})

    def _alarm(self, snapshot, features):
        value = float(self._scorer(snapshot, features))
        if not math.isfinite(value):
            raise ValueError('Nonfinite detector score')
        return value, value > snapshot.threshold

    def _reference_check(self, parent, candidate):
        normals = [r for r in self._references if not r.expected_alarm]
        controls = [r for r in self._references if r.expected_alarm]
        if not normals or not controls:
            return False, {'reason': 'missing_normal_or_control_reference'}
        def rate(snapshot, cases):
            return sum(self._alarm(snapshot, r.features)[1] for r in cases) / len(cases)
        pnormal, cnormal = rate(parent, normals), rate(candidate, normals)
        precall, crecall = rate(parent, controls), rate(candidate, controls)
        metrics = dict(parent_normal_alarm=pnormal, candidate_normal_alarm=cnormal,
                       parent_control_recall=precall, candidate_control_recall=crecall,
                       normal_windows=len(normals), control_windows=len(controls))
        c = self.config
        ok = (cnormal <= pnormal + c.max_reference_alarm_increase
              and crecall >= precall - c.max_control_recall_loss
              and crecall >= c.minimum_control_recall)
        return ok, metrics

    def observe(self, observation: Observation, admission: Admission):
        o = observation
        if self._watermark is not None and o.end <= self._watermark:
            raise ValueError('Observation ends must strictly increase')
        if o.sample_id in self._seen:
            raise ValueError('Duplicate observation ID')
        if self._dimension is not None and len(o.features) != self._dimension:
            raise ValueError('Feature dimension changed')
        # Validate scores before committing this observation.
        score, alarm = self._alarm(self._active, o.features)
        pair = None
        shadow_error = None
        cand = self._candidate
        if cand is not None:
            boundary = cand.created_at if self._state == State.SHADOW else cand.promoted_at
            deadline = boundary + (self.config.shadow_ticks if self._state == State.SHADOW
                                   else self.config.probation_ticks)
            if o.start > boundary and o.end <= deadline:
                try:
                    pair = (self._alarm(cand.parent, o.features)[1],
                            self._alarm(cand.snapshot, o.features)[1])
                except Exception as error:
                    # Shadow failures cannot interrupt a valid active prediction.
                    cand.evidence_valid = False
                    shadow_error = type(error).__name__
        self._watermark = o.end
        self._dimension = len(o.features)
        self._seen.add(o.sample_id)
        predicted_version = self._active_version
        self._emit('prediction', sample_id=o.sample_id, score=score, alarm=alarm,
                   threshold=self._active.threshold, raw_start=o.start, raw_end=o.end)
        if shadow_error is not None:
            self._emit('evaluation_error', candidate_version=cand.version,
                       error=shadow_error)
        if pair is not None:
            cand.pairs.append(pair)
            cand.evidence_valid &= admission.evidence_available
        if cand is not None:
            self._advance()
        effective = admission.decision
        if not admission.evidence_available or o.start <= self._blocked_until:
            effective = 'quarantine'
        if effective == 'admit':
            self._buffer.append(o)
        self._emit('admission', sample_id=o.sample_id, requested=admission.decision,
                   effective=effective, evidence_available=admission.evidence_available,
                   reason=admission.reason)
        self._prune()
        return {'sample_id': o.sample_id, 'time': o.end, 'score': score, 'alarm': alarm,
                'version_used': predicted_version, 'threshold_used': self._versions[
                    predicted_version].threshold, 'admission': effective,
                'state_after': self._state.value}

    def _prune(self):
        cutoff = self._watermark - self.config.training_guard_ticks - self.config.history_ticks
        while self._buffer and self._buffer[0].end <= cutoff:
            self._buffer.popleft()
        while len(self._buffer) > self.config.max_training_windows * 2:
            self._buffer.popleft()

    def propose(self, trainer: Callable[[Snapshot, tuple[Observation, ...]], Snapshot]):
        if self._watermark is None:
            raise ValueError('Observe data before proposing')
        if self._state != State.ACTIVE or self._watermark < self._next_update_at:
            self._emit('update_deferred', reason='lifecycle_or_cooldown')
            return False
        c = self.config
        cutoff = self._watermark - c.training_guard_ticks
        training = tuple(o for o in self._buffer
                         if cutoff - c.history_ticks < o.end <= cutoff
                         and o.start > self._blocked_until
                         and o.sample_id not in self._consumed)[-c.max_training_windows:]
        if len(training) < c.min_training_windows:
            self._emit('update_deferred', reason='insufficient_training', windows=len(training))
            return False
        # Consume even if fitting fails or candidate is rejected: no immediate retries
        # on the same evidence. Future proposals require newly admitted windows.
        self._consumed.update(o.sample_id for o in training)
        self._buffer = deque(o for o in self._buffer if o.sample_id not in self._consumed)
        self._next_update_at = self._watermark + c.cooldown_ticks
        version = self._next_version
        self._next_version += 1
        self._emit('training_started', candidate_version=version,
                   training_ids=[o.sample_id for o in training],
                   training_last_end=max(o.end for o in training))
        try:
            snapshot = trainer(self._active, training)
            if not isinstance(snapshot, Snapshot):
                raise ValueError('Trainer must return Snapshot')
            if snapshot.digest == self._active.digest:
                self._emit('candidate_rejected', candidate_version=version, reason='no_change')
                return False
            step = abs(math.log(snapshot.threshold) - math.log(self._active.threshold))
            anchor = abs(math.log(snapshot.threshold) - math.log(self._anchor.threshold))
            if step > c.max_step_log_threshold or anchor > c.max_anchor_log_threshold:
                self._emit('candidate_rejected', candidate_version=version,
                           reason='threshold_bound', step=step, anchor=anchor)
                return False
            reference_ok, metrics = self._reference_check(self._active, snapshot)
            if not reference_ok:
                self._emit('candidate_rejected', candidate_version=version,
                           reason='reference_guard', metrics=metrics)
                return False
        except Exception as error:
            self._emit('candidate_rejected', candidate_version=version,
                       reason='trainer_or_reference_error', error=type(error).__name__)
            return False
        self._versions[version] = snapshot
        self._candidate = Candidate(version, self._active, snapshot, self._watermark,
                                    training, metrics)
        self._state = State.SHADOW
        self._emit('shadow_started', candidate_version=version,
                   candidate_digest=snapshot.digest,
                   deadline=self._watermark + c.shadow_ticks, reference_metrics=metrics)
        return True

    def _advance(self):
        cand, c = self._candidate, self.config
        if self._state == State.SHADOW:
            if self._watermark < cand.created_at + c.shadow_ticks:
                return
            m = pair_metrics(cand.pairs)
            ok = (cand.evidence_valid and m['windows'] >= c.min_shadow_windows)
            if ok:
                reduction = m['parent_alarm_fraction'] - m['candidate_alarm_fraction']
                ok = (m['candidate_alarm_fraction'] <= m['parent_alarm_fraction']
                      + c.max_shadow_alarm_increase
                      and m['disagreement'] <= c.max_shadow_disagreement
                      and reduction >= c.min_shadow_alarm_reduction)
            if not ok:
                self._emit('candidate_rejected', candidate_version=cand.version,
                           reason='shadow_guard', evidence_valid=cand.evidence_valid, metrics=m)
                self._candidate = None
                self._state = State.ACTIVE
                return
            self._parent_version = self._active_version
            self._active = cand.snapshot
            self._active_version = cand.version
            cand.promoted_at = self._watermark
            cand.pairs = []
            cand.evidence_valid = True
            self._state = State.PROBATION
            self._emit('promoted', candidate_version=cand.version, metrics=m,
                       probation_deadline=self._watermark + c.probation_ticks)
        elif self._state == State.PROBATION:
            if self._watermark < cand.promoted_at + c.probation_ticks:
                return
            m = pair_metrics(cand.pairs)
            ok = cand.evidence_valid and m['windows'] >= c.min_probation_windows
            if ok:
                ok = (m['candidate_alarm_fraction'] <= m['parent_alarm_fraction']
                      + c.max_probation_alarm_increase
                      and m['disagreement'] <= c.max_probation_disagreement)
            if ok:
                self._emit('probation_completed', candidate_version=cand.version, metrics=m)
                self._candidate = None
                self._state = State.ACTIVE
                self._next_update_at = self._watermark + c.cooldown_ticks
            else:
                self._rollback('probation_guard', m)

    def _rollback(self, reason, metrics):
        cand = self._candidate
        self._active = cand.parent
        self._active_version = self._parent_version
        # Purge all queued evidence and guard raw overlap with the rollback time.
        # Consumed training IDs remain excluded permanently within this run.
        self._blocked_until = self._watermark
        self._buffer.clear()
        self._state = State.ACTIVE
        self._candidate = None
        self._next_update_at = self._watermark + self.config.cooldown_ticks
        self._emit('rolled_back', rejected_version=cand.version, reason=reason,
                   metrics=metrics, blocked_raw_through=self._blocked_until,
                   restored_digest=self._active.digest)

    def export(self, directory):
        """New-directory export. It is an audit bundle, not a resumable checkpoint."""
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=False)
        (destination / 'events.jsonl').write_text(''.join(
            json.dumps(e, allow_nan=False) + '\n' for e in self._events))
        (destination / 'config.json').write_text(json.dumps(asdict(self.config), indent=2)+'\n')
        for version, snapshot in self._versions.items():
            (destination / f'model_{version}.bin').write_bytes(snapshot.artifact)
        (destination / 'versions.json').write_text(json.dumps({
            str(v): {'threshold': s.threshold, 'sha256': s.digest}
            for v, s in self._versions.items()}, indent=2)+'\n')
        (destination / 'status.json').write_text(json.dumps({
            'state': self.state.value, 'active_version': self._active_version,
            'watermark': self._watermark, 'resumable': False,
            'security_validated': False}, indent=2)+'\n')
