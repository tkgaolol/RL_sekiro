"""First-life combat metrics from pre-refill memory snapshots."""

from collections import Counter
from statistics import median

from src import config


OUTCOMES = ('player_death', 'player_refill', 'phase_complete', 'time_limit')


def _pct(part, whole):
    return 100.0 * part / whole


class BattleMetrics:
    def __init__(self, initial, *, model, round_number, attempt, time_limit=60.0):
        player, boss = initial['player'], initial['boss']
        self.model = model
        self.round_number = round_number
        self.attempt = attempt
        self.time_limit = time_limit
        self.player_max_hp = player['max_hp']
        self.boss_max_hp = boss['max_hp']
        self.player_max_posture = player['max_posture']
        self.boss_max_posture = boss['max_posture']
        self.initial = self._snapshot(initial)
        self.last = self.initial.copy()
        self.end = self.initial.copy()
        self.elapsed_seconds = 0.0
        self.steps = 0
        self.first_player_damage_seconds = None
        self.first_boss_damage_seconds = None
        self.first_damage_side = None
        self.boss_damage = 0
        self.player_damage = 0
        self.boss_min_hp = boss['hp']
        self.boss_max_posture_seen = boss['posture']
        self.player_max_posture_seen = player['posture']
        self.boss_refill_events = []
        self.perfect_deflects = 0
        self.proposed_actions = Counter()
        self.executed_actions = Counter()
        self.rewrites = 0
        self.end_reason = None

    @staticmethod
    def _snapshot(state):
        return {f'{role}_{field}': state[role][field]
                for role in ('player', 'boss')
                for field in ('hp', 'posture')}

    def observe(self, info, *, proposed_action, executed_action, duration_seconds):
        if self.end_reason is not None:
            raise RuntimeError('Battle already ended')
        if duration_seconds < 0:
            raise ValueError('Negative combat duration')
        observed = self._snapshot(info['combat_state'])
        self.elapsed_seconds += duration_seconds
        self.steps += 1
        self.end = observed
        self.proposed_actions[proposed_action] += 1
        self.executed_actions[executed_action] += 1
        self.rewrites += proposed_action != executed_action

        player_delta = max(0, self.last['player_hp'] - observed['player_hp'])
        boss_delta = max(0, self.last['boss_hp'] - observed['boss_hp'])
        self.player_damage += player_delta
        self.boss_damage += boss_delta
        if player_delta and self.first_player_damage_seconds is None:
            self.first_player_damage_seconds = self.elapsed_seconds
        if boss_delta and self.first_boss_damage_seconds is None:
            self.first_boss_damage_seconds = self.elapsed_seconds
        if self.first_damage_side is None and (player_delta or boss_delta):
            self.first_damage_side = ('simultaneous' if player_delta and boss_delta else
                                      'player_hit_boss' if boss_delta else 'boss_hit_player')

        self.boss_min_hp = min(self.boss_min_hp, observed['boss_hp'])
        self.boss_max_posture_seen = max(self.boss_max_posture_seen, observed['boss_posture'])
        self.player_max_posture_seen = max(self.player_max_posture_seen, observed['player_posture'])
        self.perfect_deflects += int(info['reward_components']['perfect_deflect'] > 0)
        if info['boss_refilled']:
            self.boss_refill_events.append({'time_seconds': self.elapsed_seconds,
                                            'hp_before': observed['boss_hp'],
                                            'posture_before': observed['boss_posture']})

        # The environment has already written refills by the time step() returns.
        # Its combat_state in info is the pre-write snapshot, while the next step
        # begins from the refilled baseline.
        self.last = observed.copy()
        if info['player_refilled']:
            self.last['player_hp'] = self.player_max_hp
            self.last['player_posture'] = 0
        if info['boss_refilled']:
            self.last['boss_hp'] = self.boss_max_hp
            self.last['boss_posture'] = 0

        if observed['player_hp'] <= 0:
            self.end_reason = 'player_death'
        elif info['player_refilled']:
            self.end_reason = 'player_refill'
        elif info.get('phase_complete') or (observed['boss_hp'] <= 0 and
                                            not info['boss_refilled']):
            self.end_reason = 'phase_complete'
        elif self.time_limit is not None and self.elapsed_seconds >= self.time_limit:
            self.end_reason = 'time_limit'
        return self.end_reason

    def result(self):
        if self.end_reason not in OUTCOMES:
            raise RuntimeError('Battle has no valid endpoint')
        end_boss_hp_pct = _pct(self.end['boss_hp'], self.boss_max_hp)
        return {
            'model': self.model, 'round': self.round_number, 'attempt': self.attempt,
            'end_reason': self.end_reason, 'duration_seconds': self.elapsed_seconds,
            'steps': self.steps, 'start': self.initial, 'end_pre_refill': self.end,
            'maxima': {'player_hp': self.player_max_hp, 'boss_hp': self.boss_max_hp,
                       'player_posture': self.player_max_posture,
                       'boss_posture': self.boss_max_posture},
            'first_player_damage_seconds': self.first_player_damage_seconds,
            'first_boss_damage_seconds': self.first_boss_damage_seconds,
            'first_damage_side': self.first_damage_side or 'neither',
            'boss_hp_at_first_life_end_pct': (end_boss_hp_pct if self.end_reason in
                                               ('player_death', 'player_refill') else None),
            'boss_hp_at_time_limit_pct': (end_boss_hp_pct if self.end_reason == 'time_limit'
                                           else None),
            'boss_hp_at_end_pct': end_boss_hp_pct,
            'boss_min_hp_pct': _pct(self.boss_min_hp, self.boss_max_hp),
            'boss_peak_posture_pct': _pct(self.boss_max_posture_seen, self.boss_max_posture),
            'player_peak_posture_pct': _pct(self.player_max_posture_seen, self.player_max_posture),
            'boss_cumulative_damage_pct': _pct(self.boss_damage, self.boss_max_hp),
            'player_cumulative_damage_pct': _pct(self.player_damage, self.player_max_hp),
            'perfect_deflects': self.perfect_deflects,
            'boss_refill_count': len(self.boss_refill_events),
            'boss_refill_events': self.boss_refill_events,
            'proposed_actions': dict(self.proposed_actions),
            'executed_actions': dict(self.executed_actions),
            'action_rewrites': self.rewrites,
            'action_rewrite_pct': _pct(self.rewrites, self.steps),
        }


def summarize(battles, attempts, model_names):
    """Aggregate completed battles only; report technical attempts separately."""
    results = {}
    for model in model_names:
        rows = [row for row in battles if row['model'] == model]
        failures = [row for row in attempts if row['model'] == model and
                    row['status'] == 'technical_interruption']
        actions = Counter({action: 0 for action in config.ACTION_NAMES})
        proposals = Counter({action: 0 for action in config.ACTION_NAMES})
        for row in rows:
            actions.update(row['executed_actions'])
            proposals.update(row['proposed_actions'])
        total_actions = sum(actions.values())
        total_time = sum(row['duration_seconds'] for row in rows)

        def timed_metric(key):
            occurred = [row[key] for row in rows if row[key] is not None]
            return {'events': len(occurred),
                    'battle_pct': _pct(len(occurred), len(rows)) if rows else None,
                    'median_seconds': median(occurred) if occurred else None}

        results[model] = {
            'completed_battles': len(rows), 'technical_interruptions': len(failures),
            'end_reasons': {outcome: sum(row['end_reason'] == outcome for row in rows)
                            for outcome in OUTCOMES},
            'first_player_damage': timed_metric('first_player_damage_seconds'),
            'first_boss_damage': timed_metric('first_boss_damage_seconds'),
            'first_damage_side': {side: sum(row['first_damage_side'] == side for row in rows)
                                  for side in ('player_hit_boss', 'boss_hit_player',
                                               'simultaneous', 'neither')},
            'median_boss_hp_at_first_life_end_pct': _median_present(
                row['boss_hp_at_first_life_end_pct'] for row in rows),
            'median_boss_hp_at_time_limit_pct': _median_present(
                row['boss_hp_at_time_limit_pct'] for row in rows),
            'median_boss_peak_posture_pct': _median_present(
                row['boss_peak_posture_pct'] for row in rows),
            'median_boss_cumulative_damage_pct': _median_present(
                row['boss_cumulative_damage_pct'] for row in rows),
            'median_boss_min_hp_pct': _median_present(
                row['boss_min_hp_pct'] for row in rows),
            'median_player_cumulative_damage_pct': _median_present(
                row['player_cumulative_damage_pct'] for row in rows),
            'median_player_peak_posture_pct': _median_present(
                row['player_peak_posture_pct'] for row in rows),
            'median_duration_seconds': _median_present(row['duration_seconds'] for row in rows),
            'perfect_deflect_total': sum(row['perfect_deflects'] for row in rows),
            'perfect_deflect_battles': sum(row['perfect_deflects'] > 0 for row in rows),
            'perfect_deflect_battle_pct': (_pct(sum(row['perfect_deflects'] > 0 for row in rows),
                                             len(rows)) if rows else None),
            'boss_refill_battles': sum(row['boss_refill_count'] > 0 for row in rows),
            'boss_refill_battle_pct': (_pct(sum(row['boss_refill_count'] > 0 for row in rows),
                                           len(rows)) if rows else None),
            'boss_damage_pct_per_second': (sum(row['boss_cumulative_damage_pct'] for row in rows)
                                           / total_time if total_time else None),
            'executed_actions': dict(actions), 'proposed_actions': dict(proposals),
            'executed_action_pct': {action: _pct(count, total_actions)
                                    for action, count in actions.items()} if total_actions else {},
            'action_rewrite_pct': (_pct(sum(row['action_rewrites'] for row in rows),
                                        total_actions) if total_actions else None),
        }
    return results


def _median_present(values):
    present = [value for value in values if value is not None]
    return median(present) if present else None
