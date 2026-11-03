"""Screenshot observations, read-only telemetry, explicit memory reset writes."""
import time
import copy
import math
from src import config
from .observation import ObservationManager
from .actions import ActionManager
from .rewards import RewardManager
from .game_control import GameController
from .memory_state import MemoryStateProvider


class SekiroEnv:
    def __init__(self, state_provider=None, observation_manager=None,
                 action_manager=None, game_controller=None, attack_wait_seconds=.65):
        if not math.isfinite(attack_wait_seconds) or not 0 <= attack_wait_seconds <= 2:
            raise ValueError('attack_wait_seconds must be finite and between 0 and 2')
        self.attack_wait_seconds = float(attack_wait_seconds)
        self.observation_manager = observation_manager or ObservationManager()
        self.action_manager = action_manager or ActionManager()
        self.game_controller = game_controller or GameController()
        self.state_provider = state_provider or MemoryStateProvider()
        self.reward_manager = RewardManager()
        self.current_state = None
        self.combat_state = None
        self.step_count = 0
        self.total_reward = 0.
        self._done = True

    def _set_combat_state(self, state):
        self.combat_state = state
        self.self_blood = state['player']['hp']
        self.boss_blood = state['boss']['hp']
        self.self_rigidity = state['player']['posture']
        self.boss_rigidity = state['boss']['posture']

    def reset(self, *, restart_game=True, startup_protected=False, externally_protected=False):
        self._done = True
        try:
            if restart_game:
                self.game_controller.focus_game()
                state = (self.state_provider.reset_encounter(externally_protected=True)
                         if externally_protected else self.state_provider.reset_encounter(startup_protected=True)
                         if startup_protected else self.state_provider.reset_encounter())
            else:
                state = self.state_provider.read()
            self.state_provider.ensure_locked()
        except (OSError, RuntimeError):
            self.game_controller.set_paused(True)
            raise
        if state['player']['hp'] <= 0 or state['boss']['hp'] <= 0:
            raise RuntimeError('Reset did not produce a living player and Boss; restore the encounter')
        self._set_combat_state(state)
        self.reward_manager.reset()
        self.step_count = 0
        self.total_reward = 0.
        reset_tracking = getattr(self.observation_manager, 'reset_tracking', None)
        if callable(reset_tracking):
            reset_tracking()
        self.current_state = self.observation_manager.get_screen_state()
        self._done = False
        return self.current_state

    def _get_action_wait_time(self, action):
        return {'attack': self.attack_wait_seconds, 'defense': .2, 'dodge': .6, 'jump': config.JUMP_WAIT_SECONDS,
                'left_dodge': .6, 'right_dodge': .6, 'back_dodge': .6}[
                    self.action_manager.actions[action]]

    def step(self, action):
        if self._done or self.combat_state is None:
            raise RuntimeError('Call reset() before starting another episode')
        timing = {'action_start': time.perf_counter()}
        self.action_manager.execute_action(action)
        timing['input_sequence_end'] = time.perf_counter()
        timing['configured_wait_seconds'] = self._get_action_wait_time(action)
        time.sleep(timing['configured_wait_seconds'])
        timing['action_wait_end'] = time.perf_counter()
        try:
            self.state_provider.ensure_locked()
            timing['memory_read_start'] = time.perf_counter()
            state = self.state_provider.read()
            timing['memory_read_end'] = time.perf_counter()
            # Do not learn a cross-map, replaced-character, or rescaled transition.
            for role in ('player', 'boss'):
                for key in ('character_address', 'status_address', 'max_hp', 'max_posture'):
                    if state[role][key] != self.combat_state[role][key]:
                        raise RuntimeError(f'{role} identity or limits changed; reset the environment')
        except (OSError, RuntimeError):
            self._done = True
            self.game_controller.set_paused(True)
            raise  # No invented zero HP or invalid transition goes into replay.
        old_player, old_boss = self.combat_state['player'], self.combat_state['boss']
        player, boss = state['player'], state['boss']
        timing['reward_start'] = time.perf_counter()
        reward, done, emergency = self.reward_manager.calculate_reward(
            old_boss['hp_ratio'], boss['hp_ratio'],
            old_player['hp_ratio'], player['hp_ratio'],
            old_player['posture_ratio'], player['posture_ratio'],
            old_boss['posture_ratio'], boss['posture_ratio'])
        timing['reward_end'] = time.perf_counter()
        next_state = self.observation_manager.get_screen_state()
        timing['observation_end'] = time.perf_counter()
        boss_refilled = boss['hp_ratio'] < .05
        baseline = copy.deepcopy(state)
        if boss_refilled:
            try:
                self.state_provider.refill_boss(state)
            except (OSError, RuntimeError):
                self._done = True
                self.game_controller.set_paused(True)
                raise
            baseline['boss']['hp'] = boss['max_hp']
            baseline['boss']['hp_ratio'] = 1.
        self._set_combat_state(baseline)
        self.current_state = next_state
        self.step_count += 1
        self.total_reward += reward
        self._done = done
        info = {
            'self_blood': player['hp'], 'boss_blood': boss['hp'],
            'boss_refilled': boss_refilled,
            'self_rigidity': self.self_rigidity, 'boss_rigidity': self.boss_rigidity,
            'self_max_blood': player['max_hp'], 'boss_max_blood': boss['max_hp'],
            'self_max_rigidity': player['max_posture'], 'boss_max_rigidity': boss['max_posture'],
            'reward_components': self.reward_manager.last_components.copy(),
            'combat_state': state, 'step_count': self.step_count,
            'total_reward': self.total_reward, 'emergency_break': emergency,
            'terminal_reason': 'player_dead' if done else None,
            'timing': timing,
        }
        timing['step_return'] = time.perf_counter()
        return next_state, reward, done, info

    def get_action_space_size(self):
        return self.action_manager.get_action_space_size()

    def get_state_shape(self):
        return (3, self.observation_manager.height, self.observation_manager.width)

    def handle_pause(self):
        return self.game_controller.handle_pause()

    def is_emergency_break_triggered(self):
        return self.reward_manager.is_emergency_break_triggered()

    def get_current_state(self):
        return self.current_state

    def close(self):
        self.state_provider.close()
