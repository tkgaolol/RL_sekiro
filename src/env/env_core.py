"""Screenshot observations, read-only telemetry, explicit memory reset writes."""
import time
import copy
import math
from src import config
from .observation import ObservationManager
from .actions import ActionManager
from .rewards import RewardManager
from .game_control import GameController
from .memory_state import MemoryStateProvider, LockLostError


class SekiroEnv:
    def __init__(self, state_provider=None, observation_manager=None,
                 action_manager=None, game_controller=None,
                 neutral_wait_seconds=config.NEUTRAL_WAIT_SECONDS,
                 posture_reward_enabled=True):
        if not math.isfinite(neutral_wait_seconds) or not 0 < neutral_wait_seconds <= 2:
            raise ValueError('neutral_wait_seconds must be finite and greater than 0, up to 2')
        self.neutral_wait_seconds = float(neutral_wait_seconds)
        self.observation_manager = observation_manager or ObservationManager()
        self.action_manager = action_manager or ActionManager()
        self.game_controller = game_controller or GameController()
        self.state_provider = state_provider or MemoryStateProvider()
        self.reward_manager = RewardManager(posture_reward_enabled=posture_reward_enabled)
        self.current_state = None
        self.combat_state = None
        self._combat_positions = None
        self.step_count = 0
        self.total_reward = 0.
        self._done = True

    def _set_combat_state(self, state):
        self.combat_state = state
        self.self_blood = state['player']['hp']
        self.boss_blood = state['boss']['hp']
        self.self_rigidity = state['player']['posture']
        self.boss_rigidity = state['boss']['posture']

    def _read_reward_animation(self):
        read_animation = getattr(self.state_provider, 'read_boss_animation', None)
        if not callable(read_animation):
            return None, None
        try:
            return read_animation(), None
        except (OSError, RuntimeError, ValueError) as exc:
            return None, f'{type(exc).__name__}: {exc}'

    def reset(self, *, restart_game=True, startup_protected=False, externally_protected=False):
        self._done = True
        self.action_manager.release_all()
        try:
            if restart_game:
                self.game_controller.focus_game()
                state = (self.state_provider.reset_encounter(externally_protected=True)
                         if externally_protected else self.state_provider.reset_encounter(startup_protected=True)
                         if startup_protected else self.state_provider.reset_encounter())
            else:
                state = self.state_provider.read()
            self.state_provider.ensure_locked()
            positions = self.state_provider.read_combat_positions(state)
        except (OSError, RuntimeError):
            self.game_controller.set_paused(True)
            raise
        if state['player']['hp'] <= 0 or state['boss']['hp'] <= 0:
            raise RuntimeError('Reset did not produce a living player and Boss; restore the encounter')
        self._set_combat_state(state)
        self._combat_positions = positions
        self.reward_manager.reset()
        animation, _ = self._read_reward_animation()
        self.reward_manager.prime_boss_animation(animation)
        self.step_count = 0
        self.total_reward = 0.
        reset_tracking = getattr(self.observation_manager, 'reset_tracking', None)
        if callable(reset_tracking):
            reset_tracking()
        observe_combat = getattr(self.observation_manager, 'get_combat_state', None)
        self.current_state = (observe_combat(state) if callable(observe_combat)
                              else self.observation_manager.get_screen_state())
        self._done = False
        return self.current_state

    def step(self, action):
        if self._done or self.combat_state is None:
            raise RuntimeError('Call reset() before starting another episode')
        timing = {'action_start': time.perf_counter()}
        input_timing = self.action_manager.dispatch_action(action)
        if isinstance(input_timing, dict):
            timing.update(input_timing)
        # Finish the measured key pulse before reading or capturing the next state.
        self.action_manager.release_all()
        timing['input_sequence_end'] = time.perf_counter()
        if action == config.ACTION_NAMES.index('neutral'):
            timing['neutral_wait_start'] = time.perf_counter()
            timing['neutral_wait_target_seconds'] = self.neutral_wait_seconds
            time.sleep(self.neutral_wait_seconds)
            timing['neutral_wait_end'] = time.perf_counter()
            timing['neutral_wait_actual_seconds'] = (timing['neutral_wait_end'] -
                                                     timing['neutral_wait_start'])
        def read_validated_state():
            timing['memory_read_start'] = time.perf_counter()
            observed = self.state_provider.read()
            timing['memory_read_end'] = time.perf_counter()
            # Do not learn a cross-map, replaced-character, or rescaled transition.
            for role in ('player', 'boss'):
                for key in ('character_address', 'status_address', 'max_hp', 'max_posture'):
                    if observed[role][key] != self.combat_state[role][key]:
                        raise RuntimeError(f'{role} identity or limits changed; reset the environment')
            return observed

        try:
            state = read_validated_state()
            next_positions = self.state_provider.read_combat_positions(state)
            # Death can clear target lock. Preserve its final action/reward and
            # terminal flag instead of routing it through nonterminal truncation.
            if state['player']['hp'] > 0:
                try:
                    self.state_provider.ensure_locked(allow_restore=False)
                except LockLostError:
                    # The game keeps running between the HP read and lock check.
                    state = read_validated_state()
                    next_positions = self.state_provider.read_combat_positions(state)
                    if state['player']['hp'] > 0:
                        raise
        except LockLostError:
            self._done = True
            raise  # Trainer owns protection and reset; never invent a transition.
        except (OSError, RuntimeError):
            self._done = True
            self.game_controller.set_paused(True)
            raise  # No invented zero HP or invalid transition goes into replay.
        old_player, old_boss = self.combat_state['player'], self.combat_state['boss']
        player, boss = state['player'], state['boss']
        distance_before = math.hypot(
            self._combat_positions['player'][0] - self._combat_positions['boss'][0],
            self._combat_positions['player'][2] - self._combat_positions['boss'][2])
        distance_after = math.hypot(
            next_positions['player'][0] - next_positions['boss'][0],
            next_positions['player'][2] - next_positions['boss'][2])
        reward_animation, reward_animation_error = self._read_reward_animation()
        timing['reward_start'] = time.perf_counter()
        reward, done, emergency = self.reward_manager.calculate_reward(
            old_boss['hp_ratio'], boss['hp_ratio'],
            old_player['hp_ratio'], player['hp_ratio'],
            old_player['posture_ratio'], player['posture_ratio'],
            old_boss['posture_ratio'], boss['posture_ratio'],
            boss_animation=reward_animation)
        timing['reward_end'] = time.perf_counter()
        baseline = copy.deepcopy(state)
        player_refilled = False
        if 0 < player['hp_ratio'] < config.PLAYER_REFILL_HP_RATIO:
            try:
                player_refilled = self.state_provider.refill_player(state)
            except (OSError, RuntimeError):
                self._done = True
                self.game_controller.set_paused(True)
                raise
            if player_refilled:
                baseline['player']['hp'] = player['max_hp']
                baseline['player']['hp_ratio'] = 1.
                baseline['player']['posture_raw'] = player['max_posture']
                baseline['player']['posture'] = 0
                baseline['player']['posture_ratio'] = 0.
        observe_combat = getattr(self.observation_manager, 'get_combat_state', None)
        if not callable(observe_combat):
            timing['observation_start'] = time.perf_counter()
            next_state = self.observation_manager.get_screen_state()
            timing['observation_end'] = time.perf_counter()
        timing['input_events'] = self.action_manager.drain_input_events()
        boss_refilled = not done and boss['hp_ratio'] < config.BOSS_REFILL_HP_RATIO
        if boss_refilled:
            try:
                self.state_provider.refill_boss(state)
            except (OSError, RuntimeError):
                self._done = True
                self.game_controller.set_paused(True)
                raise
            baseline['boss']['hp'] = boss['max_hp']
            baseline['boss']['hp_ratio'] = 1.
            baseline['boss']['posture_raw'] = boss['max_posture']
            baseline['boss']['posture'] = 0
            baseline['boss']['posture_ratio'] = 0.
        reward = self.reward_manager.add_refill_rewards(
            reward, player_refilled=player_refilled, boss_refilled=boss_refilled)
        timing['reward_bonus_end'] = time.perf_counter()
        if callable(observe_combat):
            timing['observation_start'] = time.perf_counter()
            next_state = observe_combat(baseline, terminal=done)
            timing['observation_end'] = time.perf_counter()
        self._set_combat_state(baseline)
        self._combat_positions = next_positions
        self.current_state = next_state
        self.step_count += 1
        self.total_reward += reward
        self._done = done
        info = {
            'self_blood': player['hp'], 'boss_blood': boss['hp'],
            'boss_refilled': boss_refilled,
            'player_refilled': player_refilled,
            'self_rigidity': self.self_rigidity, 'boss_rigidity': self.boss_rigidity,
            'self_max_blood': player['max_hp'], 'boss_max_blood': boss['max_hp'],
            'self_max_rigidity': player['max_posture'], 'boss_max_rigidity': boss['max_posture'],
            'reward_components': self.reward_manager.last_components.copy(),
            'boss_distance_before': distance_before,
            'boss_distance_after': distance_after,
            'reward_animation': reward_animation,
            'reward_animation_error': reward_animation_error,
            'combat_state': state, 'step_count': self.step_count,
            'total_reward': self.total_reward, 'emergency_break': emergency,
            'terminal_reason': 'player_dead' if done else None,
            'timing': timing,
        }
        timing['step_return'] = time.perf_counter()
        return next_state, reward, done, info

    def get_action_space_size(self):
        return self.action_manager.get_action_space_size()

    def neutral_step(self):
        """Release owned keys and observe once without new input."""
        return self.step(config.ACTION_NAMES.index('neutral'))

    def get_state_shape(self):
        return (3, self.observation_manager.height, self.observation_manager.width)

    def handle_pause(self):
        return self.game_controller.handle_pause()

    def is_emergency_break_triggered(self):
        return self.reward_manager.is_emergency_break_triggered()

    def get_current_state(self):
        return self.current_state

    def close(self):
        try:
            self.action_manager.close()
        finally:
            self.state_provider.close()
