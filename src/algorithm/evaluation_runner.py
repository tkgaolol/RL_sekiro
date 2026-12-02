"""Shared Sekiro evaluation loop."""

import sys
import os
import argparse
import math
import time
import json
from collections import Counter
from collections import deque
from itertools import count

# Add project root to Python path to enable absolute imports from 'src'
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.temporal_observation import TemporalObservation, TemporalMemoryObservation
from src.algorithm.action_guard import ActionGuard
from src.animation_observation import with_boss_animation
from src.env import SekiroEnv
from src.env.actions import ActionManager
from src.env.action_timing import parse_duration_overrides
from src import config
from src.env.fusion_observation import FusionObservationManager
from src.env.memory_observation import MemoryObservationManager
from src.env.memory_state import MemoryStateProvider, LockLostError


def parse_args(name, sample_actions_supported=False):
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description=f'{name} Sekiro Testing')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to the model file to test')
    parser.add_argument('--episodes', type=int, default=5,
                        help='Number of episodes to test (default: 5); 0 keeps playing and resets after each death')
    parser.add_argument('--max-steps', type=int, default=0,
                        help='Stop each test episode after this many decisions; 0 disables')
    parser.add_argument('--auto-start', action='store_true',
                        help='Focus Sekiro and start after the countdown instead of waiting for T')
    parser.add_argument('--countdown', type=int, default=5)
    parser.add_argument('--event-log', type=str,
                        help='Write each test step and reward components as JSONL')
    parser.add_argument('--stop-on-combat-evidence', action='store_true',
                        help='Stop shortly after a perfect deflect and Boss HP loss within 15 seconds')
    parser.add_argument('--no-action-guard', action='store_true',
                        help='Disable memory-policy 250 ms key gap and 400 ms repeat gap')
    parser.add_argument('--history-frames', type=int, choices=[1, 4],
                        help='Default: 1 for memory, 4 for visual modes')
    parser.add_argument('--encoder', choices=['resnet', 'cnn'], default='resnet')
    parser.add_argument('--observation-mode', choices=['visual', 'visual-animation', 'memory'],
                        default='visual')
    parser.add_argument('--action-hold', action='append', default=[], metavar='ACTION=SECONDS')
    parser.add_argument('--neutral-wait', type=float, default=config.NEUTRAL_WAIT_SECONDS,
                        help='Idle seconds for neutral/release before the next observation (default .25)')
    parser.add_argument('--render', action='store_true',
                        help='Enable visual rendering during testing')
    selection = parser.add_mutually_exclusive_group()
    if sample_actions_supported:
        selection.add_argument('--sample-actions', action='store_true',
                               help='Sample from policy probabilities to inspect action diversity')
    selection.add_argument('--deterministic', action='store_true',
                           help='Select the highest-scoring action (default)')
    args = parser.parse_args()
    if args.history_frames is None:
        args.history_frames = 1 if args.observation_mode == 'memory' else 4
    if args.episodes < 0 or args.max_steps < 0 or not 0 <= args.countdown <= 60:
        parser.error('--episodes/max-steps must be >= 0 and countdown 0..60')
    if not math.isfinite(args.neutral_wait) or not 0 < args.neutral_wait <= 2:
        parser.error('--neutral-wait must be finite and greater than 0, up to 2 seconds')
    try:
        args.action_holds = parse_duration_overrides(args.action_hold)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(agent_type, *, name, model_root, log_root, sample_actions_supported=False,
         agent_kwargs=None):
    """Main testing loop"""
    args = parse_args(name, sample_actions_supported)

    # Set testing mode parameters
    config.set_testing_mode()

    # Check if model file exists
    if not os.path.exists(args.model):
        print(f"[ERROR] Model file not found: {args.model}")
        return

    if getattr(args, 'sample_actions', False) and not sample_actions_supported:
        raise ValueError('--sample-actions is unavailable for this agent')
    agent = agent_type(config.WIDTH, config.HEIGHT, config.ACTION_SIZE,
                       os.path.join(project_root, model_root),
                       os.path.join(project_root, log_root),
                       args.model, use_latest=False, image_encoder=args.encoder,
                       history_frames=args.history_frames,
                       observation_mode=args.observation_mode,
                       **(agent_kwargs or {}))

    # Initialize environment
    state_provider = MemoryStateProvider() if args.observation_mode == 'memory' else None
    observer = (MemoryObservationManager(state_provider)
                if args.observation_mode == 'memory' else
                FusionObservationManager(device='0' if agent.device.type == 'cuda' else 'cpu'))
    observer.warmup()
    env = SekiroEnv(state_provider=state_provider, observation_manager=observer,
                    action_manager=ActionManager(hold_seconds=getattr(args, 'action_holds', {})),
                    neutral_wait_seconds=getattr(args, 'neutral_wait', config.NEUTRAL_WAIT_SECONDS))
    history = (TemporalMemoryObservation(args.history_frames, config.ACTION_SIZE)
               if args.observation_mode == 'memory' else
               TemporalObservation(args.history_frames, config.ACTION_SIZE))
    action_guard = (ActionGuard() if args.observation_mode == 'memory' and
                    not args.no_action_guard else None)

    print(f"[INFO] Testing model: {args.model}")
    print(f"[INFO] Number of test episodes: {'continuous' if args.episodes == 0 else args.episodes}")
    print(f"[INFO] Action selection: {'sample from policy' if getattr(args, 'sample_actions', False) else 'deterministic argmax'}")
    print('[INFO] Startup expects trainer hotkeys ENABLED, stealth and invincibility ON. '
          'The first reset will turn protections OFF.')
    if args.auto_start:
        env.game_controller.focus_game()
        for remaining in range(args.countdown, 0, -1):
            print(f'[INFO] Starting in {remaining}...', flush=True)
            time.sleep(1)
        env.game_controller.set_paused(False)
    else:
        print("[INFO] Press 'T' to start testing")
        env.handle_pause()

    # Testing metrics
    total_rewards = []
    total_steps = []
    wins = 0
    deaths = 0
    lock_resets = 0
    test_actions = Counter()
    event_stream = open(args.event_log, 'w', encoding='utf-8') if args.event_log else None
    evidence_done = False

    try:
        for episode in count() if args.episodes == 0 else range(args.episodes):
            label = str(episode + 1) if args.episodes == 0 else f'{episode + 1}/{args.episodes}'
            print(f"\n[INFO] Starting Test Episode {label}")

            # Reset environment and get initial state
            # Adopt both startup protections for the first reset. The scope
            # turns them OFF before gameplay begins.
            state = history.reset(env.reset(startup_protected=True)
                                  if episode == 0 else env.reset())

            episode_reward = 0
            episode_steps = 0
            evidence_times = {'perfect_deflect': deque(), 'boss_damage': deque()}
            evidence_stop_at = None
            if action_guard:
                action_guard.reset()

            # Episode loop
            while True:
                # Handle pause functionality
                if env.handle_pause():
                    continue
                if args.observation_mode == 'memory':
                    state = history.refresh(observer.get_screen_state())
                if args.observation_mode == 'visual-animation':
                    state, _ = with_boss_animation(state, env.state_provider)

                proposed = (agent.choose_action(state)[0] if getattr(args, 'sample_actions', False)
                            else agent.action(state))
                action = (action_guard.resolve(proposed, time.perf_counter())
                          if action_guard else proposed)
                test_actions[config.ACTION_NAMES[action]] += 1

                # Take step in environment
                action_started = time.perf_counter()
                boss_hp_before = env.combat_state['boss']['hp']
                try:
                    next_state, reward, done, info = env.step(action)
                except LockLostError:
                    # The action was sent, but there is no valid reward or next
                    # state. Keep its input count and start a fresh encounter.
                    lock_resets += 1
                    if event_stream:
                        event_stream.write(json.dumps({
                            'episode': episode + 1, 'step': episode_steps + 1,
                            'event': 'lock_lost_reset',
                            'proposed_action': config.ACTION_NAMES[proposed],
                            'action': config.ACTION_NAMES[action]}) + '\n')
                        event_stream.flush()
                    print('[INFO] Target lock lost; resetting encounter and continuing test.', flush=True)
                    state = history.reset(env.reset())
                    if action_guard:
                        action_guard.reset()
                    evidence_times = {'perfect_deflect': deque(), 'boss_damage': deque()}
                    evidence_stop_at = None
                    continue
                step_finished = time.perf_counter()
                if event_stream:
                    event_stream.write(json.dumps({
                        'episode': episode + 1, 'step': episode_steps + 1,
                        'action_started': action_started, 'step_finished': step_finished,
                        'proposed_action': config.ACTION_NAMES[proposed],
                        'action': config.ACTION_NAMES[action], 'reward': reward,
                        'reward_components': info['reward_components'],
                        'boss_hp_before': boss_hp_before,
                        'boss_hp_after': info['boss_blood'],
                        'player_hp_after': info['self_blood'],
                        'done': done}) + '\n')
                    event_stream.flush()
                if info['reward_components']['perfect_deflect'] > 0:
                    evidence_times['perfect_deflect'].append(step_finished)
                if info['reward_components']['boss_hp'] > 0 and info['boss_blood'] < boss_hp_before:
                    evidence_times['boss_damage'].append(step_finished)
                for timestamps in evidence_times.values():
                    while timestamps and timestamps[0] < step_finished - 15:
                        timestamps.popleft()
                if (args.stop_on_combat_evidence and evidence_stop_at is None and
                        all(evidence_times.values()) and
                        abs(evidence_times['perfect_deflect'][-1] -
                            evidence_times['boss_damage'][-1]) <= 15):
                    evidence_stop_at = step_finished + 3
                    print('[INFO] Perfect deflect and Boss HP loss recorded; '
                          'capturing a few more seconds.', flush=True)
                next_state = history.append(next_state, action)

                # Update episode metrics
                state = next_state
                episode_reward += reward
                episode_steps += 1

                # Handle emergency break
                if info['emergency_break']:
                    print("[WARNING] Emergency break triggered during testing")
                    env.game_controller.set_paused(True)

                # Check if episode is done
                if done:
                    # Determine episode outcome
                    if info["self_blood"] <= config.MIN_SELF_BLOOD_ALIVE:
                        deaths += 1
                        outcome = "DEATH"
                    elif info["boss_blood"] <= 0:
                        wins += 1
                        outcome = "WIN"
                    else:
                        outcome = "TIMEOUT"

                    break
                if evidence_stop_at is not None and step_finished >= evidence_stop_at:
                    outcome = 'EVIDENCE_CAPTURED'
                    evidence_done = True
                    break
                if args.max_steps and episode_steps >= args.max_steps:
                    outcome = 'STEP_LIMIT'
                    break

            # Episode finished
            total_rewards.append(episode_reward)
            total_steps.append(episode_steps)

            print(f'[INFO] Test Episode {episode + 1} finished ({outcome}):')
            print(f'  Steps: {episode_steps}')
            print(f'  Total Reward: {episode_reward}')
            print(f'  Average Reward: {episode_reward/episode_steps if episode_steps > 0 else 0:.4f}')
            print(f'  Final Self Blood: {info["self_blood"]}')
            print(f'  Final Boss Blood: {info["boss_blood"]}')
            if args.episodes == 0 and outcome == 'DEATH':
                print('[INFO] Player died. Resetting the encounter for the next episode.')
            if evidence_done:
                break

    except KeyboardInterrupt:
        print("\n[WARNING] Testing interrupted by user")

    finally:
        print(f"[INFO] Test action counts: {dict(test_actions)}")
        print(f'[INFO] Target lock resets: {lock_resets}')
        if action_guard:
            print(f'[INFO] Action guard suppressed {action_guard.blocked} proposals '
                  'in the last episode')
        # Print final statistics
        if total_rewards:
            print(f"\n[INFO] Testing completed:")
            print(f"  Episodes: {len(total_rewards)}")
            print(f"  Wins: {wins}")
            print(f"  Deaths: {deaths}")
            print(f"  Win Rate: {wins/len(total_rewards)*100:.1f}%")
            print(f"  Average Reward: {sum(total_rewards)/len(total_rewards):.2f}")
            print(f"  Average Steps: {sum(total_steps)/len(total_steps):.1f}")
            print(f"  Best Episode Reward: {max(total_rewards)}")
            print(f"  Worst Episode Reward: {min(total_rewards)}")

        # Clean up
        env.close()
        agent.close_writer()
        if event_stream:
            event_stream.close()
        print("[INFO] Testing resources closed")
    print("[INFO] Testing finished")
