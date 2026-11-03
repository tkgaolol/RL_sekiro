"""Fusion PPO training; F8 stops."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'diagnostics' / 'ultralytics'))
from src import config
from src.algorithm.ppo.ppo import PPO, REWARD_SCALE
from src.env import SekiroEnv, directkeys
from src.env.fusion_observation import FusionObservationManager
from src.trainer_hotkeys import reset_protection


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--encoder', choices=['resnet', 'cnn'], default='resnet')
    load = p.add_mutually_exclusive_group()
    load.add_argument('--model', type=Path)
    load.add_argument('--latest', action='store_true')
    p.add_argument('--episodes', type=int, default=config.EPISODES)
    p.add_argument('--max-steps', type=int, default=0)
    p.add_argument('--attack-wait', type=float, default=.65,
                   help='Seconds to wait after attack key sequence (default .65)')
    p.add_argument('--model-path', type=Path)
    p.add_argument('--log-path', type=Path)
    p.add_argument('--list-models', action='store_true')
    start = p.add_mutually_exclusive_group()
    start.add_argument('--auto-start', action='store_true', help='Automatically focus game and start (default for regular training)')
    start.add_argument('--manual-start', action='store_true', help='Wait for T before starting')
    p.add_argument('--countdown', type=int, default=5)
    p.add_argument('--stop-file', type=Path, default=ROOT / 'STOP_PPO')
    args = p.parse_args()
    if args.episodes < 1 or args.max_steps < 0 or not 0 <= args.countdown <= 60:
        p.error('Invalid episodes/max-steps/countdown')
    if not math.isfinite(args.attack_wait) or not 0 <= args.attack_wait <= 2:
        p.error('--attack-wait must be finite and between 0 and 2 seconds')
    args.auto_start = args.auto_start or not args.manual_start
    return args


class LiveControl:
    def __init__(self, stop_file):
        import win32gui
        self.handle = win32gui.FindWindow(None, 'Sekiro')
        if not self.handle:
            raise RuntimeError('Sekiro window not found')
        self.stop_file, self.menu_opened = stop_file, False

    def check_stop(self):
        import win32api
        if self.stop_file.exists() or win32api.GetAsyncKeyState(0x77) & 0x8001:
            raise KeyboardInterrupt('F8 or stop file')

    def check(self):
        self.focus_game()

    def focus_game(self):
        import win32gui
        import win32con
        last_error = None
        for attempt in range(20):
            self.check_stop()
            if not win32gui.IsWindow(self.handle):
                raise RuntimeError('Sekiro window closed; training stopped')
            if not win32gui.IsIconic(self.handle) and win32gui.GetForegroundWindow() == self.handle:
                return
            if attempt == 0:
                print('Restoring Sekiro foreground automatically...', flush=True)
            try:
                if win32gui.IsIconic(self.handle):
                    win32gui.ShowWindow(self.handle, win32con.SW_RESTORE)
                win32gui.SetForegroundWindow(self.handle)
            except Exception as exc:
                last_error = str(exc)
            time.sleep(.25)
        self.check_stop()
        if (win32gui.IsWindow(self.handle) and not win32gui.IsIconic(self.handle)
                and win32gui.GetForegroundWindow() == self.handle):
            return
        raise RuntimeError(f'Could not restore Sekiro foreground after 5 seconds; '
                           f'no gameplay input sent. Last error: {last_error}')

    @contextmanager
    def pause(self, alive=True):
        self.check()
        if alive:
            directkeys.press_esc()
            self.menu_opened = True
        try:
            yield
        except BaseException:
            # Failed updates must leave our pause menu open.
            raise
        else:
            if self.menu_opened:
                self.wait_to_resume()
                directkeys.press_esc()
                self.menu_opened = False

    def wait_to_resume(self):
        self.focus_game()
        print('Update complete. Resuming automatically.', flush=True)

    def wait(self, auto_start, countdown, *, startup_protected=False):
        import win32api
        print('Hide player; load Genichiro; close menus. F8 stops.', flush=True)
        if startup_protected:
            print('Trainer startup required: hotkeys ENABLED, stealth ON, invincibility OFF. '
                  'First reset enables invincibility, then turns invincibility/stealth OFF '
                  'before sampling. Hotkeys stay ENABLED throughout.', flush=True)
        else:
            print('Trainer baseline required: hotkeys ENABLED throughout, '
                  'stealth OFF (Numpad .), invincibility OFF (Numpad 2).', flush=True)
        if auto_start:
            self.focus_game()
        if not auto_start:
            print('Switch to Sekiro, then press T to start.', flush=True)
            while not win32api.GetAsyncKeyState(ord('T')) & 0x8001:
                self.check_stop()
                time.sleep(.05)
        for remaining in range(countdown, 0, -1):
            print(f'Starting in {remaining}...', flush=True)
            self.check_stop()
            time.sleep(1)
        self.check()


def main():
    args = parse_args()
    config.set_training_mode()
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    base = ROOT / 'ppo_model/fusion' / args.encoder
    model_path = args.model_path or base
    log_path = args.log_path or ROOT / 'ppo_logs/fusion' / args.encoder
    if args.list_models:
        for path in sorted(model_path.glob('*/episode_*.pth')):
            print(path)
        return 0
    agent = PPO(config.WIDTH, config.HEIGHT, config.ACTION_SIZE, str(model_path), str(log_path),
                str(args.model) if args.model else None, args.latest, image_encoder=args.encoder)
    env = control = state = None
    steps = episodes = resets = updates = pose_valid = pose_total = 0
    actions = Counter()
    output = Path(agent.current_log_dir)
    status, error, done = 'failed', None, False
    try:
        control = LiveControl(args.stop_file)
        observer = FusionObservationManager(device='0' if torch.cuda.is_available() else 'cpu')
        observer.warmup()
        env = SekiroEnv(observation_manager=observer, attack_wait_seconds=args.attack_wait)
        print(f'Attack post-input wait: {args.attack_wait:.3f}s', flush=True)
        control.wait(args.auto_start, args.countdown, startup_protected=True)

        def reset(*, startup_protected=False, externally_protected=False):
            nonlocal resets
            control.check()
            try:
                result = (env.reset(externally_protected=True) if externally_protected else
                          env.reset(startup_protected=True) if startup_protected else env.reset())
            finally:
                report = getattr(env.state_provider, 'last_reset_report', None)
                if isinstance(report, dict):
                    reset_report = {'reset_attempt': resets + 1, **report}
                    reset_report['last_check'] = next(
                        (event for event in reversed(report.get('events', []))
                         if not event.get('reason', '').startswith('trainer_')), None)
                    with (output / 'resets.jsonl').open('a', encoding='utf-8') as reset_log:
                        reset_log.write(json.dumps(reset_report) + '\n')
                    (output / 'last_reset.json').write_text(
                        json.dumps(reset_report, indent=2), encoding='utf-8')
            resets += 1
            print(f'RESET {resets}: player={env.self_blood} boss={env.boss_blood}', flush=True)
            return result

        state = reset(startup_protected=True)
        with (output / 'transitions.jsonl').open('w', encoding='utf-8') as log:
            episode_reward = episode_steps = 0
            while episodes < args.episodes and (not args.max_steps or steps < args.max_steps):
                control.check()
                action, log_prob, value = agent.choose_action(state)
                next_state, reward, done, info = env.step(action)
                agent.store_experience(state, action, reward, value, log_prob, done)
                steps += 1
                episode_steps += 1
                episode_reward += reward
                actions[config.ACTION_NAMES[action]] += 1
                pose_valid += int(observer.last_pose_info['valid'])
                pose_total += 1
                log.write(json.dumps({'step': steps, 'action': config.ACTION_NAMES[action],
                                     'reward': reward, 'learning_reward': reward * REWARD_SCALE,
                                     'done': done, 'value': value, 'log_prob': log_prob,
                                     'pose': observer.last_pose_info, 'info': info}) + '\n')
                log.flush()
                state = next_state
                limit = bool(args.max_steps and steps >= args.max_steps)
                final_episode = done and episodes + 1 >= args.episodes
                reset_after_update = False
                if agent.buffer.full or limit or final_episode:
                    # Finish this rollout at its pre-protection state. A living
                    # forced reset is a truncation, so retain the value bootstrap.
                    agent.finish_episode(0. if done else agent.value(state))
                    control.check()
                    def record_update_protection(reason, **details):
                        with (output / 'update_protection.jsonl').open('a', encoding='utf-8') as protection_log:
                            protection_log.write(json.dumps({'step': steps, 't': time.perf_counter(),
                                                             'reason': reason, **details}) + '\n')
                    with reset_protection(record_update_protection):
                        # Keep the game running under trainer protection. Esc is
                        # a toggle with no verified menu state; it can leave the
                        # camera update loop paused during the following reset.
                        record_update_protection('update_started_without_menu')
                        agent.update()
                        updates += 1
                        print(f'UPDATE {updates}: {agent.last_update_metrics}', flush=True)
                        agent.save_model(episodes)
                        control.check()
                        record_update_protection('update_finished_without_menu')
                        if not limit and not final_episode:
                            # The outer scope owns both trainer toggles throughout
                            # update and reset; the reset must not toggle them again.
                            print('Update complete. Resetting encounter under protection.', flush=True)
                            state = reset(externally_protected=True)
                            reset_after_update = True
                    if reset_after_update:
                        # Establish observation/reward baseline AFTER protection
                        # is removed, without another teleport or trainer toggle.
                        state = env.reset(restart_game=False)
                if steps % 8 == 0 or done:
                    print(f'STEP {steps} player={info["self_blood"]} boss={info["boss_blood"]} '
                          f'reward={reward:+.4f} pose={pose_valid}/{pose_total}', flush=True)
                if done:
                    agent.log_episode_metrics(episodes, episode_reward, episode_steps,
                                              episode_reward / max(episode_steps, 1))
                    episodes += 1
                    episode_reward = episode_steps = 0
                    if not reset_after_update and not limit and episodes < args.episodes:
                        state, done = reset(), False
                if reset_after_update:
                    # Never carry episode totals or terminal state over a forced
                    # update reset; the updated buffer is already empty.
                    if not done:
                        with (output / 'truncations.jsonl').open('a', encoding='utf-8') as truncation_log:
                            truncation_log.write(json.dumps({'step': steps, 'reason': 'update_reset',
                                                             'episode_reward': episode_reward,
                                                             'episode_steps': episode_steps}) + '\n')
                    episode_reward = episode_steps = 0
                    done = False
                if info['emergency_break']:
                    raise RuntimeError('Environment emergency break')
        status = 'completed'
    except KeyboardInterrupt as exc:
        status, error = 'stopped', str(exc)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        import traceback
        (output / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
    finally:
        for key in ('J', 'M', 'LSHIFT', 'SPACE', 'A', 'D', 'S', 'ESC'):
            directkeys.ReleaseKey(directkeys.dk[key])
        if env is not None:
            if steps and status != 'failed':
                agent.save_model(episodes)
            env.close()
        agent.close_writer()
        summary = {'status': status, 'error': error, 'encoder': args.encoder,
                   'attack_wait_seconds': args.attack_wait,
                   'steps': steps, 'completed_episodes': episodes, 'resets': resets, 'updates': updates,
                   'actions': dict(actions),
                   'pose_valid': pose_valid, 'pose_total': pose_total,
                   'model_directory': agent.current_session_dir,
                   'menu_left_open': control.menu_opened if control else False,
                   'last_update': getattr(agent, 'last_update_metrics', None)}
        report = getattr(env.state_provider, 'last_reset_report', None) if env is not None else None
        if isinstance(report, dict):
            summary['last_reset'] = report
        (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(f'END status={status} steps={steps} episodes={episodes} '
              f'resets={resets} updates={updates}', flush=True)
        if error:
            brief_error = error.split(' Last check:', 1)[0].replace('\n', ' ')
            print(f'REASON: {brief_error[:240]}', flush=True)
        print(f'Report: {output / "summary.json"}', flush=True)
        if (output / 'last_reset.json').exists():
            print(f'Last reset/check: {output / "last_reset.json"}', flush=True)
        if (output / 'error.txt').exists():
            print(f'Traceback: {output / "error.txt"}', flush=True)
    return 0 if status in ('passed', 'completed') else 1


if __name__ == '__main__':
    raise SystemExit(main())
