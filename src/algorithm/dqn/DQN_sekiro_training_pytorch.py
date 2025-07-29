import sys
import os
# Add project root to Python path to enable absolute imports from 'src'
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
from src.env.grabscreen import grab_screen
import cv2
import time
import src.env.directkeys as directkeys
from src.env.getkeys import key_check
import random
from DQN_pytorch_gpu import DQN
import os
import pandas as pd
from src.env.restart import restart
import random
import argparse
from src.config import *

def pause_game(paused):
    keys = key_check()
    if 'T' in keys:
        if paused:
            paused = False
            print('[INFO] start game')
            time.sleep(1)
        else:
            paused = True
            print('[INFO] pause game')
            time.sleep(1)
    if paused:
        print('[INFO] paused')
        while True:
            keys = key_check()
            # pauses game and can get annoying.
            if 'T' in keys:
                if paused:
                    paused = False
                    print('[INFO] start game')
                    time.sleep(1)
                    break
                else:
                    paused = True
                    time.sleep(1)
    return paused

def self_blood_count(self_gray):
    self_blood = 0
    for self_bd_num in self_gray[SELF_BLOOD_Y][SELF_BLOOD_X_START:SELF_BLOOD_X_END]:
        if self_bd_num > SELF_BLOOD_GRAY_MIN and self_bd_num < SELF_BLOOD_GRAY_MAX:
            self_blood += 1
    return self_blood

def boss_blood_count(boss_gray):
    boss_blood = 0
    for boss_bd_num in boss_gray[BOSS_BLOOD_Y][BOSS_BLOOD_X_START:BOSS_BLOOD_X_END]:
        if boss_bd_num > BOSS_BLOOD_GRAY_MIN and boss_bd_num < BOSS_BLOOD_GRAY_MAX:
            boss_blood += 1
    return boss_blood

def take_action(action):
    if action == 0:     # n_choose
        pass
    elif action == 1:   # j
        directkeys.attack()
    elif action == 2:   # space
        directkeys.jump()
    elif action == 3:   # m
        directkeys.defense()
    elif action == 4:   # lshift
        directkeys.dodge()


def action_judge(boss_blood, next_boss_blood, self_blood, next_self_blood, stop, emergence_break):
    # get action reward
    # emergence_break is used to break down training
    # 用于防止出现意外紧急停止训练防止错误训练数据扰乱神经网络
    if next_self_blood < MIN_SELF_BLOOD_ALIVE:     # self dead
        print("[INFO] self dead")
        if emergence_break < EMERGENCY_BREAK_THRESHOLD:
            reward = DEATH_PENALTY
            done = 1
            stop = 0
            emergence_break += 1
            return reward, done, stop, emergence_break
        else:
            reward = DEATH_PENALTY
            done = 1
            stop = 0
            emergence_break = EMERGENCY_BREAK_VALUE
            return reward, done, stop, emergence_break
    elif next_boss_blood - boss_blood > BOSS_BLOOD_DEATH_INCREASE:   #boss dead
        print("[INFO] boss dead")
        if emergence_break < EMERGENCY_BREAK_THRESHOLD:
            reward = BOSS_KILL_REWARD
            done = 0
            stop = 0
            emergence_break += 1
            return reward, done, stop, emergence_break
        else:
            reward = BOSS_KILL_REWARD
            done = 0
            stop = 0
            emergence_break = EMERGENCY_BREAK_VALUE
            return reward, done, stop, emergence_break
    else:
        self_blood_reward = 0
        boss_blood_reward = 0
        # print(next_self_blood - self_blood)
        # print(next_boss_blood - boss_blood)
        if next_self_blood - self_blood < SELF_DAMAGE_THRESHOLD:
            if stop == 0:
                self_blood_reward = SELF_DAMAGE_PENALTY
                stop = 1
                # 防止连续取帧时一直计算掉血
        else:
            stop = 0
        if next_boss_blood - boss_blood <= BOSS_DAMAGE_THRESHOLD:
            boss_blood_reward = BOSS_DAMAGE_REWARD
        # print("self_blood_reward:    ",self_blood_reward)
        # print("boss_blood_reward:    ",boss_blood_reward)
        reward = self_blood_reward + boss_blood_reward
        done = 0
        emergence_break = 0
        return reward, done, stop, emergence_break
        

# used to save log graph
num_step = 0
# used to update target Q network
target_step = 0
# used to stop training
paused = True

def parse_args():
    parser = argparse.ArgumentParser(description='DQN Sekiro Training')
    parser.add_argument('--model', type=str, default=None,
                        help='Specific model file to load (default: use latest model with highest episode)')
    parser.add_argument('--episodes', type=int, default=EPISODES,
                        help=f'Number of episodes to train (default: {EPISODES})')
    parser.add_argument('--list-models', action='store_true',
                        help='List available models and exit')
    parser.add_argument('--model-path', type=str, default=DQN_MODEL_PATH,
                        help=f'Base path for model storage (default: {DQN_MODEL_PATH})')
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    
    # Set training mode parameters
    set_training_mode()
    
    # Update global variables from args
    episodes = args.episodes
    model_path = args.model_path
    
    agent = DQN(WIDTH, HEIGHT, ACTION_SIZE, model_path, DQN_LOG_PATH, args.model)
    # DQN init
    
    # List models if requested
    if args.list_models:
        print("\n[INFO] Available models:")
        models = agent.list_available_models()
        if models:
            for i, model in enumerate(models):
                print(f"  {i+1}. Episode {model['episode']:04d} - Session {model['session']}")
                print(f"      Path: {model['path']}")
        else:
            print("  No models found.")
        exit(0)
    
    paused = pause_game(paused)
    # paused at the begin
    emergence_break = 0     
    # emergence_break is used to break down training
    # 用于防止出现意外紧急停止训练防止错误训练数据扰乱神经网络
    
    try:
        for episode in range(episodes):
            screen_gray = cv2.cvtColor(grab_screen(WINDOW_SIZE),cv2.COLOR_BGR2GRAY)
            # collect station gray graph
            blood_window_gray = cv2.cvtColor(grab_screen(BLOOD_WINDOW),cv2.COLOR_BGR2GRAY)
            # collect blood gray graph for count self and boss blood
            station = cv2.resize(screen_gray,(WIDTH,HEIGHT))
            # change graph to WIDTH * HEIGHT for station input
            boss_blood = boss_blood_count(blood_window_gray)
            self_blood = self_blood_count(blood_window_gray)
            # count init blood
            target_step = 0
            # used to update jjjjmmmmmmmtarget Q network
            done = 0
            total_reward = 0
            stop = 0    
            # 用于防止连续帧重复计算reward
            last_time = time.time()
            while True:
                station = np.array(station).reshape(-1,HEIGHT,WIDTH,1)[0]
                # reshape station for torch input (C, H, W)
                station = np.transpose(station, (2, 0, 1))  # Convert from (H, W, C) to (C, H, W)
                # print('[INFO] loop took {} seconds'.format(time.time()-last_time))
                last_time = time.time()
                target_step += 1
                # get the action by state
                action = agent.Choose_Action(station)
                take_action(action)
                # take station then the station change
                screen_gray = cv2.cvtColor(grab_screen(WINDOW_SIZE),cv2.COLOR_BGR2GRAY)
                # collect station gray graph
                blood_window_gray = cv2.cvtColor(grab_screen(BLOOD_WINDOW),cv2.COLOR_BGR2GRAY)
                # collect blood gray graph for count self and boss blood
                next_station = cv2.resize(screen_gray,(WIDTH,HEIGHT))
                next_station = np.array(next_station).reshape(-1,HEIGHT,WIDTH,1)[0]
                next_station = np.transpose(next_station, (2, 0, 1))  # Convert to (C, H, W)
                next_boss_blood = boss_blood_count(blood_window_gray)
                next_self_blood = self_blood_count(blood_window_gray)
                reward, done, stop, emergence_break = action_judge(boss_blood, next_boss_blood,
                                                                   self_blood, next_self_blood,
                                                                   stop, emergence_break)
                # get action reward
                if emergence_break == EMERGENCY_BREAK_VALUE:
                    # emergence break , save model and paused
                    # 遇到紧急情况，保存数据，并且暂停
                    print("[WARNING] emergence_break")
                    agent.save_model(episode)
                    paused = True
                agent.Store_Data(station, action, reward, next_station, done)
                if len(agent.replay_buffer) > BATCH_SIZE:
                    num_step += 1
                    # Train network and log metrics (loss + reward together)
                    agent.Train_Network(BATCH_SIZE, num_step, reward)
                        
                if target_step % UPDATE_STEP == 0:
                    agent.Update_Target_Network()
                    # update target Q network
                station = next_station
                self_blood = next_self_blood
                boss_blood = next_boss_blood
                total_reward += reward
                paused = pause_game(paused)
                if done == 1:
                    break
            if episode % 10 == 0:
                agent.save_model(episode)
                # save model with episode number
            print('[INFO] episode: ', episode, 'Evaluation Average Reward:', total_reward/target_step)
            
            # Log episode metrics to TensorBoard
            average_reward = total_reward / target_step if target_step > 0 else 0
            agent.log_episode_metrics(episode, total_reward, target_step, average_reward)
            
            restart()
    except KeyboardInterrupt:
        print("[WARNING] Training interrupted by user")
        # Save model before exiting
        agent.save_model(episode)
    finally:
        # Close tensorboard writer
        agent.close_writer()
        print("[INFO] Training finished") 