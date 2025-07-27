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

def pause_game(paused):
    keys = key_check()
    if 'T' in keys:
        if paused:
            paused = False
            print('start game')
            time.sleep(1)
        else:
            paused = True
            print('pause game')
            time.sleep(1)
    if paused:
        print('paused')
        while True:
            keys = key_check()
            # pauses game and can get annoying.
            if 'T' in keys:
                if paused:
                    paused = False
                    print('start game')
                    time.sleep(1)
                    break
                else:
                    paused = True
                    time.sleep(1)
    return paused

def self_blood_count(self_gray):
    self_blood = 0
    for self_bd_num in self_gray[469][4:331]:
        if self_bd_num > 70 and self_bd_num < 85:
            self_blood += 1
    return self_blood

def boss_blood_count(boss_gray):
    boss_blood = 0
    for boss_bd_num in boss_gray[0][2:218]:
        if boss_bd_num > 40 and boss_bd_num < 65:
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
    if next_self_blood < 3:     # self dead
        if emergence_break < 2:
            reward = -10
            done = 1
            stop = 0
            emergence_break += 1
            return reward, done, stop, emergence_break
        else:
            reward = -10
            done = 1
            stop = 0
            emergence_break = 100
            return reward, done, stop, emergence_break
    elif next_boss_blood - boss_blood > 15:   #boss dead
        if emergence_break < 2:
            reward = 20
            done = 0
            stop = 0
            emergence_break += 1
            return reward, done, stop, emergence_break
        else:
            reward = 20
            done = 0
            stop = 0
            emergence_break = 100
            return reward, done, stop, emergence_break
    else:
        self_blood_reward = 0
        boss_blood_reward = 0
        # print(next_self_blood - self_blood)
        # print(next_boss_blood - boss_blood)
        if next_self_blood - self_blood < -7:
            if stop == 0:
                self_blood_reward = -6
                stop = 1
                # 防止连续取帧时一直计算掉血
        else:
            stop = 0
        if next_boss_blood - boss_blood <= -3:
            boss_blood_reward = 4
        # print("self_blood_reward:    ",self_blood_reward)
        # print("boss_blood_reward:    ",boss_blood_reward)
        reward = self_blood_reward + boss_blood_reward
        done = 0
        emergence_break = 0
        return reward, done, stop, emergence_break
        

DQN_model_path = "model_pytorch_5"
DQN_log_path = "logs_pytorch/"
WIDTH = 96
HEIGHT = 88
window_size = (320,104,704,452)#384,352  192,176 96,88 48,44 24,22
# station window_size

blood_window = (67,91,401,562)
# used to get boss and self blood

action_size = 5
# action[n_choose,j,k,m,r]
# j-attack, k-jump, m-defense, r-dodge, n_choose-do nothing

paused = True
# used to stop training

def parse_args():
    parser = argparse.ArgumentParser(description='DQN Sekiro Testing')
    parser.add_argument('--model', type=str, default=None,
                        help='Specific model file to load (default: use latest model with highest episode)')
    parser.add_argument('--list-models', action='store_true',
                        help='List available models and exit')
    parser.add_argument('--model-path', type=str, default=DQN_model_path,
                        help=f'Base path for model storage (default: {DQN_model_path})')
    parser.add_argument('--width', type=int, default=WIDTH,
                        help=f'Input width (default: {WIDTH})')
    parser.add_argument('--height', type=int, default=HEIGHT,
                        help=f'Input height (default: {HEIGHT})')
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    
    # Update global variables from args
    DQN_model_path = args.model_path
    WIDTH = args.width
    HEIGHT = args.height
    
    agent = DQN(WIDTH, HEIGHT, action_size, DQN_model_path, DQN_log_path, args.model)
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
    screen_gray = cv2.cvtColor(grab_screen(window_size),cv2.COLOR_BGR2GRAY)
    blood_window_gray = cv2.cvtColor(grab_screen(blood_window),cv2.COLOR_BGR2GRAY)
    # collect station gray graph
    station = cv2.resize(screen_gray,(WIDTH,HEIGHT))
    # change graph to WIDTH * HEIGHT for station input
    boss_blood = boss_blood_count(blood_window_gray)
    self_blood = self_blood_count(blood_window_gray)
    # count init blood
    target_step = 0
    # used to update target Q network
    done = 0
    total_reward = 0
    stop = 0    
    # 用于防止连续帧重复计算reward
    last_time = time.time()
    emergence_break = 0  
    
    try:
        while True:
            station = np.array(station).reshape(-1,HEIGHT,WIDTH,1)[0]
            # reshape station for torch input (C, H, W)
            station = np.transpose(station, (2, 0, 1))  # Convert from (H, W, C) to (C, H, W)
            print('loop took {} seconds'.format(time.time()-last_time))
            last_time = time.time()
            # get the action by state - use action() for testing (no epsilon)
            action = agent.action(station)
            take_action(action)
            # take station then the station change
            screen_gray = cv2.cvtColor(grab_screen(window_size),cv2.COLOR_BGR2GRAY)
            # collect station gray graph
            blood_window_gray = cv2.cvtColor(grab_screen(blood_window),cv2.COLOR_BGR2GRAY)
            # collect blood gray graph for count self and boss blood
            next_station = cv2.resize(screen_gray,(WIDTH,HEIGHT))
            next_station = np.array(next_station).reshape(-1,HEIGHT,WIDTH,1)[0]
            next_station = np.transpose(next_station, (2, 0, 1))  # Convert to (C, H, W)
            station = next_station
            next_boss_blood = boss_blood_count(blood_window_gray)
            next_self_blood = self_blood_count(blood_window_gray)
            reward, done, stop, emergence_break = action_judge(boss_blood, next_boss_blood,
                                                               self_blood, next_self_blood,
                                                               stop, emergence_break)
            # get action reward
            if emergence_break == 100:
                # emergence break , save model and paused
                # 遇到紧急情况，保存数据，并且暂停
                print("emergence_break")
                agent.save_model()
                paused = True
            keys = key_check()
            paused = pause_game(paused)
            if 'G' in keys:
                print('stop testing DQN')
                break
            if done == 1:
                restart()
    except KeyboardInterrupt:
        print("Testing interrupted by user")
    finally:
        # Close tensorboard writer
        agent.close_writer()
        print("Testing finished") 