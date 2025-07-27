import numpy as np
from PIL import ImageGrab
import cv2
import time
import grabscreen
import os

def self_blood_count(self_gray):
    self_blood = 0
    for self_bd_num in self_gray[469][4:331]:
        # self blood gray pixel 80~98
        # 血量灰度值80~98
        # print(self_bd_num)
        # if self_bd_num > 90 and self_bd_num < 98:
        if self_bd_num > 70 and self_bd_num < 85:
            self_blood += 1
    print(self_blood)
    return self_blood



def boss_blood_count(boss_gray):
    boss_blood = 0
    for boss_bd_num in boss_gray[0][2:218]:
    # boss blood gray pixel 65~75
    # 血量灰度值65~75 
        # print(boss_bd_num)
        # if boss_bd_num > 65 and boss_bd_num < 75:
        if boss_bd_num > 40 and boss_bd_num < 65:
            boss_blood += 1
    print(boss_blood)
    return boss_blood

wait_time = 5
L_t = 3

window_size = (320,104,704,452)#384,344  192,172 96,86
# blood_window = (60,91,280,562)
blood_window = (67,91,401,562)



for i in list(range(wait_time))[::-1]:
    print(i+1)
    time.sleep(1)

last_time = time.time()
while(True):

    #printscreen = np.array(ImageGrab.grab(bbox=(window_size)))
    #printscreen_numpy = np.array(printscreen_pil.getdata(),dtype='uint8')\
    #.reshape((printscreen_pil.size[1],printscreen_pil.size[0],3))
    #pil格式耗时太长
    
    screen_gray = cv2.cvtColor(grabscreen.grab_screen(blood_window),cv2.COLOR_BGR2GRAY)#灰度图像收集
    # screen_reshape = cv2.resize(screen_gray,(96,86))
    self_blood = self_blood_count(screen_gray)
    boss_blood = boss_blood_count(screen_gray)
    
    cv2.imshow('window1',screen_gray)
    #cv2.imshow('window3',printscreen)
    #cv2.imshow('window2',screen_reshape)
    
    #测试时间用
    print('loop took {} seconds'.format(time.time()-last_time))
    last_time = time.time()
    
    
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break
cv2.waitKey()# 视频结束后，按任意键退出
cv2.destroyAllWindows()
