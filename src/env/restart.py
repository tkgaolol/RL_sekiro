import src.env.directkeys as directkeys
import time

def restart():
    print("[INFO] 死,restart")
    time.sleep(3)
    directkeys.lock_vision()
    time.sleep(0.2)
    directkeys.attack()
    print("[INFO] 开始新一轮")
  
if __name__ == "__main__":  
    restart()