import sys
sys.path.append(r'C:\Users\krish\subway-surfers-rl')
from lib.environment import SubwaySurfersEnv
import time
import cv2

env = SubwaySurfersEnv()

print("Resetting / starting first game...")
env.reset()

print("Playing idle steps until death or 300 steps...")
died = False
for i in range(300):
    obs, reward, done, _ = env.step(4)
    if i % 20 == 0:
        print(f"step {i} | reward {reward} | done {done}")
    if done:
        env.reset()
        print(f"Game over detected at step {i}!")
        died = True
        break

if not died:
    print("Never died in 300 steps")
else:
    # save what the screen looked like right at death
    frame_at_death = env.get_screen()
    cv2.imwrite("death_frame.png", cv2.cvtColor(frame_at_death, cv2.COLOR_RGB2BGR))

    print("Calling reset() to restart...")
    env.reset()
    time.sleep(1)

    # save what the screen looks like after reset
    frame_after_reset = env.get_screen()
    cv2.imwrite("after_reset_frame.png", cv2.cvtColor(frame_after_reset, cv2.COLOR_RGB2BGR))

    done_after_reset = env.is_game_over(frame_after_reset)
    print(f"is_game_over right after reset: {done_after_reset}")