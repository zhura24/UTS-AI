import time
import csv # <-- Impor library untuk menangani file CSV
from rocket_env import SimpleRocketEnv
from stable_baselines3 import DQN

# --- Konfigurasi ---
MODEL_PATH = "logs/dqn_rocket_lander_final" # Path tanpa .zip
OUTPUT_CSV = "test_rewards.csv" # Nama file untuk menyimpan hasil

# --- Muat Model dan Lingkungan ---
env = SimpleRocketEnv(render_mode='human')
model = DQN.load(MODEL_PATH, env=env)
print("Model berhasil dimuat!")

# --- Jalankan Simulasi & Catat Hasil ---
obs, info = env.reset()
episodes = 10 # Kita akan uji agen sebanyak 10 kali untuk data yang lebih baik
episode_rewards = [] # List untuk menyimpan total reward setiap episode

print(f"\nMenjalankan pengujian untuk {episodes} episode...")

for ep in range(episodes):
    terminated = False
    truncated = False
    total_reward = 0
    
    while not terminated and not truncated:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        env.render()
        # time.sleep(0.01) # Anda bisa uncomment ini jika terlalu cepat

    print(f"Episode {ep + 1} Selesai. Total Reward: {total_reward:.2f}")
    episode_rewards.append(total_reward) # Simpan hasilnya ke list
    obs, info = env.reset()

print("\nPengujian Selesai.")
env.close()

# --- Simpan hasil ke file CSV ---
with open(OUTPUT_CSV, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Episode', 'TotalReward']) # Tulis header
    for i, reward_value in enumerate(episode_rewards):
        writer.writerow([i + 1, reward_value])

print(f"Hasil pengujian berhasil disimpan di '{OUTPUT_CSV}'")