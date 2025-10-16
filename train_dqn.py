import os
from rocket_env import SimpleRocketEnv
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback

# --- Konfigurasi ---
# Total langkah pelatihan. 200,000 adalah awal yang baik.
TOTAL_TIMESTEPS = 1000000
# Nama file untuk menyimpan model yang telah dilatih
MODEL_NAME = "dqn_rocket_lander" 
# Direktori untuk menyimpan log dan model
LOG_DIR = "logs/"
os.makedirs(LOG_DIR, exist_ok=True)

# --- Inisialisasi Lingkungan ---
# Membuat lingkungan simulasi yang sudah kita modifikasi
env = SimpleRocketEnv(render_mode=None) # Set render_mode=None untuk pelatihan cepat

# --- Callback untuk Menyimpan Model Secara Berkala ---
# Ini akan menyimpan checkpoint model setiap 10,000 langkah
checkpoint_callback = CheckpointCallback(
  save_freq=10000,
  save_path=LOG_DIR,
  name_prefix=MODEL_NAME
)

# --- Mendefinisikan Model DQN ---
# Kita menggunakan arsitektur 'MlpPolicy' (Multi-Layer Perceptron)
# verbose=1 akan mencetak progres pelatihan di terminal
model = DQN('MlpPolicy', env, 
            learning_rate=0.0005,
            buffer_size=50000,
            learning_starts=1000,
            batch_size=64,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=1000,
            exploration_fraction=0.2,
            exploration_final_eps=0.05,
            verbose=1)

# --- Memulai Pelatihan ---
print("--- Memulai Pelatihan Agen DQN ---")
model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=checkpoint_callback)
print("--- Pelatihan Selesai ---")

# --- Menyimpan Model Final ---
model.save(f"{LOG_DIR}/{MODEL_NAME}_final")
print(f"Model tersimpan di: {LOG_DIR}/{MODEL_NAME}_final.zip")

# Menutup lingkungan
env.close()