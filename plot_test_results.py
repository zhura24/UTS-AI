import pandas as pd
import matplotlib.pyplot as plt

def plot_from_csv(csv_file="test_rewards.csv"):
    """Membaca data dari CSV dan membuat bar chart reward per episode."""
    try:
        # Membaca data menggunakan pandas
        df = pd.read_csv(csv_file)
        
        episodes = df['Episode']
        rewards = df['TotalReward']

        # --- Membuat Plot ---
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.figure(figsize=(10, 6))

        # Membuat bar chart dengan warna berbeda untuk reward positif dan negatif
        colors = ['limegreen' if r > 0 else 'tomato' for r in rewards]
        bars = plt.bar(episodes, rewards, color=colors)

        # Menambahkan label nilai di atas setiap bar
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2.0, yval, f'{yval:.2f}', va='bottom' if yval >= 0 else 'top', ha='center')

        # Menambahkan garis horizontal untuk rata-rata reward
        avg_reward = rewards.mean()
        plt.axhline(avg_reward, color='royalblue', linestyle='--', linewidth=2, label=f'Rata-rata Reward: {avg_reward:.2f}')

        plt.title('Performa Agen Final: Reward per Episode', fontsize=16, fontweight='bold')
        plt.xlabel('Episode', fontsize=12)
        plt.ylabel('Total Reward', fontsize=12)
        plt.xticks(episodes) # Memastikan semua nomor episode (1, 2, 3, ...) muncul di sumbu x
        plt.legend()
        plt.tight_layout()

        # Menyimpan grafik ke file
        output_filename = 'final_performance_graph.png'
        plt.savefig(output_filename)
        print(f"\nGrafik performa final berhasil disimpan sebagai '{output_filename}'")
        
    except FileNotFoundError:
        print(f"Error: File '{csv_file}' tidak ditemukan.")
        print("Pastikan Anda sudah menjalankan 'test_agent.py' terlebih dahulu untuk menghasilkan file CSV.")
    except Exception as e:
        print(f"Terjadi kesalahan: {e}")

if __name__ == '__main__':
    plot_from_csv()