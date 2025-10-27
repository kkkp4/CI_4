import matplotlib.pyplot as plt

# โครงสร้างโมเดลและค่า MAE ที่ได้จากการทำนายล่วงหน้า 10 วัน
configs = ['6', '10', '6-4', '8-6']
mae_scores = [0.075606, 0.072097, 0.073627, 0.073276]

# ทำให้แถบที่ดีที่สุดโดดเด่น (MAE ต่ำสุด)
best_index = mae_scores.index(min(mae_scores))
colors = ['skyblue' if i != best_index else 'orange' for i in range(len(mae_scores))]

# สร้างกราฟ
plt.figure(figsize=(10, 6))
plt.bar(configs, mae_scores, color=colors)

# ตกแต่งกราฟ
plt.title('Test MAE vs. MLP Hidden Layer Configurations (10-Day Prediction)')
plt.xlabel('MLP Hidden Layer Configuration')
plt.ylabel('Mean Absolute Error (MAE)')
plt.ylim(0.07, 0.078)

# ใส่ค่า MAE บนแต่ละแท่ง
for i, v in enumerate(mae_scores):
    plt.text(i, v + 0.0005, f"{v:.5f}", ha='center', fontweight='bold')

plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
