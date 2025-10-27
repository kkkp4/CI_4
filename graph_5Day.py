import matplotlib.pyplot as plt

# ข้อมูลจากผลการทดลองของคุณ
configs = ['6', '10', '6-4', '8-6']
mae_scores = [0.067634, 0.071655, 0.067763, 0.064734]

# กำหนดสีให้แท่งที่ดีที่สุด (8-6) โดดเด่น
colors = ['skyblue', 'skyblue', 'skyblue', 'orange']

# สร้างกราฟแท่ง
plt.figure(figsize=(10, 6))
plt.bar(configs, mae_scores, color=colors)

# ตกแต่งกราฟ
plt.title('Test MAE vs. MLP Hidden Layer Configurations 5 Day')
plt.xlabel('MLP Hidden Layer Configuration')
plt.ylabel('Mean Absolute Error (MAE)')
plt.ylim(0.06, 0.075)

# แสดงค่าบนแต่ละแท่ง
for i, v in enumerate(mae_scores):
    plt.text(i, v + 0.0005, f"{v:.4f}", ha='center', fontweight='bold')

# แสดงกราฟ
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
