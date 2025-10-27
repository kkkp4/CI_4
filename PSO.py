import random
import math

# CONFIG
INPUT_ATTRS = [0, 2, 3, 4, 5, 6, 7, 8]   # index ของ input ใน row ที่ตัดมาแล้ว
OUTPUT_ATTR_INDEX = 1  
FORWARD_SHIFT = 240  # 5 days ahead (5 x 24) เปลี่ยนตามวันที่ต้องการทำนาย
NUM_INPUTS = len(INPUT_ATTRS)
NUM_OUTPUTS = 1
TRAIN_SPLIT = 0.9
NUM_PARTICLES = 30
MAX_ITER = 20

# Activation
def sigmoid(x):
    if x < -709:
        return 0.0
    elif x > 709:
        return 1.0
    return 1 / (1 + math.exp(-x))

# MAE
def mean_absolute_error(predictions, targets):
    error = 0.0
    for p, t in zip(predictions, targets):
        error += abs(p - t)
    return error / len(predictions)

# Normalization
def normalize_dataset(dataset):
    min_vals = [min(col) for col in zip(*dataset)]
    max_vals = [max(col) for col in zip(*dataset)]
    norm_data = []
    for row in dataset:
        norm_row = []
        for i, val in enumerate(row):
            if max_vals[i] == min_vals[i]:
                norm_row.append(0.0)
            else:
                norm_row.append((val - min_vals[i]) / (max_vals[i] - min_vals[i]))
        norm_data.append(norm_row)
    return norm_data

# Load Data
def load_data(filename):
    with open(filename, 'r') as f:
        lines = f.readlines()[1:]

    # ใช้เฉพาะ attributes ที่จำเป็น (3, 5, 6, 8, 10, 11, 12, 13, 14)
    USED_ATTR_INDEXES = [3, 5, 6, 8, 10, 11, 12, 13, 14]

    data = []
    for line in lines:
        parts = line.strip().split(',')
        if len(parts) < 15:
            continue
        row = []
        skip = False
        for i in USED_ATTR_INDEXES:
            val = parts[i].replace(',', '.')
            try:
                v = float(val)
                if v == -200:
                    skip = True
                row.append(v)
            except:
                skip = True
        if not skip and len(row) == len(USED_ATTR_INDEXES):
            data.append(row)
    return data

# Prepare Dataset
def prepare_dataset(raw_data, forward_shift):
    inputs, targets = [], []
    for i in range(len(raw_data) - forward_shift):
        input_row = [raw_data[i][idx] for idx in INPUT_ATTRS]
        output_val = raw_data[i + forward_shift][OUTPUT_ATTR_INDEX]
        inputs.append(input_row)
        targets.append([output_val])
    return inputs, targets

# MLP Feedforward
def feedforward(weights, inputs, layer_sizes):
    current_input = inputs[:]
    offset = 0
    for layer_index in range(len(layer_sizes)):
        next_input = []
        num_inputs = len(current_input)
        num_outputs = layer_sizes[layer_index]
        for o in range(num_outputs):
            sum_o = 0
            for i in range(num_inputs):
                sum_o += weights[offset] * current_input[i]
                offset += 1
            sum_o += weights[offset]  # bias
            offset += 1
            next_input.append(sigmoid(sum_o))
        current_input = next_input
    return current_input

# Particle class
class Particle:
    def __init__(self, num_weights):
        self.position = [random.uniform(-1, 1) for _ in range(num_weights)]
        self.velocity = [random.uniform(-0.1, 0.1) for _ in range(num_weights)]
        self.best_position = list(self.position)
        self.best_error = float('inf')

# PSO Training
def train_pso(train_x, train_y, layer_sizes):
    num_weights = 0
    layer_inputs = NUM_INPUTS
    for layer_outputs in layer_sizes:
        num_weights += (layer_inputs + 1) * layer_outputs
        layer_inputs = layer_outputs

    particles = [Particle(num_weights) for _ in range(NUM_PARTICLES)]
    global_best_position = []
    global_best_error = float('inf')

    for iteration in range(MAX_ITER):
        for p in particles:
            predictions = []
            for x in train_x:
                pred = feedforward(p.position, x, layer_sizes)
                predictions.append(pred[0])
            error = mean_absolute_error(predictions, [t[0] for t in train_y])

            if error < p.best_error:
                p.best_error = error
                p.best_position = list(p.position)

            if error < global_best_error:
                global_best_error = error
                global_best_position = list(p.position)

        for p in particles:
            for i in range(len(p.position)):
                r1 = random.random()
                r2 = random.random()
                cognitive = 2 * r1 * (p.best_position[i] - p.position[i])
                social = 2 * r2 * (global_best_position[i] - p.position[i])
                p.velocity[i] = 0.7 * p.velocity[i] + cognitive + social
                p.position[i] += p.velocity[i]
        print(f"Iteration {iteration+1}, Best MAE: {global_best_error:.6f}")
    return global_best_position

if __name__ == "__main__":
    print("Loading data...")
    raw_data = load_data("AirQualityUCI.csv")
    print(f"Total valid rows: {len(raw_data)}")

    print("Preparing 10-day ahead data...")
    inputs, targets = prepare_dataset(raw_data, FORWARD_SHIFT)

    print("Normalizing...")
    full_data = [x + y for x, y in zip(inputs, targets)]
    norm_data = normalize_dataset(full_data)
    norm_inputs = [row[:NUM_INPUTS] for row in norm_data]
    norm_targets = [row[NUM_INPUTS:] for row in norm_data]

    split_idx = int(len(norm_inputs) * TRAIN_SPLIT)
    train_x = norm_inputs[:split_idx]
    train_y = norm_targets[:split_idx]
    test_x = norm_inputs[split_idx:]
    test_y = norm_targets[split_idx:]

    configs = [
        [6],         # 1 hidden layer: 6 nodes
        [10],        # 1 hidden layer: 10 nodes
        [6, 4],      # 2 hidden layers: 6 -> 4
        [8, 6]       # 2 hidden layers: 8 -> 6
    ]

    for config in configs:
        print(f"\n=== Training MLP with layers: {config} ===")
        best_weights = train_pso(train_x, train_y, config)

        predictions = []
        for x in test_x:
            pred = feedforward(best_weights, x, config)
            predictions.append(pred[0])

        mae = mean_absolute_error(predictions, [t[0] for t in test_y])
        print(f"Test MAE (config {config}): {mae:.6f}")
