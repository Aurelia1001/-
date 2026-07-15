import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
import math

import os

# ==========================================
# 1. 数据下载、清洗与 EDA
# ==========================================
def load_and_merge_data():
    print(">>> 正在下载并拼接多源数据...")
    d10 = load_dataset("Antajitters/WindSpeed_10m", split="train").to_pandas()
    d50 = load_dataset("Antajitters/WindSpeed_50m", split="train").to_pandas()
    d100 = load_dataset("Antajitters/WindSpeed_100m", split="train").to_pandas()

    d10 = d10.add_suffix('_10m').rename(columns={'Date & Time Stamp_10m': 'Timestamp'})
    d50 = d50.add_suffix('_50m').rename(columns={'Date & Time Stamp_50m': 'Timestamp'})
    d100 = d100.add_suffix('_100m').rename(columns={'Date & Time Stamp_100m': 'Timestamp'})

    df = pd.merge(d10, d50, on='Timestamp', how='inner')
    df = pd.merge(df, d100, on='Timestamp', how='inner')
    
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df = df.sort_values('Timestamp').reset_index(drop=True)
    
    # 前向+后向填充缺失值
    df = df.ffill().bfill()
    return df

def generate_eda_plots(df):
    print(">>> 正在生成探索性数据分析(EDA)图表...")
    os.makedirs("results", exist_ok=True)
    
    # 1. 相关性热力图
    plt.figure(figsize=(14, 10))
    cols = [c for c in df.columns if '10m' in c and 'Timestamp' not in c]
    corr = df[cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Feature Correlation Heatmap (10m Sensor)")
    plt.tight_layout()
    plt.savefig("results/1_Correlation_Heatmap.png")
    plt.close()

    # 2. 数据分布图
    plt.figure(figsize=(12, 8))
    plot_cols = ['SpeedAvg_10m', 'TemperatureAvg_10m', 'PressureAvg_10m', 'HumidtyAvg_10m']
    for i, col in enumerate(plot_cols):
        plt.subplot(2, 2, i+1)
        sns.histplot(df[col], kde=True, bins=50, color='teal')
        plt.title(f"Distribution of {col}")
    plt.tight_layout()
    plt.savefig("results/2_Data_Distribution.png")
    plt.close()

# ==========================================
# 2. 数据集构造 (支持多步预测)
# ==========================================
class TimeSeriesDataset(Dataset):
    def __init__(self, data, target_col_idx, seq_len, pred_len):
        self.data = data
        self.target_col_idx = target_col_idx
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, index):
        x = self.data[index : index + self.seq_len]
        y = self.data[index + self.seq_len : index + self.seq_len + self.pred_len, self.target_col_idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

def prepare_dataloaders(df, target_col='SpeedAvg_10m', seq_len=48, pred_len=1):
    features = df.drop(columns=['Timestamp']).values
    target_idx = df.drop(columns=['Timestamp']).columns.get_loc(target_col)
    
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    n = len(features_scaled)
    train_end, val_end = int(n * 0.7), int(n * 0.9)
    
    train_ds = TimeSeriesDataset(features_scaled[:train_end], target_idx, seq_len, pred_len)
    val_ds = TimeSeriesDataset(features_scaled[train_end:val_end], target_idx, seq_len, pred_len)
    test_ds = TimeSeriesDataset(features_scaled[val_end:], target_idx, seq_len, pred_len)
    
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    
    return train_loader, val_loader, test_loader, features.shape[1]

# ==========================================
# 3. 核心模型定义
# ==========================================
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TransformerModel(nn.Module):
    def __init__(self, input_size, d_model, nhead, num_layers, output_size):
        super(TransformerModel, self).__init__()
        self.embedding = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, output_size)

    def forward(self, x):
        x = self.embedding(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        return self.fc(x[:, -1, :])

# ==========================================
# 4. 训练、评估与可视化引擎
# ==========================================
def run_linear_baseline(train_loader, test_loader, task_name):
    def extract_xy(loader):
        X_list, Y_list = [], []
        for x, y in loader:
            X_list.append(x.view(x.size(0), -1).numpy())
            Y_list.append(y.numpy())
        return np.vstack(X_list), np.vstack(Y_list)
        
    X_train, Y_train = extract_xy(train_loader)
    X_test, Y_test = extract_xy(test_loader)
    
    model = LinearRegression()
    model.fit(X_train, Y_train)
    preds = model.predict(X_test)
    
    evaluate_and_plot(Y_test, preds, f"LinearRegression_{task_name}")

def train_and_eval_dl(model, train_loader, test_loader, model_name, task_name, epochs=15):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    print(f"\n>>> 训练 {model_name} [{task_name}]...")
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            
    # 保存模型
    file_path = f"results/{model_name}_{task_name}.pth"
    torch.save(model.state_dict(), file_path)
    
    # 评估
    model.eval()
    preds, actuals = [], []
    with torch.no_grad():
        for x, y in test_loader:
            preds.append(model(x).numpy())
            actuals.append(y.numpy())
            
    evaluate_and_plot(np.vstack(actuals), np.vstack(preds), f"{model_name}_{task_name}")

def evaluate_and_plot(y_true, y_pred, name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print(f"[{name}] MSE: {mse:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f}")
    
    plt.figure(figsize=(12, 4))
    # 对于多步预测，我们取第一个预测步长进行可视化展示
    plt.plot(y_true[:200, 0], label='True Wind Speed', alpha=0.7)
    plt.plot(y_pred[:200, 0], label='Predicted', alpha=0.7)
    plt.title(f"{name} Prediction vs True")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/3_Pred_{name}.png")
    plt.close()

# ==========================================
# 主程序流
# ==========================================
if __name__ == "__main__":
    df = load_and_merge_data()
    generate_eda_plots(df)
    
    # 任务定义：(任务名称, 预测步长)
    # 单步=1，1小时=6(10分钟/步)，16小时=96
    tasks = [
        ("SingleStep", 1), 
        ("Multi_1_Hour", 6), 
        ("Multi_16_Hours", 96)
    ]
    
    for task_name, pred_len in tasks:
        print(f"\n{'='*40}\n开始执行任务: {task_name} (预测未来 {pred_len} 步)\n{'='*40}")
        train_loader, val_loader, test_loader, input_size = prepare_dataloaders(df, seq_len=48, pred_len=pred_len)
        
        # 1. Linear Regression
        run_linear_baseline(train_loader, test_loader, task_name)
        
        # 2. LSTM
        lstm = LSTMModel(input_size=input_size, hidden_size=64, num_layers=2, output_size=pred_len)
        train_and_eval_dl(lstm, train_loader, test_loader, "LSTM", task_name, epochs=10)
        
        # 3. Transformer
        transformer = TransformerModel(input_size=input_size, d_model=32, nhead=4, num_layers=2, output_size=pred_len)
        train_and_eval_dl(transformer, train_loader, test_loader, "Transformer", task_name, epochs=10)
        
    print("\n>>> 全部任务运行完毕！图表和模型均已保存在 results/ 文件夹下。")