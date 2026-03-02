import os
import sys
# 获取当前脚本所在目录的绝对路径
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
# 将 pytorch 文件夹添加到 Python 的搜索路径中
sys.path.append(os.path.join(project_root, 'pytorch'))
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import pandas as pd
import librosa
from tqdm import tqdm
from models import Cnn14  # pytorch 文件夹已添加到 sys.path

# --- 你之前已经完成的部分 ---

class ESC50Dataset(Dataset):
    def __init__(self, csv_file, audio_dir, sample_rate=32000):
        self.df = pd.read_csv(csv_file)
        self.audio_dir = audio_dir
        self.sr = sample_rate

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        path = f"{self.audio_dir}/{self.df.iloc[idx]['filename']}"
        # 强制进行 32kHz 重采样以匹配 PANNs 预训练设置
        audio, _ = librosa.load(path, sr=self.sr, mono=True)
        
        # ESC-50 音频长度固定为 5秒 (32000 * 5 = 160000 采样点)
        if len(audio) < 160000:
            audio = np.pad(audio, (0, 160000 - len(audio)), 'constant')
        else:
            audio = audio[:160000]
            
        label = self.df.iloc[idx]['target']
        return torch.tensor(audio), torch.tensor(label)

def get_model(checkpoint_path, num_classes=50):
    # 1. 实例化原始 Cnn14 模型
    model = Cnn14(sample_rate=32000, window_size=1024, hop_size=320, 
                  mel_bins=64, fmin=50, fmax=14000, classes_num=527)
    
    # 2. 加载 AudioSet 527 类的预训练权重
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    
    # 3. 替换检测头（fc_audioset）为 ESC-50 的 50 类
    in_features = model.fc_audioset.in_features
    model.fc_audioset = nn.Linear(in_features, num_classes)
    
    # 4. 初始化新层的权重
    nn.init.xavier_uniform_(model.fc_audioset.weight)
    return model

# --- 新增的训练与验证逻辑 ---

def train(model, device, train_loader, optimizer, loss_func, epoch):
    model.train()
    total_loss = 0
    for batch_idx, (data, target) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch} [Train]")):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        # 前向传播：PANNs 模型内部会自动处理 Log-Mel 频谱转换
        output = model(data)
        loss = loss_func(output['clipwise_output'], target)
        
        # 反向传播与优化
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    return total_loss / len(train_loader)

def validate(model, device, test_loader, loss_func):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in tqdm(test_loader, desc="[Validating]"):
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            test_loss += loss_func(output['clipwise_output'], target).item()
            pred = output['clipwise_output'].argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader)
    accuracy = 100. * correct / len(test_loader.dataset)
    return test_loss, accuracy

# --- Main 启动部分 ---

if __name__ == "__main__":
    # 1. 路径设置（请根据你的实际路径修改）
    CSV_FILE = "D:/Datasets/ESC-50/meta/esc50.csv"
    AUDIO_DIR = "D:/Datasets/ESC-50/audio"
    CHECKPOINT_PATH = "./_my_research/checkpoints/Cnn14_mAP=0.431.pth"
    SAVE_PATH = "./_my_research/checkpoints/cnn14_esc50_best.pth"

    # 2. 硬件与超参数
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 16  # 如果显存不够（如小于8G），请调小此值
    EPOCHS = 30
    LR = 1e-4        # 微调建议使用较小的学习率

    # 3. 准备数据 (ESC-50 官方建议使用 fold 1-4 训练，fold 5 验证)
    full_dataset = ESC50Dataset(CSV_FILE, AUDIO_DIR)
    
    # 简单划分：前 1600 个作为训练，后 400 个作为测试
    train_idx = list(range(0, 1600))
    test_idx = list(range(1600, 2000))
    
    train_loader = DataLoader(Subset(full_dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(Subset(full_dataset, test_idx), batch_size=BATCH_SIZE, shuffle=False)

    # 4. 初始化模型与优化器
    print("Initializing PANNs CNN14 for ESC-50...")
    model = get_model(CHECKPOINT_PATH, num_classes=50).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    loss_func = nn.CrossEntropyLoss()

    # 5. 开始循环训练
    best_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        train_loss = train(model, device, train_loader, optimizer, loss_func, epoch)
        val_loss, val_acc = validate(model, device, test_loader, loss_func)
        
        print(f"Epoch {epoch}: Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # 保存表现最好的模型权重
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({'model': model.state_dict()}, SAVE_PATH)
            print(f"==> Best model saved with accuracy: {best_acc:.2f}%")

    print(f"Training Complete! Best Accuracy: {best_acc:.2f}%")