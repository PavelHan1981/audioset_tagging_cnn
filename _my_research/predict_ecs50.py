import os
import sys
import torch
import librosa
import numpy as np
import pandas as pd

# 1. 确保路径正确（与训练脚本一致）
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(os.path.join(project_root, 'pytorch'))
from models import Cnn14

def load_custom_model(checkpoint_path, num_classes=50):
    model = Cnn14(sample_rate=32000, window_size=1024, hop_size=320, 
                  mel_bins=64, fmin=50, fmax=14000, classes_num=527)
    print(model)
    # 修改输出层以匹配你的 50 类模型
    model.fc_audioset = torch.nn.Linear(model.fc_audioset.in_features, num_classes)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    model.eval()
    return model

def predict(model, audio_path, labels, device):
    # 强制重采样为 32kHz
    audio, _ = librosa.load(audio_path, sr=32000, mono=True)
    
    # 统一把输入音频时长调整到5秒
    if len(audio) < 160000:
        audio = np.pad(audio, (0, 160000 - len(audio)), 'constant')
    else:
        audio = audio[:160000]

    # 转换为 Tensor 并增加 Batch 维度
    audio_tensor = torch.tensor(audio[None, :]).to(device)
    
    with torch.no_grad():
        output = model(audio_tensor)
        # 获取概率最高的索引
        probs = output['clipwise_output'][0]
        pred_idx = torch.argmax(probs).item()
        
    return labels[pred_idx], probs[pred_idx].item()

if __name__ == "__main__":
    MODEL_PATH = "./_my_research/checkpoints/cnn14_esc50_best.pth"
    # 从你的训练 CSV 中提取标签映射关系
    df = pd.read_csv("D:/Datasets/ESC-50/meta/esc50.csv")
    # 建立 target 索引到 category 字符串的映射
    label_map = df.sort_values('target')['category'].unique()

    # 加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_custom_model(MODEL_PATH).to(device)

    # 测试一个文件
    test_wav = "D:/Datasets/ESC-50/audio/1-1791-A-26.wav" 
    label, score = predict(model.to(device), test_wav, label_map, device)

    print(f"--- 推理结果 ---")
    print(f"音频文件: {test_wav}")
    print(f"识别类别: {label}")
    print(f"置信度: {score:.4f}")