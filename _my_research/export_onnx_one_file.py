import torch
import os
import sys
import onnx

# 1. 环境路径修复：确保能找到 PANNs 的底层工具类
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(os.path.join(project_root, 'pytorch'))

from models import Cnn14

def export_for_rk3588(checkpoint_path, final_onnx_path):
    # --- 第一阶段：构建并加载模型 ---
    print(f"正在加载模型权重: {checkpoint_path}...")
    
    # 初始化 50 类的 CNN14 模型
    model = Cnn14(sample_rate=32000, window_size=1024, hop_size=320, 
                  mel_bins=64, fmin=50, fmax=14000, classes_num=527)
    model.fc_audioset = torch.nn.Linear(model.fc_audioset.in_features, 50)
    
    # 加载你训练好的 93.4% 准确率权重
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    model.eval()

    # --- 第二阶段：导出为中间 ONNX (Opset 12) ---
    # RK3588 NPU 对 Opset 12 的支持最稳健，且建议使用静态 Shape
    temp_onnx = "temp_model_with_external.onnx"
    dummy_input = torch.randn(1, 160000) # 5秒 32kHz 音频

    print(f"执行初步导出 (Opset 12)...")
    torch.onnx.export(
        model, 
        dummy_input, 
        temp_onnx,
        export_params=True,
        opset_version=12,          # 降级至 12 以适配 RKNN 转换工具
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=None          # RK3588 部署建议关闭动态维度
    )

    # --- 第三阶段：自动合并 .data 权重到单个文件 ---
    # 即使是 Opset 12，大模型也可能被存为外部数据，我们需要强制合并
    print(f"正在检测并合并外部权重数据到单文件...")
    try:
        # 加载刚才导出的模型（它会自动寻找旁边的 .data 文件）
        onnx_model = onnx.load(temp_onnx)
        
        # 强制保存为单一文件（save_as_external_data=False）
        # 这会把所有权重数值写进 .onnx 文件的 Protobuf 结构中
        onnx.save_model(
            onnx_model, 
            final_onnx_path, 
            save_as_external_data=False 
        )
        
        # 清理中间产生的临时文件
        if os.path.exists(temp_onnx):
            os.remove(temp_onnx)
        data_file = temp_onnx + ".data"
        if os.path.exists(data_file):
            os.remove(data_file)
            
        print(f"✅ 导出成功！生成的单文件模型路径: {final_onnx_path}")
        print(f"文件大小约为: {os.path.getsize(final_onnx_path) / (1024*1024):.2f} MB")

    except Exception as e:
        print(f"❌ 合并失败: {e}")

if __name__ == "__main__":
    CHECKPOINT = "./_my_research/checkpoints/cnn14_esc50_best.pth"
    OUTPUT = "./_my_research/checkpoints/cnn14_esc50_rk3588.onnx"
    
    export_for_rk3588(CHECKPOINT, OUTPUT)