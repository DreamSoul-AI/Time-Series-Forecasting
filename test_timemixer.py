import torch
import sys
sys.path.append('src')
from model.timemixer import TimeMixer

def test_timemixer():
    print("🧪 测试TimeMixer模型...")
    
    # 测试模型创建
    data_shape = (1, 384, 3)
    model = TimeMixer(data_shape, 128, 1, 384, 96)
    print('✅ TimeMixer模型创建成功')
    
    # 测试前向传播
    input_data = {
        'data': torch.randn(1, 512, 3)
    }
    try:
        output = model(input_data)
        print('✅ 前向传播成功')
        print(f'输出形状: {output["predicted_steps"].shape}')
        print(f'目标形状: {output["target"].shape}')
        print(f'损失: {output["loss"].item():.6f}')
        
        # 检查输出是否合理
        pred = output["predicted_steps"]
        target = output["target"]
        
        if pred.shape == target.shape:
            print('✅ 输出形状匹配')
        else:
            print('❌ 输出形状不匹配')
            
        if not torch.isnan(output["loss"]):
            print('✅ 损失值正常')
        else:
            print('❌ 损失值为NaN')
            
    except Exception as e:
        print(f'❌ 前向传播失败: {e}')
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_timemixer() 