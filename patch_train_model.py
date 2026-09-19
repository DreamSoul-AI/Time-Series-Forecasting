#!/usr/bin/env python3
"""
修改 train_model.py 设置 max_samples=20000
"""

# 读取原文件
with open('src/train_model.py', 'r') as f:
    lines = f.readlines()

# 修改 max_samples 相关的行
new_lines = []
skip_until_line = None

for i, line in enumerate(lines):
    # 找到 max_samples 设置的开始
    if "# 设置训练集数量限制（None表示使用全部数据）" in line:
        # 替换整个 max_samples 设置块
        new_lines.append("    # 设置训练集数量限制为20000条序列（根据会议结论）\n")
        new_lines.append("    cfg['max_samples'] = 20000\n")
        new_lines.append("    print(f\"📊 训练集数量限制: {cfg['max_samples']} 条序列\")\n")
        
        # 跳过接下来的5行（原来的 max_samples 设置代码）
        skip_until_line = i + 5
        continue
    
    # 如果在跳过范围内，继续跳过
    if skip_until_line is not None and i <= skip_until_line:
        continue
    
    new_lines.append(line)

# 写入修改后的文件
with open('src/train_model.py', 'w') as f:
    f.writelines(new_lines)

print("✅ 成功修改 train_model.py")
print("📝 修改内容：")
print("  - 设置 max_samples = 20000")
print("  - 移除了动态获取配置的逻辑")

