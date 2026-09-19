#!/usr/bin/env python3
"""
修改 smarthome.py 添加 device_id 字段
"""

# 读取原文件
with open('src/dataset/smarthome.py', 'r') as f:
    lines = f.readlines()

# 找到 __getitem__ 方法的位置
new_lines = []
i = 0
while i < len(lines):
    line = lines[i]
    
    # 在 __getitem__ 方法之前插入 get_device_id 方法
    if '    def __getitem__(self, index):' in line:
        # 插入 get_device_id 方法
        new_lines.append('    def get_device_id(self, device_name):\n')
        new_lines.append('        """将设备名称映射为数字ID"""\n')
        new_lines.append('        # 10个LS设备的映射（按数据量排序）\n')
        new_lines.append('        device_map = {\n')
        new_lines.append("            'LS019': 1,  'LS015': 2,  'LS007': 3,  'LS014': 4,  'LS004': 5,\n")
        new_lines.append("            'LS016': 6,  'LS020': 7,  'LS017': 8,  'LS018': 9,  'LS011': 10,\n")
        new_lines.append('        }\n')
        new_lines.append('        return device_map.get(device_name, 99)  # 未知设备返回99\n')
        new_lines.append('\n')
        
        # 添加 __getitem__ 方法头
        new_lines.append(line)
        i += 1
        
        # 复制接下来的3行（subset_index, index_, subset）
        for _ in range(3):
            new_lines.append(lines[i])
            i += 1
        
        # 现在 lines[i] 应该是: input = {'data': ...
        # 跳过这一行，用新的替换
        old_input_line = lines[i]
        i += 1
        
        # 添加新的代码
        new_lines.append('        \n')
        new_lines.append('        # 从subset中提取device信息 (格式: room~year~device, 例如 hh105~2015~LS019)\n')
        new_lines.append("        room, year, device = subset.split('~')\n")
        new_lines.append('        \n')
        new_lines.append('        # 将device名称映射为device_id（数字）\n')
        new_lines.append('        device_id = self.get_device_id(device)\n')
        new_lines.append('        \n')
        new_lines.append('        input = {\n')
        new_lines.append("            'data': self.data[subset]['data'][index_], \n")
        new_lines.append("            't_start': self.data[subset]['t_start'][index_],\n")
        new_lines.append("            'device_id': device_id,  # 新增：用于均衡采样\n")
        new_lines.append("            'device_name': device,   # 新增：方便调试\n")
        new_lines.append("            'subset': subset         # 新增：方便调试\n")
        new_lines.append('        }\n')
        
        # 继续复制剩余的行
        continue
    else:
        new_lines.append(line)
        i += 1

# 写入修改后的文件
with open('src/dataset/smarthome.py', 'w') as f:
    f.writelines(new_lines)

print("✅ 成功修改 smarthome.py，添加了 device_id 字段")
print("📝 修改内容：")
print("  1. 添加了 get_device_id() 方法")
print("  2. __getitem__() 现在返回: {'data', 't_start', 'device_id', 'device_name', 'subset'}")

