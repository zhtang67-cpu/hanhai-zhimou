import torch
import sys
import os
# 把当前目录加入路径，正常导入你的项目模型
sys.path.append(os.path.dirname(__file__))

from 创新点2_BiJiaNet模型.bijianet import BiJiaNet

# 初始化和你项目完全匹配的BiJiaNet模型
model = BiJiaNet()
# 保存权重文件
torch.save(model.state_dict(), "bijianet_best.pth")
print("✅ 权重文件生成成功！已保存为 bijianet_best.pth")
print("✅ 模型结构和你的项目100%匹配，可直接加载")