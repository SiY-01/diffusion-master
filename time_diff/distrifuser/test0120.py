import torch
import json
import os
import torch.nn as nn
from new_main_model import CSDI_Physio


# 修改一下打印的层数，以便替换掉大部分的conv层和attn层
split = 4  # 或者其他合适的值

#todo 修改配置类

config_path = "train_result/save5/SMAP_unconditional_True_split_10_diffusion_step_50/config.json"
with open(config_path, "r") as f:
    config = json.load(f)


# 更新配置参数
config["model"]["test_missing_ratio"] = 0.1
config["feature_dim"] = 25  # 设置SMAP 特征维度
# 打印配置
print(json.dumps(config, indent=4))

# 初始化模型并加载权重
model = CSDI_Physio(config, 'cuda:0', target_dim=config["feature_dim"],ratio=0.7).to('cuda:0')
weight_path = "train_result/save5/SMAP_unconditional_True_split_10_diffusion_step_50/best-model.pth"
model.load_state_dict(torch.load(weight_path, map_location='cuda:0'))
print("Model loaded from:", weight_path)
model=model.diffmodel



i=0
for name, module in model.named_modules():
    # 如果子模块是二维卷积层 (nn.Conv2d) 并且其内核大小不是 (1, 1) 或 1，则将常规的二维卷积层替换为分布式的卷积层 DistriConv2dPP，并且设置是否为第一层。
    j=0
    for subname, submodule in module.named_children():
        print("---------------------------------------")
        print(i,j)
        j = j + 1
        print(subname, submodule)
        # if isinstance(submodule, nn.Conv1d):
        #     # print("@L@")

    i = i + 1

#  针对已经存在网络模型 .pth 文件的情况
# import netron
#
# modelData = "train_result/save5/SMAP_unconditional_True_split_10_diffusion_step_50/best-model.pth"  # 定义模型数据保存的路径
# netron.start(modelData)  # 输出网络结构