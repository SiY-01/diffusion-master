import torch
import numpy as np
from new_utils import DistriConfig

import json
import os

from dataset import get_dataloader #test 1

from tqdm import tqdm
import pickle
import time

# 记录开始时间
start_time = time.time()

# data_id = "MSL"
# train_data_path = "data/Machine/MSL_train.pkl"
# test_data_path = "data/Machine/MSL_test.pkl"
# label_data_path = "data/Machine/MSL_test_label.pkl"
data_id = "SMD"
train_data_path = "data/Machine/SMD_train.pkl"
test_data_path = "data/Machine/SMD_test.pkl"
label_data_path = "data/Machine/SMD_test_label.pkl"

# 获取数据加载器
split = 4  # 或者其他合适的值
train_loader, valid_loader, train_error_loader_list, test_loader_list = get_dataloader(
    train_data_path,
    test_data_path,
    label_data_path,
    batch_size=24,
    window_split=2,
    split=split
)


# config_path = "train_result/MSL_unconditional_True_split10_diffusion_step50/config.json"
config_path = "train_result/save5/SMD_unconditional_True_split_10_diffusion_step_50/config.json"
with open(config_path, "r") as f:
    config = json.load(f)



# 更新配置参数
config["model"]["test_missing_ratio"] = 0.1
config["feature_dim"] = 38  # 设置SMAP 特征维度 25 MSL55
# 打印配置
print(json.dumps(config, indent=4))

distri_config = DistriConfig(warmup_steps=4)


#-------------------test0214--------------------
from new_main_model import CSDI_Physio #test 2
from new_im_utils import window_trick_evaluate_middle #test 3

model = CSDI_Physio(config,'cuda:0', target_dim=38, ratio=0.1).to('cuda:0')
weight_path = "train_result/save5/SMD_unconditional_True_split_10_diffusion_step_50/best-model.pth"
model.load_state_dict(torch.load(weight_path, map_location='cuda:0'))
print("Model2 loaded from:", weight_path)
os.makedirs("window_result/SMD2/evaluation_results", exist_ok=True)
window_trick_evaluate_middle(
    model,
    train_error_loader_list,
    test_loader_list,
    nsample=1,
    scaler=1,
    foldername="window_result/SMD2/evaluation_results",
    epoch_number=0,
    name=str(0),
    split=split
)
#-------------------test0214--------------------







