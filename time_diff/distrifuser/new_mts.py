import torch
import numpy as np
from new_pipelines import DistriPipeline
from new_utils import DistriConfig

import json
import os

from new_dataset import get_dataloader

from tqdm import tqdm
import pickle
import time

# 记录开始时间
start_time = time.time()
#目标：首先实现时间序列diffusion的单机分布式并行，稀疏计算策略、修正的异步groupNorm、预热步骤后续再实现
# 定义数据路径
# data_id = "SMAP"
# train_data_path = "data/Machine/SMAP_train.pkl"
# test_data_path = "data/Machine/SMAP_test.pkl"
# label_data_path = "data/Machine/SMAP_test_label.pkl"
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

# 加载配置
# config_path = "train_result/save5/SMAP_unconditional_True_split_10_diffusion_step_50/config.json"
# config_path = "train_result/MSL_unconditional_True_split10_diffusion_step50/config.json"
config_path = "train_result/save5/SMD_unconditional_True_split_10_diffusion_step_50/config.json"
with open(config_path, "r") as f:
    config = json.load(f)



# 更新配置参数
config["model"]["test_missing_ratio"] = 0.1
config["feature_dim"] = 38  # 设置SMAP 特征维度 25 MSL55
# 打印配置
print(json.dumps(config, indent=4))
iterator = iter(train_loader)# train_error_loader_list
try:
    shot_data = next(iterator)  # 这将返回一个 batch 数据
except StopIteration:
    print("The DataLoader is empty.")
#todo window_trick_evaluate_middle的内容搬到这里，只对model和diff_model(unet)新建一个Pipeline类
distri_config = DistriConfig(warmup_steps=4)
pipeline = DistriPipeline.from_pretrained(
    config,
    shot_data=shot_data,
    distri_config=distri_config,
    # pretrained_model_name_or_path="train_result/MSL_unconditional_True_split10_diffusion_step50/best-model.pth"
    # pretrained_model_name_or_path="train_result/save5/SMAP_unconditional_True_split_10_diffusion_step_50/best-model.pth"
    pretrained_model_name_or_path="train_result/save5/SMD_unconditional_True_split_10_diffusion_step_50/best-model.pth"
    
    # variant="fp16",
    # use_safetensors=True
)

pipeline.set_progress_bar_config(disable=distri_config.rank != 0)


# 创建结果保存目录
# result_base_folder = "window_result/SMAP"
# result_base_folder = "window_result/MSL"
result_base_folder = "window_result/SMD"

os.makedirs(result_base_folder, exist_ok=True)
target_folder = os.path.join(result_base_folder, "evaluation_results")
os.makedirs(target_folder, exist_ok=True)

#-------------------test0214--------------------
# from new_main_model import CSDI_Physio
# from new_im_utils import window_trick_evaluate_middle

# model = CSDI_Physio(config,'cuda:0', target_dim=38, ratio=0.1).to('cuda:0')
# weight_path = "train_result/save5/SMD_unconditional_True_split_10_diffusion_step_50/best-model.pth"
# model.load_state_dict(torch.load(weight_path, map_location='cuda:0'))
# print("Model2 loaded from:", weight_path)
# os.makedirs("window_result/SMD2/evaluation_results", exist_ok=True)
# window_trick_evaluate_middle(
#     model,
#     train_error_loader_list,
#     test_loader_list,
#     nsample=1,
#     scaler=1,
#     foldername="window_result/SMD2/evaluation_results",
#     epoch_number=0,
#     name=str(0),
#     split=split
# )
#-------------------test0214--------------------


nsample=1,
scaler=1
foldername=target_folder
epoch_number=0
name=str(0)
stop_number=-1
mean_scaler=0
#todo
with torch.no_grad():
    mse_total = 0
    mae_total = 0
    evalpoints_total = 0

    all_target = []
    all_observed_point = []
    all_observed_time = []
    all_evalpoint = []
    all_generated_samples = []
    all_middle = []
    test_loader2 = iter(test_loader_list)

    with tqdm(train_error_loader_list, mininterval=5.0, maxinterval=50.0) as it:
        for batch_no, test_batch in enumerate(it, start=1):
            # 计算strategy1的结果

            if batch_no == stop_number:
                break

            # output = pipeline.get_middle_evaluate(test_batch, nsample)
            output = pipeline(test_batch, nsample)

            samples, c_target, eval_points, observed_points, observed_time, middle_result = output
            # print("shape of samples is")
            # print(samples.shape)
            # print("shape of middle result is")
            # print(middle_result.shape)
            middle_result = middle_result.permute(0, 1, 3, 2)
            samples = samples.permute(0, 1, 3, 2)  # (B,nsample,L,K)
            c_target = c_target.permute(0, 2, 1)  # (B,L,K)
            eval_points = eval_points.permute(0, 2, 1)
            observed_points = observed_points.permute(0, 2, 1)

            # 计算strategy2的结果
            # output2 = pipeline.get_middle_evaluate(next(test_loader2), nsample)
            output2 = pipeline(next(test_loader2), nsample)
            samples2 = output2[0]
            eval_points2 = output2[2].permute(0, 2, 1)

            middle_result2 = output2[-1]
            middle_result2 = middle_result2.permute(0, 1, 3, 2)

            samples2 = samples2.permute(0, 1, 3, 2)  # (B,nsample,L,K)
            # samples_length = samples.shape[2]

            samples = samples.squeeze() * eval_points + samples2.squeeze() * eval_points2

            samples_length = samples.shape[1]
            # print(f"shape of samples after merging is {samples.shape}")

            # print(f"shape of middle result before merging is {middle_result.shape}")

            # print(f"shape of eval points is {eval_points.shape}")

            middle_result = middle_result.cpu() * eval_points.unsqueeze(
                1).cpu() + middle_result2.cpu() * eval_points2.unsqueeze(1).cpu()

            # print("shape of middle result after merging")
            # print(middle_result.shape)
            # 保存头条带
            if batch_no == 1:
                head = samples[0, 0: samples_length // split, :]
                # print("shape of head is")
                # print(head.shape)
                head_c_target = c_target[0, 0: samples_length // split, :]
                # print("shape of head c target is")
                # print(head_c_target.shape)
                head_observed_points = observed_points[0, 0: samples_length // split, :]
                # print("shape of observed points is")
                # print(head_observed_points.shape)
                head_middle = middle_result[0, :, 0: samples_length // split, :]
                # print("shape of head middle is")
                # print(head_middle.shape)  # -> [100,25,25]

            samples = samples[:, samples_length // split: samples_length - samples_length // split, :]
            c_target = c_target[:, samples_length // split: samples_length - samples_length // split, :]
            observed_points = observed_points[:, samples_length // split: samples_length - samples_length // split,
                              :]

            middle_result = middle_result[:, :, samples_length // split: samples_length - samples_length // split, :]

            eval_points = torch.ones_like(samples)
            samples_median = samples

            # print("shape of samples is")
            # print(samples.shape)
            # print("shape of c target is")
            # print(c_target.shape)
            all_target.append(c_target)
            all_evalpoint.append(eval_points)
            all_observed_point.append(observed_points)
            all_observed_time.append(observed_time)
            all_generated_samples.append(samples)
            all_middle.append(middle_result)

            mse_current = (
                                  ((samples_median - c_target)) ** 2
                          ) * (scaler ** 2)
            mae_current = (
                              torch.abs((samples_median - c_target))
                          ) * scaler

            mse_total += mse_current.sum().item()
            mae_total += mae_current.sum().item()
            evalpoints_total += torch.ones_like(samples).sum().item()

            it.set_postfix(
                ordered_dict={
                    "rmse_total": np.sqrt(mse_total / evalpoints_total),
                    "mae_total": mae_total / evalpoints_total,
                    "batch_no": batch_no,
                },
                refresh=True,
            )

            # if np.sqrt(mse_total / evalpoints_total) > 20:
            #     residual = ((samples_median.values - c_target)) ** 2 * (scaler ** 2)
            #     print(residual)
        # todo 只在rank0保存文件
            #
        if distri_config.rank == 0:
            with open(
                    foldername + f"/{epoch_number}-generated_outputs_nsample" + str(
                        nsample) + f"{name}_stop_number_{stop_number}.pk", "wb"
            ) as f:
                all_target = torch.cat(all_target, dim=0).to("cpu")
                all_evalpoint = torch.cat(all_evalpoint, dim=0).to("cpu")
                all_observed_point = torch.cat(all_observed_point, dim=0).to("cpu")
                all_observed_time = torch.cat(all_observed_time, dim=0).to("cpu")
                all_generated_samples = torch.cat(all_generated_samples, dim=0).to("cpu")
                all_middle = torch.cat(all_middle, dim=0).to("cpu")
                head = head.to("cpu")
                head_c_target = head_c_target.to("cpu")
                head_observed_points = head_observed_points.to("cpu")

                pickle.dump(
                    [
                        all_generated_samples,
                        all_target,
                        all_evalpoint,
                        all_observed_point,
                        all_observed_time,
                        head,
                        head_c_target,
                        head_observed_points,
                        scaler,
                        mean_scaler,
                        all_middle,
                        head_middle
                    ],
                    f,
                )
            # 记录结束时间
            end_time = time.time()

            # 计算经过的时间并打印
            elapsed_time = end_time - start_time
            print(f"程序运行时间: {elapsed_time:.2f} 秒")




