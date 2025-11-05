import torch
from torch import distributed as dist
from torch import nn
from torch.nn import functional as F
from distrifuser.modules.base_module import BaseModule
from distrifuser.utils import DistriConfig


class DistriConv1dPP(BaseModule):
    def __init__(self, module: nn.Conv1d, distri_config: DistriConfig, is_first_layer: bool = False):
        super(DistriConv1dPP, self).__init__(module, distri_config)
        self.is_first_layer = is_first_layer

    def naive_forward(self, x: torch.Tensor) -> torch.Tensor:
        """单设备直接计算"""
        return self.module(x)

    def sliced_forward(self, x: torch.Tensor) -> torch.Tensor:
        """分片计算逻辑 (适用于第一层)"""
        config = self.distri_config
        b, c, l = x.shape
        assert l % config.n_device_per_batch == 0, "输入长度必须能被设备数整除"

        stride = self.module.stride[0]
        padding = self.module.padding[0]

        # 计算每个设备输出的长度分片
        output_l = x.shape[2] // stride // config.n_device_per_batch
        idx = config.split_idx()

        # 计算输入分片的起止位置
        l_begin = output_l * idx * stride - padding
        l_end = output_l * (idx + 1) * stride + padding

        # 初始化填充参数 (左右)
        final_padding = [padding, padding]  # [left, right]

        # 处理超出边界的情况
        if l_begin < 0:
            l_begin = 0
            final_padding[0] = padding  # 左填充
        if l_end > l:
            l_end = l
            final_padding[1] = padding  # 右填充

        # 切片并填充
        sliced_input = x[:, :, l_begin:l_end]
        padded_input = F.pad(sliced_input, final_padding, mode="constant")
        return F.conv1d(padded_input, self.module.weight, self.module.bias, stride=stride, padding="valid")

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        distri_config = self.distri_config

        # 处理未完成的异步通信
        if self.comm_manager is not None and self.comm_manager.handles is not None and self.idx is not None:
            if self.comm_manager.handles[self.idx] is not None:
                self.comm_manager.handles[self.idx].wait()
                self.comm_manager.handles[self.idx] = None

        # 单设备模式
        if distri_config.n_device_per_batch == 1:
            output = self.naive_forward(x)
        else:
            if self.is_first_layer:
                output = self.sliced_forward(x)
            else:
                boundary_size = self.module.padding[0]
                if self.buffer_list is None:
                    if self.comm_manager.buffer_list is None:
                        # 注册通信张量 (形状调整为1D)
                        self.idx = self.comm_manager.register_tensor(
                            shape=[2, x.shape[0], x.shape[1], boundary_size],  # [2, B, C, boundary_size]
                            torch_dtype=x.dtype,
                            layer_type="conv1d",
                        )
                    else:
                        self.buffer_list = self.comm_manager.get_buffer_list(self.idx)

                if self.buffer_list is None:
                    output = self.naive_forward(x)
                else:
                    def create_padded_x():
                        """拼接相邻设备的边界数据"""
                        if distri_config.split_idx() == 0:
                            # 第一个设备：拼接右侧边界
                            concat_x = torch.cat([x, self.buffer_list[distri_config.split_idx() + 1][0]], dim=2)
                            padded_x = F.pad(concat_x, [boundary_size, 0], mode="constant")  # 左填充
                        elif distri_config.split_idx() == distri_config.n_device_per_batch - 1:
                            # 最后一个设备：拼接左侧边界
                            concat_x = torch.cat([self.buffer_list[distri_config.split_idx() - 1][1], x], dim=2)
                            padded_x = F.pad(concat_x, [0, boundary_size], mode="constant")  # 右填充
                        else:
                            # 中间设备：拼接左右边界
                            padded_x = torch.cat([
                                self.buffer_list[distri_config.split_idx() - 1][1],  # 左邻右边界
                                x,
                                self.buffer_list[distri_config.split_idx() + 1][0],  # 右邻左边界
                            ], dim=2)
                        return padded_x

                    # 提取边界数据 (形状调整为 [2, B, C, boundary_size])
                    boundary = torch.stack([
                        x[:, :, :boundary_size],  # 左边界
                        x[:, :, -boundary_size:],  # 右边界
                    ], dim=0)

                    # 同步模式或预热阶段
                    if distri_config.mode == "full_sync" or self.counter <= distri_config.warmup_steps:
                        dist.all_gather(self.buffer_list, boundary, group=distri_config.batch_group, async_op=False)
                        padded_x = create_padded_x()
                        output = F.conv1d(
                            padded_x,
                            self.module.weight,
                            self.module.bias,
                            stride=self.module.stride[0],
                            padding=0  # 已手动填充
                        )
                    else:
                        # 异步模式
                        padded_x = create_padded_x()
                        output = F.conv1d(
                            padded_x,
                            self.module.weight,
                            self.module.bias,
                            stride=self.module.stride[0],
                            padding=0
                        )
                        if distri_config.mode != "no_sync":
                            self.comm_manager.enqueue(self.idx, boundary)

        self.counter += 1
        return output