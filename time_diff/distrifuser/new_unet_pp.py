import torch
from torch.nn import MultiheadAttention
from modules.pp.new_attn import DistriSelfAttentionPP
from new_diff_models import diff_CSDI
from torch import distributed as dist, nn
from models.base_model import BaseModel
from new_utils import DistriConfig
from distrifuser.modules.base_module import BaseModule
from modules.pp.new_conv1d import DistriConv1dPP



class NewUNetPP(BaseModel):  # for Patch Parallelism
    def __init__(self, model: diff_CSDI, distri_config: DistriConfig):
        """
        初始化方法接受一个预训练的 diff_CSDI 实例 (model) 和配置对象 (distri_config)
        """
        #断言传入的 model 必须是 diff_CSDI 的实例，确保类型安全。
        assert isinstance(model, diff_CSDI)

        super(NewUNetPP, self).__init__(model, distri_config)
        self.step=0

    def forward(
        self,
        x,
        cond_info,
        diffusion_step,
        strategy_type,
        begin: bool = False,
        record: bool = False,
    ):
        distri_config = self.distri_config
        if begin:
            self.step =1

        B, inputdim, K, L= x.shape #  b, c, h, w = x.shape
        route=0
        
        if distri_config.world_size == 1 or record:#单卡模式
            output = self.model(x, cond_info, diffusion_step, strategy_type)
            route=1
        else:#多卡模式

            # 判断是否需要通信（示例逻辑：每10步的第9步通信）
            communication_needed = (self.step % 10 == 9)
            is_whole_size = (self.step % 10 == 0)
            # communication_needed = (self.step % 2 == 1)
            # is_whole_size = (self.step % 2 == 0)
            static_inputs = self.static_inputs

            # CUDA图模式处理（仅在非通信步骤使用）
            if is_whole_size:#不分块数据，使用全量数据
                # static_inputs["diff_input"].copy_(x)
                # static_inputs["side_info"].copy_(cond_info)
                # static_inputs["t"].copy_(diffusion_step)
                # static_inputs["strategy_type"].copy_(strategy_type)
                # # 选择全步图（不分块数据处理）
                # self.cuda_graphs[0].replay()
                # output = self.static_outputs[0]
                output = self.model(x, cond_info, diffusion_step, strategy_type)
                route=2
            else:

                # 1.按rank分割数据
                rank = self.distri_config.rank
                boundary=L//self.distri_config.world_size
                x=x[:,:,:,rank*boundary:(rank+1)*boundary]
                cond_info=cond_info[:,:,:,rank*boundary:(rank+1)*boundary]

                static_inputs["diff_input"].copy_(x)
                static_inputs["side_info"].copy_(cond_info)
                static_inputs["t"].copy_(diffusion_step)
                static_inputs["strategy_type"].copy_(strategy_type)
                #异步图
                self.cuda_graphs.replay()
                output = self.static_outputs
                
                if communication_needed:# 通信步骤：收集各设备数据
                    if self.output_buffer is None:
                        self.output_buffer = torch.empty((B, K, L), device=output.device, dtype=output.dtype)
                    output_list = [torch.empty_like(output) for _ in range(distri_config.world_size)]
                    dist.all_gather(output_list, output, async_op=False)
                    torch.cat(output_list, dim=2, out=self.output_buffer)
                    output = self.output_buffer
                    route=3
                else:#非通信步骤：补0成全尺寸，以便处理
                    full_tensor = torch.zeros(B, K, L)
                    full_tensor[:,:,rank*boundary:(rank+1)*boundary] = output
                    output=full_tensor
                    route=4

                if record:#如果 record=True，则保存静态输入和其他必要的状态信息，以便后续可以捕捉 CUDA 图形。
                    if self.static_inputs is None:
                        self.static_inputs = {
                            "diff_input": x,
                            "side_info": cond_info,
                            "t": diffusion_step,
                            "strategy_type": strategy_type,
                        }
                    self.synchronize()
        
        # print(self.step,"-------------------",route)
        # if output is None:
        #     print("^^^^^^^^^^^^^^^^",route)

        self.step += 1
        self.counter += 1
        return output




