import torch
from TSDiffPipeline import TSDiffPipeline
from utils import DistriConfig, PatchParallelismCommManager
from torch import distributed as dist

class DistriPipeline:
    def __init__(self, pipeline: TSDiffPipeline, module_config: DistriConfig,shot_data=None):
        self.pipeline = pipeline
        self.distri_config = module_config
        self.static_inputs = {}
        self.prepare(shot_data)

    @staticmethod
    def from_pretrained(config,shot_data,distri_config: DistriConfig, pretrained_model_name_or_path):
        device = distri_config.device
        torch_dtype = torch.float16
        pipeline = TSDiffPipeline.from_pretrained(
            config,pretrained_model_name_or_path, torch_dtype=torch_dtype,distri_config=distri_config
        )
        return DistriPipeline(pipeline, distri_config,shot_data)

    def set_progress_bar_config(self, **kwargs):
        # 模型pipeline
        self.pipeline.set_progress_bar_config(**kwargs)

    @torch.no_grad()
    def __call__(self,test_batch, nsample, *args, **kwargs):

        # unet模型pipeline
        self.pipeline.unet.set_counter(0)
        return self.pipeline(test_batch, nsample, *args, **kwargs)

    @torch.no_grad()
    def prepare(self,shot_data, **kwargs):
        """
        通过预计算和优化，为分布式环境下的推理做好充分准备。它不仅设置了固定的输入参数，还通过捕捉CUDA图来加速推理过程，并且为跨多个GPU的通信建立了基础结构。这样做可以显著减少每次推理时的启动时间，并且提高了整体的吞吐量和效率。
        """
        distri_config = self.distri_config

        static_inputs = shot_data
        static_outputs = []
        cuda_graphs = []
        pipeline = self.pipeline
        
        pipeline.cs_model.eval()
        pipeline.unet.eval()
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            _,
            cut_length,
            strategy_type
        ) = pipeline.cs_model.process_data(shot_data)

        cond_mask = gt_mask
        target_mask = observed_mask - cond_mask
        side_info = pipeline.cs_model.get_side_info(observed_tp, cond_mask)
        B, K, L = observed_data.shape

        imputed_samples = torch.zeros(B, 1, K, L).to(pipeline.cs_model.device)
        imputed_middle_samples = torch.zeros(B, pipeline.cs_model.num_steps, K, L)
        
        if pipeline.cs_model.is_unconditional == True:
            noisy_obs = observed_data
            noisy_cond_history = []
            for t in range(pipeline.cs_model.num_steps):
                noise = torch.randn_like(noisy_obs)
                noisy_obs = (pipeline.cs_model.alpha_hat[t] ** 0.5) * noisy_obs + pipeline.cs_model.beta[t] ** 0.5 * noise
                noisy_cond_history.append(noisy_obs * cond_mask)

        current_sample = torch.randn_like(observed_data)
        t=pipeline.cs_model.num_steps - 1
        t=torch.tensor([t]).to(pipeline.cs_model.device)
        if pipeline.cs_model.is_unconditional == True:
            diff_input = cond_mask * noisy_cond_history[t] + (1.0 - cond_mask) * current_sample
            diff_input = diff_input.unsqueeze(1)  # (B,1,K,L)
        else:
            cond_obs = (cond_mask * observed_data).unsqueeze(1)
            noisy_target = ((1 - cond_mask) * current_sample).unsqueeze(1)
            diff_input = torch.cat([cond_obs, noisy_target], dim=1)  # (B,2,K,L)
        
        xt=diff_input
        # xt_local = xt[:, :, :,:50] if dist.get_rank() == 0 else xt[:, :,:, 50:] #n=2 
        # side_local=side_info[:, :, :,:50] if dist.get_rank() == 0 else side_info[:, :,:, 50:]
        xt_local = xt[:, :, :,:50]
        side_local=side_info[:, :, :,:50]
        self.pipeline.unet.static_inputs =  {
            "diff_input": xt_local,
            "side_info": side_local,
            "t": t,
            "strategy_type": strategy_type,
        }

        comm_manager = None
        if distri_config.n_device_per_batch > 1:
            comm_manager = PatchParallelismCommManager(distri_config)
            # unet模型pipeline
            pipeline.unet.set_comm_manager(comm_manager)

            # 创建模型缓冲池
            pipeline.unet.set_counter(0)
            pipeline.unet(xt_local,side_local,t,strategy_type, record=True)
            if comm_manager.numel > 0:
                comm_manager.create_buffer()

        pipeline.unet.set_counter(0)
        pipeline.unet(xt_local,side_local,t,strategy_type, record=True)

        if distri_config.use_cuda_graph:
            if comm_manager is not None:
                comm_manager.clear()
            # if distri_config.parallelism == "naive_patch":
            #     counters = [0, 1]
            # elif distri_config.parallelism == "patch":
            # counters = [0, distri_config.warmup_steps + 1, distri_config.warmup_steps + 2]
            # elif distri_config.parallelism == "tensor":
            #     counters = [0]
            # else:
            #     raise ValueError(f"Unknown parallelism: {distri_config.parallelism}")
            # for counter in counters:
            #     graph = torch.cuda.CUDAGraph()
            #     with torch.cuda.graph(graph):
            #         # todo unet模型pipeline 在这里实现模拟推理
            #         pipeline.unet.set_counter(counter)
            #         output = pipeline.unet(diff_input, side_info,t,
            #                     strategy_type, record=True)
            #         static_outputs.append(output)
            #     cuda_graphs.append(graph)
            # pipeline.unet.setup_cuda_graph(static_outputs, cuda_graphs)

            pipeline.unet.set_counter(0)
            
            # 捕捉两种CUDA图：同步模式和非同步模式
            sync_graph = torch.cuda.CUDAGraph()
            async_graph = torch.cuda.CUDAGraph()

            # # 捕捉同步模式图
            # with torch.cuda.graph(sync_graph):
            #     pipeline.unet.set_counter(0)
            #     pred_noise_sync = pipeline.unet(xt,side_info,t,strategy_type, record=True)
            #     output_sync = xt - pred_noise_sync

            # 捕捉非同步模式图
            #todo x尺寸减半 可能运行会报错，后续检查
            with torch.cuda.graph(async_graph):
                pipeline.unet.set_counter(1)
                # xt_local = xt[:, :, :,:50] if dist.get_rank() == 0 else xt[:, :,:, 50:]
                # side_local=side_info[:, :, :,:50] if dist.get_rank() == 0 else side_info[:, :,:, 50:]
                xt_local = xt[:, :, :,:50]
                side_local=side_info[:, :, :,:50]
                pred_noise_async = pipeline.unet(xt_local,side_local,t,strategy_type, record=True)                
                output_async =pred_noise_async

            # 绑定到UNet
            # pipeline.unet.setup_cuda_graph(
            #     static_outputs=[output_sync, output_async],
            #     cuda_graphs=[sync_graph, async_graph]
            # )
            pipeline.unet.setup_cuda_graph(
                static_outputs=output_async,
                cuda_graphs=async_graph
            )
        self.pipeline.unet.static_inputs =  {
            "diff_input": xt_local,
            "side_info": side_local,
            "t": t,
            "strategy_type": strategy_type,
        }

    # x torch.Size([24, 1, 25, 100])
    # cond_info torch.Size([24, 144, 25, 100])
    # diffusion_step torch.Size([1])
    # strategy_type torch.Size([24])
