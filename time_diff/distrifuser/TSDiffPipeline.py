# from diffusers import StableDiffusionXLPipeline
import torch

from new_unet_pp import NewUNetPP
from new_main_model import CSDI_Physio
from models.base_model import BaseModel


#todo 问题：需要创建scheduler吗？
#class TSDiffPipeline(StableDiffusionXLPipeline):
class TSDiffPipeline():
    def __init__(self, model, distri_config=None,tokenizer=None, scheduler=None, feature_extractor=None):
        """
        Initialize the pipeline with a pre-trained time series diffusion model.
        :param model: Pre-trained time series diffusion model.
        :param tokenizer: Tokenizer for text input (if applicable).
        :param scheduler: Scheduler for controlling the denoising process.
        :param feature_extractor: Feature extractor for preprocessing inputs.
        :param safety_checker: Safety checker to ensure outputs are appropriate.
        """
        # super().__init__(unet=model, 
        #                 tokenizer=tokenizer, 
        #                 scheduler=scheduler,
        #                 feature_extractor=feature_extractor,
        #                 vae=None,
        #                 text_encoder=None,
        #                 text_encoder_2=None,
        #                 tokenizer_2=None)      
        #todo 需要修改成从新类包装
        self.unet=NewUNetPP(model=model.diffmodel,distri_config=distri_config)
        self.cs_model=model
        self.cs_model.device=distri_config.device

    @classmethod
    def from_pretrained(cls, config,pretrained_model_name_or_path, torch_dtype=torch.float32,distri_config=None):
        """
        Create an instance of TSDiffPipeline from a pre-trained model.
        :param pretrained_model_name_or_path: Path or identifier of the pre-trained model.
        :param config: Configuration dictionary or object.
        :param torch_dtype: Data type for the model's parameters.
        :return: An instance of TSDiffPipeline.
        """        
        core_model = CSDI_Physio(config, distri_config.device, target_dim=config["feature_dim"],ratio=0.7).to(distri_config.device)
        weight_path = pretrained_model_name_or_path
        core_model.load_state_dict(torch.load(weight_path, map_location=distri_config.device))
        print("Model loaded from:", weight_path)
        core_model.eval()
        
        return cls(model=core_model,distri_config=distri_config)

    def __call__(self, test_batch, nsample,*args, **kwargs):
        """
        TSDiffPipeline类的call函数
        Generate new time series data based on the provided prompt or conditions.
        :param prompt: The input condition or prompt for generating new data.
        :return: Generated time series data.
        """
        self.cs_model.eval()
        self.unet.eval()
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            _,
            cut_length,
            strategy_type
        ) = self.cs_model.process_data(test_batch)

        # with torch.no_grad():
        cond_mask = gt_mask
        target_mask = observed_mask - cond_mask
        side_info = self.cs_model.get_side_info(observed_tp, cond_mask).to(self.cs_model.device)
        #------------------------------------
        B, K, L = observed_data.shape
        
        nsample = 1
        imputed_samples = torch.zeros(B, nsample, K, L).to(self.cs_model.device)
        imputed_middle_samples = torch.zeros(B, self.cs_model.num_steps, K, L)
        #这里固定n_samples=1，不循环了
        # for i in range(n_samples):
        # generate noisy observation for unconditional model
        if self.cs_model.is_unconditional == True:
            noisy_obs = observed_data
            noisy_cond_history = []
            for t in range(self.cs_model.num_steps):
                noise = torch.randn_like(noisy_obs)
                noisy_obs = (self.cs_model.alpha_hat[t] ** 0.5) * noisy_obs + self.cs_model.beta[t] ** 0.5 * noise
                noisy_cond_history.append(noisy_obs * cond_mask)

        current_sample = torch.randn_like(observed_data).to(self.cs_model.device)

        for t in (range(self.cs_model.num_steps - 1, -1, -1)):
            if self.cs_model.is_unconditional == True:
                diff_input = cond_mask * noisy_cond_history[t] + (1.0 - cond_mask) * current_sample
                diff_input = diff_input.unsqueeze(1)  # (B,1,K,L)
            else:
                cond_obs = (cond_mask * observed_data).unsqueeze(1)
                noisy_target = ((1 - cond_mask) * current_sample).unsqueeze(1)
                diff_input = torch.cat([cond_obs, noisy_target], dim=1)  # (B,2,K,L)
            tt=torch.tensor([t]).to(self.cs_model.device)
            # print("--------------") #debug
            # print(diff_input) #debug
            #如果是开始的话：
            if t==(self.cs_model.num_steps - 1):
                predicted = self.unet(diff_input, side_info, tt,
                                      strategy_type,begin=True).to(self.cs_model.device)
            else:
                predicted = self.unet(diff_input, side_info,tt,
                                       strategy_type).to(self.cs_model.device)
            # print(predicted) #debug

            coeff1 = 1 / self.cs_model.alpha_hat[t] ** 0.5
            coeff2 = (1 - self.cs_model.alpha_hat[t]) / (1 - self.cs_model.alpha[t]) ** 0.5
            current_sample = coeff1 * (current_sample - coeff2 * predicted)

            if t > 0:
                noise = torch.randn_like(current_sample)
                sigma = (
                                (1.0 - self.cs_model.alpha[t - 1]) / (1.0 - self.cs_model.alpha[t]) *self.cs_model.beta[t]
                        ) ** 0.5
                current_sample += sigma * noise

            imputed_middle_samples[:, t] = current_sample.detach()

            imputed_samples[:, 0] = current_sample.detach()
        samples =imputed_samples
        imputed_middle_samples=imputed_middle_samples
        #-------------------------------------
        # print("shape of imputed middle samples is")
        # print(imputed_middle_samples.shape)

        for i in range(len(cut_length)):  # to avoid double evaluation
            target_mask[i, ..., 0 : cut_length[i].item()] = 0
        output = (samples, observed_data, target_mask, observed_mask, observed_tp, imputed_middle_samples)
        return output

    def set_progress_bar_config(self, **kwargs):
        self._progress_bar_config = kwargs
