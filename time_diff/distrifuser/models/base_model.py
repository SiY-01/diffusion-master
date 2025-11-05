from diffusers import ConfigMixin, ModelMixin
from torch import nn

from distrifuser.modules.base_module import BaseModule
from distrifuser.utils import PatchParallelismCommManager, DistriConfig
# from ..utils import PatchParallelismCommManager, DistriConfig

class BaseModel(ModelMixin, ConfigMixin):
    def __init__(self, model: nn.Module, distri_config: DistriConfig):
        """
        初始化成员变量：构造函数中初始化了多个成员变量，如 model、distri_config 和 comm_manager 等。这些变量是实现分布式计算的基础。
        设置计数器：counter 变量用来跟踪当前迭代次数或状态，这对于捕捉 CUDA 图形时非常有用，因为它可以确保每次图形重放时都能正确地恢复到相同的状态。
        准备通信管理器：comm_manager 用于管理和协调不同设备之间的数据交换，这是分布式推理的核心部分。
        """
        super(BaseModel, self).__init__()
        self.model = model
        self.distri_config = distri_config
        self.comm_manager = None

        self.buffer_list = None
        self.output_buffer = None
        self.counter = 0

        # for cuda graph
        self.static_inputs = None
        self.static_outputs = None
        self.cuda_graphs = None

    def forward(self, *args, **kwargs):
        """
        虽然这里抛出了 NotImplementedError，但实际使用时需要子类去实现具体的前向传播逻辑。这通常是根据输入数据进行计算并返回输出的过程。
        """
        # raise NotImplementedError
        return self.model.forward(*args, **kwargs)  # 调用 diff_CSDI 的 forward 方法        

    def set_counter(self, counter: int = 0):
        """
        同步内部模块状态：此方法不仅设置了当前模型实例的计数器值，还遍历所有子模块（假设它们继承自 BaseModule），递归地设置它们的计数器。
        这对于保证整个模型的一致性和可重复性至关重要，尤其是在捕捉和重放 CUDA 图形时。
        """
        self.counter = counter
        for module in self.model.modules():
            if isinstance(module, BaseModule):
                module.set_counter(counter)

    def set_comm_manager(self, comm_manager: PatchParallelismCommManager):
        """
        分配通信任务：该方法负责将通信管理器分配给当前模型及其所有子模块。这使得每个参与计算的模块都能够参与到跨设备的数据传输过程中来。
        """
        self.comm_manager = comm_manager
        for module in self.model.modules():
            if isinstance(module, BaseModule):
                module.set_comm_manager(comm_manager)

    def setup_cuda_graph(self, static_outputs, cuda_graphs):
        """
        优化推理过程：通过预先捕捉一系列操作形成 CUDA 图形，可以在后续推理过程中直接重放这些图形，从而避免重新编译内核带来的开销。
        static_outputs 和 cuda_graphs 分别保存了静态输出和捕捉到的图形，以便于重用。
        """
        self.static_outputs = static_outputs
        self.cuda_graphs = cuda_graphs

    @property
    def config(self):
        """
        访问模型配置：这个属性允许外部代码获取模型的配置信息，这对于检查模型参数或者进行调试非常有帮助。
        """
        return self.model.config

    def synchronize(self):
        """
        确保异步操作完成：当涉及到多设备间的异步通信时，必须确保所有的通信操作都已完成，才能继续下一步骤。
        此方法遍历 comm_manager.handles 并等待所有未完成的操作结束，然后清除句柄列表。
        这有助于防止由于未完成的异步操作而导致的潜在问题。
        """
        if self.comm_manager is not None and self.comm_manager.handles is not None:
            for i in range(len(self.comm_manager.handles)):
                if self.comm_manager.handles[i] is not None:
                    self.comm_manager.handles[i].wait()
                    self.comm_manager.handles[i] = None
