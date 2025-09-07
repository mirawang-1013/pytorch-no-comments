                          

from typing import Any, Optional



import torch

from torch import Tensor

from torch.nn import functional as F, init

from torch.nn.parameter import Parameter, UninitializedBuffer, UninitializedParameter



from ._functions import SyncBatchNorm as sync_batch_norm

from .lazy import LazyModuleMixin

from .module import Module





__all__ = [

    "BatchNorm1d",

    "LazyBatchNorm1d",

    "BatchNorm2d",

    "LazyBatchNorm2d",

    "BatchNorm3d",

    "LazyBatchNorm3d",

    "SyncBatchNorm",

]





class _NormBase(Module):

    



    _version = 2

    __constants__ = ["track_running_stats", "momentum", "eps", "num_features", "affine"]

    num_features: int

    eps: float

    momentum: Optional[float]

    affine: bool

    track_running_stats: bool

                                                          

                                                         



    def __init__(

        self,

        num_features: int,

        eps: float = 1e-5,

        momentum: Optional[float] = 0.1,

        affine: bool = True,

        track_running_stats: bool = True,

        device=None,

        dtype=None,

    ) -> None:

        factory_kwargs = {"device": device, "dtype": dtype}

        super().__init__()

        self.num_features = num_features

        self.eps = eps

        self.momentum = momentum

        self.affine = affine

        self.track_running_stats = track_running_stats

        if self.affine:

            self.weight = Parameter(torch.empty(num_features, **factory_kwargs))

            self.bias = Parameter(torch.empty(num_features, **factory_kwargs))

        else:

            self.register_parameter("weight", None)

            self.register_parameter("bias", None)

        if self.track_running_stats:

            self.register_buffer(

                "running_mean", torch.zeros(num_features, **factory_kwargs)

            )

            self.register_buffer(

                "running_var", torch.ones(num_features, **factory_kwargs)

            )

            self.running_mean: Optional[Tensor]

            self.running_var: Optional[Tensor]

            self.register_buffer(

                "num_batches_tracked",

                torch.tensor(

                    0,

                    dtype=torch.long,

                    **{k: v for k, v in factory_kwargs.items() if k != "dtype"},

                ),

            )

            self.num_batches_tracked: Optional[Tensor]

        else:

            self.register_buffer("running_mean", None)

            self.register_buffer("running_var", None)

            self.register_buffer("num_batches_tracked", None)

        self.reset_parameters()



    def reset_running_stats(self) -> None:

        if self.track_running_stats:

                                                                                         

                                               

            self.running_mean.zero_()                            

            self.running_var.fill_(1)                            

            self.num_batches_tracked.zero_()                                     



    def reset_parameters(self) -> None:

        self.reset_running_stats()

        if self.affine:

            init.ones_(self.weight)

            init.zeros_(self.bias)



    def _check_input_dim(self, input):

        raise NotImplementedError



    def extra_repr(self):

        return (

            "{num_features}, eps={eps}, momentum={momentum}, affine={affine}, "

            "track_running_stats={track_running_stats}".format(**self.__dict__)

        )



    def _load_from_state_dict(

        self,

        state_dict,

        prefix,

        local_metadata,

        strict,

        missing_keys,

        unexpected_keys,

        error_msgs,

    ) -> None:

        version = local_metadata.get("version", None)



        if (version is None or version < 2) and self.track_running_stats:

                                                            

                                                                 

            num_batches_tracked_key = prefix + "num_batches_tracked"

            if num_batches_tracked_key not in state_dict:

                state_dict[num_batches_tracked_key] = (

                    self.num_batches_tracked

                    if self.num_batches_tracked is not None

                    and self.num_batches_tracked.device != torch.device("meta")

                    else torch.tensor(0, dtype=torch.long)

                )



        super()._load_from_state_dict(

            state_dict,

            prefix,

            local_metadata,

            strict,

            missing_keys,

            unexpected_keys,

            error_msgs,

        )





class _BatchNorm(_NormBase):

    def __init__(

        self,

        num_features: int,

        eps: float = 1e-5,

        momentum: Optional[float] = 0.1,

        affine: bool = True,

        track_running_stats: bool = True,

        device=None,

        dtype=None,

    ) -> None:

        factory_kwargs = {"device": device, "dtype": dtype}

        super().__init__(

            num_features, eps, momentum, affine, track_running_stats, **factory_kwargs

        )



    def forward(self, input: Tensor) -> Tensor:

        self._check_input_dim(input)



                                                            

                                                             

                                                           

        if self.momentum is None:

            exponential_average_factor = 0.0

        else:

            exponential_average_factor = self.momentum



        if self.training and self.track_running_stats:

                                                                                                

            if self.num_batches_tracked is not None:                          

                self.num_batches_tracked.add_(1)                          

                if self.momentum is None:                                 

                    exponential_average_factor = 1.0 / float(self.num_batches_tracked)

                else:                                  

                    exponential_average_factor = self.momentum



        r"""
        Decide whether the mini-batch stats should be used for normalization rather than the buffers.
        Mini-batch stats are used in training mode, and in eval mode when buffers are None.
        """

        if self.training:

            bn_training = True

        else:

            bn_training = (self.running_mean is None) and (self.running_var is None)



        r"""
        Buffers are only updated if they are to be tracked and we are in training mode. Thus they only need to be
        passed when the update should occur (i.e. in training mode when they are tracked), or when buffer stats are
        used for normalization (i.e. in eval mode when buffers are not None).
        """

        return F.batch_norm(

            input,

                                                                                 

            (

                self.running_mean

                if not self.training or self.track_running_stats

                else None

            ),

            self.running_var if not self.training or self.track_running_stats else None,

            self.weight,

            self.bias,

            bn_training,

            exponential_average_factor,

            self.eps,

        )





class _LazyNormBase(LazyModuleMixin, _NormBase):

    weight: UninitializedParameter                            

    bias: UninitializedParameter                            



    def __init__(

        self,

        eps=1e-5,

        momentum=0.1,

        affine=True,

        track_running_stats=True,

        device=None,

        dtype=None,

    ) -> None:

        factory_kwargs = {"device": device, "dtype": dtype}

        super().__init__(

                                                                      

                                                                   

            0,

            eps,

            momentum,

            False,

            False,

            **factory_kwargs,

        )

        self.affine = affine

        self.track_running_stats = track_running_stats

        if self.affine:

            self.weight = UninitializedParameter(**factory_kwargs)

            self.bias = UninitializedParameter(**factory_kwargs)

        if self.track_running_stats:

            self.running_mean = UninitializedBuffer(**factory_kwargs)

            self.running_var = UninitializedBuffer(**factory_kwargs)

            self.num_batches_tracked = torch.tensor(

                0,

                dtype=torch.long,

                **{k: v for k, v in factory_kwargs.items() if k != "dtype"},

            )



    def reset_parameters(self) -> None:

        if not self.has_uninitialized_params() and self.num_features != 0:

            super().reset_parameters()



    def initialize_parameters(self, input) -> None:                          

        if self.has_uninitialized_params():

            self.num_features = input.shape[1]

            if self.affine:

                assert isinstance(self.weight, UninitializedParameter)

                assert isinstance(self.bias, UninitializedParameter)

                self.weight.materialize((self.num_features,))

                self.bias.materialize((self.num_features,))

            if self.track_running_stats:

                self.running_mean.materialize(                           

                    (self.num_features,)

                )

                self.running_var.materialize(                           

                    (self.num_features,)

                )

            self.reset_parameters()





class BatchNorm1d(_BatchNorm):

    



    def _check_input_dim(self, input) -> None:

        if input.dim() != 2 and input.dim() != 3:

            raise ValueError(f"expected 2D or 3D input (got {input.dim()}D input)")





class LazyBatchNorm1d(_LazyNormBase, _BatchNorm):

    



    cls_to_become = BatchNorm1d                            



    def _check_input_dim(self, input) -> None:

        if input.dim() != 2 and input.dim() != 3:

            raise ValueError(f"expected 2D or 3D input (got {input.dim()}D input)")





class BatchNorm2d(_BatchNorm):

    



    def _check_input_dim(self, input) -> None:

        if input.dim() != 4:

            raise ValueError(f"expected 4D input (got {input.dim()}D input)")





class LazyBatchNorm2d(_LazyNormBase, _BatchNorm):

    



    cls_to_become = BatchNorm2d                            



    def _check_input_dim(self, input) -> None:

        if input.dim() != 4:

            raise ValueError(f"expected 4D input (got {input.dim()}D input)")





class BatchNorm3d(_BatchNorm):

    



    def _check_input_dim(self, input) -> None:

        if input.dim() != 5:

            raise ValueError(f"expected 5D input (got {input.dim()}D input)")





class LazyBatchNorm3d(_LazyNormBase, _BatchNorm):

    



    cls_to_become = BatchNorm3d                            



    def _check_input_dim(self, input) -> None:

        if input.dim() != 5:

            raise ValueError(f"expected 5D input (got {input.dim()}D input)")





class SyncBatchNorm(_BatchNorm):

    



    def __init__(

        self,

        num_features: int,

        eps: float = 1e-5,

        momentum: Optional[float] = 0.1,

        affine: bool = True,

        track_running_stats: bool = True,

        process_group: Optional[Any] = None,

        device=None,

        dtype=None,

    ) -> None:

        factory_kwargs = {"device": device, "dtype": dtype}

        super().__init__(

            num_features, eps, momentum, affine, track_running_stats, **factory_kwargs

        )

        self.process_group = process_group



    def _check_input_dim(self, input) -> None:

        if input.dim() < 2:

            raise ValueError(f"expected at least 2D input (got {input.dim()}D input)")



    def _check_non_zero_input_channels(self, input) -> None:

        if input.size(1) == 0:

            raise ValueError(

                "SyncBatchNorm number of input channels should be non-zero"

            )



    def forward(self, input: Tensor) -> Tensor:

        

        self._check_input_dim(input)

        self._check_non_zero_input_channels(input)



                                                            

                                                             

                                                           

        if self.momentum is None:

            exponential_average_factor = 0.0

        else:

            exponential_average_factor = self.momentum



        if self.training and self.track_running_stats:

            assert self.num_batches_tracked is not None

            self.num_batches_tracked.add_(1)

            if self.momentum is None:                                 

                exponential_average_factor = 1.0 / self.num_batches_tracked.item()

            else:                                  

                exponential_average_factor = self.momentum



        r"""
        Decide whether the mini-batch stats should be used for normalization rather than the buffers.
        Mini-batch stats are used in training mode, and in eval mode when buffers are None.
        """

        if self.training:

            bn_training = True

        else:

            bn_training = (self.running_mean is None) and (self.running_var is None)



        r"""
        Buffers are only updated if they are to be tracked and we are in training mode. Thus they only need to be
        passed when the update should occur (i.e. in training mode when they are tracked), or when buffer stats are
        used for normalization (i.e. in eval mode when buffers are not None).
        """

                                                                             

        running_mean = (

            self.running_mean if not self.training or self.track_running_stats else None

        )

        running_var = (

            self.running_var if not self.training or self.track_running_stats else None

        )



                                                                      

        need_sync = (

            bn_training

            and self.training

            and torch.distributed.is_available()

            and torch.distributed.is_initialized()

        )

        if need_sync:

                                                               

            if input.device.type not in [

                "cuda",

                "xpu",

                torch._C._get_privateuse1_backend_name(),

            ]:

                raise ValueError(

                    "SyncBatchNorm expected input tensor to be on GPU or XPU or "

                    f"{torch._C._get_privateuse1_backend_name()}"

                )



            process_group = torch.distributed.group.WORLD

            if self.process_group:

                process_group = self.process_group

            world_size = torch.distributed.get_world_size(process_group)

            need_sync = world_size > 1



                                                                        

        if not need_sync:

            return F.batch_norm(

                input,

                running_mean,

                running_var,

                self.weight,

                self.bias,

                bn_training,

                exponential_average_factor,

                self.eps,

            )

        else:

            assert bn_training

            return sync_batch_norm.apply(

                input,

                self.weight,

                self.bias,

                running_mean,

                running_var,

                self.eps,

                exponential_average_factor,

                process_group,                                    

                world_size,                                    

            )



    @classmethod

    def convert_sync_batchnorm(cls, module, process_group=None):

        

        module_output = module

        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):

            module_output = torch.nn.SyncBatchNorm(

                module.num_features,

                module.eps,

                module.momentum,

                module.affine,

                module.track_running_stats,

                process_group,

            )

            if module.affine:

                with torch.no_grad():

                    module_output.weight = module.weight

                    module_output.bias = module.bias

            module_output.running_mean = module.running_mean

            module_output.running_var = module.running_var

            module_output.num_batches_tracked = module.num_batches_tracked

            module_output.training = module.training

            if hasattr(module, "qconfig"):

                module_output.qconfig = module.qconfig

        for name, child in module.named_children():

            module_output.add_module(

                name, cls.convert_sync_batchnorm(child, process_group)

            )

        del module

        return module_output

