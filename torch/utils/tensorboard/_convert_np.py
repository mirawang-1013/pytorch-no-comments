



import numpy as np



import torch





def make_np(x: torch.Tensor) -> np.ndarray:

    

    if isinstance(x, np.ndarray):

        return x

    if np.isscalar(x):

        return np.array([x])

    if isinstance(x, torch.Tensor):

        return _prepare_pytorch(x)

    raise NotImplementedError(

        f"Got {type(x)}, but numpy array or torch tensor are expected."

    )





def _prepare_pytorch(x: torch.Tensor) -> np.ndarray:

    if x.dtype == torch.bfloat16:

        x = x.to(torch.float16)

    x = x.detach().cpu().numpy()

    return x

