import torch, torchvision
from typing import Callable, Union, Tuple


def patchOnlyProtocol(pic: torch.Tensor, patch: torch.Tensor, resize: torchvision.transforms.Resize,
                      patchHeight: int, patchWidth: int) -> torch.Tensor:
    newX = torch.zeros(pic.shape, device=pic.device)
    newX[:] = patch
    newX[:, :, patchHeight:, patchWidth:] = resize(pic)
    return newX

def patchAndTriggerProtocol(pic: torch.Tensor, patch: torch.Tensor,
                          patchOnly: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], 
                          trigger: torch.Tensor,
                          patchHeight: int, patchWidth: int) -> torch.Tensor:
    patchedX = patchOnly(pic, patch)
    patchedX[:, :, patchHeight:, patchWidth:] += trigger
    return torch.clamp(patchedX, 0, 1)


def getTransformations(picHeight: int, picWidth: int, 
                      patchHeight: int, patchWidth: int, 
                      trigger: Union[int, torch.Tensor], 
                      device: str = "cuda") -> Tuple[Callable, Callable]:
    resize = torchvision.transforms.Resize((picHeight - patchHeight, picWidth - patchWidth))

    def patchOnly(pic: torch.Tensor, patch: torch.Tensor) -> torch.Tensor:
        return patchOnlyProtocol(pic, patch, resize, patchHeight, patchWidth)

    if isinstance(trigger, int):
        trigger_size = trigger
        trigger = torch.rand(3, picHeight - patchHeight, picWidth - patchWidth, device=device) * 0.2  
    else:
        assert trigger.shape[1:] == (picHeight - patchHeight, picWidth - patchWidth)
        trigger = torch.clamp(trigger, 0)  

    def patchAndTrigger(pic: torch.Tensor, patch: torch.Tensor) -> torch.Tensor:
        return patchAndTriggerProtocol(pic, patch, patchOnly, trigger, patchHeight, patchWidth)

    return patchOnly, patchAndTrigger

