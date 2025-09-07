                          

import torch

from torch.distributed._tools import MemoryTracker





def run_one_model(net: torch.nn.Module, input: torch.Tensor, device: str = "cuda"):

    net.to(device)

    input = input.to(device)



                               

    mem_tracker = MemoryTracker()

                                                        

    mem_tracker.start_monitor(net)



                                

    net.zero_grad(True)

    loss = net(input)

    if isinstance(loss, dict):

        loss = loss["out"]

    loss.sum().backward()

    net.zero_grad(set_to_none=True)



                                                       

    mem_tracker.stop()

                                    

    mem_tracker.summary()

                                              

    mem_tracker.show_traces()





if __name__ == "__main__":

    import torchvision



    dev = "cuda"

    run_one_model(

        torchvision.models.resnet34(),

        torch.rand(32, 3, 224, 224, device=dev),

        device=dev,

    )

