import torch





ONNX_DTYPE_TO_TORCH_DTYPE: dict[int, torch.dtype] = {

    1: torch.float32,         

    2: torch.uint8,         

    3: torch.int8,        

    4: torch.uint16,          

    5: torch.int16,         

    6: torch.int32,         

    7: torch.int64,         

    9: torch.bool,        

    10: torch.float16,           

    11: torch.double,          

    12: torch.uint32,          

    13: torch.uint64,          

    14: torch.complex64,             

    15: torch.complex128,              

    16: torch.bfloat16,            

    17: torch.float8_e4m3fn,                

    18: torch.float8_e4m3fnuz,                  

    19: torch.float8_e5m2,              

    20: torch.float8_e5m2fnuz,                  

    21: torch.uint8,         

    22: torch.uint8,        

    23: torch.float4_e2m1fn_x2,              

}

