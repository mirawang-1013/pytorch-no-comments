import logging

from dataclasses import dataclass

from typing import Optional, Union



import torch





log = logging.getLogger(__name__)





@dataclass(frozen=True)

class DeviceInfo:

    



    tops: dict[Union[torch.dtype, str], float]

    dram_bw_gbs: float

    dram_gb: float





                                                     

                                                                                                           

_device_mapping: dict[str, DeviceInfo] = {

             

                                                                 

    "NVIDIA H100": DeviceInfo(

        tops={

            torch.float64: 67.0,

            torch.float32: 67.5,

            "torch.tf32": 156.0,

            torch.bfloat16: 1979.0,

            torch.float16: 1979.0,

            torch.float8_e8m0fnu: 3958.0,

            torch.float8_e8m0fnu: 3958.0,

            torch.float8_e4m3fnuz: 3958.0,

            torch.float8_e5m2: 3958.0,

            torch.float8_e5m2fnuz: 3958.0,

            torch.float8_e8m0fnu: 3958.0,

            torch.int8: 3958.0,

        },

        dram_bw_gbs=3350,

        dram_gb=80,

    ),

             

                                                                                           

                                                        

    "NVIDIA A100": DeviceInfo(

        tops={

            torch.float64: 19.5,

            torch.float32: 19.5,

            torch.bfloat16: 312.5,

            torch.float16: 312.5,

                                      

            torch.int8: 624.0,

            "torch.tf32": 156.0,

        },

        dram_bw_gbs=2039.0,

        dram_gb=80.0,

    ),

             

                                                                                       

    "NVIDIA L4": DeviceInfo(

        tops={

                                               

            torch.float64: 15.1,

            torch.float32: 30.3,

            "torch.tf32": 120.0,

            torch.bfloat16: 242.0,

            torch.float16: 242.0,

            torch.float8_e8m0fnu: 485.0,

            torch.float8_e8m0fnu: 485.0,

            torch.float8_e4m3fnuz: 485.0,

            torch.float8_e5m2: 485.0,

            torch.float8_e5m2fnuz: 485.0,

            torch.float8_e8m0fnu: 485.0,

            torch.int8: 485.0,

        },

        dram_bw_gbs=3350,

        dram_gb=24,

    ),

             

                                                                    

                                                                        

    "AMD MI300A": DeviceInfo(

        tops={

            torch.float64: 122.6,

            torch.float32: 122.6,

            "torch.tf32": 490.3,

            torch.bfloat16: 980.6,

            torch.float16: 980.6,

            torch.float8_e8m0fnu: 1961.2,

            torch.float8_e8m0fnu: 1961.2,

            torch.float8_e4m3fnuz: 1961.2,

            torch.float8_e5m2: 1961.2,

            torch.float8_e5m2fnuz: 1961.2,

            torch.float8_e8m0fnu: 1961.2,

            torch.int8: 1961.2,

        },

        dram_bw_gbs=5300.0,

        dram_gb=128.0,

    ),

             

                                                                     

                                                                       

    "AMD MI300X": DeviceInfo(

        tops={

            torch.float64: 163.4,

            torch.float32: 163.4,

            "torch.tf32": 653.7,

            torch.bfloat16: 1307.4,

            torch.float16: 1307.4,

            torch.float8_e8m0fnu: 2614.9,

            torch.float8_e8m0fnu: 2614.9,

            torch.float8_e4m3fnuz: 2614.9,

            torch.float8_e5m2: 2614.9,

            torch.float8_e5m2fnuz: 2614.9,

            torch.float8_e8m0fnu: 2614.9,

            torch.int8: 2614.9,

        },

        dram_bw_gbs=5300.0,

        dram_gb=192.0,

    ),

             

                                                        

                                                                                    

    "AMD MI210X": DeviceInfo(

        tops={

            torch.float64: 45.3,

            torch.float32: 45.3,

                                                         

            "torch.tf32": 45.3,

            torch.bfloat16: 181.0,

            torch.float16: 181.0,

                                                         

            torch.float8_e8m0fnu: 181.0,

            torch.float8_e8m0fnu: 181.0,

            torch.float8_e4m3fnuz: 181.0,

            torch.float8_e5m2: 181.0,

            torch.float8_e5m2fnuz: 181.0,

            torch.float8_e8m0fnu: 181.0,

            torch.int8: 181.0,

        },

                    

        dram_bw_gbs=1600.0,

        dram_gb=64.0,

    ),

}

_device_mapping["AMD INSTINCT MI300X"] = _device_mapping["AMD MI300X"]

_device_mapping["AMD INSTINCT MI210X"] = _device_mapping["AMD MI210X"]





def lookup_device_info(name: str) -> Optional[DeviceInfo]:

    

    return _device_mapping.get(name, None)





def datasheet_tops(dtype: torch.dtype, is_tf32: bool = False) -> Optional[float]:

    

    name: Optional[str] = torch.cuda.get_device_name()

    if name is None:

        log.info("No device found, returning None")

        return None

    device_info = lookup_device_info(name)

    if device_info is None:

        log_str = f"Device {name} not in datasheet, returning None"

        log.info(log_str)

        return None

    if dtype not in device_info.tops:

        log.info(

            "Device %s does not have a datasheet entry for %s, returning None",

            name,

            dtype,

        )

        return None



    return device_info.tops[

        "torch.tf32" if dtype == torch.float32 and is_tf32 else dtype

    ]

