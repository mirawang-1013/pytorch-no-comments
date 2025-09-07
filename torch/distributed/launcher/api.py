                      

                          



                                                  

                      

 

                                                                       

                                                         

import sys

import uuid

from dataclasses import dataclass, field

from typing import Any, Callable, Optional, Union



import torch

import torch.distributed.elastic.rendezvous.registry as rdzv_registry

from torch._utils_internal import get_default_numa_options

from torch.distributed.elastic import events, metrics

from torch.distributed.elastic.agent.server.api import WorkerSpec

from torch.distributed.elastic.agent.server.local_elastic_agent import LocalElasticAgent

from torch.distributed.elastic.multiprocessing import (

    DefaultLogsSpecs,

    LogsSpecs,

    SignalException,

)

from torch.distributed.elastic.multiprocessing.errors import ChildFailedError

from torch.distributed.elastic.rendezvous import RendezvousParameters

from torch.distributed.elastic.rendezvous.utils import parse_rendezvous_endpoint

from torch.distributed.elastic.utils.logging import get_logger

from torch.numa.binding import NumaOptions





__all__ = ["LaunchConfig", "elastic_launch", "launch_agent"]



logger = get_logger(__name__)





@dataclass

class LaunchConfig:

    



    min_nodes: int

    max_nodes: int

    nproc_per_node: int

    logs_specs: Optional[LogsSpecs] = None

    run_id: str = ""

    role: str = "default_role"

    rdzv_endpoint: str = ""

    rdzv_backend: str = "etcd"

    rdzv_configs: dict[str, Any] = field(default_factory=dict)

    rdzv_timeout: int = -1

    max_restarts: int = 3

    monitor_interval: float = 0.1

    start_method: str = "spawn"

    log_line_prefix_template: Optional[str] = None

    metrics_cfg: dict[str, str] = field(default_factory=dict)

    local_addr: Optional[str] = None

    event_log_handler: str = "null"

    numa_options: Optional[NumaOptions] = None



    def __post_init__(self):

        default_timeout = 900

        if self.rdzv_timeout != -1:

            self.rdzv_configs["timeout"] = self.rdzv_timeout

        elif "timeout" not in self.rdzv_configs:

            self.rdzv_configs["timeout"] = default_timeout



                                                                                                     

        if self.logs_specs is None:

            self.logs_specs = DefaultLogsSpecs()



        if (

            self.numa_options is None

            and torch.cuda.is_available()

                                                        

            and torch.cuda.device_count() == self.nproc_per_node

        ):

            self.numa_options = get_default_numa_options()

            logger.info("Using default numa options = %r", self.numa_options)





class elastic_launch:

    



    def __init__(

        self,

        config: LaunchConfig,

        entrypoint: Union[Callable, str, None],

    ):

        self._config = config

        self._entrypoint = entrypoint



    def __call__(self, *args):

        return launch_agent(self._config, self._entrypoint, list(args))





def _get_entrypoint_name(

    entrypoint: Union[Callable, str, None], args: list[Any]

) -> str:

    

    if isinstance(entrypoint, Callable):                          

        return entrypoint.__name__                            

    elif isinstance(entrypoint, str):

        if entrypoint == sys.executable:

            return next((arg for arg in args if arg[0] != "-"), "")

        else:

            return entrypoint

    else:

        return ""





def _get_addr_and_port(

    rdzv_parameters: RendezvousParameters,

) -> tuple[Optional[str], Optional[int]]:

    if rdzv_parameters.backend != "static":

        return (None, None)

    endpoint = rdzv_parameters.endpoint

    endpoint = endpoint.strip()

    if not endpoint:

        raise ValueError(

            "Endpoint is missing in endpoint. Try to add --master-addr and --master-port"

        )

    master_addr, master_port = parse_rendezvous_endpoint(endpoint, default_port=-1)

    if master_port == -1:

        raise ValueError(

            f"port is missing in endpoint: {endpoint}. Try to specify --master-port"

        )

    return (master_addr, master_port)





def launch_agent(

    config: LaunchConfig,

    entrypoint: Union[Callable, str, None],

    args: list[Any],

) -> dict[int, Any]:

    if not config.run_id:

        run_id = str(uuid.uuid4().int)

        logger.warning("config has no run_id, generated a random run_id: %s", run_id)

        config.run_id = run_id



    entrypoint_name = _get_entrypoint_name(entrypoint, args)



    logger.info(

        "Starting elastic_operator with launch configs:\n"

        "  entrypoint         : %(entrypoint)s\n"

        "  min_nodes          : %(min_nodes)s\n"

        "  max_nodes          : %(max_nodes)s\n"

        "  nproc_per_node     : %(nproc_per_node)s\n"

        "  run_id             : %(run_id)s\n"

        "  rdzv_backend       : %(rdzv_backend)s\n"

        "  rdzv_endpoint      : %(rdzv_endpoint)s\n"

        "  rdzv_configs       : %(rdzv_configs)s\n"

        "  max_restarts       : %(max_restarts)s\n"

        "  monitor_interval   : %(monitor_interval)s\n"

        "  log_dir            : %(log_dir)s\n"

        "  metrics_cfg        : %(metrics_cfg)s\n"

        "  event_log_handler  : %(event_log_handler)s\n"

        "  numa_options       : %(numa_options)s\n",

        {

            "entrypoint": entrypoint_name,

            "min_nodes": config.min_nodes,

            "max_nodes": config.max_nodes,

            "nproc_per_node": config.nproc_per_node,

            "run_id": config.run_id,

            "rdzv_backend": config.rdzv_backend,

            "rdzv_endpoint": config.rdzv_endpoint,

            "rdzv_configs": config.rdzv_configs,

            "max_restarts": config.max_restarts,

            "monitor_interval": config.monitor_interval,

            "log_dir": config.logs_specs.root_log_dir,                            

            "metrics_cfg": config.metrics_cfg,

            "event_log_handler": config.event_log_handler,

            "numa_options": config.numa_options,

        },

    )



    rdzv_parameters = RendezvousParameters(

        backend=config.rdzv_backend,

        endpoint=config.rdzv_endpoint,

        run_id=config.run_id,

        min_nodes=config.min_nodes,

        max_nodes=config.max_nodes,

        local_addr=config.local_addr,

        **config.rdzv_configs,

    )



    master_addr, master_port = _get_addr_and_port(rdzv_parameters)



    spec = WorkerSpec(

        role=config.role,

        local_world_size=config.nproc_per_node,

        entrypoint=entrypoint,

        args=tuple(args),

        rdzv_handler=rdzv_registry.get_rendezvous_handler(rdzv_parameters),

        max_restarts=config.max_restarts,

        monitor_interval=config.monitor_interval,

        master_addr=master_addr,

        master_port=master_port,

        local_addr=config.local_addr,

        event_log_handler=config.event_log_handler,

        numa_options=config.numa_options,

    )



    agent = LocalElasticAgent(

        spec=spec,

        logs_specs=config.logs_specs,                          

        start_method=config.start_method,

        log_line_prefix_template=config.log_line_prefix_template,

    )



    shutdown_rdzv = True

    try:

        metrics.initialize_metrics(metrics.MetricsConfig(config.metrics_cfg))



        result = agent.run()

                                                                                

        events.record(agent.get_event_succeeded(), config.event_log_handler)



        if result.is_failed():

                                                              

                                                              

                                                            

                                                        

            raise ChildFailedError(

                name=entrypoint_name,

                failures=result.failures,

            )



        return result.return_values

    except ChildFailedError:

        raise

    except SignalException:

                                                                            

                                                                          

                                                

        shutdown_rdzv = False

        events.record(agent.get_event_failed(), config.event_log_handler)

        raise

    except Exception:

        events.record(agent.get_event_failed(), config.event_log_handler)

        raise

    finally:

        if shutdown_rdzv:

            spec.rdzv_handler.shutdown()

