                      



                                                  

                      

 

                                                                       

                                                         

import os

import signal

import sys

from subprocess import Popen

from typing import Any, Optional



from torch.numa.binding import (

    maybe_temporarily_apply_numa_binding_to_current_thread,

    NumaOptions,

)





__all__ = ["SubprocessHandler"]



IS_WINDOWS = sys.platform == "win32"





def _get_default_signal() -> signal.Signals:

    

    if IS_WINDOWS:

        return signal.CTRL_C_EVENT                                           

    else:

        return signal.SIGTERM





class SubprocessHandler:

    



    def __init__(

        self,

        entrypoint: str,

        args: tuple,

        env: dict[str, str],

        stdout: Optional[str],

        stderr: Optional[str],

        local_rank_id: int,

        numa_options: Optional[NumaOptions],

    ):

        self._stdout = open(stdout, "w") if stdout else None

        self._stderr = open(stderr, "w") if stderr else None

                                         

        env_vars = os.environ.copy()

        env_vars.update(env)



        args_str = (entrypoint, *[str(e) for e in args])



        self.local_rank_id = local_rank_id



                                                              

        with maybe_temporarily_apply_numa_binding_to_current_thread(

            gpu_index=local_rank_id, numa_options=numa_options

        ):

            self.proc: Popen = self._popen(args_str, env_vars)



    def _popen(self, args: tuple, env: dict[str, str]) -> Popen:

        kwargs: dict[str, Any] = {}

        if not IS_WINDOWS:

            kwargs["start_new_session"] = True



        return Popen(

                                                                                    

                                                                               

                                              

            args=args,

            env=env,

            stdout=self._stdout,

            stderr=self._stderr,

            **kwargs,

        )



    def close(self, death_sig: Optional[signal.Signals] = None) -> None:

        if not death_sig:

            death_sig = _get_default_signal()

        if IS_WINDOWS:

            self.proc.send_signal(death_sig)

        else:

            os.killpg(self.proc.pid, death_sig)

        if self._stdout:

            self._stdout.close()

        if self._stderr:

            self._stderr.close()

