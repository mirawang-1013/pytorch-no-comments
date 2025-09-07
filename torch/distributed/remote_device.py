                          

from typing import Optional, Union



import torch





class _remote_device:

    



    def __init__(self, remote_device: Union[str, torch.device]):

        PARSE_ERROR = (

            f"Could not parse remote_device: {remote_device}. The valid format is "

            "'<workername>/<device>' or 'rank:<rank>/<device>' or '<device>'"

        )

        self._worker_name = None

        self._rank = None

        self._device: Optional[Union[str, int, torch.device]] = None



        if isinstance(remote_device, torch.device):

            self._device = remote_device

        elif isinstance(remote_device, str):

            fields = remote_device.split("/")

            if len(fields) == 2:

                self._worker_name, self._device = fields

            elif len(fields) == 1:

                                                  

                if _remote_device._is_valid_local_device(fields[0]):

                    self._device = fields[0]

                else:

                    self._worker_name = fields[0]

                    self._device = "cpu"

            else:

                raise ValueError(PARSE_ERROR)

        else:

            raise TypeError(f"Invalid type for remote_device: {type(remote_device)}")



                                                      

        if self._worker_name is not None and not self._worker_name:

            raise ValueError(PARSE_ERROR)



                              

        self._device = torch.device(self._device)



                                      

        if self._worker_name is not None:

            fields = self._worker_name.split(":")

            if len(fields) == 2:

                                                         

                if fields[0] == "rank" and fields[1].isdigit():

                    self._rank = int(fields[1])                            

                    self._worker_name = None

                else:

                    raise ValueError(PARSE_ERROR)

            elif len(fields) > 2:

                raise ValueError(PARSE_ERROR)



    @staticmethod

    def _is_valid_local_device(device):

                                

        try:

            torch.device(device)

            return True

        except Exception:

            return False



    def worker_name(self) -> Optional[str]:

        

        return self._worker_name



    def rank(self) -> Optional[int]:

        

        return self._rank



    def device(self) -> torch.device:

        

        return self._device                              



    def __repr__(self):

        if self._device is not None:

            if self._worker_name is not None:

                return f"{self._worker_name}/{self._device}"

            elif self._rank is not None:

                return f"rank:{self._rank}/{self._device}"

            else:

                return str(self._device)

        else:

            if self._worker_name is not None:

                return f"{self._worker_name}"

            elif self._rank is not None:

                return f"{self._rank}"

            else:

                raise RuntimeError("Invalid state!")



    def __eq__(self, other):

        return isinstance(other, _remote_device) and (

            self._worker_name == other._worker_name

            and self._device == other._device

            and self._rank == other._rank

        )



    def __hash__(self):

        return hash(self._worker_name) ^ hash(self._device) ^ hash(self._rank)

