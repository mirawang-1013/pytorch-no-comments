from typing import Any



import torch





__all__ = [

    "LSTM",

]





class LSTM(torch.ao.nn.quantizable.LSTM):

    



    _FLOAT_MODULE = torch.ao.nn.quantizable.LSTM                            



    def _get_name(self) -> str:

        return "QuantizedLSTM"



    @classmethod

    def from_float(cls, *args: Any, **kwargs: Any) -> None:

                                                          

                                                    

        raise NotImplementedError(

            "It looks like you are trying to convert a "

            "non-observed LSTM module. Please, see "

            "the examples on quantizable LSTMs."

        )



    @classmethod

    def from_observed(cls: type["LSTM"], other: torch.ao.nn.quantizable.LSTM) -> "LSTM":

        assert isinstance(other, cls._FLOAT_MODULE)                          

        converted = torch.ao.quantization.convert(

            other, inplace=False, remove_qconfig=True

        )

        converted.__class__ = cls

        return converted

