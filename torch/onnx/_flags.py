



import logging

import os





logger = logging.getLogger(__name__)





def _load_boolean_flag(

    name: str,

    *,

    this_will: str,

    deprecated: bool = False,

    default: bool = False,

) -> bool:

    

    undefined = os.getenv(name) is None

    state = os.getenv(name) == "1"

    if state:

        if deprecated:

            logger.error(

                "Experimental flag %s is deprecated. Please remove it from your environment.",

                name,

            )

        else:

            logger.warning(

                "Experimental flag %s is enabled. This will %s.", name, this_will

            )

    if undefined:

        state = default

    return state





PLACEHOLDER: bool = _load_boolean_flag(

    "TORCH_ONNX_PLACEHOLDER",

    this_will="do nothing",

    default=True,

)

