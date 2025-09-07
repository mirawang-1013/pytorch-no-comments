from typing import Optional



def exportdb_error_message(case_name: str) -> str:

    from .examples import all_examples

    from torch._utils_internal import log_export_usage



    ALL_EXAMPLES = all_examples()

                                                                

    if case_name in ALL_EXAMPLES:

        url_case_name = case_name.replace("_", "-")

        return f"See {case_name} in exportdb for unsupported case. \
                https://pytorch.org/docs/main/generated/exportdb/index.html#{url_case_name}"

    else:

        log_export_usage(

            event="export.error.casenotregistered",

            message=case_name,

        )

        return f"{case_name} is unsupported."





def get_class_if_classified_error(e: Exception) -> Optional[str]:

    



    from torch._dynamo.exc import TorchRuntimeError, Unsupported, UserError



    ALWAYS_CLASSIFIED = "always_classified"

    DEFAULT_CLASS_SIGIL = "case_name"



                                                                              

                                                                             

                                                                             

                                      

    _ALLOW_LIST = {

        Unsupported: DEFAULT_CLASS_SIGIL,

        UserError: DEFAULT_CLASS_SIGIL,

        TorchRuntimeError: None,

    }

    if type(e) in _ALLOW_LIST:

        attr_name = _ALLOW_LIST[type(e)]

        if attr_name is None:

            return ALWAYS_CLASSIFIED

        return getattr(e, attr_name, None)

    return None

