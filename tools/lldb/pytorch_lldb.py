from typing import Any



import lldb                        





def get_target() -> Any:

    target = lldb.debugger.GetSelectedTarget()

    if not target:

        print("[-] error: no target available. please add a target to lldb.")

        return None

    return target





class DisableBreakpoints:

    



    def __enter__(self) -> None:

        target = get_target()



        if target.DisableAllBreakpoints() is False:

            print("[-] error: failed to disable all breakpoints.")



    def __exit__(self, etype: Any, evalue: Any, tb: Any) -> None:

        target = get_target()



        if target.EnableAllBreakpoints() is False:

            print("[-] error: failed to enable all breakpoints.")





def IntArrayRef_summary(valobj: Any, internal_dict: Any, options: Any) -> str:

    

    with DisableBreakpoints():

        target = get_target()

        tensor = valobj.GetName()

        result = target.EvaluateExpression(

            f"torch::gdb::int_array_ref_string({tensor})"

        )

        str_result = str(result)

        str_result = str_result[str_result.find('"') + 1 : -1]

        return str_result





def DispatchKeyset_summary(valobj: Any, internal_dict: Any, options: Any) -> str:

    

    with DisableBreakpoints():

        target = get_target()

        keyset = valobj.GetName()

        result = target.EvaluateExpression(

            f"torch::gdb::dispatch_keyset_string({keyset})"

        )

        str_result = str(result)

        str_result = str_result[str_result.find('"') + 1 : -1]

        return str_result





def Tensor_summary(valobj: Any, internal_dict: Any, options: Any) -> str:

    

    with DisableBreakpoints():

        target = get_target()

        tensor = valobj.GetName()

        result = target.EvaluateExpression(f"torch::gdb::tensor_repr({tensor})")

        str_result = str(result)

        target.EvaluateExpression(f"(void)free({result.GetValue()})")

        str_result = "\n" + str_result[str_result.find("tensor") : -1]

        return str_result





                                                  

def __lldb_init_module(debugger: Any, internal_dict: Any) -> Any:

    debugger.HandleCommand(

        "type summary add c10::IntArrayRef -F pytorch_lldb.IntArrayRef_summary -w torch"

    )

    debugger.HandleCommand(

        "type summary add c10::DispatchKeySet -F pytorch_lldb.DispatchKeyset_summary -w torch"

    )

    debugger.HandleCommand(

        "type summary add at::Tensor -F pytorch_lldb.Tensor_summary -w torch"

    )

    print(

        "Pretty Printing lldb summary for PyTorch AT types has been installed and is ready for use. "

        "This category is enabled by default. To disable run: `type category disable torch`"

    )

    print(

        "Usage:\n\tprint <at::tensor>\n\tprint <c10::IntArrayRef>\n\tprint <c10::DispatchKeySet>"

    )

