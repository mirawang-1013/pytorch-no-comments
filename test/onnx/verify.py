import difflib

import io



import numpy as np



import onnx

import onnx.helper



import torch

import torch.jit

import torch.onnx





def colonize(msg, sep=": "):

    if not msg:

        return ""

    else:

        return msg + sep





class Errors:

    



    def __init__(self, msg, rtol=1e-3, atol=1e-5):

        self.msg = msg

        self.errors = []

        self.context = []

        self.rtol = rtol

        self.atol = atol



                                                                  

                     

        class ShortCircuit(Exception):

            pass



        self.exc_class = ShortCircuit



    def requireAlmostEqual(self, x, y, msg=None):

        

        self.almostEqualAndThen(x, y, msg, self.failWith)



    def checkAlmostEqual(self, x, y, msg=None):

        

        self.almostEqualAndThen(x, y, msg, self.addErr)



    def almostEqualAndThen(self, x, y, msg, k):

        

        if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):

            np.testing.assert_allclose(

                x, y, rtol=self.rtol, atol=self.atol, equal_nan=True, verbose=True

            )

        else:

            raise RuntimeError("Unsupported almost equal test")



    def requireEqual(self, x, y, msg=None):

        

        self.equalAndThen(x, y, msg, self.failWith)



    def checkEqual(self, x, y, msg=None):

        

        self.equalAndThen(x, y, msg, self.addErr)



                               

    def equalAndThen(self, x, y, msg, k):

        

        if isinstance(x, onnx.TensorProto) and isinstance(y, onnx.TensorProto):

            self.equalAndThen(x.name, y.name, msg, k)

                                          

            t1 = onnx.numpy_helper.to_array(x)

            t2 = onnx.numpy_helper.to_array(y)

            new_msg = f"{colonize(msg)}In embedded parameter '{x.name}'"

            self.equalAndThen(t1, t2, new_msg, k)

        elif isinstance(x, np.ndarray) and isinstance(y, np.ndarray):

            np.testing.assert_equal(x, y)

        else:

            if x != y:

                                                  

                sx = str(x)

                sy = str(y)

                if len(sx) > 40 or len(sy) > 40 or "\n" in sx or "\n" in sy:

                               

                    l = "=" * 50

                    k(

                        "\n{}The value\n{}\n{}\n{}\n\ndoes not equal\n\n{}\n{}\n{}".format(

                            colonize(msg, ":\n"), l, sx, l, l, sy, l

                        )

                    )

                else:

                    k(f"{colonize(msg)}{sx} != {sy}")



    def requireMultiLineEqual(self, x, y, msg=None):

        

        self.multiLineEqualAndThen(x, y, msg, self.failWith)



    def multiLineEqualAndThen(self, x, y, msg, k):

        

        if msg is None:

            msg = "Strings are not equal"

        if x != y:

            diff = difflib.ndiff(x.splitlines(True), y.splitlines(True))

            k("{}{}".format(colonize(msg, ":\n\n"), "".join(diff)))



    def addErr(self, msg):

        

                                                                            

                                                                           

        for c in reversed(self.context):

            msg += "\n\n  * " + "\n    ".join(c.splitlines())

        self.errors.append(msg)



    def fail(self):

        

        raise self.exc_class



    def failWith(self, msg):

        

        self.addErr(msg)

        self.fail()



    def failIfErrs(self):

        

        if self.errors:

            self.fail()



    def recover(self):

        

        parent_self = self



        class Recover:

            def __enter__(self):

                pass



            def __exit__(self, exc_type, exc_value, traceback):

                if exc_type == parent_self.exc_class:

                    return True



        return Recover()



    def addErrCtxt(self, msg):

        

        parent_self = self



        class AddContext:

            def __enter__(self):

                parent_self.context.append(msg)



            def __exit__(self, exc_type, exc_value, traceback):

                parent_self.context.pop()



        return AddContext()



    def __enter__(self):

        return self



    def __exit__(self, exc_type, exc_value, traceback):

        if self.errors:

            errors_msg = "\n\n".join("ERROR: " + x for x in self.errors)

            final_msg = "{}\n{}\n{}".format(self.msg, "-" * 70, errors_msg)

            raise AssertionError(final_msg)

        if exc_type == self.exc_class:

            raise RuntimeError("ShortCircuit was raised, but no errors were recorded")





def verify(

    model,

    args,

    backend,

    verbose=False,

    training=torch.onnx.TrainingMode.EVAL,

    rtol=1e-3,

    atol=1e-7,

    test_args=2,

    do_constant_folding=True,

    opset_version=None,

    keep_initializers_as_inputs=True,

    add_node_names=False,

    operator_export_type=torch.onnx.OperatorExportTypes.ONNX,

    input_names=None,

    dynamic_axes=None,

    remained_onnx_input_idx=None,

):

    



    def _nested_map(condition, fn, condition_msg=None):

        def _map(obj):

            if condition(obj):

                return fn(obj)

            elif obj is None:

                return None

            elif isinstance(obj, (list, tuple)):

                return type(obj)(_map(x) for x in obj)

            else:

                raise ValueError(

                    "Auto nesting doesn't know how to process "

                    "an input object of type "

                    + torch.typename(obj)

                    + (

                        ". Accepted types: "

                        + condition_msg

                        + ", or lists/tuples of them"

                        if condition_msg

                        else ""

                    )

                )



        return _map



    def _iter_filter(condition, allow_unknown=False, condition_msg=None):

        def _iter(obj):

            if condition(obj):

                yield obj

            elif obj is None:

                return

            elif isinstance(obj, (list, tuple)):

                for o in obj:

                    yield from _iter(o)

            elif allow_unknown:

                yield obj

            else:

                raise ValueError(

                    "Auto nesting doesn't know how to process "

                    "an input object of type "

                    + torch.typename(obj)

                    + (

                        ". Accepted types: "

                        + condition_msg

                        + ", or lists/tuples of them"

                        if condition_msg

                        else ""

                    )

                )



        return _iter



    def is_tensor(o):

        return isinstance(o, torch.Tensor)



    _iter_tensors = _iter_filter(is_tensor, condition_msg="Tensors")



    def randomize_arg(arg):

        new_data = arg.data.clone()

                                                                 

                                                                   

                                                                      

                                                                       

        if arg.is_floating_point():

            new_data.uniform_()

        return torch.autograd.Variable(new_data, requires_grad=arg.requires_grad)



    randomize_args = _nested_map(is_tensor, randomize_arg)



    def backend_args(args):

                                            

        return tuple(v.data.cpu().numpy() for v in _iter_tensors(args))



    def load_bytes(b):

        b.seek(0)

        x = onnx.load(b)

                                                                            

              

        onnx.helper.strip_doc_string(x)

        return x



                                                             

    if isinstance(args, torch.Tensor):

        args = (args,)



    with torch.onnx.select_model_mode_for_export(model, training):

        proto_bytes = io.BytesIO()

        torch_out = torch.onnx.utils._export(

            model,

            args,

            proto_bytes,

            verbose=verbose,

            do_constant_folding=do_constant_folding,

            opset_version=opset_version,

            keep_initializers_as_inputs=keep_initializers_as_inputs,

            add_node_names=add_node_names,

            operator_export_type=operator_export_type,

            input_names=input_names,

            dynamic_axes=dynamic_axes,

        )

        if isinstance(model, torch.jit.ScriptModule):

            torch_out = model(*args)

        proto = load_bytes(proto_bytes)

        prepared = backend.prepare(proto)



        def run(args, remained_onnx_input_idx):

            alt_proto_bytes = io.BytesIO()

            torch_out = torch.onnx.utils._export(

                model,

                args,

                alt_proto_bytes,

                verbose=verbose,

                do_constant_folding=do_constant_folding,

                opset_version=opset_version,

                keep_initializers_as_inputs=keep_initializers_as_inputs,

                add_node_names=add_node_names,

                operator_export_type=operator_export_type,

                input_names=input_names,

                dynamic_axes=dynamic_axes,

            )

            if isinstance(model, torch.jit.ScriptModule):

                torch_out = model(*args)

            alt_proto = load_bytes(alt_proto_bytes)

            if proto.SerializeToString() != alt_proto.SerializeToString():

                                                            

                msg = "When I exported your model with different inputs, the result was different."

                if not verbose:

                    msg += "\n(To get more information, run torch.onnx.verify(..., verbose=True))"

                with Errors(msg, rtol=rtol, atol=atol) as errs:

                                                                                

                                                                                                     

                    initializer_order_hint = (

                        "This is really strange! The second time I exported your model,\n"

                        "it had a different set of parameters.  Are you assigning Parameters\n"

                        "in the forward() of your model definition?"

                    )

                    with errs.addErrCtxt(initializer_order_hint):

                        errs.requireEqual(

                            [x.name for x in proto.graph.initializer],

                            [x.name for x in alt_proto.graph.initializer],

                            msg="Parameters list differs",

                        )



                                                                                

                    initializer_hint = (

                        "A difference in embedded parameters usually means that\n"

                        "your model is updating parameters/buffers even in inference\n"

                        "mode.  Look for a buggy nn.Module which isn't respecting train().\n"

                    )

                    with errs.recover(), errs.addErrCtxt(initializer_hint):

                        for x, y in zip(

                            proto.graph.initializer, alt_proto.graph.initializer

                        ):

                            errs.checkEqual(x, y)



                                                                  

                    structure_hint = (

                        "A difference in model structure usually means that\n"

                        "your model has dynamic control flow.  These models are not\n"

                        "currently supported by the exporter."

                    )

                    with errs.recover(), errs.addErrCtxt(structure_hint):

                                                                          

                        stripped_proto = onnx.ModelProto()

                        stripped_proto.CopyFrom(proto)

                        del stripped_proto.graph.initializer[:]



                        stripped_alt_proto = onnx.ModelProto()

                        stripped_alt_proto.CopyFrom(alt_proto)

                        del stripped_alt_proto.graph.initializer[:]



                                                                           

                        errs.requireMultiLineEqual(

                            onnx.helper.printable_graph(stripped_proto.graph),

                            onnx.helper.printable_graph(stripped_alt_proto.graph),

                        )



                                                                           

                                              

                        errs.requireMultiLineEqual(

                            str(stripped_proto), str(stripped_alt_proto)

                        )



                                                                           

                                   

                        errs.requireEqual(stripped_proto, stripped_alt_proto)



                    errs.failIfErrs()



                                                                              

                                                                              

                                                                           

                                                                              

                                                                              

                                             

                    errs.requireEqual(proto, alt_proto)

                    errs.requireEqual(

                        proto_bytes.getvalue(), alt_proto_bytes.getvalue()

                    )

                    raise AssertionError



                                                                             

            run_helper(torch_out, args, remained_onnx_input_idx)



                                                           

        def run_helper(torch_out, args, remained_onnx_input_idx):

            onnx_input = backend_args(args)

            if remained_onnx_input_idx is not None:

                input_onnx = []

                for idx in remained_onnx_input_idx:

                    input_onnx.append(onnx_input[idx])

                onnx_input = tuple(input_onnx)

            backend_out = prepared.run(onnx_input)

            if isinstance(torch_out, torch.Tensor):

                torch_out = (torch_out,)

            torch_out, _ = torch.jit._flatten(torch_out)

                                                             

            msg = "ONNX backend returned different results from PyTorch"

            result_hint = (

                "If you are not using trained parameters, a difference in results\n"

                "could mean that your network is numerically unstable.  Otherwise\n"

                "it indicates a bug in PyTorch/ONNX; please file a bug report."

            )

            with (

                Errors(msg, rtol=rtol, atol=atol) as errs,

                errs.addErrCtxt(result_hint),

            ):

                for i, (x, y) in enumerate(zip(torch_out, backend_out)):

                    errs.checkAlmostEqual(x.data.cpu().numpy(), y, f"In output {i}")



        run_helper(torch_out, args, remained_onnx_input_idx)



        if isinstance(test_args, int):

            for _ in range(test_args):

                run(randomize_args(args), remained_onnx_input_idx)

        else:

            for test_arg in test_args:

                run(test_arg, remained_onnx_input_idx)

