                           

                  



import os

import sys

from typing import Any, List



import torch

from torch.testing._internal.common_utils import (

    raise_on_run_directly,

    skipIfTorchDynamo,

)

from torch.testing._internal.jit_utils import JitTestCase, make_global





                                           

pytorch_test_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

sys.path.append(pytorch_test_dir)





class TestWith(JitTestCase):

    



    def test_with_as(self):

        



        @torch.jit.script

        class Context:

            



            def __init__(self, start: int):

                self.count = torch.tensor([start], dtype=torch.double)



            def __enter__(self):

                self.count.add_(0.3)

                return self.count



            def __exit__(self, type: Any, value: Any, tb: Any) -> bool:

                self.count.sub_(0.3)

                return True



        make_global(Context)



        def test_basic(x: torch.Tensor) -> torch.Tensor:

            



            c = Context(1)



            with c as mult:

                y = x + mult



            y *= c.count

            return y



        def test_pass(x: torch.Tensor) -> torch.Tensor:

            

            c = Context(1)



            with c as mult:

                pass



            x *= c.count

            return x



        def test_early_return(x: torch.Tensor, c: Context) -> torch.Tensor:

            

            with c as mult:

                y = x + mult

                return y



            x = y + y

            return x



        def test_conditional_early_return(x: torch.Tensor, c: Context) -> torch.Tensor:

            

            with c as mult:

                y = x + mult

                if mult > 0:

                    return y



            x = y + y

            return x



        def test_break(x: torch.Tensor, c: Context, l: List[int]) -> torch.Tensor:

            

            with c as mult:

                for a in l:

                    if a == 0:

                        break

                    x += a * mult



            return x



        def test_continue(x: torch.Tensor, c: Context, l: List[int]) -> torch.Tensor:

            

            with c as mult:

                for a in l:

                    if a == 0:

                        continue

                    x += a * mult



            return x



        def test_serial(x: torch.Tensor) -> torch.Tensor:

            

            c = Context(1)



            with c as mult:

                y = x + mult



            with c as mult:

                y *= mult



            return y



        def test_nested(x: torch.Tensor) -> torch.Tensor:

            

            c = Context(1)



            with c as m:

                with c as n:

                    y = x + n



                y *= m



            return y



        def test_combined(x: torch.Tensor) -> torch.Tensor:

            

            c = Context(1)

            d = Context(2)



            with c as m, d as n:

                y = x + (m + n)



            return y



        test_input = torch.randn(2, 2)

        test_context = Context(2)

        test_list = [2, 0, 1, 3, 0, 2]



        self.checkScript(test_basic, (test_input,))

        self.checkScript(test_pass, (test_input,))

        self.checkScript(test_early_return, (test_input, test_context))

        self.checkScript(test_break, (test_input, test_context, test_list))

        self.checkScript(test_continue, (test_input, test_context, test_list))

        self.assertEqual(test_context.count, 2)

        self.checkScript(test_serial, (test_input,))

        self.checkScript(test_nested, (test_input,))

        self.checkScript(test_combined, (test_input,))



    def test_with_no_as(self):

        



        @torch.jit.script

        class Context:

            



            def __init__(self, start: int):

                self.count = torch.tensor([start], dtype=torch.double)



            def __enter__(self):

                self.count.add_(0.3)

                return self.count



            def __exit__(self, type: Any, value: Any, tb: Any):

                self.count.sub_(0.3)



        make_global(Context)



        def test_basic(x: torch.Tensor) -> torch.Tensor:

            



            c = Context(1)



            with c:

                y = x + c.count



            y *= c.count

            return y



        def test_pass(x: torch.Tensor) -> torch.Tensor:

            

            c = Context(1)



            with c:

                pass



            x *= c.count

            return x



        def test_early_return(x: torch.Tensor, c: Context) -> torch.Tensor:

            

            with c:

                y = x + c.count

                return y



            x = y + y

            return x



        def test_conditional_early_return(x: torch.Tensor, c: Context) -> torch.Tensor:

            

            with c:

                y = x + c.count

                if c.count > 0:

                    return y



            x = y + y

            return x



        def test_break(x: torch.Tensor, c: Context, l: List[int]) -> torch.Tensor:

            

            with c:

                for a in l:

                    if a == 0:

                        break

                    x += a * c.count



            return x



        def test_continue(x: torch.Tensor, c: Context, l: List[int]) -> torch.Tensor:

            

            with c:

                for a in l:

                    if a == 0:

                        continue

                    x += a * c.count



            return x



        def test_serial(x: torch.Tensor) -> torch.Tensor:

            

            c = Context(1)



            with c:

                y = x + c.count



            with c:

                y *= c.count



            return y



        def test_nested(x: torch.Tensor) -> torch.Tensor:

            

            c = Context(1)



            with c:

                with c:

                    y = x + c.count



                y *= c.count



            return y



        def test_combined(x: torch.Tensor) -> torch.Tensor:

            

            c = Context(1)

            d = Context(2)



            with c, d:

                y = x + (c.count + d.count)



            return y



        test_input = torch.randn(2, 2)

        test_context = Context(2)

        test_list = [2, 0, 1, 3, 0, 2]



        self.checkScript(test_basic, (test_input,))

        self.checkScript(test_pass, (test_input,))

        self.checkScript(test_early_return, (test_input, test_context))

        self.checkScript(test_break, (test_input, test_context, test_list))

        self.checkScript(test_continue, (test_input, test_context, test_list))

        self.assertEqual(test_context.count, 2)

        self.checkScript(test_serial, (test_input,))

        self.checkScript(test_nested, (test_input,))

        self.checkScript(test_combined, (test_input,))



    def test_with_exceptions(self):

        



        @torch.jit.script

        class Context:

            



            def __init__(self, start: int):

                self.count = torch.tensor([start], dtype=torch.double)



            def __enter__(self):

                self.count.add_(0.3)

                return self.count



            def __exit__(self, type: Any, value: Any, tb: Any):

                self.count.sub_(0.3)



        make_global(Context)



        @torch.jit.script

        def method_that_raises() -> torch.Tensor:

            raise Exception("raised exception")                



        @torch.jit.script

        def test_exception(x: torch.Tensor, c: Context) -> torch.Tensor:

            

            with c as _:

                x += method_that_raises()



            return x



        @torch.jit.script

        def test_exception_nested(x: torch.Tensor, c: Context) -> torch.Tensor:

            

            with c as _:

                with c as _:

                    x += method_that_raises()



            return x



        @torch.jit.script

        def with_that_raises(c: Context) -> torch.Tensor:

            a = torch.tensor([1])



            with c as _:

                a += method_that_raises()



            return a



        @torch.jit.script

        def test_exception_fn_call(x: torch.Tensor, c: Context) -> torch.Tensor:

            

            with c as _:

                x += with_that_raises(c)



            return x



        c = Context(1)



                                                                                                

                                                                                                 

                  

        with self.assertRaisesRegexWithHighlight(

            Exception, r"raised exception", 'raise Exception("raised exception'

        ):

            test_exception(torch.randn(2), c)

        self.assertEqual(c.count, 1)



        with self.assertRaisesRegexWithHighlight(

            Exception, r"raised exception", 'raise Exception("raised exception'

        ):

            test_exception_nested(torch.randn(2), c)

        self.assertEqual(c.count, 1)



        with self.assertRaisesRegexWithHighlight(

            Exception, r"raised exception", 'raise Exception("raised exception'

        ):

            test_exception_fn_call(torch.randn(2), c)

        self.assertEqual(c.count, 1)



    def test_with_errors(self):

        



        @torch.jit.script

        class NoEnterNoExit:

            



            def __init__(self) -> None:

                self.count = 1



        @torch.jit.script

        class BadEnter:

            



            def __init__(self) -> None:

                self.count = 1



            def __enter__(self, incr: int):                 

                self.count += incr



            def __exit__(self, type: Any, value: Any, tb: Any):

                pass



        @torch.jit.script

        class BadExit:

            



            def __init__(self) -> None:

                self.count = 1



            def __enter__(self):

                self.count += 1



            def __exit__(self, type: Any, value: Any):                 

                pass



        @torch.jit.script

        class ExitIncorrectTypes:

            



            def __init__(self) -> None:

                self.count = 1



            def __enter__(self):

                self.count += 1



            def __exit__(self, type: Any, value: int, tb: int):

                pass



        def test_no_enter_no_exit(x: torch.Tensor, cm: NoEnterNoExit) -> torch.Tensor:

            with cm as _:

                pass



            return x



        def test_bad_enter(x: torch.Tensor, cm: BadEnter) -> torch.Tensor:

            with cm as _:

                pass



            return x



        def test_bad_exit(x: torch.Tensor, cm: BadExit) -> torch.Tensor:

            with cm as _:

                pass



            return x



        def test_exit_incorrect_types(

            x: torch.Tensor, cm: ExitIncorrectTypes

        ) -> torch.Tensor:

            with cm as _:

                pass



            return x



        def test_enter_without_object():

            with "not_object" as obj:

                pass



        test_tensor = torch.randn(5, dtype=torch.double)



        with self.assertRaisesRegexWithHighlight(

            RuntimeError, r"does not define __enter__ and __exit__ methods", "cm"

        ):

            self.checkScript(test_no_enter_no_exit, (test_tensor, NoEnterNoExit()))



        with self.assertRaisesRegexWithHighlight(

            RuntimeError,

            r"__enter__ must have only one argument and one return value",

            "cm",

        ):

            self.checkScript(test_bad_enter, (test_tensor, BadEnter()))



        with self.assertRaisesRegexWithHighlight(

            RuntimeError, r"__exit__ must have four arguments", "cm"

        ):

            self.checkScript(test_bad_exit, (test_tensor, BadExit()))



        with self.assertRaisesRegexWithHighlight(

            RuntimeError, r"argument 2 of __exit__ must have Any type", "cm"

        ):

            self.checkScript(

                test_exit_incorrect_types, (test_tensor, ExitIncorrectTypes())

            )



        with self.assertRaisesRegexWithHighlight(

            RuntimeError, r"must return an object", '"not_object"'

        ):

            self.checkScript(test_enter_without_object, ())



    def test_with_no_grad(self):

        



                             

        def test_no_grad(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

            with torch.no_grad():

                w = x + y



            return w



        s = torch.jit.script(test_no_grad)

        x = torch.ones(5, 5, requires_grad=True)

        y = torch.ones(5, 5) * 4

        w = s(x, y)



        self.assertFalse(w.requires_grad)

        self.assertRaises(RuntimeError, lambda: w.backward(torch.ones(5, 5)))

        self.assertIsNone(w.grad_fn)



                                                                          

                             

        def test_no_grad_assignment(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

            with torch.no_grad():

                x[0] = y



            return x



        s = torch.jit.script(test_no_grad_assignment)

        z = torch.randn(5)

        w = s(x, z)

        self.assertTrue(w.requires_grad)

        self.assertIsNone(w.grad_fn)



                                                                            

                             

        class NoGradModule(torch.nn.Module):

            @torch.jit.ignore

            def adder(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

                w = x + y

                return w



            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

                with torch.no_grad():

                    w = self.adder(x, y)



                return w



        s = torch.jit.script(NoGradModule())

        w = s(x, y)



        self.assertFalse(w.requires_grad)



    @skipIfTorchDynamo("Torchdynamo cannot correctly handle profiler.profile calls")

    def test_with_record_function(self):

        



        def with_rf(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

            with torch.autograd.profiler.record_function("foo"):

                                         

                with torch.autograd.profiler.record_function("nested"):

                    a = x + y

            return a



        scripted = torch.jit.script(with_rf)

        x, y = torch.ones(2), torch.ones(2)

        with torch.autograd.profiler.profile() as p:

            scripted(x, y)



                                                      

        p.key_averages()

        function_events = p.function_events

                                                   

        rf_events = [evt for evt in function_events if evt.name == "foo"]

        self.assertEqual(len(rf_events), 1)

        rf_event = rf_events[0]

        child_events = rf_event.cpu_children

                                                     

        self.assertTrue("nested" in (child.name for child in child_events))

        nested_function_event = [

            evt for evt in function_events if evt.name == "nested"

        ][0]

                                                              

        nested_child_events = nested_function_event.cpu_children

        self.assertTrue("aten::add" in (child.name for child in nested_child_events))





if __name__ == "__main__":

    raise_on_run_directly("test/test_jit.py")

