from __future__ import annotations



from dataclasses import dataclass

from typing import TYPE_CHECKING



from torchgen.api.types.types_base import Binding, CType, Expr





if TYPE_CHECKING:

    from collections.abc import Iterator, Sequence



    from torchgen.model import (

        BackendIndex,

        FunctionSchema,

        NativeFunction,

        NativeFunctionsGroup,

        NativeFunctionsViewGroup,

    )





@dataclass(frozen=True)

class CppSignature:

    



                                               

    func: FunctionSchema



                                                                    

    method: bool



                                                                                           

                                                                                   

    faithful: bool



                                                                          

                                                                        

                                          

     

                                                              

    symint: bool



                                                                             

    cpp_no_default_args: set[str]



                                                                       

                                                                     

                                                                        

                                       

    fallback_binding: bool = False



                                                               

                                                                   

                            

    def arguments(self) -> Sequence[Binding]:

        return cpp.arguments(

            self.func.arguments,

            faithful=self.faithful,

            symint=self.symint,

            method=self.method,

            cpp_no_default_args=self.cpp_no_default_args,

        )



    def name(self, *, suppress_symint_suffix: bool = False) -> str:

        n = cpp.name(

            self.func,

            faithful_name_for_out_overloads=self.faithful,

            symint_overload=False if suppress_symint_suffix else self.symint,

        )

        if self.fallback_binding:

            n = f"__dispatch_{n}"

        return n



                                                   

    def decl(

        self,

        *,

        name: str | None = None,

        prefix: str = "",

        is_redispatching_fn: bool = False,

        suppress_symint_suffix: bool = False,

    ) -> str:

        returns_type = cpp.returns_type(

            self.func.returns, symint=self.symint

        ).cpp_type()

        cpp_args = [a.decl() for a in self.arguments()]

        if is_redispatching_fn:

            cpp_args = ["c10::DispatchKeySet dispatchKeySet"] + cpp_args

        cpp_args_str = ", ".join(cpp_args)

        if name is None:

            name = prefix + self.name(suppress_symint_suffix=suppress_symint_suffix)

        return f"{returns_type} {name}({cpp_args_str})"



                                                                 

                                  

    def defn(

        self,

        *,

        name: str | None = None,

        prefix: str = "",

        is_redispatching_fn: bool = False,

    ) -> str:

        returns_type = cpp.returns_type(

            self.func.returns, symint=self.symint

        ).cpp_type()

        cpp_args = [a.defn() for a in self.arguments()]

        if is_redispatching_fn:

            cpp_args = ["c10::DispatchKeySet dispatchKeySet"] + cpp_args

        cpp_args_str = ", ".join(cpp_args)

        if name is None:

            name = prefix + self.name()

        return f"{returns_type} {name}({cpp_args_str})"



    def ptr_type(self) -> str:

        args_types_str = ", ".join(a.type for a in self.arguments())

        return f"{cpp.returns_type(self.func.returns, symint=self.symint).cpp_type()} (*)({args_types_str})"



                                                                  

    def type(self) -> str:

        args_types_str = ", ".join(a.type for a in self.arguments())

        return f"{cpp.returns_type(self.func.returns, symint=self.symint).cpp_type()} ({args_types_str})"





                                                         

                                                              

                                                            

                

@dataclass(frozen=True)

class CppSignatureGroup:

    func: FunctionSchema

    signature: CppSignature

    faithful_signature: CppSignature | None

    symint_signature: CppSignature | None

    symint_faithful_signature: CppSignature | None



    def most_faithful_signature(self) -> CppSignature:

        if self.faithful_signature:

            return self.faithful_signature

        else:

            return self.signature



    def signatures(self, *, symint: bool = True) -> Iterator[CppSignature]:

        yield self.signature

        if self.faithful_signature:

            yield self.faithful_signature

        if symint:

            if self.symint_signature:

                yield self.symint_signature

            if self.symint_faithful_signature:

                yield self.symint_faithful_signature



    @staticmethod

    def from_native_function(

        f: NativeFunction, *, method: bool, fallback_binding: bool = False

    ) -> CppSignatureGroup:

        func = f.func



        def make_sig(*, faithful: bool, symint: bool) -> CppSignature:

            return CppSignature(

                func=func,

                faithful=faithful,

                symint=symint,

                method=method,

                fallback_binding=fallback_binding,

                cpp_no_default_args=f.cpp_no_default_args,

            )



        def make_sigs(*, symint: bool) -> tuple[CppSignature, CppSignature | None]:

            faithful_signature: CppSignature | None = None

            if func.arguments.tensor_options is not None or len(func.arguments.out) > 0:

                faithful_signature = make_sig(faithful=True, symint=symint)

            signature = make_sig(faithful=False, symint=symint)

            return signature, faithful_signature



        signature, faithful_signature = make_sigs(symint=False)

        symint_signature: CppSignature | None = None

        symint_faithful_signature: CppSignature | None = None

        if func.has_symint():

            symint_signature, symint_faithful_signature = make_sigs(symint=True)



        return CppSignatureGroup(

            func=func,

            signature=signature,

            faithful_signature=faithful_signature,

            symint_signature=symint_signature,

            symint_faithful_signature=symint_faithful_signature,

        )





@dataclass(frozen=True)

class DispatcherSignature:

                                               

    func: FunctionSchema



                                                                      

                                                                                    

                                          

    prefix: str = ""



    symint: bool = True



    def arguments(self) -> list[Binding]:

        return dispatcher.arguments(self.func, symint=self.symint)



    def name(self) -> str:

        return self.prefix + dispatcher.name(self.func)



    def decl(self, name: str | None = None) -> str:

        args_str = ", ".join(a.decl() for a in self.arguments())

        if name is None:

            name = self.name()

        return f"{self.returns_type().cpp_type()} {name}({args_str})"



    def defn(

        self, name: str | None = None, *, is_redispatching_fn: bool = False

    ) -> str:

        args = [a.defn() for a in self.arguments()]

        if is_redispatching_fn:

            args = ["c10::DispatchKeySet dispatchKeySet"] + args

        args_str = ", ".join(args)

        if name is None:

            name = self.name()

        return f"{self.returns_type().cpp_type()} {name}({args_str})"



    def exprs(self) -> list[Expr]:

        return [Expr(a.name, a.nctype) for a in self.arguments()]



    def returns_type(self) -> CType:

        return dispatcher.returns_type(self.func.returns, symint=self.symint)



    def ptr_type(self) -> str:

        dispatcher_args_types_str = ", ".join(a.type for a in self.arguments())

        return f"{self.returns_type().cpp_type()} (*)({dispatcher_args_types_str})"



                                                                  

    def type(self) -> str:

        dispatcher_args_types_str = ", ".join(a.type for a in self.arguments())

        return f"{self.returns_type().cpp_type()} ({dispatcher_args_types_str})"



    @staticmethod

    def from_schema(

        func: FunctionSchema, *, prefix: str = "", symint: bool = True

    ) -> DispatcherSignature:

        return DispatcherSignature(func, prefix, symint)





@dataclass(frozen=True)

class NativeSignature:

                                               

    func: FunctionSchema



    symint: bool



    prefix: str = ""



    def name(self) -> str:

        return self.prefix + native.name(self.func)



    def decl(self, name: str | None = None) -> str:

        args_str = ", ".join(a.decl() for a in self.arguments())

        if name is None:

            name = self.name()

        return f"{native.returns_type(self.func.returns, symint=self.symint).cpp_type()} {name}({args_str})"



    def defn(self, name: str | None = None) -> str:

        args_str = ", ".join(a.defn() for a in self.arguments())

        if name is None:

            name = self.name()

        return f"{native.returns_type(self.func.returns, symint=self.symint).cpp_type()} {name}({args_str})"



    def ptr_type(self) -> str:

                                                   

        args_str = ", ".join(a.defn() for a in self.arguments())

        return f"{native.returns_type(self.func.returns, symint=self.symint).cpp_type()} (*)({args_str})"



    def arguments(self) -> list[Binding]:

        return native.arguments(self.func, symint=self.symint)



    def returns_type(self) -> CType:

        return native.returns_type(self.func.returns, symint=self.symint)



    def dispatcher_exprs(self) -> list[Expr]:

        return translate.translate(

            self.arguments(), dispatcher.arguments(self.func), method=False

        )





@dataclass(frozen=True)

class ViewInverseSignature:

    g: NativeFunctionsViewGroup



    def name(self) -> str:

        return functionalization.reverse_name(self.g.view, include_namespace=False)



    def decl(self) -> str:

        return_type = functionalization.returns_type(self.g.view.func)

        decls = [

            a.decl()

            for a in functionalization.inner_arguments(

                self.g.view.func, is_reverse=True

            )

        ]

        return f"static {return_type.cpp_type()} {self.name()}({', '.join(decls)});"





@dataclass(frozen=True)

class FunctionalizationLambda:

    g: NativeFunctionsViewGroup



                                                                 

    is_reverse: bool



    def captures(self) -> list[Expr]:

                                                                                                                            

                                                                                                                  

                                       

        outer_ctx = dispatcher.arguments(self.g.view.func) + [

            functionalization.reapply_views_binding,

            functionalization.inverse_return_mode_binding,

        ]

        capture_bindings = functionalization.capture_arguments(

            self.g.view.func, is_reverse=self.is_reverse

        )

                                                                       

                                                                              

        capture_exprs = translate.translate(

            outer_ctx, capture_bindings, method=False, allow_expensive_conversions=True

        )

        return capture_exprs



    def decl(self) -> str:

        return_type = functionalization.returns_type(self.g.view.func)

        capture_str = ", ".join(

            f"{val.type.name} = {val.expr}" for val in self.captures()

        )

        decls = [

            a.decl()

            for a in functionalization.outer_arguments(is_reverse=self.is_reverse)

        ]

        return f"[{capture_str}]({', '.join(decls)}) -> {return_type.cpp_type()}"



    def inner_call(self, *, reapply_views: bool | None = None) -> str:

        inner_call_name = functionalization.name(

            self.g,

            is_reverse=self.is_reverse,

            include_namespace=True,

            reapply_views=reapply_views,

        )



        arg_ctx = functionalization.outer_arguments(is_reverse=self.is_reverse)

        capture_ctx = functionalization.capture_arguments(

            self.g.view.func, is_reverse=self.is_reverse

        )

        full_ctx = arg_ctx + capture_ctx



        assert self.g.view_copy is not None

        call_bindings = functionalization.inner_arguments(

            self.g.view_copy.func, is_reverse=self.is_reverse

        )

        maybe_index = functionalization.inner_call_index(self.g.view_copy.func)

        call_exprs = [

            e.expr for e in translate.translate(full_ctx, call_bindings, method=False)

        ]

        if not self.is_reverse and maybe_index is not None:

            return f"{inner_call_name}({', '.join(call_exprs)})[{maybe_index.name}];"

        else:

            return f"{inner_call_name}({', '.join(call_exprs)});"



    @staticmethod

    def from_func(

        g: NativeFunctionsViewGroup, *, is_reverse: bool

    ) -> FunctionalizationLambda:

        return FunctionalizationLambda(g, is_reverse)





@dataclass(frozen=True)

class StructuredImplSignature:

    g: NativeFunctionsGroup

    name: str



    def defn(self, name: str | None = None) -> str:

        args_str = ", ".join(a.defn() for a in self.arguments())

        return f"TORCH_IMPL_FUNC({self.name})({args_str})"



    def arguments(self) -> list[Binding]:

        return structured.impl_arguments(self.g)





                  





def kernel_signature(

    f: NativeFunction, backend_index: BackendIndex, *, prefix: str = ""

) -> NativeSignature | DispatcherSignature:

                                                    

                                                                     

                                                                       

                                                                                   

                                                                                      

                                                                                              

                                                                

                                                                                             

                                                          

    meta = backend_index.get_kernel(f)

    symint = meta is not None and meta.supports_symint()

    if symint:

        assert f.func.has_symint(), (

            f"attempted to define symint kernel for {backend_index.dispatch_key} without SymInt in schema"

        )

    if backend_index.external:

        return DispatcherSignature.from_schema(f.func, prefix=prefix, symint=symint)

    else:

        return NativeSignature(f.func, prefix=prefix, symint=symint)





                          

from torchgen.api import (

    cpp,

    dispatcher,

    functionalization,

    native,

    structured,

    translate,

)

