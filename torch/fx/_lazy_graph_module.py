                          

from contextlib import contextmanager



from torch.fx.graph_module import (

    _format_import_block,

    GraphModule,

    reduce_graph_module,

    reduce_package_graph_module,

)

from torch.package import PackageExporter, sys_importer



from ._compatibility import compatibility





_use_lazy_graph_module_flag = False

_force_skip_lazy_graph_module_flag = False





@compatibility(is_backward_compatible=False)

@contextmanager

def _force_skip_lazy_graph_module():

    

    try:

        global _force_skip_lazy_graph_module_flag

        prior = _force_skip_lazy_graph_module_flag

        _force_skip_lazy_graph_module_flag = True

        yield

    finally:

        _force_skip_lazy_graph_module_flag = prior





@compatibility(is_backward_compatible=False)

@contextmanager

def _use_lazy_graph_module(should_use: bool):

    try:

        global _use_lazy_graph_module_flag

        prior = _use_lazy_graph_module_flag

        _use_lazy_graph_module_flag = (

            should_use and not _force_skip_lazy_graph_module_flag

        )

        yield

    finally:

        _use_lazy_graph_module_flag = prior





@compatibility(is_backward_compatible=False)

def _get_graph_module_cls():

    return _LazyGraphModule if _use_lazy_graph_module_flag else GraphModule





def _make_graph_module(*args, graph_module_cls=None, **kwargs):

    if graph_module_cls is None:

        graph_module_cls = _get_graph_module_cls()



    return graph_module_cls(*args, **kwargs)





@compatibility(is_backward_compatible=False)

class _LazyGraphModule(GraphModule):

    



    @classmethod

    def from_graphmodule(cls, gm: GraphModule):

        if isinstance(gm, _LazyGraphModule):

            return gm

        else:

            return _LazyGraphModule(gm, gm.graph)



    @staticmethod

    def force_recompile(gm):

        

        if isinstance(gm, _LazyGraphModule):

            gm.real_recompile()



    def real_recompile(self):

        if self._needs_recompile():

            self._real_recompile()



    @classmethod

    def _needs_recompile(cls):

        return cls.forward is cls._lazy_forward



    def _lazy_forward(self, *args, **kwargs):

                                                                             

                                                                    

                                                                            

                                  

        self.real_recompile()

        assert not self._needs_recompile()



                                                                       

                                                                        

                  

        return self(*args, **kwargs)



    forward = _lazy_forward



    def __reduce_package__(self, exporter: PackageExporter):

        

        python_code = self._real_recompile()

        dict_without_graph = self.__dict__.copy()

        dict_without_graph["_graphmodule_cls_name"] = self.__class__.__name__

        del dict_without_graph["_graph"]



        generated_module_name = f"fx-generated._{exporter.get_unique_id()}"

        import_block = _format_import_block(python_code.globals, exporter.importer)

        module_code = import_block + self.code

        exporter.save_source_string(generated_module_name, module_code)

        return (

            reduce_package_graph_module,

            (dict_without_graph, generated_module_name),

        )



    def __reduce__(self):

        

        python_code = self._real_recompile()

        dict_without_graph = self.__dict__.copy()

        import_block = _format_import_block(python_code.globals, sys_importer)

        del dict_without_graph["_graph"]

        return (reduce_graph_module, (dict_without_graph, import_block))



    def _real_recompile(self):

        return super().recompile()



    @classmethod

    def recompile(cls):

        cls.forward = cls._lazy_forward



    @property

    def code(self) -> str:

        self.real_recompile()

        return super().code



    def __str__(self) -> str:

        

        self.real_recompile()

        return super().__str__()

