                          

import importlib

import logging

from abc import ABC, abstractmethod

from pickle import (                              

    _getattribute,

    _Pickler,

    whichmodule as _pickle_whichmodule,

)

from types import ModuleType

from typing import Any, Optional



from ._mangling import demangle, get_mangle_prefix, is_mangled





__all__ = ["ObjNotFoundError", "ObjMismatchError", "Importer", "OrderedImporter"]

log = logging.getLogger(__name__)





class ObjNotFoundError(Exception):

    





class ObjMismatchError(Exception):

    





class Importer(ABC):

    



    modules: dict[str, ModuleType]



    @abstractmethod

    def import_module(self, module_name: str) -> ModuleType:

        



    def get_name(self, obj: Any, name: Optional[str] = None) -> tuple[str, str]:

        

        if name is None and obj and _Pickler.dispatch.get(type(obj)) is None:

                                                                               

                                                              

                                                     

            reduce = getattr(obj, "__reduce__", None)

            if reduce is not None:

                try:

                    rv = reduce()

                    if isinstance(rv, str):

                        name = rv

                except Exception:

                    pass

        if name is None:

            name = getattr(obj, "__qualname__", None)

        if name is None:

            name = obj.__name__



        orig_module_name = self.whichmodule(obj, name)

                                                                              

                                                                            

                  

        module_name = demangle(orig_module_name)



                                                                    

        try:

            module = self.import_module(module_name)

            obj2, _ = _getattribute(module, name)

        except (ImportError, KeyError, AttributeError):

            raise ObjNotFoundError(

                f"{obj} was not found as {module_name}.{name}"

            ) from None



        if obj is obj2:

            return module_name, name



        def get_obj_info(obj):

            assert name is not None

            module_name = self.whichmodule(obj, name)

            is_mangled_ = is_mangled(module_name)

            location = (

                get_mangle_prefix(module_name)

                if is_mangled_

                else "the current Python environment"

            )

            importer_name = (

                f"the importer for {get_mangle_prefix(module_name)}"

                if is_mangled_

                else "'sys_importer'"

            )

            return module_name, location, importer_name



        obj_module_name, obj_location, obj_importer_name = get_obj_info(obj)

        obj2_module_name, obj2_location, obj2_importer_name = get_obj_info(obj2)

        msg = (

            f"\n\nThe object provided is from '{obj_module_name}', "

            f"which is coming from {obj_location}."

            f"\nHowever, when we import '{obj2_module_name}', it's coming from {obj2_location}."

            "\nTo fix this, make sure this 'PackageExporter's importer lists "

            f"{obj_importer_name} before {obj2_importer_name}."

        )

        raise ObjMismatchError(msg)



    def whichmodule(self, obj: Any, name: str) -> str:

        

        module_name = getattr(obj, "__module__", None)

        if module_name is not None:

            return module_name



                                                                                    

                                                                              

        for module_name, module in self.modules.copy().items():

            if (

                module_name == "__main__"

                or module_name == "__mp_main__"             

                or module is None

            ):

                continue

            try:

                if _getattribute(module, name)[0] is obj:

                    return module_name

            except AttributeError:

                pass



        return "__main__"





class _SysImporter(Importer):

    



    def import_module(self, module_name: str):

        return importlib.import_module(module_name)



    def whichmodule(self, obj: Any, name: str) -> str:

        return _pickle_whichmodule(obj, name)





sys_importer = _SysImporter()





class OrderedImporter(Importer):

    



    def __init__(self, *args):

        self._importers: list[Importer] = list(args)



    def _is_torchpackage_dummy(self, module):

        

        if not getattr(module, "__torch_package__", False):

            return False

        if not hasattr(module, "__path__"):

            return False

        if not hasattr(module, "__file__"):

            return True

        return module.__file__ is None



    def get_name(self, obj: Any, name: Optional[str] = None) -> tuple[str, str]:

        for importer in self._importers:

            try:

                return importer.get_name(obj, name)

            except (ObjNotFoundError, ObjMismatchError) as e:

                warning_message = (

                    f"Tried to call get_name with obj {obj}, "

                    f"and name {name} on {importer} and got {e}"

                )

                log.warning(warning_message)

        raise ObjNotFoundError(

            f"Could not find obj {obj} and name {name} in any of the importers {self._importers}"

        )



    def import_module(self, module_name: str) -> ModuleType:

        last_err = None

        for importer in self._importers:

            if not isinstance(importer, Importer):

                raise TypeError(

                    f"{importer} is not a Importer. "

                    "All importers in OrderedImporter must inherit from Importer."

                )

            try:

                module = importer.import_module(module_name)

                if self._is_torchpackage_dummy(module):

                    continue

                return module

            except ModuleNotFoundError as err:

                last_err = err



        if last_err is not None:

            raise last_err

        else:

            raise ModuleNotFoundError(module_name)



    def whichmodule(self, obj: Any, name: str) -> str:

        for importer in self._importers:

            module_name = importer.whichmodule(obj, name)

            if module_name != "__main__":

                return module_name



        return "__main__"

