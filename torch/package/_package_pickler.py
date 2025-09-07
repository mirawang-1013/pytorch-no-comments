                          

from pickle import (                              

    _compat_pickle,

    _extension_registry,

    _getattribute,

    _Pickler,

    EXT1,

    EXT2,

    EXT4,

    GLOBAL,

    PicklingError,

    STACK_GLOBAL,

)

from struct import pack

from types import FunctionType



from .importer import Importer, ObjMismatchError, ObjNotFoundError, sys_importer





class _PyTorchLegacyPickler(_Pickler):

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self._persistent_id = None



    def persistent_id(self, obj):

        if self._persistent_id is None:

            return super().persistent_id(obj)

        return self._persistent_id(obj)





class PackagePickler(_PyTorchLegacyPickler):

    



    def __init__(self, importer: Importer, *args, **kwargs):

        self.importer = importer

        super().__init__(*args, **kwargs)



                                                                          

                                                                           

                                                                             

                                                                               

                                                                           

                            

        self.dispatch = _Pickler.dispatch.copy()                      

        self.dispatch[FunctionType] = PackagePickler.save_global                            



    def save_global(self, obj, name=None):

                          

                                                                  

                                                                          

                        

        write = self.write                              

        memo = self.memo                              



                                                                              

        try:

            module_name, name = self.importer.get_name(obj, name)

        except (ObjNotFoundError, ObjMismatchError) as err:

            raise PicklingError(f"Can't pickle {obj}: {str(err)}") from err



        module = self.importer.import_module(module_name)

        _, parent = _getattribute(module, name)

                     



        if self.proto >= 2:                              

            code = _extension_registry.get((module_name, name))

            if code:

                assert code > 0

                if code <= 0xFF:

                    write(EXT1 + pack("<B", code))

                elif code <= 0xFFFF:

                    write(EXT2 + pack("<H", code))

                else:

                    write(EXT4 + pack("<i", code))

                return

        lastname = name.rpartition(".")[2]

        if parent is module:

            name = lastname

                                                                       

        if self.proto >= 4:                              

            self.save(module_name)                              

            self.save(name)                              

            write(STACK_GLOBAL)

        elif parent is not module:

            self.save_reduce(getattr, (parent, lastname))                              

        elif self.proto >= 3:                              

            write(

                GLOBAL

                + bytes(module_name, "utf-8")

                + b"\n"

                + bytes(name, "utf-8")

                + b"\n"

            )

        else:

            if self.fix_imports:                              

                r_name_mapping = _compat_pickle.REVERSE_NAME_MAPPING

                r_import_mapping = _compat_pickle.REVERSE_IMPORT_MAPPING

                if (module_name, name) in r_name_mapping:

                    module_name, name = r_name_mapping[(module_name, name)]

                elif module_name in r_import_mapping:

                    module_name = r_import_mapping[module_name]

            try:

                write(

                    GLOBAL

                    + bytes(module_name, "ascii")

                    + b"\n"

                    + bytes(name, "ascii")

                    + b"\n"

                )

            except UnicodeEncodeError as exc:

                raise PicklingError(

                    f"can't pickle global identifier '{module}.{name}' using "

                    f"pickle protocol {self.proto:d}"                              

                ) from exc



        self.memoize(obj)                              





def create_pickler(data_buf, importer, protocol=4):

    if importer is sys_importer:

                                                                

                                                                   

        return _PyTorchLegacyPickler(data_buf, protocol=protocol)

    else:

        return PackagePickler(importer, data_buf, protocol=protocol)

